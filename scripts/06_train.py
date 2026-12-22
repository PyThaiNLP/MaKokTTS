#!/usr/bin/env python3
"""Multi-GPU SFT for Qwen3-TTS-12Hz-0.6B-Base (Apache 2.0) — Thai Inline Emotions + Zero-Shot Voice Cloning.

Key fixes over upstream `Qwen3-TTS/finetuning/sft_12hz.py`:
  1. Preserves frozen `speaker_encoder` and `tts_model_type = "base"` for true zero-shot voice cloning.
  2. Multi-speaker fixed-frame `ref_mel` batching (`MultiSpeakerTTSDataset`).
  3. Passes `text_embedding` through `talker.text_projection` (2048 -> 1024 for 0.6B-Base).
  4. Proper DDP gradient sync via `Qwen3EmoTrainWrapper`.
  5. Exact 1-step causal talker alignment (full sequence, no double shift, no clipped `codec_eos`).
  6. Exact unshifted cross-entropy on `sub_talker_logits` (fixes upstream `code_predictor.forward_finetune`
     calling `ForCausalLMLoss` which shifted RVQ layers 1..15 off by +1).
  7. Matches training layout (`non_streaming_mode=True`) during showcase inference.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import soundfile as sf
import torch
from accelerate import Accelerator
from huggingface_hub import snapshot_download
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel
from safetensors.torch import save_file
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoConfig

from qwen3_thai_em.dataset import MultiSpeakerTTSDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("TrainQwen3ThaiEm")

SHOWCASE_TESTS = [
    ("showcase_neutral_to_sad.wav", "[neutral]ผมมีข่าวร้าย [sad]คุณยายจากเราไปแล้ว"),
    ("showcase_happy_to_whisper.wav", "[happy]ยินดีด้วยนะ [whisper]แต่อย่าเพิ่งบอกใครล่ะ"),
    ("showcase_calm_to_angry.wav", "[calm]ใจเย็นก่อนนะครับ [angry]ทำไมไม่ฟังเหตุผลกันบ้างเลย"),
    ("showcase_neutral_to_fear.wav", "[neutral]ได้ยินเสียงอะไรไหม [fear]เหมือนมีคนเดินอยู่ข้างหลังเรา"),
]


@torch.inference_mode()
def generate_zero_shot_showcase(
    ckpt_dir: Path,
    out_dir: Path,
    ref_audio: Path,
    device: str = "cuda:0",
) -> None:
    """Generate zero-shot voice-cloned showcase WAVs after each epoch."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tts = Qwen3TTSModel.from_pretrained(
        str(ckpt_dir),
        device_map=device,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    prompt = tts.create_voice_clone_prompt(ref_audio=str(ref_audio), x_vector_only_mode=True)
    for fname, text in SHOWCASE_TESTS:
        wavs, sr = tts.generate_voice_clone(
            text=text,
            language="Auto",
            voice_clone_prompt=prompt,
            non_streaming_mode=True,
        )
        sf.write(str(out_dir / fname), wavs[0], sr)

    del tts
    torch.cuda.empty_cache()
    logger.info(f"Generated zero-shot showcase WAVs -> {out_dir}")


class Qwen3EmoTrainWrapper(torch.nn.Module):
    """DDP-safe training wrapper with exact 1-step causal talker & unshifted sub-talker CE."""

    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model

    def forward(self, batch):
        m = self.base_model
        input_ids = batch["input_ids"]
        codec_ids = batch["codec_ids"]
        ref_mels = batch["ref_mels"]
        text_embedding_mask = batch["text_embedding_mask"]
        codec_embedding_mask = batch["codec_embedding_mask"]
        attention_mask = batch["attention_mask"]
        codec_0_labels = batch["codec_0_labels"]
        codec_mask = batch["codec_mask"]

        with torch.no_grad():
            speaker_embedding = m.speaker_encoder(
                ref_mels.to(input_ids.device).to(torch.bfloat16)
            )

        input_text_ids = input_ids[:, :, 0]
        input_codec_ids = input_ids[:, :, 1]

        input_text_embedding = m.talker.text_projection(
            m.talker.model.text_embedding(input_text_ids)
        ) * text_embedding_mask
        input_codec_embedding = m.talker.model.codec_embedding(input_codec_ids) * codec_embedding_mask
        input_codec_embedding[:, 6, :] = speaker_embedding

        input_embeddings = input_text_embedding + input_codec_embedding
        for i in range(1, 16):
            codec_i_embedding = m.talker.code_predictor.get_input_embeddings()[i - 1](
                codec_ids[:, :, i]
            )
            input_embeddings = input_embeddings + codec_i_embedding * codec_mask.unsqueeze(-1)

        # Full sequence: ForCausalLMLoss shifts labels left by 1 internally so logits[:, t] -> labels[:, t+1].
        outputs = m.talker(
            inputs_embeds=input_embeddings,
            attention_mask=attention_mask,
            labels=codec_0_labels,
            output_hidden_states=True,
        )

        # hidden_states[:, t] predicts codec_ids[:, t+1] -> align via codec_mask[:, 1:]
        hidden_states = outputs.hidden_states[0][-1]  # [B, T, H]
        shifted_mask = codec_mask[:, 1:]
        talker_hidden_states = hidden_states[:, :-1, :][shifted_mask]
        talker_codec_ids = codec_ids[:, 1:][shifted_mask]

        # Compute exact unshifted CE directly on sub_talker_logits (avoiding upstream double-shift bug).
        sub_talker_logits, _ = m.talker.forward_sub_talker_finetune(
            talker_codec_ids, talker_hidden_states
        )
        sub_talker_loss = torch.nn.functional.cross_entropy(
            sub_talker_logits.reshape(-1, sub_talker_logits.size(-1)),
            talker_codec_ids[:, 1:].reshape(-1),
        )
        return outputs.loss + 0.3 * sub_talker_loss


def save_base_checkpoint(base_local_dir: Path, unwrapped_model, out_dir: Path) -> None:
    """Save a complete HuggingFace-loadable Qwen3-TTS Base checkpoint (keeping speaker_encoder)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in base_local_dir.iterdir():
        dst = out_dir / item.name
        if item.name == "model.safetensors":
            continue
        if item.is_dir():
            shutil.copytree(item, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(item, dst)

    state_dict = {k: v.detach().to("cpu") for k, v in unwrapped_model.state_dict().items()}
    save_file(state_dict, str(out_dir / "model.safetensors"))


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Qwen3-TTS-12Hz-0.6B-Base for Thai Inline Emotions.")
    parser.add_argument("--init-model", type=str, default="Qwen/Qwen3-TTS-12Hz-0.6B-Base")
    parser.add_argument("--train-jsonl", type=Path, default=Path("data/qwen3_codes/train_with_codes.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/qwen3_thai_em"))
    parser.add_argument("--showcase-ref-audio", type=Path, default=None, help="Optional 3-10s WAV for per-epoch zero-shot showcase.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--num-epochs", type=int, default=6)
    parser.add_argument("--ref-mel-frames", type=int, default=360)
    parser.add_argument("--max-steps", type=int, default=0, help="Optional max optimizer steps (0 = full epochs).")
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    accelerator = Accelerator(
        gradient_accumulation_steps=args.grad_accum,
        mixed_precision="bf16",
    )

    if Path(args.init_model).exists():
        base_local_dir = Path(args.init_model)
    else:
        base_local_dir = Path(snapshot_download(args.init_model))

    qwen3tts = Qwen3TTSModel.from_pretrained(
        str(base_local_dir),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    config = AutoConfig.from_pretrained(str(base_local_dir))

    # Freeze speaker_encoder so zero-shot speaker embedding space stays aligned
    for p in qwen3tts.model.speaker_encoder.parameters():
        p.requires_grad_(False)
    qwen3tts.model.speaker_encoder.eval()

    train_data = [
        json.loads(line)
        for line in args.train_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    dataset = MultiSpeakerTTSDataset(
        train_data, qwen3tts.processor, config, ref_mel_frames=args.ref_mel_frames
    )
    train_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=dataset.collate_fn,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    train_wrapper = Qwen3EmoTrainWrapper(qwen3tts.model)
    trainable_params = [p for p in train_wrapper.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    steps_per_epoch = max(1, math.ceil(len(train_loader) / (args.grad_accum * accelerator.num_processes)))
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.num_epochs
    warmup_steps = min(200, max(1, total_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    model, optimizer, train_loader, scheduler = accelerator.prepare(
        train_wrapper, optimizer, train_loader, scheduler
    )

    if accelerator.is_main_process:
        logger.info(
            f"Starting Qwen3-Thai-Em SFT | rows={len(train_data)} | "
            f"epochs={args.num_epochs} | total_steps≈{total_steps} | gpus={accelerator.num_processes}"
        )

    global_step = 0
    t0 = time.time()
    running_loss = 0.0
    log_every = 50 if total_steps > 200 else 1

    for epoch in range(args.num_epochs):
        model.train()
        accelerator.unwrap_model(model).base_model.speaker_encoder.eval()

        for batch in train_loader:
            if args.max_steps > 0 and global_step >= args.max_steps:
                break

            with accelerator.accumulate(model):
                loss = model(batch)
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                global_step += 1
                running_loss += loss.detach().float().item()
                if accelerator.is_main_process and (global_step % log_every == 0 or global_step == total_steps):
                    n_avg = log_every if global_step % log_every == 0 else (global_step % log_every)
                    avg_l = running_loss / max(1, n_avg)
                    running_loss = 0.0
                    dt = time.time() - t0
                    logger.info(
                        f"[Qwen3-Thai-Em] Ep {epoch} | Step {global_step}/{total_steps} | "
                        f"loss={avg_l:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | "
                        f"{global_step/max(0.1, dt):.2f} step/s"
                    )

        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            ckpt_dir = args.output_dir / f"checkpoint-epoch-{epoch}"
            save_base_checkpoint(base_local_dir, accelerator.unwrap_model(model).base_model, ckpt_dir)
            logger.info(f"Saved Base checkpoint -> {ckpt_dir}")
            if args.showcase_ref_audio is not None and args.showcase_ref_audio.exists():
                generate_zero_shot_showcase(
                    ckpt_dir,
                    args.output_dir / f"samples_epoch_{epoch}",
                    ref_audio=args.showcase_ref_audio,
                    device=str(accelerator.device),
                )
        accelerator.wait_for_everyone()

        if args.max_steps > 0 and global_step >= args.max_steps:
            break

    if accelerator.is_main_process:
        logger.info(f"TRAINING COMPLETE! Checkpoints saved in {args.output_dir}")


if __name__ == "__main__":
    main()
