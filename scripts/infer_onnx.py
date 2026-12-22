#!/usr/bin/env python3
"""Pure ONNX Runtime inference for Qwen3-Thai-Em (Zero-Shot Voice Cloning + Inline Thai Emotions).

Runs 100% on `onnxruntime` + `numpy` + `librosa` + `soundfile` + `transformers` tokenizer
(NO PyTorch required at runtime!).

Example:
  python3 scripts/infer_onnx.py \
    --onnx-dir models/qwen3_thai_em_onnx \
    --ref-audio path/to/ref.wav \
    --text "[neutral]ผมมีข่าวร้าย [sad]คุณยายจากเราไปแล้ว" \
    --out output_onnx.wav
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List, Optional

import librosa
import numpy as np
import onnxruntime as ort
import soundfile as sf
from transformers import AutoTokenizer


def extract_ref_mel(audio_path: Path, sr_target: int = 24000) -> np.ndarray:
    """Exact match to Qwen3-TTS `mel_spectrogram` in pure numpy/librosa -> [1, T_mel, 128]."""
    wav, sr = librosa.load(str(audio_path), sr=sr_target, mono=True)
    wav = wav.astype(np.float32)

    n_fft = 1024
    hop_size = 256
    win_size = 1024
    pad = (n_fft - hop_size) // 2
    wav_padded = np.pad(wav, (pad, pad), mode="reflect")

    stft = librosa.stft(
        wav_padded,
        n_fft=n_fft,
        hop_length=hop_size,
        win_length=win_size,
        window="hann",
        center=False,
    )
    mag = np.sqrt(np.real(stft) ** 2 + np.imag(stft) ** 2 + 1e-9).astype(np.float32)
    mel_basis = librosa.filters.mel(
        sr=sr_target, n_fft=n_fft, n_mels=128, fmin=0.0, fmax=12000.0
    ).astype(np.float32)
    mel = np.matmul(mel_basis, mag)
    log_mel = np.log(np.clip(mel, 1e-5, None))  # [128, T_mel]
    return log_mel.T[None, :, :].astype(np.float32)  # [1, T_mel, 128]


def sample_token(
    logits: np.ndarray,
    generated: List[int],
    eos_id: int,
    vocab_size: int,
    temperature: float = 0.9,
    top_k: int = 50,
    top_p: float = 1.0,
    repetition_penalty: float = 1.05,
    rng: Optional[np.random.Generator] = None,
) -> int:
    logits = logits.astype(np.float64).copy()

    # Suppress special codec tokens [2048 .. vocab_size-1] except eos_id
    for tid in range(2048, vocab_size):
        if tid != eos_id:
            logits[tid] = -1e9

    # Repetition penalty
    if repetition_penalty != 1.0 and generated:
        for tid in set(generated):
            if logits[tid] > 0:
                logits[tid] /= repetition_penalty
            else:
                logits[tid] *= repetition_penalty

    if temperature <= 0.0:
        return int(np.argmax(logits))

    logits /= temperature

    # Top-k filtering
    if 0 < top_k < logits.shape[0]:
        top_idx = np.argpartition(logits, -top_k)[-top_k:]
        mask = np.full_like(logits, -1e9)
        mask[top_idx] = logits[top_idx]
        logits = mask

    # Softmax
    logits -= np.max(logits)
    probs = np.exp(logits)
    probs /= np.sum(probs)

    # Top-p (nucleus) filtering
    if 0.0 < top_p < 1.0:
        order = np.argsort(probs)[::-1]
        sorted_probs = probs[order]
        cum = np.cumsum(sorted_probs)
        cutoff = cum > top_p
        cutoff[0] = False
        probs[order[cutoff]] = 0.0
        probs /= np.sum(probs)

    if rng is None:
        rng = np.random.default_rng()
    return int(rng.choice(len(probs), p=probs))


class Qwen3ThaiEmONNX:
    def __init__(self, onnx_dir: Path, providers: Optional[List[str]] = None):
        self.onnx_dir = Path(onnx_dir)
        self.cfg = json.loads((self.onnx_dir / "onnx_config.json").read_text(encoding="utf-8"))
        self.sp = self.cfg["special_ids"]
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.onnx_dir))

        if providers is None:
            avail = ort.get_available_providers()
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.sess_spk = ort.InferenceSession(str(self.onnx_dir / "speaker_encoder.onnx"), opts, providers=providers)
        self.sess_txt = ort.InferenceSession(str(self.onnx_dir / "text_project.onnx"), opts, providers=providers)
        self.sess_cod = ort.InferenceSession(str(self.onnx_dir / "codec_embed.onnx"), opts, providers=providers)
        self.sess_talker = ort.InferenceSession(str(self.onnx_dir / "talker.onnx"), opts, providers=providers)
        self.sess_cp = ort.InferenceSession(str(self.onnx_dir / "code_predictor.onnx"), opts, providers=providers)
        self.sess_dec = ort.InferenceSession(str(self.onnx_dir / "speech_decoder.onnx"), opts, providers=providers)

    def synthesize(
        self,
        text: str,
        ref_audio: Path,
        max_new_tokens: int = 240,
        temperature: float = 0.9,
        top_k: int = 50,
        top_p: float = 1.0,
        repetition_penalty: float = 1.05,
        seed: int = 42,
    ) -> tuple[np.ndarray, int]:
        rng = np.random.default_rng(seed)
        sp = self.sp
        num_layers = self.cfg["num_layers"]
        num_kv_heads = self.cfg["num_kv_heads"]
        head_dim = self.cfg["head_dim"]
        vocab_size = self.cfg["vocab_size"]

        # 1. Speaker embedding from 3-10s reference audio
        ref_mel = extract_ref_mel(ref_audio, sr_target=self.cfg["sample_rate"])
        spk_embed = self.sess_spk.run(None, {"ref_mel": ref_mel})[0]  # [1, 1024]
        spk_embed = spk_embed.reshape(1, 1, -1)

        # 2. Tokenize assistant text (matching Qwen3-TTS non_streaming_mode=True layout)
        prompt_str = f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"
        full_ids = np.array([self.tokenizer.encode(prompt_str, add_special_tokens=False)], dtype=np.int64)
        role_ids = full_ids[:, :3]      # <|im_start|>assistant\n
        content_ids = full_ids[:, 3:-5] # actual tagged Thai text

        # Special text & codec embeddings
        special_txt_ids = np.array([[sp["tts_bos"], sp["tts_eos"], sp["tts_pad"]]], dtype=np.int64)
        special_txt_emb = self.sess_txt.run(None, {"text_ids": special_txt_ids})[0]
        tts_bos_emb = special_txt_emb[:, 0:1, :]
        tts_eos_emb = special_txt_emb[:, 1:2, :]
        tts_pad_emb = special_txt_emb[:, 2:3, :]

        role_emb = self.sess_txt.run(None, {"text_ids": role_ids})[0]
        content_emb = self.sess_txt.run(None, {"text_ids": content_ids})[0]

        prefill_cod_ids = np.array([[sp["codec_nothink"], sp["codec_think_bos"], sp["codec_think_eos"]]], dtype=np.int64)
        prefill_cod_emb = self.sess_cod.run(None, {"codec_ids": prefill_cod_ids})[0]  # [1, 3, 1024]
        cod_pad_bos = self.sess_cod.run(None, {"codec_ids": np.array([[sp["codec_pad"], sp["codec_bos"]]], dtype=np.int64)})[0]
        cod_pad_emb = cod_pad_bos[:, 0:1, :]
        cod_bos_emb = cod_pad_bos[:, 1:2, :]

        # Assemble prefill sequence (exact non_streaming_mode=True layout):
        #   [0..2]  role_emb
        #   [3..5]  tts_pad + [codec_nothink, codec_think_bos, codec_think_eos]
        #   [6]     tts_pad + spk_embed
        #   [7]     tts_bos + codec_pad
        #   [8..]   [content_emb, tts_eos] + codec_pad
        #   [last]  tts_pad + codec_bos
        block_meta = np.concatenate(
            [
                np.repeat(tts_pad_emb, 4, axis=1) + np.concatenate([prefill_cod_emb, spk_embed], axis=1),
                tts_bos_emb + cod_pad_emb,
            ],
            axis=1,
        )
        text_plus_eos = np.concatenate([content_emb, tts_eos_emb], axis=1)
        block_text = text_plus_eos + np.repeat(cod_pad_emb, text_plus_eos.shape[1], axis=1)
        block_bos = tts_pad_emb + cod_bos_emb

        prefill_embeds = np.concatenate([role_emb, block_meta, block_text, block_bos], axis=1).astype(np.float32)
        prefill_len = prefill_embeds.shape[1]

        # 3. Talker prefill (past_len = 0)
        pos_ids = np.broadcast_to(np.arange(prefill_len, dtype=np.int64)[None, None, :], (3, 1, prefill_len)).copy()
        ort_in = {"inputs_embeds": prefill_embeds, "position_ids": pos_ids}
        empty_kv = np.zeros((1, num_kv_heads, 0, head_dim), dtype=np.float32)
        for i in range(num_layers):
            ort_in[f"past_key_{i}"] = empty_kv
            ort_in[f"past_value_{i}"] = empty_kv

        outs = self.sess_talker.run(None, ort_in)
        logits = outs[0][0, -1, :]              # [3072]
        last_hidden = outs[1][:, -1:, :]        # [1, 1, 1024]
        past_kv = outs[2:]                      # 2 * num_layers tensors

        # 4. Autoregressive 12Hz generation loop
        frames: List[np.ndarray] = []
        generated_c0: List[int] = []
        cur_pos = prefill_len

        for _ in range(max_new_tokens):
            c0 = sample_token(
                logits,
                generated_c0,
                eos_id=sp["codec_eos"],
                vocab_size=vocab_size,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                rng=rng,
            )
            if c0 == sp["codec_eos"]:
                break
            generated_c0.append(c0)

            # Predict RVQ layers 1..15 + summed frame embedding in 1 ONNX call
            c0_arr = np.array([[c0]], dtype=np.int64)
            codes_1_15, summed_embed = self.sess_cp.run(
                None, {"talker_hidden": last_hidden, "code_0": c0_arr}
            )
            frame_codes = np.concatenate([c0_arr, codes_1_15], axis=1)  # [1, 16]
            frames.append(frame_codes)

            # Next talker step: tts_pad_embed + summed_embed
            next_embed = (tts_pad_emb + summed_embed).astype(np.float32)
            next_pos = np.full((3, 1, 1), cur_pos, dtype=np.int64)
            step_in = {"inputs_embeds": next_embed, "position_ids": next_pos}
            for i in range(num_layers):
                step_in[f"past_key_{i}"] = past_kv[2 * i]
                step_in[f"past_value_{i}"] = past_kv[2 * i + 1]

            outs = self.sess_talker.run(None, step_in)
            logits = outs[0][0, -1, :]
            last_hidden = outs[1][:, -1:, :]
            past_kv = outs[2:]
            cur_pos += 1

        if not frames:
            raise RuntimeError("Talker emitted EOS immediately (0 audio frames).")

        # 5. Decode 12Hz RVQ codes -> 24kHz waveform
        codes_seq = np.stack([f[0] for f in frames], axis=1)[None, :, :].astype(np.int64)  # [1, 16, T]
        wav = self.sess_dec.run(None, {"codes": codes_seq})[0][0, 0]
        return wav.astype(np.float32), int(self.cfg["sample_rate"])


def main():
    parser = argparse.ArgumentParser(description="Run Qwen3-Thai-Em ONNX models with ONNX Runtime.")
    parser.add_argument("--onnx-dir", type=Path, default=Path("models/qwen3_thai_em_onnx"))
    parser.add_argument("--ref-audio", type=Path, required=True, help="3-10s reference voice WAV.")
    parser.add_argument("--text", type=str, required=True, help="Thai text with inline emotion tags.")
    parser.add_argument("--out", type=Path, default=Path("output_onnx.wav"))
    parser.add_argument("--max-new-tokens", type=int, default=240)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    engine = Qwen3ThaiEmONNX(args.onnx_dir)
    t_load = time.time() - t0
    t1 = time.time()
    wav, sr = engine.synthesize(
        text=args.text,
        ref_audio=args.ref_audio,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        seed=args.seed,
    )
    dt = time.time() - t1
    dur = len(wav) / float(sr)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.out), wav, sr)
    print(f"Saved {args.out} ({dur:.2f}s @ {sr} Hz | load={t_load:.1f}s | synth={dt:.2f}s | RTF={dt/max(0.01, dur):.2f})")


if __name__ == "__main__":
    main()
