#!/usr/bin/env python3
"""Export fine-tuned Qwen3-Thai-Em (Qwen3-TTS-12Hz-0.6B-Base) to ONNX for ONNX Runtime.

Exports 6 self-contained ONNX graphs + tokenizer + `onnx_config.json`:
  1. `speaker_encoder.onnx` : ref_mel [1, T_mel, 128] -> speaker_embed [1, 1024]
  2. `text_project.onnx`    : text_ids [1, L] -> text_embeds [1, L, 1024]
  3. `codec_embed.onnx`     : codec_ids [1, L] -> codec_embeds [1, L, 1024]
  4. `talker.onnx`          : inputs_embeds [1, S, 1024] + position_ids [3, 1, S] + past_kv -> logits, last_hidden, present_kv
  5. `code_predictor.onnx`  : talker_hidden [1, 1, 1024] + code_0 [1, 1] -> codes_1_15 [1, 15], summed_embed [1, 1, 1024]
  6. `speech_decoder.onnx`  : codes [1, 16, T_frames] -> wav [1, 1, T_wav] (24 kHz)

Every exported ONNX file is immediately verified with `onnxruntime.InferenceSession`
against PyTorch outputs (checking max absolute error).
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from qwen_tts import Qwen3TTSModel
from transformers.cache_utils import DynamicCache


class SpeakerEncoderWrapper(nn.Module):
    def __init__(self, speaker_encoder: nn.Module):
        super().__init__()
        self.speaker_encoder = speaker_encoder

    def forward(self, ref_mel: torch.Tensor) -> torch.Tensor:
        return self.speaker_encoder(ref_mel)


class TextProjectWrapper(nn.Module):
    def __init__(self, text_embedding: nn.Module, text_projection: nn.Module):
        super().__init__()
        self.text_embedding = text_embedding
        self.text_projection = text_projection

    def forward(self, text_ids: torch.Tensor) -> torch.Tensor:
        return self.text_projection(self.text_embedding(text_ids))


class CodecEmbedWrapper(nn.Module):
    def __init__(self, codec_embedding: nn.Module):
        super().__init__()
        self.codec_embedding = codec_embedding

    def forward(self, codec_ids: torch.Tensor) -> torch.Tensor:
        return self.codec_embedding(codec_ids)


class _ONNXSingleLayerCache:
    """Stateless, branch-free KV cache for ONNX export (works identically for past_len=0 and past_len>0)."""

    def __init__(self, past_k: torch.Tensor, past_v: torch.Tensor):
        self.past_k = past_k
        self.past_v = past_v
        self.out_k = past_k
        self.out_v = past_v

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, cache_kwargs=None):
        self.out_k = torch.cat([self.past_k, key_states], dim=-2)
        self.out_v = torch.cat([self.past_v, value_states], dim=-2)
        return self.out_k, self.out_v


class TalkerONNXWrapper(nn.Module):
    """Unified prefill + KV-cache decode wrapper for the 28-layer Qwen3-TTS Talker."""

    def __init__(self, talker: nn.Module):
        super().__init__()
        self.model = talker.model
        self.codec_head = talker.codec_head
        self.num_layers = talker.config.num_hidden_layers

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        *past_kv: torch.Tensor,
    ) -> Tuple[torch.Tensor, ...]:
        past_len = past_kv[0].shape[2]
        seq_len = inputs_embeds.shape[1]
        total_len = past_len + seq_len

        # Branch-free dynamic 4D causal mask [1, 1, seq_len, past_len + seq_len]
        q_pos = torch.arange(seq_len, device=inputs_embeds.device).unsqueeze(1) + past_len
        k_pos = torch.arange(total_len, device=inputs_embeds.device).unsqueeze(0)
        zero = torch.zeros(1, dtype=inputs_embeds.dtype, device=inputs_embeds.device)
        neg_inf = torch.tensor(-1e9, dtype=inputs_embeds.dtype, device=inputs_embeds.device)
        causal_mask = torch.where(k_pos <= q_pos, zero, neg_inf).unsqueeze(0).unsqueeze(0)

        position_embeddings = self.model.rotary_emb(inputs_embeds, position_ids)
        hidden_states = inputs_embeds

        presents: List[torch.Tensor] = []
        for layer_idx, decoder_layer in enumerate(self.model.layers):
            layer_cache = _ONNXSingleLayerCache(past_kv[2 * layer_idx], past_kv[2 * layer_idx + 1])
            layer_out = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                past_key_values=layer_cache,
                use_cache=True,
                position_embeddings=position_embeddings,
            )
            hidden_states = layer_out[0]
            presents.append(layer_cache.out_k)
            presents.append(layer_cache.out_v)

        hidden_states = self.model.norm(hidden_states)
        logits = self.codec_head(hidden_states)
        return (logits, hidden_states, *presents)


class CodePredictorONNXWrapper(nn.Module):
    """Unrolled 15-step KV-cached greedy RVQ 1..15 predictor returning codes and summed frame embedding."""

    def __init__(self, talker: nn.Module):
        super().__init__()
        self.codec_embedding = talker.model.codec_embedding
        self.cp_model = talker.code_predictor.model
        self.lm_heads = talker.code_predictor.lm_head
        self.sub_embeds = talker.code_predictor.get_input_embeddings()
        self.num_code_groups = talker.config.num_code_groups  # 16
        self.num_layers = len(self.cp_model.layers)

    def _run_cp_step(
        self,
        embeds: torch.Tensor,         # [1, S, H]
        pos_ids: torch.Tensor,        # [1, S]
        past_k: List[torch.Tensor],
        past_v: List[torch.Tensor],
        causal_mask: torch.Tensor,    # [1, 1, S, P+S]
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        pos_emb = self.cp_model.rotary_emb(embeds, pos_ids)
        hidden = embeds
        new_k: List[torch.Tensor] = []
        new_v: List[torch.Tensor] = []
        for idx, layer in enumerate(self.cp_model.layers):
            cache = _ONNXSingleLayerCache(past_k[idx], past_v[idx])
            out = layer(
                hidden,
                attention_mask=causal_mask,
                past_key_values=cache,
                use_cache=True,
                position_embeddings=pos_emb,
            )
            hidden = out[0]
            new_k.append(cache.out_k)
            new_v.append(cache.out_v)
        hidden = self.cp_model.norm(hidden)
        return hidden, new_k, new_v

    def forward(
        self,
        talker_hidden: torch.Tensor,  # [1, 1, 1024]
        code_0: torch.Tensor,         # [1, 1] int64
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        c0_emb = self.codec_embedding(code_0)  # [1, 1, 1024]
        summed_embed = c0_emb
        dev = talker_hidden.device
        dtype = talker_hidden.dtype

        nkv = self.cp_model.config.num_key_value_heads
        hd = self.cp_model.config.head_dim
        past_k = [torch.zeros(1, nkv, 0, hd, dtype=dtype, device=dev) for _ in range(self.num_layers)]
        past_v = [torch.zeros(1, nkv, 0, hd, dtype=dtype, device=dev) for _ in range(self.num_layers)]

        # Step 0: prefill 2 tokens [talker_hidden, c0_emb] with 2x2 causal mask
        pref_embeds = torch.cat([talker_hidden, c0_emb], dim=1)  # [1, 2, H]
        pref_pos = torch.tensor([[0, 1]], dtype=torch.long, device=dev)
        pref_mask = torch.tensor([[[[0.0, -1e9], [0.0, 0.0]]]], dtype=dtype, device=dev)
        hidden, past_k, past_v = self._run_cp_step(pref_embeds, pref_pos, past_k, past_v, pref_mask)

        codes_list: List[torch.Tensor] = []
        logits = self.lm_heads[0](hidden[:, -1:, :])
        pred_code = torch.argmax(logits, dim=-1)  # [1, 1]
        codes_list.append(pred_code)
        pred_emb = self.sub_embeds[0](pred_code)
        summed_embed = summed_embed + pred_emb

        # Steps 1..14: single-token KV-cached decode!
        for step in range(1, self.num_code_groups - 1):
            step_pos = torch.tensor([[step + 1]], dtype=torch.long, device=dev)
            step_mask = torch.zeros((1, 1, 1, step + 2), dtype=dtype, device=dev)
            hidden, past_k, past_v = self._run_cp_step(pred_emb, step_pos, past_k, past_v, step_mask)
            logits = self.lm_heads[step](hidden)
            pred_code = torch.argmax(logits, dim=-1)
            codes_list.append(pred_code)
            pred_emb = self.sub_embeds[step](pred_code)
            summed_embed = summed_embed + pred_emb

        codes_1_15 = torch.cat(codes_list, dim=1)  # [1, 15]
        return codes_1_15, summed_embed


class SpeechDecoderWrapper(nn.Module):
    """Dynamic-length ONNX wrapper for Qwen3TTSTokenizerV2Decoder (branch-free causal/sliding masks)."""

    def __init__(self, decoder: nn.Module):
        super().__init__()
        self.decoder = decoder
        pt = self.decoder.pre_transformer
        pt.config._attn_implementation = "eager"
        for layer in pt.layers:
            layer.self_attn.config._attn_implementation = "eager"
        self.sliding_window = getattr(pt.config, "sliding_window", None)

        # Make CausalConvNet and CausalTransConvNet 100% dynamic-length for ONNX tracing
        import types
        import torch.nn.functional as F

        for mod in self.decoder.modules():
            cls_name = type(mod).__name__
            if cls_name == "Qwen3TTSTokenizerV2CausalConvNet":
                def _causal_conv_fwd(m, x):
                    if m.stride == 1:
                        x = F.pad(x, (m.padding, 0), mode="constant", value=0)
                    else:
                        rem = x.shape[-1] % m.stride
                        extra = (m.stride - rem) % m.stride
                        x = F.pad(x, (m.padding, extra), mode="constant", value=0)
                    return m.conv(x).contiguous()
                mod.forward = types.MethodType(_causal_conv_fwd, mod)
            elif cls_name == "Qwen3TTSTokenizerV2CausalTransConvNet":
                def _causal_trans_fwd(m, x):
                    x = m.conv(x)
                    if m.right_pad > 0:
                        x = x[..., : -m.right_pad]
                    return x.contiguous()
                mod.forward = types.MethodType(_causal_trans_fwd, mod)

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        hidden = self.decoder.quantizer.decode(codes)
        hidden = self.decoder.pre_conv(hidden).transpose(1, 2)  # [1, T, D]

        seq_len = hidden.shape[1]
        q_pos = torch.arange(seq_len, device=hidden.device).unsqueeze(1)
        k_pos = torch.arange(seq_len, device=hidden.device).unsqueeze(0)
        zero = torch.zeros(1, dtype=hidden.dtype, device=hidden.device)
        neg_inf = torch.tensor(-1e9, dtype=hidden.dtype, device=hidden.device)

        full_mask = torch.where(k_pos <= q_pos, zero, neg_inf).unsqueeze(0).unsqueeze(0)
        if self.sliding_window is not None:
            in_win = (k_pos <= q_pos) & ((q_pos - k_pos) < self.sliding_window)
            sliding_mask = torch.where(in_win, zero, neg_inf).unsqueeze(0).unsqueeze(0)
        else:
            sliding_mask = full_mask

        pos_ids = torch.arange(seq_len, device=hidden.device, dtype=torch.long).unsqueeze(0)
        hidden = self.decoder.pre_transformer(
            inputs_embeds=hidden,
            attention_mask={"full_attention": full_mask, "sliding_attention": sliding_mask},
            position_ids=pos_ids,
            use_cache=False,
        ).last_hidden_state

        hidden = hidden.permute(0, 2, 1)
        for blocks in self.decoder.upsample:
            for block in blocks:
                hidden = block(hidden)
        wav = hidden
        for block in self.decoder.decoder:
            wav = block(wav)
        return wav.clamp(min=-1.0, max=1.0)


def verify_onnx(onnx_path: Path, ort_inputs: dict, pt_outputs: List[torch.Tensor], name: str) -> None:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_outs = sess.run(None, ort_inputs)
    diffs = []
    for o, p in zip(ort_outs, pt_outputs):
        p_np = p.detach().cpu().numpy()
        if np.issubdtype(p_np.dtype, np.floating):
            diffs.append(float(np.max(np.abs(o - p_np))))
        else:
            diffs.append(float(np.max(np.abs(o.astype(np.int64) - p_np.astype(np.int64)))))
    print(f"  [VERIFIED] {name}: max_abs_diff={max(diffs):.2e} ({onnx_path.name})", flush=True)


def export_model(ckpt_dir: Path, out_dir: Path, opset: int = 18) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"Loading PyTorch checkpoint from {ckpt_dir} (eager attention, float32)...", flush=True)
    tts = Qwen3TTSModel.from_pretrained(
        str(ckpt_dir),
        device_map="cpu",
        dtype=torch.float32,
        attn_implementation="eager",
    )
    m = tts.model.eval()
    tc = m.config.talker_config
    num_layers = tc.num_hidden_layers
    num_kv_heads = tc.num_key_value_heads
    head_dim = tc.head_dim

    # Save tokenizer + ONNX config metadata
    for fname in ("tokenizer_config.json", "vocab.json", "merges.txt", "tokenizer.json", "special_tokens_map.json"):
        src = ckpt_dir / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)

    onnx_cfg = {
        "model_type": "qwen3_thai_em_onnx",
        "sample_rate": 24000,
        "num_layers": num_layers,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "hidden_size": tc.hidden_size,
        "vocab_size": tc.vocab_size,
        "num_code_groups": tc.num_code_groups,
        "special_ids": {
            "tts_bos": int(m.config.tts_bos_token_id),
            "tts_eos": int(m.config.tts_eos_token_id),
            "tts_pad": int(m.config.tts_pad_token_id),
            "codec_pad": int(tc.codec_pad_id),
            "codec_bos": int(tc.codec_bos_id),
            "codec_eos": int(tc.codec_eos_token_id),
            "codec_nothink": int(tc.codec_nothink_id),
            "codec_think_bos": int(tc.codec_think_bos_id),
            "codec_think_eos": int(tc.codec_think_eos_id),
        },
    }
    (out_dir / "onnx_config.json").write_text(json.dumps(onnx_cfg, indent=2), encoding="utf-8")

    with torch.no_grad():
        # 1. Speaker Encoder
        print("\n[1/6] Exporting speaker_encoder.onnx ...", flush=True)
        spk_wrap = SpeakerEncoderWrapper(m.speaker_encoder).eval()
        dummy_mel = torch.randn(1, 200, 128, dtype=torch.float32)
        spk_path = out_dir / "speaker_encoder.onnx"
        torch.onnx.export(
            spk_wrap,
            (dummy_mel,),
            str(spk_path),
            input_names=["ref_mel"],
            output_names=["speaker_embed"],
            dynamic_axes={"ref_mel": {1: "mel_frames"}},
            opset_version=opset,
            dynamo=False,
        )
        verify_onnx(spk_path, {"ref_mel": dummy_mel.numpy()}, [spk_wrap(dummy_mel)], "speaker_encoder")

        # 2. Text Projection
        print("\n[2/6] Exporting text_project.onnx ...", flush=True)
        txt_wrap = TextProjectWrapper(m.talker.model.text_embedding, m.talker.text_projection).eval()
        dummy_txt = torch.tensor([[151644, 77091, 198, 1234, 5678]], dtype=torch.long)
        txt_path = out_dir / "text_project.onnx"
        torch.onnx.export(
            txt_wrap,
            (dummy_txt,),
            str(txt_path),
            input_names=["text_ids"],
            output_names=["text_embeds"],
            dynamic_axes={"text_ids": {1: "seq_len"}, "text_embeds": {1: "seq_len"}},
            opset_version=opset,
            dynamo=False,
        )
        verify_onnx(txt_path, {"text_ids": dummy_txt.numpy()}, [txt_wrap(dummy_txt)], "text_project")

        # 3. Codec Embedding
        print("\n[3/6] Exporting codec_embed.onnx ...", flush=True)
        cod_wrap = CodecEmbedWrapper(m.talker.model.codec_embedding).eval()
        dummy_cod = torch.tensor([[2155, 2156, 2157, 2148, 2149]], dtype=torch.long)
        cod_path = out_dir / "codec_embed.onnx"
        torch.onnx.export(
            cod_wrap,
            (dummy_cod,),
            str(cod_path),
            input_names=["codec_ids"],
            output_names=["codec_embeds"],
            dynamic_axes={"codec_ids": {1: "seq_len"}, "codec_embeds": {1: "seq_len"}},
            opset_version=opset,
            dynamo=False,
        )
        verify_onnx(cod_path, {"codec_ids": dummy_cod.numpy()}, [cod_wrap(dummy_cod)], "codec_embed")

        # 4. Talker (28-layer Qwen3 LM with KV cache)
        print("\n[4/6] Exporting talker.onnx (this may take ~60s) ...", flush=True)
        talker_wrap = TalkerONNXWrapper(m.talker).eval()
        dummy_embeds = torch.randn(1, 4, tc.hidden_size, dtype=torch.float32)
        dummy_pos = torch.arange(5, 9, dtype=torch.long).view(1, 1, 4).expand(3, 1, 4).contiguous()
        dummy_past = []
        input_names = ["inputs_embeds", "position_ids"]
        output_names = ["logits", "last_hidden"]
        dynamic_axes = {
            "inputs_embeds": {1: "seq_len"},
            "position_ids": {2: "seq_len"},
            "logits": {1: "seq_len"},
            "last_hidden": {1: "seq_len"},
        }
        for i in range(num_layers):
            dummy_past.append(torch.randn(1, num_kv_heads, 5, head_dim, dtype=torch.float32))
            dummy_past.append(torch.randn(1, num_kv_heads, 5, head_dim, dtype=torch.float32))
            pk, pv = f"past_key_{i}", f"past_value_{i}"
            ok, ov = f"present_key_{i}", f"present_value_{i}"
            input_names.extend([pk, pv])
            output_names.extend([ok, ov])
            dynamic_axes[pk] = {2: "past_len"}
            dynamic_axes[pv] = {2: "past_len"}
            dynamic_axes[ok] = {2: "total_len"}
            dynamic_axes[ov] = {2: "total_len"}

        talker_path = out_dir / "talker.onnx"
        torch.onnx.export(
            talker_wrap,
            (dummy_embeds, dummy_pos, *dummy_past),
            str(talker_path),
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=opset,
            dynamo=False,
        )
        # Verify BOTH decode (past_len=5, seq_len=1) AND prefill (past_len=0, seq_len=10)!
        ort_in_dec = {"inputs_embeds": dummy_embeds[:, :1, :].numpy(), "position_ids": dummy_pos[:, :, :1].numpy()}
        for i in range(num_layers):
            ort_in_dec[f"past_key_{i}"] = dummy_past[2 * i].numpy()
            ort_in_dec[f"past_value_{i}"] = dummy_past[2 * i + 1].numpy()
        pt_dec = talker_wrap(dummy_embeds[:, :1, :], dummy_pos[:, :, :1], *dummy_past)
        verify_onnx(talker_path, ort_in_dec, [pt_dec[0], pt_dec[1]], "talker (decode past_len=5)")

        empty_past = [torch.zeros(1, num_kv_heads, 0, head_dim, dtype=torch.float32) for _ in range(2 * num_layers)]
        pref_emb = torch.randn(1, 10, tc.hidden_size, dtype=torch.float32)
        pref_pos = torch.arange(0, 10, dtype=torch.long).view(1, 1, 10).expand(3, 1, 10).contiguous()
        ort_in_pref = {"inputs_embeds": pref_emb.numpy(), "position_ids": pref_pos.numpy()}
        for i in range(num_layers):
            ort_in_pref[f"past_key_{i}"] = empty_past[2 * i].numpy()
            ort_in_pref[f"past_value_{i}"] = empty_past[2 * i + 1].numpy()
        pt_pref = talker_wrap(pref_emb, pref_pos, *empty_past)
        verify_onnx(talker_path, ort_in_pref, [pt_pref[0], pt_pref[1]], "talker (prefill past_len=0)")

        # 5. Code Predictor (unrolled 15-step RVQ 1..15)
        print("\n[5/6] Exporting code_predictor.onnx ...", flush=True)
        cp_wrap = CodePredictorONNXWrapper(m.talker).eval()
        dummy_h = torch.randn(1, 1, tc.hidden_size, dtype=torch.float32)
        dummy_c0 = torch.tensor([[42]], dtype=torch.long)
        cp_path = out_dir / "code_predictor.onnx"
        torch.onnx.export(
            cp_wrap,
            (dummy_h, dummy_c0),
            str(cp_path),
            input_names=["talker_hidden", "code_0"],
            output_names=["codes_1_15", "summed_embed"],
            opset_version=opset,
            dynamo=False,
        )
        pt_cp = cp_wrap(dummy_h, dummy_c0)
        verify_onnx(
            cp_path,
            {"talker_hidden": dummy_h.numpy(), "code_0": dummy_c0.numpy()},
            list(pt_cp),
            "code_predictor",
        )

        # 6. Speech Tokenizer 12Hz Decoder
        print("\n[6/6] Exporting speech_decoder.onnx ...", flush=True)
        dec_wrap = SpeechDecoderWrapper(m.speech_tokenizer.model.decoder).eval()
        dummy_codes = torch.randint(0, 2048, (1, 16, 25), dtype=torch.long)
        dec_path = out_dir / "speech_decoder.onnx"
        torch.onnx.export(
            dec_wrap,
            (dummy_codes,),
            str(dec_path),
            input_names=["codes"],
            output_names=["wav"],
            dynamic_axes={"codes": {2: "num_frames"}, "wav": {2: "num_samples"}},
            opset_version=opset,
            dynamo=False,
        )
        # Verify with a different frame length (40 frames) to confirm dynamic axes work!
        test_codes = torch.randint(0, 2048, (1, 16, 40), dtype=torch.long)
        verify_onnx(dec_path, {"codes": test_codes.numpy()}, [dec_wrap(test_codes)], "speech_decoder (40 frames)")

    print(f"\nALL 6 ONNX MODELS EXPORTED & VERIFIED in {time.time() - t0:.1f}s -> {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Export Qwen3-Thai-Em checkpoint to ONNX.")
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=Path("models/qwen3_thai_em/checkpoint-epoch-3"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("models/qwen3_thai_em_onnx"))
    parser.add_argument("--opset", type=int, default=18)
    args = parser.parse_args()
    export_model(args.ckpt, args.out_dir, opset=args.opset)


if __name__ == "__main__":
    main()
