#!/usr/bin/env python3
"""Zero-Shot Voice Cloning + Inline Thai Emotion Control CLI for Qwen3-Thai-Em.

Supported inline emotion tags:
  [neutral], [happy], [sad], [angry], [fear], [surprise], [calm], [whisper], [loud]

Examples:
  # X-vector zero-shot voice cloning (only needs 3-10s reference audio)
  python3 scripts/infer.py \
    --ckpt models/qwen3_thai_em/checkpoint-epoch-3 \
    --ref-audio ref_voice.wav \
    --text "[neutral]ผมมีข่าวร้าย [sad]คุณยายจากเราไปแล้ว" \
    --out output.wav

  # Full ICL zero-shot voice cloning (also pass transcript of ref-audio)
  python3 scripts/infer.py \
    --ckpt models/qwen3_thai_em/checkpoint-epoch-3 \
    --ref-audio ref_voice.wav \
    --ref-text "สวัสดีครับนี่คือเสียงตัวอย่างของผม" \
    --text "[happy]ยินดีด้วยนะ [whisper]แต่อย่าเพิ่งบอกใครล่ะ" \
    --out output_icl.wav
"""

from __future__ import annotations

import argparse
from pathlib import Path

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel


def main():
    parser = argparse.ArgumentParser(description="Qwen3-Thai-Em Zero-Shot Voice Cloning + Inline Emotion CLI.")
    parser.add_argument("--ckpt", type=Path, required=True, help="Path or HF repo ID of fine-tuned checkpoint.")
    parser.add_argument("--ref-audio", type=Path, required=True, help="3-10s reference speaker WAV.")
    parser.add_argument("--ref-text", type=str, default=None, help="Optional transcript of ref-audio for ICL mode.")
    parser.add_argument("--text", type=str, required=True, help="Thai text with inline emotion tags.")
    parser.add_argument("--out", type=Path, default=Path("output.wav"))
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if "cuda" in device else torch.float32

    tts = Qwen3TTSModel.from_pretrained(
        str(args.ckpt),
        device_map=device,
        dtype=dtype,
        attn_implementation="sdpa",
    )

    if args.ref_text:
        prompt = tts.create_voice_clone_prompt(
            ref_audio=str(args.ref_audio),
            ref_text=args.ref_text,
            x_vector_only_mode=False,
        )
    else:
        prompt = tts.create_voice_clone_prompt(
            ref_audio=str(args.ref_audio),
            x_vector_only_mode=True,
        )

    wavs, sr = tts.generate_voice_clone(
        text=args.text,
        language="Auto",
        voice_clone_prompt=prompt,
        non_streaming_mode=True,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.out), wavs[0], sr)
    print(f"Saved {args.out} ({len(wavs[0]) / sr:.2f}s @ {sr} Hz)")


if __name__ == "__main__":
    main()
