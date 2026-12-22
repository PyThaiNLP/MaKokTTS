#!/usr/bin/env python3
"""Optimize exported Qwen3-Thai-Em ONNX models for fast CPU (INT8) or GPU (FP16) inference.

Usage:
  # Fast CPU INT8 quantized models (~1.1 GB, ~2.5-4x faster on CPU)
  python3 scripts/optimize_onnx.py \
    --src-dir models/qwen3_thai_em_onnx \
    --out-dir models/qwen3_thai_em_onnx_int8 \
    --mode int8

  # Fast GPU FP16 models (~2.0 GB, faster than real-time with onnxruntime-gpu)
  python3 scripts/optimize_onnx.py \
    --src-dir models/qwen3_thai_em_onnx \
    --out-dir models/qwen3_thai_em_onnx_fp16 \
    --mode fp16
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.transformers import float16

INT8_TARGETS = ("talker.onnx", "code_predictor.onnx", "text_project.onnx")
FP16_TARGETS = (
    "talker.onnx",
    "code_predictor.onnx",
    "text_project.onnx",
    "codec_embed.onnx",
    "speaker_encoder.onnx",
    "speech_decoder.onnx",
)


def optimize_int8(src_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in sorted(src_dir.iterdir()):
        dst = out_dir / item.name
        if item.name in INT8_TARGETS:
            t0 = time.time()
            print(f"[INT8] Quantizing {item.name} ({item.stat().st_size / 1e6:.1f} MB)...", flush=True)
            quantize_dynamic(
                model_input=str(item),
                model_output=str(dst),
                weight_type=QuantType.QUInt8,
                op_types_to_quantize=["MatMul", "Gemm"],
                extra_options={"MatMulConstBOnly": True},
            )
            print(
                f"  -> {dst.name}: {dst.stat().st_size / 1e6:.1f} MB ({time.time() - t0:.1f}s)",
                flush=True,
            )
        elif item.is_file():
            shutil.copy2(item, dst)


def optimize_fp16(src_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in sorted(src_dir.iterdir()):
        dst = out_dir / item.name
        if item.name in FP16_TARGETS:
            t0 = time.time()
            print(f"[FP16] Converting {item.name} ({item.stat().st_size / 1e6:.1f} MB)...", flush=True)
            model = onnx.load(str(item))
            model_fp16 = float16.convert_float_to_float16(
                model,
                keep_io_types=True,
                disable_shape_infer=True,
            )
            onnx.save(model_fp16, str(dst))
            print(
                f"  -> {dst.name}: {dst.stat().st_size / 1e6:.1f} MB ({time.time() - t0:.1f}s)",
                flush=True,
            )
        elif item.is_file():
            shutil.copy2(item, dst)


def main():
    parser = argparse.ArgumentParser(description="Quantize/convert Qwen3-Thai-Em ONNX models to INT8 or FP16.")
    parser.add_argument("--src-dir", type=Path, default=Path("models/qwen3_thai_em_onnx"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=["int8", "fp16"], required=True)
    args = parser.parse_args()

    t0 = time.time()
    if args.mode == "int8":
        optimize_int8(args.src_dir, args.out_dir)
    else:
        optimize_fp16(args.src_dir, args.out_dir)

    total_mb = sum(p.stat().st_size for p in args.out_dir.glob("*.onnx")) / 1e6
    print(f"\nDONE ({args.mode.upper()}) in {time.time() - t0:.1f}s | Total ONNX size: {total_mb:.1f} MB -> {args.out_dir}")


if __name__ == "__main__":
    main()
