#!/usr/bin/env python3
"""Multi-GPU verified emotional Thai studio dataset generator (OmniVoice + THAI-SER).

Launches one worker per GPU over sharded splits of `train_prompts.jsonl` / `val_prompts.jsonl`
using `qwen3_thai_em.data_pipeline` (ECAPA-TDNN speaker similarity + Whisper Thai CER gates).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description="Run multi-GPU OmniVoice + THAI-SER dataset generation.")
    parser.add_argument("--prompts", type=Path, default=Path("data/corpus_v1/train_prompts.jsonl"))
    parser.add_argument("--refbank", type=Path, default=Path("data/thaiser_refbank/refbank.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/dataset_v1"))
    parser.add_argument("--gpus", type=str, default="0,1", help="Comma-separated GPU IDs.")
    parser.add_argument("--min-spk-sim", type=float, default=0.55)
    parser.add_argument("--max-cer", type=float, default=0.20)
    parser.add_argument("--max-retries", type=int, default=2)
    args = parser.parse_args()

    gpu_ids = [g.strip() for g in args.gpus.split(",") if g.strip()]
    num_shards = len(gpu_ids)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")
    env["PYTHONUNBUFFERED"] = "1"

    procs = []
    for shard_idx, gpu_id in enumerate(gpu_ids):
        cmd = [
            sys.executable,
            "-m",
            "qwen3_thai_em.data_pipeline",
            "--prompts",
            str(args.prompts),
            "--teacher",
            "omnivoice",
            "--refbank",
            str(args.refbank),
            "--output-dir",
            str(args.output_dir),
            "--device",
            f"cuda:{gpu_id}",
            "--shard-index",
            str(shard_idx),
            "--num-shards",
            str(num_shards),
            "--min-spk-sim",
            str(args.min_spk_sim),
            "--max-cer",
            str(args.max_cer),
            "--max-retries",
            str(args.max_retries),
        ]
        print(f"[Shard {shard_idx}/{num_shards} | GPU {gpu_id}] {' '.join(cmd)}", flush=True)
        procs.append(subprocess.Popen(cmd, env=env))

    exit_codes = [p.wait() for p in procs]
    if any(code != 0 for code in exit_codes):
        raise RuntimeError(f"One or more dataset shards failed: exit_codes={exit_codes}")
    print(f"Dataset generation complete -> {args.output_dir / 'manifest.jsonl'}")


if __name__ == "__main__":
    main()
