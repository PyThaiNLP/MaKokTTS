#!/usr/bin/env python3
"""Download the published HuggingFace dataset into local WAVs + manifest.jsonl for training.

Allows reproducing training (Steps 5-6) directly from the HuggingFace dataset without
regenerating the 76h audio dataset from scratch.

Usage:
  python3 scripts/04b_download_hf_dataset.py \
    --hf-repo YOUR_USERNAME/qwen3-thai-em-dataset \
    --output-dir outputs/dataset_v1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import soundfile as sf
from datasets import load_dataset


def main():
    parser = argparse.ArgumentParser(description="Export HF Qwen3-Thai-Em dataset to local WAVs + manifest.jsonl.")
    parser.add_argument("--hf-repo", type=str, required=True, help="HuggingFace dataset repo ID or local path.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/dataset_v1"))
    args = parser.parse_args()

    wav_dir = args.output_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.jsonl"

    ds = load_dataset(args.hf_repo)
    total = 0
    with manifest_path.open("w", encoding="utf-8") as fout:
        for split_name in ("train", "validation", "test"):
            if split_name not in ds:
                continue
            for row in ds[split_name]:
                utt_id = row["utt_id"]
                wav_path = wav_dir / f"{utt_id}.wav"
                if not wav_path.exists():
                    audio = row["audio"]
                    sf.write(str(wav_path), audio["array"], int(audio["sampling_rate"]))
                rec = {
                    "utt_id": utt_id,
                    "speaker_id": row["speaker_id"],
                    "wav_path": str(wav_path.resolve()),
                    "tagged_text": row["text"],
                    "plain_text": row["plain_text"],
                    "emotions": row["emotions"],
                    "duration_sec": float(row["duration_sec"]),
                    "sample_rate": int(row["audio"]["sampling_rate"]),
                    "speaker_sim": float(row["speaker_sim"]),
                    "cer": float(row["cer"]),
                    "source": row["source"],
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                total += 1
            print(f"[{split_name}] exported {len(ds[split_name])} clips", flush=True)

    print(f"Done! Exported {total} clips -> {manifest_path}")


if __name__ == "__main__":
    main()
