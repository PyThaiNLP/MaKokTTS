#!/usr/bin/env python3
"""Package the verified Qwen3-Thai-Em audio dataset into HuggingFace Hub Parquet shards.

Encodes 24 kHz studio WAVs losslessly to FLAC bytes embedded inside Parquet shards
with native HuggingFace `datasets.Audio(sampling_rate=24000)` schema metadata:
  - `data/train-00000-of-XXXXX.parquet`
  - `data/validation-00000-of-XXXXX.parquet`
  - `data/test-00000-of-XXXXX.parquet`
  - `dataset_stats.json`

Usage:
  python3 scripts/08_build_hf_dataset.py \
    --manifest outputs/dataset_v1/manifest.jsonl \
    --out-dir qwen3-thai-em-dataset-hf
"""

from __future__ import annotations

import argparse
import io
import json
import math
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf
from datasets import Audio, Dataset, Features, Sequence, Value


def encode_flac_worker(args: Tuple[str, str]) -> Tuple[str, bytes]:
    """Read WAV and encode losslessly to FLAC bytes in memory."""
    utt_id, wav_path = args
    data, sr = sf.read(wav_path, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="FLAC", subtype="PCM_16")
    return f"{utt_id}.flac", buf.getvalue()


def build_features() -> Features:
    return Features(
        {
            "utt_id": Value("string"),
            "audio": Audio(sampling_rate=24000),
            "text": Value("string"),
            "plain_text": Value("string"),
            "speaker_id": Value("string"),
            "gender": Value("string"),
            "emotions": Sequence(Value("string")),
            "primary_emotion": Value("string"),
            "num_emotions": Value("int32"),
            "duration_sec": Value("float32"),
            "speaker_sim": Value("float32"),
            "cer": Value("float32"),
            "source": Value("string"),
        }
    )


def write_split(
    split_name: str,
    rows: List[Dict],
    data_dir: Path,
    features: Features,
    shard_size: int,
    workers: int,
) -> int:
    n_total = len(rows)
    n_shards = max(1, math.ceil(n_total / shard_size))
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=workers) as pool:
        for shard_idx in range(n_shards):
            chunk = rows[shard_idx * shard_size : (shard_idx + 1) * shard_size]
            tasks = [(r["utt_id"], r["wav_path"]) for r in chunk]
            encoded = list(pool.map(encode_flac_worker, tasks, chunksize=32))

            col = {
                "utt_id": [],
                "audio": [],
                "text": [],
                "plain_text": [],
                "speaker_id": [],
                "gender": [],
                "emotions": [],
                "primary_emotion": [],
                "num_emotions": [],
                "duration_sec": [],
                "speaker_sim": [],
                "cer": [],
                "source": [],
            }
            for r, (fname, flac_bytes) in zip(chunk, encoded):
                emos = list(r.get("emotions") or ["neutral"])
                spk = str(r["speaker_id"])
                gender = "female" if "female" in spk.lower() else ("male" if "male" in spk.lower() else "unknown")
                col["utt_id"].append(str(r["utt_id"]))
                col["audio"].append({"bytes": flac_bytes, "path": fname})
                col["text"].append(str(r["tagged_text"]))
                col["plain_text"].append(str(r["plain_text"]))
                col["speaker_id"].append(spk)
                col["gender"].append(gender)
                col["emotions"].append(emos)
                col["primary_emotion"].append(emos[0])
                col["num_emotions"].append(len(emos))
                col["duration_sec"].append(float(r.get("duration_sec", 0.0)))
                col["speaker_sim"].append(float(r.get("speaker_sim", 0.0)))
                col["cer"].append(float(r.get("cer", 0.0)))
                col["source"].append(str(r.get("source", "omnivoice_thaiser")))

            ds = Dataset.from_dict(col, features=features)
            shard_path = data_dir / f"{split_name}-{shard_idx:05d}-of-{n_shards:05d}.parquet"
            ds.to_parquet(str(shard_path))
            done = min((shard_idx + 1) * shard_size, n_total)
            print(
                f"[{split_name}] Shard {shard_idx + 1}/{n_shards} -> {shard_path.name} "
                f"({shard_path.stat().st_size / 1e6:.1f} MB | {done}/{n_total} rows | {time.time() - t0:.1f}s)",
                flush=True,
            )
    return n_shards


def main():
    parser = argparse.ArgumentParser(description="Build HuggingFace Hub Parquet dataset from manifest.jsonl.")
    parser.add_argument("--manifest", type=Path, default=Path("outputs/dataset_v1/manifest.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("qwen3-thai-em-dataset-hf"))
    parser.add_argument("--shard-size", type=int, default=2000, help="Rows per Parquet shard (~250-350 MB).")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    data_dir = args.out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    splits: Dict[str, List[Dict]] = {"train": [], "validation": [], "test": []}
    emo_counts = Counter()
    spk_counts = Counter()
    durs, sims, cers = [], [], []
    uniq_texts = set()

    for line in args.manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if not Path(r["wav_path"]).exists():
            continue
        uid = r["utt_id"]
        if "_val_" in uid:
            splits["validation"].append(r)
        elif "_test_" in uid:
            splits["test"].append(r)
        else:
            splits["train"].append(r)

        for e in r.get("emotions") or []:
            emo_counts[e] += 1
        spk_counts[r["speaker_id"]] += 1
        durs.append(float(r.get("duration_sec", 0.0)))
        sims.append(float(r.get("speaker_sim", 0.0)))
        cers.append(float(r.get("cer", 0.0)))
        uniq_texts.add(r["tagged_text"])

    features = build_features()
    shard_counts = {}
    for split_name in ("train", "validation", "test"):
        if splits[split_name]:
            shard_counts[split_name] = write_split(
                split_name, splits[split_name], data_dir, features, args.shard_size, args.workers
            )

    total_bytes = sum(p.stat().st_size for p in data_dir.glob("*.parquet"))
    stats = {
        "total_clips": sum(len(v) for v in splits.values()),
        "splits": {k: len(v) for k, v in splits.items()},
        "shards": shard_counts,
        "total_hours": round(sum(durs) / 3600.0, 2),
        "unique_tagged_texts": len(uniq_texts),
        "mean_duration_sec": round(float(np.mean(durs)), 2),
        "mean_speaker_sim": round(float(np.mean(sims)), 4),
        "mean_cer": round(float(np.mean(cers)), 4),
        "speakers": dict(spk_counts),
        "emotion_span_counts": dict(emo_counts),
        "total_parquet_gb": round(total_bytes / 1e9, 2),
    }
    (args.out_dir / "dataset_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== DATASET BUILD COMPLETE ===")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
