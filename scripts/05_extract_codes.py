#!/usr/bin/env python3
"""Multi-GPU 12Hz Audio-Code Extractor for Qwen3-TTS-12Hz-0.6B-Base Emotional Fine-Tuning.

Reads `outputs/dataset_v1/manifest.jsonl`, pairs each clip with its speaker's studio
Neutral reference audio (for `speaker_encoder` zero-shot conditioning), extracts 12Hz RVQ
`audio_codes` across GPUs, and writes:
  - `data/qwen3_codes/train_with_codes.jsonl`
  - `data/qwen3_codes/val_with_codes.jsonl`
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import time
from pathlib import Path
from typing import Dict, List

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ExtractQwen3Codes")


def encode_worker(
    gpu_id: int,
    records: List[Dict],
    out_jsonl: Path,
    tokenizer_model_path: str,
    batch_size: int,
) -> None:
    from qwen_tts import Qwen3TTSTokenizer

    device = f"cuda:{gpu_id}"
    t0 = time.time()
    tok = Qwen3TTSTokenizer.from_pretrained(tokenizer_model_path, device_map=device)
    print(f"[GPU {gpu_id}] Loaded {tokenizer_model_path} in {time.time()-t0:.1f}s | items={len(records)}", flush=True)

    written = 0
    with out_jsonl.open("w", encoding="utf-8") as fout:
        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            audios = [r["audio"] for r in batch]
            try:
                enc_res = tok.encode(audios)
                for code, r in zip(enc_res.audio_codes, batch):
                    row = dict(r)
                    row["audio_codes"] = code.cpu().tolist()
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                    written += 1
            except Exception:
                for r in batch:
                    try:
                        enc = tok.encode([r["audio"]])
                        row = dict(r)
                        row["audio_codes"] = enc.audio_codes[0].cpu().tolist()
                        fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                        written += 1
                    except Exception:
                        continue
            if (start // batch_size) % 20 == 0 or start + batch_size >= len(records):
                fout.flush()
                dt = time.time() - t0
                print(
                    f"[GPU {gpu_id}] {min(start+batch_size, len(records))}/{len(records)} "
                    f"({written} encoded | {written/max(0.1, dt):.1f} utt/s)",
                    flush=True,
                )


def main():
    parser = argparse.ArgumentParser(description="Extract Qwen3-TTS 12Hz audio codes across GPUs.")
    parser.add_argument("--manifest", type=Path, default=Path("outputs/dataset_v1/manifest.jsonl"))
    parser.add_argument("--refbank", type=Path, default=Path("data/thaiser_refbank/refbank.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/qwen3_codes"))
    parser.add_argument("--tokenizer-model", type=str, default="Qwen/Qwen3-TTS-Tokenizer-12Hz")
    parser.add_argument("--gpus", type=str, default="0,1")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-items", type=int, default=0, help="Optional cap for smoke testing (0 = all).")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    refbank = json.loads(args.refbank.read_text(encoding="utf-8"))["speakers"]

    train_items: List[Dict] = []
    val_items: List[Dict] = []

    for line in args.manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        spk = rec["speaker_id"]
        if spk not in refbank:
            continue
        wav_path = Path(rec["wav_path"])
        dur = float(rec.get("duration_sec", 0.0))
        if not wav_path.exists() or dur < 1.0 or dur > 14.0:
            continue

        item = {
            "utt_id": rec["utt_id"],
            "speaker_id": spk,
            "audio": str(wav_path),
            "text": rec["tagged_text"],
            "ref_audio": refbank[spk]["emotions"]["neutral"]["wav_path"],
        }
        if "_val_" in rec["utt_id"] or "_test_" in rec["utt_id"]:
            val_items.append(item)
        else:
            train_items.append(item)

    if args.max_items > 0:
        train_items = train_items[: args.max_items]
        val_items = val_items[: min(len(val_items), max(8, args.max_items // 5))]

    logger.info(f"Prepared items: train={len(train_items)}, val={len(val_items)}")
    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]

    val_out = args.out_dir / "val_with_codes.jsonl"
    if val_items and not val_out.exists():
        encode_worker(gpu_ids[0], val_items, val_out, args.tokenizer_model, args.batch_size)

    train_out = args.out_dir / "train_with_codes.jsonl"
    if train_out.exists() and args.max_items == 0:
        logger.info(f"Existing {train_out} found; skipping encoding.")
        return

    if len(gpu_ids) == 1:
        encode_worker(gpu_ids[0], train_items, train_out, args.tokenizer_model, args.batch_size)
    else:
        ctx = mp.get_context("spawn")
        procs = []
        shard_files = []
        for rank, gid in enumerate(gpu_ids):
            shard = train_items[rank :: len(gpu_ids)]
            sf_path = args.out_dir / f"_train_codes_gpu{gid}.jsonl"
            shard_files.append(sf_path)
            p = ctx.Process(
                target=encode_worker,
                args=(gid, shard, sf_path, args.tokenizer_model, args.batch_size),
            )
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Encode worker failed with exit code {p.exitcode}")

        total = 0
        with train_out.open("w", encoding="utf-8") as fout:
            for sf_path in shard_files:
                for line in sf_path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        fout.write(line + "\n")
                        total += 1
                sf_path.unlink(missing_ok=True)
        logger.info(f"Merged {total} train audio-code rows -> {train_out}")


if __name__ == "__main__":
    main()
