#!/usr/bin/env python3
"""Validate, deduplicate, and split the generated emotional Thai prompt corpus.

Produces:
  - `all_prompts.jsonl`
  - `train_prompts.jsonl`
  - `val_prompts.jsonl`
  - `test_prompts.jsonl`
  - `eval_showcase.jsonl`
  - `corpus_stats.json`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qwen3_thai_em.corpus_taxonomy import clean_and_validate_prompt
from qwen3_thai_em.tags import EMOTION_LIST

CURATED_SHOWCASE = [
    "[neutral]ผมมีข่าวร้าย [sad]คุณยายจากเราไปแล้ว",
    "[happy]ยินดีด้วยนะ [whisper]แต่อย่าเพิ่งบอกใครล่ะ",
    "[calm]ใจเย็นก่อนนะครับ [angry]ทำไมไม่ฟังเหตุผลกันบ้างเลย",
    "[neutral]ได้ยินเสียงอะไรไหม [fear]เหมือนมีคนเดินอยู่ข้างหลังเรา",
    "[sad]ตอนแรกฉันคิดว่าไม่รอดแล้ว [surprise]แต่จู่ๆ ผลก็ออกมาดีเกินคาด [happy]ดีใจที่สุดเลย",
    "[whisper]เบาๆ หน่อยเดี๋ยวเขารู้ตัว [loud]ระวังข้างหลังด้วยรีบวิ่งเร็ว",
    "[calm]ทุกอย่างผ่านไปแล้วนะ [neutral]พักผ่อนให้เต็มที่ [happy]พรุ่งนี้จะเป็นวันที่ดีกว่าเดิม",
]


def main():
    parser = argparse.ArgumentParser(description="Clean, deduplicate, and split emotional Thai prompt corpus.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/corpus_v1/raw_shards"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/corpus_v1"))
    parser.add_argument("--val-size", type=int, default=500)
    parser.add_argument("--test-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    shard_files = sorted(args.raw_dir.glob("*.jsonl"))
    if not shard_files:
        raise FileNotFoundError(f"No .jsonl shards found in {args.raw_dir}")

    seen_hashes = set()
    cleaned: List[Dict] = []
    rejected = 0

    for sf_path in shard_files:
        for line in sf_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            raw_text = row.get("text") or row.get("tagged_text") or ""
            res = clean_and_validate_prompt(raw_text)
            if res is None:
                rejected += 1
                continue
            norm_key = hashlib.sha1(res["plain_text"].encode("utf-8")).hexdigest()
            if norm_key in seen_hashes:
                continue
            seen_hashes.add(norm_key)
            cleaned.append(
                {
                    "id": f"prompt_{len(cleaned):06d}",
                    "text": res["tagged_text"],
                    "plain_text": res["plain_text"],
                    "emotions": res["emotions"],
                    "tier": row.get("tier", "unknown"),
                    "domain": row.get("domain", "general"),
                }
            )

    rng = random.Random(args.seed)
    rng.shuffle(cleaned)

    n_val = min(args.val_size, max(1, len(cleaned) // 10))
    n_test = min(args.test_size, max(1, len(cleaned) // 10))
    val_rows = cleaned[:n_val]
    test_rows = cleaned[n_val : n_val + n_test]
    train_rows = cleaned[n_val + n_test :]

    def write_jsonl(path: Path, rows: List[Dict]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    write_jsonl(args.out_dir / "all_prompts.jsonl", cleaned)
    write_jsonl(args.out_dir / "train_prompts.jsonl", train_rows)
    write_jsonl(args.out_dir / "val_prompts.jsonl", val_rows)
    write_jsonl(args.out_dir / "test_prompts.jsonl", test_rows)
    write_jsonl(
        args.out_dir / "eval_showcase.jsonl",
        [{"id": f"showcase_{i:02d}", "text": t} for i, t in enumerate(CURATED_SHOWCASE)],
    )

    emo_counts = Counter()
    pair_counts = Counter()
    for r in cleaned:
        emos = r["emotions"]
        for e in emos:
            emo_counts[e] += 1
        for a, b in zip(emos, emos[1:]):
            if a != b:
                pair_counts[f"{a}->{b}"] += 1

    stats = {
        "total_valid": len(cleaned),
        "rejected": rejected,
        "train": len(train_rows),
        "val": len(val_rows),
        "test": len(test_rows),
        "emotions_covered": len([e for e in EMOTION_LIST if emo_counts[e] > 0]),
        "emotion_span_counts": dict(emo_counts),
        "unique_switch_pairs": len(pair_counts),
    }
    (args.out_dir / "corpus_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
