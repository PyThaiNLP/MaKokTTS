#!/usr/bin/env python3
"""Multi-GPU Emotional Thai TTS Prompt Corpus Generator (4 Tiers).

Generates a balanced, high-diversity emotional Thai prompt corpus with inline tags:
  - Tier A: Single-emotion natural Thai sentences (9 emotions x 20 domains x 6 registers)
  - Tier B: 2-emotion mid-sentence switches (all 72 ordered pairs, + optional intensity tags)
  - Tier C: 3-emotion storytelling arcs (24 narrative arcs)
  - Tier D: Content-emotion disentanglement anchors from MakHamTTS raw Thai corpora

Runs batched LLM generation in parallel across all available GPUs (e.g. 2x RTX 4090).
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen3_thai_em.corpus_taxonomy import (
    ALL_TWO_EMOTION_PAIRS,
    EMOTION_THAI_DESC,
    SPEAKER_REGISTERS,
    THAI_DOMAINS,
    THREE_EMOTION_ARCS,
    clean_and_validate_prompt,
    normalize_thai_span,
)
from qwen3_thai_em.tags import EMOTION_LIST

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("PromptCorpusGen")

_THAI_ONLY_RE = re.compile(r"^[\u0e00-\u0e7f\s]+$")


@dataclass
class GenTask:
    task_id: int
    tier: str  # "single", "switch2", "switch3"
    expected_emotions: Tuple[str, ...]
    domain_id: str
    domain_th: str
    register_id: str
    register_th: str
    n_sentences: int
    use_intensity: bool = False


def build_llm_instruction(task: GenTask) -> str:
    """Create a tight, high-precision Thai instruction for the LLM."""
    rules = (
        "กฎเข้มงวด:\n"
        "- เขียนเฉพาะประโยคภาษาไทยล้วน ห้ามมีภาษาอังกฤษ ห้ามมีตัวเลข ห้ามมีเครื่องหมายวรรคตอน ห้ามมีอีโมจิ\n"
        "- ห้ามใช้ไม้ยมก (ๆ) โดยเด็ดขาด ให้เขียนคำซ้ำเต็มแทนถ้าจำเป็น เช่น มากมาก หรือ ช้าช้า\n"
        "- ความยาวแต่ละประโยคประมาณ 8 ถึง 25 คำ แต่ละช่วงอารมณ์ต้องมีอย่างน้อย 3 คำขึ้นไป\n"
        "- เขียนประโยคละ 1 บรรทัดเท่านั้น ห้ามใส่เลขข้อ ห้ามใส่ขีดนำหน้า ห้ามใส่เครื่องหมายคำพูด ห้ามอธิบายเพิ่ม\n"
    )

    if task.tier == "single":
        emo = task.expected_emotions[0]
        desc = EMOTION_THAI_DESC[emo]
        return (
            f"สร้างประโยคพูดภาษาไทยที่เป็นธรรมชาติและไม่ซ้ำกัน {task.n_sentences} ประโยค\n"
            f"หัวข้อ: {task.domain_th}\n"
            f"ลักษณะผู้พูด: {task.register_th}\n"
            f"อารมณ์ที่ต้องการ: [{emo}] ({desc})\n"
            f"รูปแบบทุกบรรทัดต้องขึ้นต้นด้วย [{emo}] ตามด้วยข้อความทันที เช่น:\n"
            f"[{emo}]วันนี้เหนื่อยมากแต่ก็ดีใจที่ทำเสร็จทันเวลา\n"
            f"{rules}"
        )

    if task.tier == "switch2":
        e1, e2 = task.expected_emotions
        d1, d2 = EMOTION_THAI_DESC[e1], EMOTION_THAI_DESC[e2]
        intensity_note = ""
        if task.use_intensity:
            intensity_note = (
                f"สามารถใส่ระดับความเข้มของอารมณ์ที่สองเป็น [{e2}:0.7] หรือ [{e2}:1.2] ได้ในบางประโยค\n"
            )
        return (
            f"สร้างประโยคพูดภาษาไทยที่เป็นธรรมชาติและไม่ซ้ำกัน {task.n_sentences} ประโยค "
            f"ที่มีการเปลี่ยนอารมณ์กลางประโยคอย่างชัดเจนจาก [{e1}] ไปเป็น [{e2}]\n"
            f"หัวข้อ: {task.domain_th}\n"
            f"ลักษณะผู้พูด: {task.register_th}\n"
            f"ช่วงแรก [{e1}]: {d1}\n"
            f"ช่วงหลัง [{e2}]: {d2}\n"
            f"{intensity_note}"
            f"รูปแบบทุกบรรทัดต้องมีแท็กครบทั้งสองช่วง เช่น:\n"
            f"[{e1}]ผมมีเรื่องสำคัญจะบอกคุณ [{e2}]คุณยายจากพวกเราไปแล้วครับ\n"
            f"{rules}"
        )

    # tier == "switch3"
    e1, e2, e3 = task.expected_emotions
    d1, d2, d3 = EMOTION_THAI_DESC[e1], EMOTION_THAI_DESC[e2], EMOTION_THAI_DESC[e3]
    return (
        f"สร้างประโยคเล่าเรื่องภาษาไทยที่เป็นธรรมชาติและไม่ซ้ำกัน {task.n_sentences} ประโยค "
        f"ที่มีการเปลี่ยนอารมณ์ 3 ช่วงต่อเนื่องจาก [{e1}] ไป [{e2}] และจบด้วย [{e3}]\n"
        f"หัวข้อ: {task.domain_th}\n"
        f"ลักษณะผู้พูด: {task.register_th}\n"
        f"ช่วงที่หนึ่ง [{e1}]: {d1}\n"
        f"ช่วงที่สอง [{e2}]: {d2}\n"
        f"ช่วงที่สาม [{e3}]: {d3}\n"
        f"รูปแบบทุกบรรทัดต้องมีแท็กครบทั้งสามช่วง เช่น:\n"
        f"[{e1}]เมื่อคืนฝนตกหนักมาก [{e2}]อยู่ดีดีไฟในบ้านก็ดับลงทั้งหมด [{e3}]แต่โชคดีที่พ่อรีบเดินมาจุดเทียนให้\n"
        f"{rules}"
    )


def build_task_plan(
    single_per_emotion: int = 500,
    switch2_per_pair: int = 65,
    switch3_per_arc: int = 45,
    n_per_prompt: int = 8,
    seed: int = 42,
) -> List[GenTask]:
    """Create a balanced list of LLM generation tasks across Tiers A, B, and C."""
    rng = random.Random(seed)
    tasks: List[GenTask] = []
    tid = 0

    # Tier A: Single-emotion prompts (request ~1.35x to account for filtering & dedup)
    calls_per_emo = max(1, int((single_per_emotion * 1.35) / n_per_prompt))
    for emo in EMOTION_LIST:
        for i in range(calls_per_emo):
            dom_id, dom_th = THAI_DOMAINS[(i + hash(emo)) % len(THAI_DOMAINS)]
            reg_id, reg_th = SPEAKER_REGISTERS[i % len(SPEAKER_REGISTERS)]
            tasks.append(
                GenTask(
                    task_id=tid,
                    tier="single",
                    expected_emotions=(emo,),
                    domain_id=dom_id,
                    domain_th=dom_th,
                    register_id=reg_id,
                    register_th=reg_th,
                    n_sentences=n_per_prompt,
                )
            )
            tid += 1

    # Tier B: All 72 ordered 2-emotion switch pairs
    calls_per_pair = max(1, int((switch2_per_pair * 1.45) / n_per_prompt))
    for p_idx, (e1, e2) in enumerate(ALL_TWO_EMOTION_PAIRS):
        for i in range(calls_per_pair):
            dom_id, dom_th = THAI_DOMAINS[(p_idx * 3 + i) % len(THAI_DOMAINS)]
            reg_id, reg_th = SPEAKER_REGISTERS[(p_idx + i) % len(SPEAKER_REGISTERS)]
            tasks.append(
                GenTask(
                    task_id=tid,
                    tier="switch2",
                    expected_emotions=(e1, e2),
                    domain_id=dom_id,
                    domain_th=dom_th,
                    register_id=reg_id,
                    register_th=reg_th,
                    n_sentences=n_per_prompt,
                    use_intensity=(i % 5 == 0),
                )
            )
            tid += 1

    # Tier C: 24 3-emotion storytelling arcs
    calls_per_arc = max(1, int((switch3_per_arc * 1.6) / n_per_prompt))
    for a_idx, arc in enumerate(THREE_EMOTION_ARCS):
        for i in range(calls_per_arc):
            dom_id, dom_th = THAI_DOMAINS[(a_idx * 5 + i) % len(THAI_DOMAINS)]
            reg_id, reg_th = SPEAKER_REGISTERS[(a_idx + i) % len(SPEAKER_REGISTERS)]
            tasks.append(
                GenTask(
                    task_id=tid,
                    tier="switch3",
                    expected_emotions=arc,
                    domain_id=dom_id,
                    domain_th=dom_th,
                    register_id=reg_id,
                    register_th=reg_th,
                    n_sentences=n_per_prompt,
                )
            )
            tid += 1

    rng.shuffle(tasks)
    return tasks


def worker_fn(
    gpu_id: int,
    model_id: str,
    tasks: List[GenTask],
    out_jsonl: Path,
    batch_size: int,
    seed: int,
) -> None:
    """Dedicated GPU worker that generates & validates Thai emotional prompts in batches."""
    torch.manual_seed(seed + gpu_id)
    device = f"cuda:{gpu_id}"
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map=device
    )
    model.eval()
    print(f"[GPU {gpu_id}] Loaded {model_id} in {time.time() - t0:.1f}s | tasks={len(tasks)}", flush=True)

    kept = 0
    seen_plain = set()
    with out_jsonl.open("w", encoding="utf-8") as fout:
        for start in range(0, len(tasks), batch_size):
            batch_tasks = tasks[start : start + batch_size]
            prompts = [
                tok.apply_chat_template(
                    [{"role": "user", "content": build_llm_instruction(t)}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for t in batch_tasks
            ]
            enc = tok(prompts, return_tensors="pt", padding=True).to(device)
            in_len = enc["input_ids"].shape[1]

            with torch.inference_mode():
                out = model.generate(
                    **enc,
                    max_new_tokens=640,
                    do_sample=True,
                    temperature=0.88,
                    top_p=0.92,
                    repetition_penalty=1.06,
                    pad_token_id=tok.pad_token_id,
                )

            for t, seq in zip(batch_tasks, out):
                gen_text = tok.decode(seq[in_len:], skip_special_tokens=True)
                for raw_line in gen_text.splitlines():
                    res = clean_and_validate_prompt(
                        raw_line,
                        expected_emotions=t.expected_emotions,
                        min_span_chars=6,
                        min_total_chars=14,
                        max_total_chars=165,
                    )
                    if res is None:
                        continue
                    canonical_tagged, plain_text, spans = res
                    norm_key = plain_text.replace(" ", "")
                    if norm_key in seen_plain:
                        continue
                    seen_plain.add(norm_key)

                    rec = {
                        "tier": t.tier,
                        "text": canonical_tagged,
                        "plain_text": plain_text,
                        "emotions": [s.emotion for s in spans],
                        "intensities": [round(s.intensity, 2) for s in spans],
                        "domain": t.domain_id,
                        "register": t.register_id,
                        "source": f"llm:{model_id}",
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    kept += 1

            fout.flush()
            done = min(start + batch_size, len(tasks))
            if done % (batch_size * 4) == 0 or done == len(tasks):
                elapsed = time.time() - t0
                print(
                    f"[GPU {gpu_id}] {done}/{len(tasks)} tasks | kept={kept} valid prompts | {elapsed:.1f}s",
                    flush=True,
                )


def build_disentanglement_anchor(
    raw_text_dir: Path,
    out_jsonl: Path,
    target_count: int = 2250,
    seed: int = 42,
) -> int:
    """Tier D: Sample clean real Thai sentences from MakHamTTS raw_text for content-emotion disentanglement."""
    rng = random.Random(seed)
    source_files = [
        ("everyday_conversations.txt", "daily"),
        ("call_center_conversations.txt", "service"),
        ("news.txt", "news"),
        ("Wannaphong.txt", "daily"),
        ("thsentences.txt", "daily"),
        ("sentence-collector.txt", "general"),
    ]

    pool: List[Tuple[str, str, str]] = []
    seen = set()
    for fname, dom in source_files:
        fpath = raw_text_dir / fname
        if not fpath.exists():
            continue
        lines = fpath.read_text(encoding="utf-8").splitlines()
        rng.shuffle(lines)
        for line in lines:
            cleaned = normalize_thai_span(line)
            if not cleaned or "ๆ" in cleaned or not _THAI_ONLY_RE.match(cleaned):
                continue
            n_chars = len(cleaned.replace(" ", ""))
            if n_chars < 18 or n_chars > 110:
                continue
            key = cleaned.replace(" ", "")
            if key in seen:
                continue
            seen.add(key)
            pool.append((cleaned, dom, fname))
            if fname == "sentence-collector.txt" and len(pool) >= target_count * 3:
                break

    rng.shuffle(pool)
    selected = pool[:target_count]
    kept = 0
    with out_jsonl.open("w", encoding="utf-8") as fout:
        for i, (sent, dom, fname) in enumerate(selected):
            # 70% single-emotion across all 9 emotions, 30% neutral -> emotion split on space boundary
            parts = sent.split(" ")
            if i % 10 < 3 and len(parts) >= 2:
                mid = len(parts) // 2
                left = " ".join(parts[:mid]).strip()
                right = " ".join(parts[mid:]).strip()
                e2 = EMOTION_LIST[1 + (i % (len(EMOTION_LIST) - 1))]
                candidate = f"[neutral]{left} [{e2}]{right}"
                res = clean_and_validate_prompt(candidate, expected_emotions=("neutral", e2))
                if res is not None:
                    canonical_tagged, plain_text, spans = res
                    rec = {
                        "tier": "anchor_switch2",
                        "text": canonical_tagged,
                        "plain_text": plain_text,
                        "emotions": [s.emotion for s in spans],
                        "intensities": [1.0, 1.0],
                        "domain": dom,
                        "register": "corpus_anchor",
                        "source": f"makham_raw:{fname}",
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    kept += 1
                    continue

            emo = EMOTION_LIST[i % len(EMOTION_LIST)]
            candidate = f"[{emo}]{sent}"
            res = clean_and_validate_prompt(candidate, expected_emotions=(emo,))
            if res is None:
                continue
            canonical_tagged, plain_text, spans = res
            rec = {
                "tier": "anchor_single",
                "text": canonical_tagged,
                "plain_text": plain_text,
                "emotions": [s.emotion for s in spans],
                "intensities": [1.0],
                "domain": dom,
                "register": "corpus_anchor",
                "source": f"makham_raw:{fname}",
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1

    logger.info(f"Tier D disentanglement anchor: wrote {kept} prompts -> {out_jsonl}")
    return kept


def main():
    parser = argparse.ArgumentParser(description="Generate full Emotional Thai TTS Prompt Corpus.")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--gpus", type=str, default="0,1", help="Comma-separated CUDA device IDs.")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--single-per-emotion", type=int, default=500)
    parser.add_argument("--switch2-per-pair", type=int, default=65)
    parser.add_argument("--switch3-per-arc", type=int, default=45)
    parser.add_argument("--anchor-count", type=int, default=2250)
    parser.add_argument(
        "--raw-text-dir",
        type=Path,
        default=Path("data/raw_text"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/corpus_v1/raw_shards"),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]

    # Build Tier D immediately (CPU, <1s)
    build_disentanglement_anchor(
        raw_text_dir=args.raw_text_dir,
        out_jsonl=args.out_dir / "tier_d_anchor.jsonl",
        target_count=args.anchor_count,
        seed=args.seed,
    )

    # Build Tier A/B/C task list and shard across GPUs
    tasks = build_task_plan(
        single_per_emotion=args.single_per_emotion,
        switch2_per_pair=args.switch2_per_pair,
        switch3_per_arc=args.switch3_per_arc,
        seed=args.seed,
    )
    logger.info(f"Total LLM generation tasks: {len(tasks)} across GPUs {gpu_ids}")

    shards = [tasks[i :: len(gpu_ids)] for i in range(len(gpu_ids))]
    ctx = mp.get_context("spawn")
    procs = []
    for gpu_id, shard in zip(gpu_ids, shards):
        shard_out = args.out_dir / f"llm_gpu{gpu_id}.jsonl"
        p = ctx.Process(
            target=worker_fn,
            args=(gpu_id, args.model_id, shard, shard_out, args.batch_size, args.seed),
        )
        p.start()
        procs.append(p)

    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Worker exited with code {p.exitcode}")

    logger.info("All GPU generation workers finished cleanly.")


if __name__ == "__main__":
    main()
