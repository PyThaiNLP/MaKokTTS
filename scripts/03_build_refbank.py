#!/usr/bin/env python3
"""Build a curated multi-actor studio emotional reference bank from `airesearch/thai-ser`.

Selects Male and Female Thai actors who have clean, high-agreement (>=0.85) studio
`mic_con` recordings across all core THAI-SER emotions (Neutral, Happy, Sad, Angry,
Frustrated), resamples to 24 kHz, transcribes with `biodatlab/whisper-small-th-combined`,
and saves `refbank.json` for OmniVoice emotional voice cloning.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf
import torch
import torchaudio
from datasets import load_dataset
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("BuildThaiSERRefBank")

CORE_EMOS = ("Neutral", "Happy", "Sad", "Angry", "Frustrated")


def audio_rms_db(arr: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2) + 1e-12))
    return float(20.0 * np.log10(rms + 1e-12))


def main():
    parser = argparse.ArgumentParser(description="Build curated THAI-SER studio emotion reference bank.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/thaiser_refbank"),
    )
    parser.add_argument("--n-female", type=int, default=2, help="Number of female actors to select.")
    parser.add_argument("--n-male", type=int, default=2, help="Number of male actors to select.")
    parser.add_argument("--min-agreement", type=float, default=0.85)
    parser.add_argument("--min-dur", type=float, default=2.5)
    parser.add_argument("--max-dur", type=float, default=7.0)
    parser.add_argument("--max-scan", type=int, default=12000, help="Max THAI-SER rows to scan.")
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = args.out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Scanning airesearch/thai-ser (streaming) for studio actors with all 5 core emotions...")
    ds = load_dataset("airesearch/thai-ser", split="train", streaming=True)

    # actor_id -> {"gender": str, "clips": {emo: (score, arr, sr, audio_id, agreement)}}
    actors: Dict[str, Dict] = {}
    complete_female: List[str] = []
    complete_male: List[str] = []

    for idx, row in enumerate(ds):
        if idx >= args.max_scan:
            break
        emo = row.get("majority_emo")
        if emo not in CORE_EMOS:
            continue
        agr = float(row.get("agreement") or 0.0)
        if agr < args.min_agreement:
            continue
        mc = row.get("mic_con")
        if not mc or mc.get("array") is None:
            continue

        arr = np.asarray(mc["array"], dtype=np.float32)
        sr = int(mc["sampling_rate"])
        dur = len(arr) / float(sr)
        if dur < args.min_dur or dur > args.max_dur:
            continue
        rms_db = audio_rms_db(arr)
        peak = float(np.max(np.abs(arr)))
        if rms_db < -38.0 or peak > 0.99:
            continue

        aid = str(row["actor_id"])
        gender = str(row.get("actor_gender") or "Unknown").strip().lower()
        if gender not in ("female", "male"):
            continue

        info = actors.setdefault(aid, {"gender": gender, "clips": {}})
        # Prefer agreement=1.0 and duration near 4.5s and clean loudness
        score = agr * 10.0 - abs(dur - 4.5) * 0.5 + (rms_db + 35.0) * 0.05
        prev = info["clips"].get(emo)
        if prev is None or score > prev[0]:
            info["clips"][emo] = (score, arr, sr, str(row["audio_id"]), agr, dur)

        if len(info["clips"]) == len(CORE_EMOS):
            if gender == "female" and aid not in complete_female:
                complete_female.append(aid)
                logger.info(f"Found complete female actor {aid} (at row {idx})")
            elif gender == "male" and aid not in complete_male:
                complete_male.append(aid)
                logger.info(f"Found complete male actor {aid} (at row {idx})")

        # Stop early once we have enough candidates to pick the cleanest ones
        if len(complete_female) >= args.n_female * 2 and len(complete_male) >= args.n_male * 2:
            break

    def rank_actor(aid: str) -> float:
        return sum(v[0] for v in actors[aid]["clips"].values())

    selected_female = sorted(complete_female, key=rank_actor, reverse=True)[: args.n_female]
    selected_male = sorted(complete_male, key=rank_actor, reverse=True)[: args.n_male]
    selected_ids = selected_female + selected_male

    if not selected_ids:
        raise RuntimeError("No complete THAI-SER actors found! Try relaxing --min-agreement or increasing --max-scan.")

    logger.info(f"Selected actors: female={selected_female}, male={selected_male}")

    # Transcribe selected studio reference clips with Thai Whisper
    device = args.device if torch.cuda.is_available() else "cpu"
    w_model_id = "biodatlab/whisper-small-th-combined"
    logger.info(f"Transcribing {len(selected_ids) * len(CORE_EMOS)} reference clips with {w_model_id}...")
    w_proc = AutoProcessor.from_pretrained(w_model_id)
    w_mod = AutoModelForSpeechSeq2Seq.from_pretrained(
        w_model_id, dtype=torch.float16 if "cuda" in device else torch.float32
    ).to(device).eval()

    refbank = {"source": "airesearch/thai-ser", "sample_rate": 24000, "speakers": {}}

    for idx_f, aid in enumerate(selected_female, 1):
        spk_key = f"thaiser_female_{idx_f}"
        refbank["speakers"][spk_key] = {"actor_id": aid, "gender": "female", "emotions": {}}
    for idx_m, aid in enumerate(selected_male, 1):
        spk_key = f"thaiser_male_{idx_m}"
        refbank["speakers"][spk_key] = {"actor_id": aid, "gender": "male", "emotions": {}}

    aid_to_spk = {v["actor_id"]: k for k, v in refbank["speakers"].items()}

    with torch.inference_mode():
        for aid in selected_ids:
            spk_key = aid_to_spk[aid]
            for emo in CORE_EMOS:
                score, arr, sr, audio_id, agr, dur = actors[aid]["clips"][emo]
                # Peak-normalize gently to -3 dBFS so reference levels are consistent
                peak = float(np.max(np.abs(arr)) + 1e-8)
                arr_norm = (arr / peak * 0.707).astype(np.float32)

                wav_24k = torchaudio.functional.resample(torch.from_numpy(arr_norm), sr, 24000).numpy()
                wav_16k = torchaudio.functional.resample(torch.from_numpy(arr_norm), sr, 16000).numpy()

                wav_path = wav_dir / f"{spk_key}_{emo.lower()}.wav"
                sf.write(str(wav_path), wav_24k, 24000)

                feats = w_proc(wav_16k, sampling_rate=16000, return_tensors="pt").input_features.to(
                    device=device, dtype=w_mod.dtype
                )
                gen_ids = w_mod.generate(feats, language="thai", task="transcribe")
                ref_text = w_proc.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()

                refbank["speakers"][spk_key]["emotions"][emo.lower()] = {
                    "wav_path": str(wav_path),
                    "ref_text": ref_text,
                    "source_audio_id": audio_id,
                    "agreement": round(agr, 3),
                    "duration_sec": round(dur, 2),
                }
                logger.info(f"  {spk_key:16s} | {emo:10s} | {dur:.2f}s | agr={agr:.2f} | {ref_text}")

    out_json = args.out_dir / "refbank.json"
    out_json.write_text(json.dumps(refbank, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"Saved THAI-SER reference bank -> {out_json}")


if __name__ == "__main__":
    main()
