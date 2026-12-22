#!/usr/bin/env python3
"""Evaluate generated WAVs with Thai Whisper CER + ECAPA-TDNN zero-shot speaker similarity."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from speechbrain.inference.speaker import EncoderClassifier
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

DEFAULT_TESTS = [
    ("showcase_neutral_to_sad.wav", "ผมมีข่าวร้าย คุณยายจากเราไปแล้ว"),
    ("showcase_happy_to_whisper.wav", "ยินดีด้วยนะ แต่อย่าเพิ่งบอกใครล่ะ"),
    ("showcase_calm_to_angry.wav", "ใจเย็นก่อนนะครับ ทำไมไม่ฟังเหตุผลกันบ้างเลย"),
    ("showcase_neutral_to_fear.wav", "ได้ยินเสียงอะไรไหม เหมือนมีคนเดินอยู่ข้างหลังเรา"),
]


def clean_th(text: str) -> str:
    return re.sub(r"\s+", "", re.sub(r"\[[^\]]+\]", "", text)).strip()


def compute_cer(ref: str, hyp: str) -> float:
    r, h = clean_th(ref), clean_th(hyp)
    if not r:
        return 0.0
    dp = list(range(len(h) + 1))
    for i, cr in enumerate(r, 1):
        ndp = [i]
        for j, ch in enumerate(h, 1):
            ndp.append(min(dp[j] + 1, ndp[j - 1] + 1, dp[j - 1] + (0 if cr == ch else 1)))
        dp = ndp
    return dp[-1] / len(r)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Thai CER and ECAPA-TDNN speaker similarity.")
    parser.add_argument("--samples-dir", type=Path, required=True, help="Directory of generated showcase WAVs.")
    parser.add_argument("--ref-audio", type=Path, required=True, help="Reference voice WAV used for cloning.")
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    asr_dtype = torch.float16 if "cuda" in device else torch.float32

    processor = AutoProcessor.from_pretrained("biodatlab/whisper-small-th-combined")
    asr = AutoModelForSpeechSeq2Seq.from_pretrained(
        "biodatlab/whisper-small-th-combined", dtype=asr_dtype
    ).to(device).eval()
    spk_enc = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": device}
    )

    def get_emb(path: Path) -> np.ndarray:
        wav, sr = sf.read(str(path))
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != 16000:
            wav = librosa.resample(wav.astype(np.float32), orig_sr=sr, target_sr=16000)
        with torch.no_grad():
            emb = spk_enc.encode_batch(
                torch.tensor(wav, dtype=torch.float32).unsqueeze(0).to(device)
            ).squeeze().cpu().numpy()
        return emb / (np.linalg.norm(emb) + 1e-8)

    ref_emb = get_emb(args.ref_audio)
    cers, sims = [], []

    for fname, ref_txt in DEFAULT_TESTS:
        wav_path = args.samples_dir / fname
        if not wav_path.exists():
            print(f"[SKIP] Missing {wav_path}")
            continue
        wav, sr = sf.read(str(wav_path))
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        dur = len(wav) / float(sr)
        wav16 = librosa.resample(wav.astype(np.float32), orig_sr=sr, target_sr=16000)
        inputs = processor(wav16, sampling_rate=16000, return_tensors="pt").input_features.to(
            device, dtype=asr_dtype
        )
        with torch.no_grad():
            ids = asr.generate(inputs, language="th", task="transcribe", max_new_tokens=128)
        hyp = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        c = compute_cer(ref_txt, hyp)
        sim = float(np.dot(ref_emb, get_emb(wav_path)))
        cers.append(c)
        sims.append(sim)
        print(f"{fname}: dur={dur:.2f}s | CER={c:.3f} | spk_sim={sim:.3f}")
        print(f"  REF: {ref_txt}")
        print(f"  HYP: {hyp}")

    if cers:
        print(f"\n==> MEAN CER={np.mean(cers):.3f} | MEAN spk_sim={np.mean(sims):.3f}")


if __name__ == "__main__":
    main()
