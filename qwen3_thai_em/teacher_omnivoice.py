"""OmniVoice + THAI-SER Studio Emotional Teacher Generator.

Combines `k2-fsa/OmniVoice` (proven Thai 5-tone fidelity from MakHamTTS) with a
curated multi-actor studio reference bank from `airesearch/thai-ser` (`mic_con`,
44.1 kHz resampled to 24 kHz) so each speaker maintains consistent voice identity
across all 9 inline emotions while expressing authentic native Thai emotional prosody.
"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from omnivoice import OmniVoice

from .tags import EmotionSpan, parse_emotion_tags

logger = logging.getLogger("OmniVoiceThaiSERTeacher")

DEFAULT_REFBANK_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "thaiser_refbank" / "refbank.json"
)

# Maps our 9 inline emotion tags -> (THAI-SER reference emotion, optional OmniVoice instruct suffix, relative gain)
EMOTION_TO_OMNIVOICE_SPEC: Dict[str, Tuple[str, Optional[str], float]] = {
    "neutral":  ("neutral",    None,         1.00),
    "happy":    ("happy",      None,         1.05),
    "sad":      ("sad",        None,         0.92),
    "angry":    ("angry",      None,         1.10),
    "fear":     ("frustrated", None,         0.95),
    "surprise": ("happy",      "high pitch", 1.05),
    "calm":     ("neutral",    "low pitch",  0.92),
    "whisper":  ("neutral",    "whisper",    0.65),
    "loud":     ("angry",      "high pitch", 1.15),
}


def _rms_normalize(wav: np.ndarray, target_rms: float = 0.08) -> np.ndarray:
    rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2) + 1e-12))
    if rms < 1e-5:
        return wav.astype(np.float32)
    out = wav.astype(np.float32) * (target_rms / rms)
    peak = float(np.max(np.abs(out)) + 1e-8)
    if peak > 0.95:
        out = out * (0.95 / peak)
    return out


def _trim_silence(wav: np.ndarray, sr: int = 24000, thresh: float = 0.008, pad_ms: int = 35) -> np.ndarray:
    idx = np.where(np.abs(wav) > thresh)[0]
    if len(idx) == 0:
        return wav
    pad = int(sr * pad_ms / 1000.0)
    start = max(0, int(idx[0]) - pad)
    end = min(len(wav), int(idx[-1]) + pad)
    return wav[start:end]


def stitch_spans(
    span_wavs: List[np.ndarray],
    sr: int = 24000,
    pause_ms_range: Tuple[int, int] = (150, 230),
    crossfade_ms: int = 15,
    rng: Optional[random.Random] = None,
) -> np.ndarray:
    """Concatenate multi-emotion spans with natural room-tone pauses and smooth fades."""
    if len(span_wavs) == 1:
        return span_wavs[0].astype(np.float32)

    rng = rng or random.Random()
    out_parts: List[np.ndarray] = []
    fade = int(sr * crossfade_ms / 1000.0)

    for i, w in enumerate(span_wavs):
        seg = _trim_silence(w.astype(np.float32), sr=sr, pad_ms=40).copy()
        f = min(fade, len(seg) // 4)
        if f > 0:
            if i > 0:
                seg[:f] *= np.linspace(0.0, 1.0, f, dtype=np.float32)
            if i < len(span_wavs) - 1:
                seg[-f:] *= np.linspace(1.0, 0.0, f, dtype=np.float32)
        out_parts.append(seg)
        if i < len(span_wavs) - 1:
            pause_samples = int(sr * rng.randint(*pause_ms_range) / 1000.0)
            room_tone = np.random.normal(0.0, 1e-4, size=pause_samples).astype(np.float32)
            out_parts.append(room_tone)

    return np.concatenate(out_parts, axis=0)


class OmniVoiceThaiSERTeacher:
    """Multi-speaker emotional Thai teacher backed by OmniVoice + THAI-SER studio references."""

    def __init__(
        self,
        refbank_path: Union[str, Path] = DEFAULT_REFBANK_PATH,
        model_name: str = "k2-fsa/OmniVoice",
        device: str = "cuda:0",
        dtype: torch.dtype = torch.float16,
    ):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.sample_rate = 24000
        self.refbank = json.loads(Path(refbank_path).read_text(encoding="utf-8"))
        self.speakers: Dict[str, Dict] = self.refbank["speakers"]

        logger.info(f"Loading OmniVoice ({model_name}) on {self.device}...")
        self.model = OmniVoice.from_pretrained(
            model_name,
            device_map=self.device if "cuda" in self.device else "cpu",
            dtype=dtype if "cuda" in self.device else torch.float32,
        )

        # Precompute reusable voice clone prompts for every (speaker_id, core_emotion)
        self.prompts: Dict[str, Dict[str, object]] = {}
        for spk_id, info in self.speakers.items():
            self.prompts[spk_id] = {}
            for emo_key, emo_meta in info["emotions"].items():
                self.prompts[spk_id][emo_key] = self.model.create_voice_clone_prompt(
                    ref_audio=emo_meta["wav_path"],
                    ref_text=emo_meta["ref_text"],
                )
        logger.info(
            f"Precomputed OmniVoice clone prompts for {len(self.speakers)} THAI-SER actors: "
            f"{list(self.speakers.keys())}"
        )

    def speaker_ids(self) -> List[str]:
        return list(self.speakers.keys())

    def reference_wav_for_speaker(self, speaker_id: str) -> str:
        """Return the speaker's Neutral studio clip for ECAPA-TDNN speaker verification."""
        return self.speakers[speaker_id]["emotions"]["neutral"]["wav_path"]

    @torch.inference_mode()
    def synthesize(
        self,
        tagged_text: str,
        speaker_id: str,
        seed: int = 42,
    ) -> Tuple[np.ndarray, int, str, List[EmotionSpan]]:
        """Synthesize tagged Thai text (single-emotion or mid-sentence-switched) at 24 kHz."""
        if speaker_id not in self.speakers:
            raise ValueError(f"Unknown speaker_id '{speaker_id}'. Available: {self.speaker_ids()}")

        plain_text, spans = parse_emotion_tags(tagged_text)
        gender = self.speakers[speaker_id]["gender"]
        spk_prompts = self.prompts[speaker_id]
        rng = random.Random(seed)

        span_wavs: List[np.ndarray] = []
        for span in spans:
            seg_text = span.text.strip()
            if not seg_text:
                continue
            ref_emo, instruct_suffix, rel_gain = EMOTION_TO_OMNIVOICE_SPEC.get(
                span.emotion, ("neutral", None, 1.0)
            )
            if ref_emo not in spk_prompts:
                ref_emo = "neutral"

            kw = {
                "text": seg_text,
                "voice_clone_prompt": spk_prompts[ref_emo],
            }
            if instruct_suffix:
                kw["instruct"] = f"{gender}, {instruct_suffix}"

            res = self.model.generate(**kw)
            w = res[0]
            if isinstance(w, torch.Tensor):
                w = w.squeeze().float().cpu().numpy()
            w = np.asarray(w, dtype=np.float32).squeeze()

            # Level-balance across spans while preserving intended dynamic contrast (e.g. whisper vs loud)
            target_rms = 0.08 * rel_gain
            w = _rms_normalize(w, target_rms=target_rms)
            span_wavs.append(w)

        if not span_wavs:
            return np.zeros(self.sample_rate, dtype=np.float32), self.sample_rate, plain_text, spans

        combined = stitch_spans(span_wavs, sr=self.sample_rate, rng=rng)
        return combined, self.sample_rate, plain_text, spans
