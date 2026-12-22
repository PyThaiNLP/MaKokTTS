"""Inline emotion tag parser for Emo-TTS.

Supports inline tags with optional intensity weights (0.0 .. 1.5, default 1.0):
    "[neutral]ผมมีข่าวร้าย [sad]คุณยายจากเราไปแล้ว"
    "[happy:0.8]ยินดีด้วยนะ [whisper]อย่าบอกใครล่ะ"
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

EMOTION_LIST: Tuple[str, ...] = (
    "neutral",
    "happy",
    "sad",
    "angry",
    "fear",
    "surprise",
    "calm",
    "whisper",
    "loud",
)

EMOTION_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(EMOTION_LIST)}
ID_TO_EMOTION: Dict[int, str] = {i: name for i, name in enumerate(EMOTION_LIST)}

# Aliases normalized to canonical emotion names
EMOTION_ALIASES: Dict[str, str] = {
    "normal": "neutral",
    "default": "neutral",
    "joy": "happy",
    "excited": "happy",
    "cheerful": "happy",
    "sorrow": "sad",
    "cry": "sad",
    "crying": "sad",
    "mad": "angry",
    "rage": "angry",
    "frustrated": "angry",
    "scared": "fear",
    "afraid": "fear",
    "fearful": "fear",
    "surprised": "surprise",
    "shocked": "surprise",
    "serene": "calm",
    "gentle": "calm",
    "soft": "calm",
    "shout": "loud",
    "shouting": "loud",
}

# Calibrated ZONOS3-Mini steering directions (within safe bounds of studio_bundle_mect60k_x10.json)
ZONOS3_EMOTION_CONTROLS: Dict[str, Dict[str, float]] = {
    "neutral": {},
    "happy": {"emotions.happy": 2.6, "mood.valence": 1.2},
    "sad": {"emotions.sad": 3.8, "delivery.tempo": -0.5},
    "angry": {"emotions.angry": 2.8, "mood.arousal": 1.2},
    "fear": {"emotions.scared": 6.0},
    "surprise": {"emotions.surprised": 3.0, "mood.arousal": 1.5},
    "calm": {"emotions.serene": 3.5, "delivery.tempo": -0.4},
    "whisper": {"delivery.whisper": 1.3},
    "loud": {"delivery.loud": 1.5},
}

_TAG_RE = re.compile(r"\[([a-zA-Z_]+)(?::([0-9]*\.?[0-9]+))?\]")


@dataclass(frozen=True)
class EmotionSpan:
    text: str
    emotion: str
    emotion_id: int
    intensity: float
    char_start: int
    char_end: int

    def zonos3_controls(self) -> Dict[str, float]:
        base = ZONOS3_EMOTION_CONTROLS.get(self.emotion, {})
        return {k: v * self.intensity for k, v in base.items()}


def normalize_emotion(raw: str) -> str:
    key = raw.strip().lower()
    key = EMOTION_ALIASES.get(key, key)
    if key not in EMOTION_TO_ID:
        raise ValueError(
            f"Unknown emotion tag '[{raw}]'. Supported: {list(EMOTION_TO_ID.keys())}"
        )
    return key


def parse_emotion_tags(
    tagged_text: str,
    default_emotion: str = "neutral",
) -> Tuple[str, List[EmotionSpan]]:
    """Parse inline tagged text into clean plain text and character-aligned EmotionSpans.

    Example:
        plain, spans = parse_emotion_tags("[neutral]ผมมีข่าวร้าย [sad]คุณยายจากเราไปแล้ว")
        # plain == "ผมมีข่าวร้าย คุณยายจากเราไปแล้ว"
        # spans == [
        #   EmotionSpan(text="ผมมีข่าวร้าย ", emotion="neutral", emotion_id=0, intensity=1.0, char_start=0, char_end=13),
        #   EmotionSpan(text="คุณยายจากเราไปแล้ว", emotion="sad", emotion_id=2, intensity=1.0, char_start=13, char_end=31),
        # ]
    """
    cur_emotion = normalize_emotion(default_emotion)
    cur_intensity = 1.0
    spans: List[EmotionSpan] = []
    plain_parts: List[str] = []
    plain_cursor = 0
    pos = 0

    for m in _TAG_RE.finditer(tagged_text):
        chunk = tagged_text[pos : m.start()]
        if chunk:
            plain_parts.append(chunk)
            spans.append(
                EmotionSpan(
                    text=chunk,
                    emotion=cur_emotion,
                    emotion_id=EMOTION_TO_ID[cur_emotion],
                    intensity=cur_intensity,
                    char_start=plain_cursor,
                    char_end=plain_cursor + len(chunk),
                )
            )
            plain_cursor += len(chunk)

        cur_emotion = normalize_emotion(m.group(1))
        cur_intensity = float(m.group(2)) if m.group(2) is not None else 1.0
        pos = m.end()

    tail = tagged_text[pos:]
    if tail:
        plain_parts.append(tail)
        spans.append(
            EmotionSpan(
                text=tail,
                emotion=cur_emotion,
                emotion_id=EMOTION_TO_ID[cur_emotion],
                intensity=cur_intensity,
                char_start=plain_cursor,
                char_end=plain_cursor + len(tail),
            )
        )

    return "".join(plain_parts), spans


def align_spans_to_phonemes(
    spans: List[EmotionSpan],
    g2p_fn,
    vocab: Dict[str, int],
    default_emotion: str = "neutral",
) -> Tuple[List[int], List[int], List[float]]:
    """Convert EmotionSpans into aligned (phoneme_ids, emotion_ids, emotion_weights).

    Each span is phonemized independently with `g2p_fn(text) -> str` (e.g. FastThaiG2P)
    so every phoneme inherits the exact emotion & intensity of its source span.
    """
    phoneme_ids: List[int] = []
    emotion_ids: List[int] = []
    emotion_weights: List[float] = []

    space_id = vocab.get(" ", 16)
    for idx, span in enumerate(spans):
        seg_text = span.text.strip()
        if not seg_text:
            continue
        phonemes = g2p_fn(seg_text)
        seg_ids = [vocab[ch] for ch in phonemes if ch in vocab]
        if not seg_ids:
            continue
        if phoneme_ids and phoneme_ids[-1] != space_id:
            phoneme_ids.append(space_id)
            emotion_ids.append(span.emotion_id)
            emotion_weights.append(span.intensity)
        phoneme_ids.extend(seg_ids)
        emotion_ids.extend([span.emotion_id] * len(seg_ids))
        emotion_weights.extend([span.intensity] * len(seg_ids))

    if not phoneme_ids:
        eid = EMOTION_TO_ID[normalize_emotion(default_emotion)]
        return [space_id], [eid], [1.0]

    return phoneme_ids, emotion_ids, emotion_weights
