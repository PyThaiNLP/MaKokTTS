"""Taxonomy, domain definitions, and strict validator for the Emotional Thai TTS Prompt Corpus."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

from .tags import EMOTION_LIST, EmotionSpan, parse_emotion_tags

EMOTION_THAI_DESC: Dict[str, str] = {
    "neutral": "น้ำเสียงปกติ เป็นธรรมชาติ เหมือนเล่าเรื่องหรือพูดคุยทั่วไป",
    "happy": "น้ำเสียงดีใจ ร่าเริง ตื่นเต้น มีความสุข หรือยินดี",
    "sad": "น้ำเสียงเศร้า เสียใจ ผิดหวัง เหงา หรืออาลัย",
    "angry": "น้ำเสียงโกรธ หงุดหงิด ไม่พอใจ หรือตำหนิอย่างจริงจัง",
    "fear": "น้ำเสียงกลัว ตกใจกลัว กังวลใจ หรือหวาดระแวง",
    "surprise": "น้ำเสียงประหลาดใจ ตกใจ อึ้ง หรือคาดไม่ถึง",
    "calm": "น้ำเสียงสงบ นุ่มนวล ปลอบโยน อบอุ่น หรือผ่อนคลาย",
    "whisper": "น้ำเสียงกระซิบ เบาๆ แอบบอกความลับ หรือไม่อยากให้คนอื่นได้ยิน",
    "loud": "น้ำเสียงตะโกน ดัง ชัดเจน เรียกร้องความสนใจ หรือเตือนภัยเร่งด่วน",
}

THAI_DOMAINS: Tuple[Tuple[str, str], ...] = (
    ("family", "ครอบครัว พ่อแม่ พี่น้อง และชีวิตในบ้าน"),
    ("workplace", "ที่ทำงาน ออฟฟิศ เพื่อนร่วมงาน และหัวหน้า"),
    ("school", "โรงเรียน มหาวิทยาลัย การสอบ และเพื่อนร่วมชั้น"),
    ("health", "โรงพยาบาล สุขภาพ อาการป่วย และการดูแลตัวเอง"),
    ("travel", "การเดินทาง รถติด สนามบิน และทริปท่องเที่ยว"),
    ("food", "ร้านอาหาร การทำกับข้าว และของอร่อย"),
    ("love", "ความรัก แฟน คู่รัก และความสัมพันธ์"),
    ("friends", "เพื่อนสนิท การนัดเจอ และเรื่องเม้าท์"),
    ("finance", "การเงิน เงินเดือน การออม และธุรกิจ"),
    ("news", "ข่าวสาร เหตุการณ์บ้านเมือง และพยากรณ์อากาศ"),
    ("gaming", "เกม อีสปอร์ต และสตรีมมิ่ง"),
    ("storytelling", "นิทาน ตำนาน และเรื่องเล่าพื้นบ้าน"),
    ("mystery", "เรื่องลึกลับ บ้านร้าง และความสยองขวัญ"),
    ("sports", "กีฬา ฟุตบอล การแข่งขัน และการออกกำลังกาย"),
    ("tech", "เทคโนโลยี มือถือ คอมพิวเตอร์ และอินเทอร์เน็ต"),
    ("pets", "สัตว์เลี้ยง หมา แมว และธรรมชาติ"),
    ("service", "ร้านค้า ช้อปปิ้ง คาเฟ่ และบริการลูกค้า"),
    ("festival", "เทศกาล สงกรานต์ ลอยกระทง ปีใหม่ และงานเลี้ยง"),
    ("drama", "บทละคร ภาพยนตร์ และฉากอารมณ์เข้มข้น"),
    ("daily", "ชีวิตประจำวันทั่วไป บ้านใกล้เรือนเคียง และชุมชน"),
)

SPEAKER_REGISTERS: Tuple[Tuple[str, str], ...] = (
    ("polite_male", "ผู้ชายพูดสุภาพ ลงท้ายด้วย ครับ หรือ นะครับ"),
    ("polite_female", "ผู้หญิงพูดสุภาพ ลงท้ายด้วย ค่ะ หรือ นะคะ"),
    ("casual_friend", "เพื่อนสนิทคุยกันเอง ใช้ภาษาพูดเป็นธรรมชาติ"),
    ("narrator", "ผู้บรรยายหรือคนเล่าเรื่อง น้ำเสียงชัดเจนเป็นธรรมชาติ"),
    ("elder_care", "ผู้ใหญ่หรือคนในครอบครัวพูดคุยอย่างใกล้ชิด"),
    ("expressive_drama", "ตัวละครในละครหรือซีรีส์ที่แสดงอารมณ์ชัดเจน"),
)

# All 72 ordered pairs (e1, e2) with e1 != e2
ALL_TWO_EMOTION_PAIRS: List[Tuple[str, str]] = [
    (e1, e2) for e1 in EMOTION_LIST for e2 in EMOTION_LIST if e1 != e2
]

# High-value 3-emotion storytelling arcs
THREE_EMOTION_ARCS: Tuple[Tuple[str, str, str], ...] = (
    ("neutral", "fear", "calm"),
    ("neutral", "sad", "calm"),
    ("neutral", "happy", "surprise"),
    ("neutral", "angry", "sad"),
    ("neutral", "surprise", "happy"),
    ("neutral", "whisper", "loud"),
    ("calm", "surprise", "fear"),
    ("calm", "angry", "sad"),
    ("calm", "neutral", "happy"),
    ("happy", "surprise", "sad"),
    ("happy", "whisper", "happy"),
    ("happy", "angry", "calm"),
    ("sad", "calm", "happy"),
    ("sad", "angry", "whisper"),
    ("angry", "loud", "calm"),
    ("angry", "sad", "calm"),
    ("fear", "whisper", "loud"),
    ("fear", "surprise", "happy"),
    ("surprise", "fear", "calm"),
    ("surprise", "happy", "whisper"),
    ("whisper", "surprise", "angry"),
    ("whisper", "fear", "calm"),
    ("loud", "angry", "sad"),
    ("loud", "happy", "calm"),
)

_PREFIX_CLEAN_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.)\]])\s*")
_THAI_SPACE_RE = re.compile(r"^[\u0e00-\u0e7f\s]+$")
_MULTI_SPACE_RE = re.compile(r"\s+")
_VALID_TAG_FORMAT_RE = re.compile(r"\[([a-zA-Z_]+)(?::([0-9]*\.?[0-9]+))?\]")


def normalize_thai_span(text: str) -> str:
    """Clean whitespace and punctuation from a Thai text span."""
    # Remove common surrounding quotes or punctuation that MakHam raw text excludes
    text = text.replace('"', "").replace("'", "").replace("“", "").replace("”", "")
    text = text.replace("…", " ").replace("...", " ").replace(",", " ").replace(".", " ")
    text = text.replace("!", " ").replace("?", " ").replace("—", " ").replace("-", " ")
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def clean_and_validate_prompt(
    raw_line: str,
    expected_emotions: Optional[Sequence[str]] = None,
    min_span_chars: int = 6,
    min_total_chars: int = 14,
    max_total_chars: int = 165,
) -> Optional[Tuple[str, str, List[EmotionSpan]]]:
    """Validate and canonicalize a single tagged Thai prompt line.

    Returns:
        (canonical_tagged_text, plain_text, spans) or None if invalid.
    """
    line = _PREFIX_CLEAN_RE.sub("", raw_line.strip())
    line = line.strip('"\'“”` ')
    if not line or "[" not in line or "]" not in line:
        return None
    # Must start with an emotion tag
    if not line.startswith("["):
        return None
    # Reject stray/unbalanced brackets
    if line.count("[") != line.count("]"):
        return None
    # Reject Thai maiyamok 'ๆ' (matches MakHamTTS check_thai rule)
    if "ๆ" in line:
        return None

    try:
        _, raw_spans = parse_emotion_tags(line)
    except ValueError:
        return None

    if not raw_spans:
        return None

    # Clean each span and rebuild canonical tagged string
    cleaned_parts: List[str] = []
    plain_parts: List[str] = []
    for sp in raw_spans:
        t = normalize_thai_span(sp.text)
        if not t or not _THAI_SPACE_RE.match(t):
            return None
        thai_only_len = len(t.replace(" ", ""))
        if thai_only_len < min_span_chars:
            return None
        tag = f"[{sp.emotion}]" if abs(sp.intensity - 1.0) < 1e-6 else f"[{sp.emotion}:{sp.intensity:.2f}]"
        cleaned_parts.append(f"{tag}{t}")
        plain_parts.append(t)

    canonical_tagged = " ".join(cleaned_parts)
    plain_text, spans = parse_emotion_tags(canonical_tagged)

    total_thai_chars = len(plain_text.replace(" ", ""))
    if total_thai_chars < min_total_chars or total_thai_chars > max_total_chars:
        return None

    if expected_emotions is not None:
        got = [s.emotion for s in spans]
        if list(expected_emotions) != got:
            return None

    return canonical_tagged, plain_text, spans
