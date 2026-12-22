"""Qwen3-Thai-Em: Open-source Thai TTS with inline emotion control and zero-shot voice cloning."""

from qwen3_thai_em.tags import EMOTION_LIST, EmotionSpan, normalize_emotion, parse_emotion_tags

__all__ = ["EMOTION_LIST", "EmotionSpan", "normalize_emotion", "parse_emotion_tags"]
