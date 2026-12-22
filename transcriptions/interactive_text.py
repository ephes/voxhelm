"""What a transcript of a short voice command needs before it is used."""

from __future__ import annotations

import re

from synthesis.service import (
    detect_routing_language,
)
from transcriptions.languages import normalize_language_code

LEADING_FILLER_WORDS = {
    "de": ("okay", "ok", "und", "also", "äh", "ah", "hm", "hmm"),
    "en": ("okay", "ok", "and", "so", "well"),
}
LEADING_FILLER_PATTERNS = {
    language: re.compile(
        r"^(?:" + "|".join(re.escape(word) for word in words) + r")(?:[\s,.;:!?\-…]+|$)",
        re.IGNORECASE,
    )
    for language, words in LEADING_FILLER_WORDS.items()
}
GERMAN_DISCOURSE_PARTICLE_PATTERN = re.compile(
    r"^(?P<prefix>(?:wie|was)\s+ist)\s+(?P<particle>denn|eigentlich|mal)\s+",
    re.IGNORECASE,
)


def normalize_interactive_transcript(text: str, *, language: str | None) -> str:
    normalized = " ".join(text.split()).strip()
    if not normalized:
        return normalized

    language_key = normalize_language_code(language)
    pattern = LEADING_FILLER_PATTERNS.get(language_key)
    if pattern is None:
        return normalized

    candidate = normalized
    while True:
        stripped = pattern.sub("", candidate, count=1).lstrip(" ,.;:!?-…")
        if not stripped or stripped == candidate:
            candidate = normalized if not stripped else candidate
            break
        candidate = stripped

    if language_key == "de":
        candidate = GERMAN_DISCOURSE_PARTICLE_PATTERN.sub(r"\g<prefix> ", candidate)

    return candidate


def needs_language_retry(text: str, language: str | None) -> bool:
    """True when Parakeet's transcript is not in the pipeline's language.

    Parakeet detects the language itself and turns short German follow-ups
    ("Das linke", "Ja") into English ("Uh, that's linking.", "Yep."); the
    conversation agent then answers in English. Only de/en are judged, with
    the TTS routing detector (``routing`` extra); without it nothing retries.
    """
    expected = (language or "").strip().lower()[:2]
    if expected not in {"de", "en"} or not text.strip():
        return False
    try:
        detection = detect_routing_language(text.strip())
    except Exception:
        return False
    return detection is not None and detection.language != expected
