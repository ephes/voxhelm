"""Languages the backends support; a request without a language is passed through."""

from __future__ import annotations

# Parakeet TDT 0.6B v3 detects the language itself; these are the 25 it supports.
PARAKEET_LANGUAGES = frozenset(
    "bg cs da de el en es et fi fr hr hu it lt lv mt nl pl pt ro ru sk sl sv uk".split()
)
# The 14 languages of Cohere Transcribe 2; without a language it detects one.
COHERE_LANGUAGES = frozenset("ar de el en es fr it ja ko nl pl pt vi zh".split())


def normalize_language_code(language: str | None) -> str:
    if not language:
        return ""
    return language.strip().lower().replace("_", "-").split("-", 1)[0]


def parakeet_supports_language(language: str | None) -> bool:
    """A job without a language is passed through; Parakeet detects it."""
    normalized = normalize_language_code(language)
    return not normalized or normalized in PARAKEET_LANGUAGES


def cohere_supports_language(language: str | None) -> bool:
    """A job without a language is passed through; Cohere detects it."""
    normalized = normalize_language_code(language)
    return normalized in {"", "auto"} or normalized in COHERE_LANGUAGES
