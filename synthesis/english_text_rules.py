"""Number spelling for English Kokoro voices, applied before espeak phonemization."""

from __future__ import annotations

import re

# A list ("1,250,30"), a version ("3.14.2") or an address is not one number, and the
# decimals of an amount ("$3.50") or a time ("9.30 pm", "9.30 to 10.45 pm") are not read
# digit by digit.
NUMBER_RE = re.compile(
    r"(?P<currency>[$£€]\s?)?(?<![\w.,:/])"
    r"(?P<whole>\d{1,3}(?:,\d{3})+|\d+)(?:\.(?P<decimals>\d+))?"
    r"(?![\d:]|[.,]\d)"
    r"(?P<time>(?=(?:\s*(?:-|–|,|to|and|or|until)\s*\d{1,2}(?:[.:]\d\d)?){0,3}\s*(?i:[ap]\.?m)\b))?"
)


def normalize_english_numbers(text: str) -> str:
    """Remove the separators inside numbers, at which the phonemizer cuts the text.

    "1,250" would be spoken "one, two hundred fifty" and "72.5" "seventy-two. five".
    """

    def replace_number(match: re.Match[str]) -> str:
        whole = match["whole"].replace(",", "")
        decimals = match["decimals"]
        currency = match["currency"] or ""
        if decimals is None:
            return f"{currency}{whole}"
        if match["time"] is not None or (currency and len(decimals) == 2):
            return f"{currency}{whole}.{decimals}"
        return f"{currency}{whole} point {' '.join(decimals)}"

    return NUMBER_RE.sub(replace_number, text)
