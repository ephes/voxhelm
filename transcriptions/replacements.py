"""Deterministic word replacements for dictation transcripts.

A rules file holds one rule per line::

    Merch Request, Merch-Request, MerchRequest => Merge Request

Left of ``=>`` are the misheard spellings (comma-separated), right the intended
one. ``#`` starts a comment line. Matching follows VoiceInk's word
replacements: literal text, no regular expressions, case-insensitive, and only
whole words, so a rule never fires inside a longer word ("Voxel" does not touch
"Voxels", "Soul" does not touch "Soulmusik"). A hyphen ends a word, so "Soul"
does touch "Soul-Musik". A space in a spelling matches any run of whitespace.
When several spellings match at the same place, the longest wins. A rule
written all in lowercase on both sides ("merchen => mergen") is an ordinary word,
so a capital at the start of the match carries over ("Merchen" becomes
"Mergen" at the start of a sentence); any other replacement is used exactly as
written ("E-Merge => emerge" keeps the project name lowercase). A spelling
that ends with a period ("Voice Inc.") gives the period back when it also ends
the sentence: at the end of the text, before closing punctuation (a quote or
bracket) or before an uppercase letter. ``text`` is authoritative: segments
get the same rules one by one, so a spelling split across two segments (a
sentence boundary inside "Merch Request") is replaced in ``text`` only.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transcriptions.service import TranscriptionResult

RULE_SEPARATOR = "=>"
MAX_RULES_FILE_BYTES = 256 * 1024


class ReplacementRulesError(ValueError):
    """The rules file cannot be used; the message names the line."""


@dataclass(frozen=True)
class ReplacementRule:
    originals: tuple[str, ...]
    replacement: str


@dataclass(frozen=True)
class Replacements:
    rules: tuple[ReplacementRule, ...]
    pattern: re.Pattern[str] | None
    # casefolded spelling -> (replacement, whether a leading capital carries over)
    targets: dict[str, tuple[str, bool]]

    def apply(self, text: str) -> tuple[str, int]:
        """Return the text with every rule applied and the number of replacements."""
        if self.pattern is None or not text:
            return text, 0
        count = 0

        def substitute(match: re.Match[str]) -> str:
            nonlocal count
            found = match.group(0)
            if _in_word(text, match.start(), match.end()):
                return found
            replacement, carries_capital = self.targets.get(_key(found), (found, False))
            if carries_capital and found[:1].isupper():
                replacement = replacement[:1].upper() + replacement[1:]
            if replacement == found:
                return found
            count += 1
            if found.endswith(".") and not replacement.endswith("."):
                if _ends_sentence(text, match.end()):
                    replacement += "."
            return replacement

        return self.pattern.sub(substitute, text), count


def _key(spelling: str) -> str:
    # lower(), not casefold(): it must agree with re.IGNORECASE, which does not
    # equate "ß" with "SS".
    return " ".join(spelling.split()).lower()


def _in_word(text: str, start: int, end: int) -> bool:
    """A combining mark next to the match makes it part of a longer word
    (decomposed "Café" is "Cafe" plus U+0301); the regex boundary misses it."""
    return (end < len(text) and unicodedata.category(text[end]).startswith("M")) or (
        start > 0 and unicodedata.category(text[start - 1]).startswith("M")
    )


# Closing quotes in English, German (“ ‘) and French (« ») use, and brackets.
CLOSING_PUNCTUATION = "\"'”’“‘»«)]}"


def _ends_sentence(text: str, end: int) -> bool:
    rest = text[end:]
    if rest[:1] and rest[0] in CLOSING_PUNCTUATION:
        return True
    stripped = rest.lstrip()
    if not stripped:
        return True
    return stripped != rest and stripped[0].isupper()


def parse_rules(source: str) -> tuple[ReplacementRule, ...]:
    rules: list[ReplacementRule] = []
    seen: dict[str, int] = {}
    for number, raw_line in enumerate(source.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        left, separator, right = line.partition(RULE_SEPARATOR)
        if not separator or RULE_SEPARATOR in right:
            raise ReplacementRulesError(f"line {number}: expected 'spelling, ... => replacement'")
        replacement = " ".join(right.split())
        originals = tuple(" ".join(part.split()) for part in left.split(","))
        if not replacement or not all(originals):
            raise ReplacementRulesError(f"line {number}: empty spelling or replacement")
        for original in originals:
            if not (original[0].isalnum() and (original[-1].isalnum() or original[-1] == ".")):
                raise ReplacementRulesError(
                    f"line {number}: '{original}' must start with a letter or digit and end "
                    "with one or a period"
                )
            key = _key(original)
            if key in seen:
                raise ReplacementRulesError(
                    f"line {number}: '{original}' is already a spelling on line {seen[key]}"
                )
            seen[key] = number
        rules.append(ReplacementRule(originals=originals, replacement=replacement))
    return tuple(rules)


def compile_rules(rules: tuple[ReplacementRule, ...]) -> Replacements:
    targets = {
        _key(original): (
            rule.replacement,
            original.islower() and rule.replacement.islower(),
        )
        for rule in rules
        for original in rule.originals
    }
    if not targets:
        return Replacements(rules=rules, pattern=None, targets={})
    # Longest first, so "Merch Request" wins over a shorter spelling at the same place.
    spellings = sorted(
        {" ".join(original.split()) for rule in rules for original in rule.originals},
        key=lambda spelling: (-len(spelling), spelling),
    )
    alternatives = "|".join(
        r"\s+".join(re.escape(word) for word in spelling.split(" ")) for spelling in spellings
    )
    # Whole words only: no word character (letters incl. umlauts, digits, "_")
    # directly before or after the match.
    pattern = re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)", re.IGNORECASE)
    return Replacements(rules=rules, pattern=pattern, targets=targets)


def load_replacements(path: str | Path) -> Replacements:
    rules_path = Path(path)
    try:
        with rules_path.open("rb") as stream:
            raw = stream.read(MAX_RULES_FILE_BYTES + 1)
    except OSError as exc:
        raise ReplacementRulesError(f"cannot read {rules_path}: {exc.strerror}") from exc
    if len(raw) > MAX_RULES_FILE_BYTES:
        raise ReplacementRulesError(f"{rules_path} is larger than {MAX_RULES_FILE_BYTES} bytes")
    try:
        source = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ReplacementRulesError(f"{rules_path} is not UTF-8") from exc
    try:
        return compile_rules(parse_rules(source))
    except ReplacementRulesError as exc:
        raise ReplacementRulesError(f"{rules_path}: {exc}") from exc


def apply_to_result(
    result: TranscriptionResult, replacements: Replacements
) -> tuple[TranscriptionResult, int]:
    """Apply the rules to the text and every segment; word timings stay as they are."""
    text, count = replacements.apply(result.text)
    segments = [
        replace(segment, text=replacements.apply(segment.text)[0]) for segment in result.segments
    ]
    if count == 0 and all(
        new.text == old.text for new, old in zip(segments, result.segments, strict=True)
    ):
        return result, 0
    return replace(result, text=text, segments=segments), count
