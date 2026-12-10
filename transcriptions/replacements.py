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
bracket, but not "Inc.'s") or before an uppercase letter. A combining mark or
a zero-width joiner next to a spelling makes it part of a longer word.

``text`` is authoritative: each segment gets the same rules on its own, so a
spelling split across two segments (a sentence boundary inside "Merch
Request") is replaced in ``text`` only, and ``X-Voxhelm-Replacements`` counts
the replacements in ``text``.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, replace
from functools import cache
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
    # One named group per spelling: group name -> (replacement, whether a
    # leading capital carries over). The regex decides what matched, so case
    # equivalence is the regex's alone.
    targets: dict[str, tuple[str, bool]]

    def apply(self, text: str) -> tuple[str, int]:
        """Return the text with every rule applied and the number of replacements."""
        if self.pattern is None or not text:
            return text, 0
        count = 0

        def substitute(match: re.Match[str]) -> str:
            nonlocal count
            found = match.group(0)
            assert match.lastgroup is not None
            replacement, carries_capital = self.targets[match.lastgroup]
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
    """Duplicate detection only; matching is the regex's IGNORECASE."""
    return " ".join(spelling.split()).lower()


@cache
def _word_continuation_class() -> str:
    """Characters that continue a word besides ``\\w``: combining marks (a
    decomposed "é" is "e" plus U+0301) and format controls such as the
    zero-width joiners inside Persian or Indic words."""
    ranges: list[tuple[int, int]] = []
    for code in range(0x110000):
        if unicodedata.category(chr(code))[0] == "M" or unicodedata.category(chr(code)) == "Cf":
            if ranges and ranges[-1][1] == code - 1:
                ranges[-1] = (ranges[-1][0], code)
            else:
                ranges.append((code, code))
    return "".join(
        re.escape(chr(low)) if low == high else f"{re.escape(chr(low))}-{re.escape(chr(high))}"
        for low, high in ranges
    )


# Closing quotes in English, German (“ ‘) and French (« ») use, and brackets.
CLOSING_PUNCTUATION = "\"'”’“‘»«)]}"


def _ends_sentence(text: str, end: int) -> bool:
    rest = text[end:]
    if rest[:1] and rest[0] in CLOSING_PUNCTUATION:
        # A closing mark, unless it is an apostrophe with a word suffix
        # ("Inc.'s" is a possessive).
        return not (rest[0] in "'’" and rest[1:2].isalpha())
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
    # Longest first, so "Merch Request" wins over a shorter spelling at the same place.
    spellings = sorted(
        ((original, rule) for rule in rules for original in rule.originals),
        key=lambda item: (-len(item[0]), item[0]),
    )
    if not spellings:
        return Replacements(rules=rules, pattern=None, targets={})
    targets: dict[str, tuple[str, bool]] = {}
    alternatives: list[str] = []
    for index, (spelling, rule) in enumerate(spellings):
        name = f"s{index}"
        targets[name] = (rule.replacement, spelling.islower() and rule.replacement.islower())
        words = r"\s+".join(re.escape(word) for word in spelling.split(" "))
        alternatives.append(f"(?P<{name}>{words})")
    # Whole words only: nothing that continues a word (a letter, digit, "_", a
    # combining mark or a joiner) directly before or after the match. Checked
    # inside the regex, so a shorter spelling still matches where a longer one
    # would end inside a word.
    word = rf"\w{_word_continuation_class()}"
    pattern = re.compile(rf"(?<![{word}])(?:{'|'.join(alternatives)})(?![{word}])", re.IGNORECASE)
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
