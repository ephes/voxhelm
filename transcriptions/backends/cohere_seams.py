"""Second hearing at the cuts between Cohere's decode windows.

mlx-audio decodes a long recording in windows of at most 35 s without overlap.
The words next to a cut have context on one side only, so words there are
doubled, lost or misheard far more often than elsewhere. Every cut is therefore
decoded once more with the cut in the middle, and the words close to it are
taken from that hearing. Farther away the two hearings differ only by chance,
so the first one stays.
"""

from __future__ import annotations

import wave
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from transcriptions.types import TranscriptionWord

# Audio on each side of a cut in the second hearing.
SEAM_CONTEXT_SECONDS = 12.0
# The words this close to a cut come from the second hearing.
SEAM_REACH_SECONDS = 2.0
# Beyond that, the two hearings must agree on two words in a row within this
# distance; there the text changes over. Without such a place nothing changes.
SEAM_ANCHOR_SECONDS = 6.0
# The same word may start this far apart in the two hearings.
_MAX_SHIFT_SECONDS = 0.5


class PlacedWord(Protocol):
    """A word with its times; its text is what the two hearings are compared by."""

    @property
    def word(self) -> TranscriptionWord: ...


def window_cuts(raw_segments: object) -> list[float]:
    """The times where one decode window ends and the next one starts."""
    if not isinstance(raw_segments, list):
        return []
    cuts: list[float] = []
    for left, right in zip(raw_segments, raw_segments[1:], strict=False):
        if not isinstance(left, dict) or not isinstance(right, dict):
            continue
        cut = right.get("start")
        if isinstance(cut, int | float) and left.get("end") == cut:
            cuts.append(float(cut))
    return cuts


def write_seam_audio(source: Path, target: Path, cut: float) -> float:
    """Write the audio around ``cut`` from a PCM WAV file; return where it starts."""
    with wave.open(str(source), "rb") as reader:
        rate = reader.getframerate()
        first = max(0, int((cut - SEAM_CONTEXT_SECONDS) * rate))
        last = min(reader.getnframes(), int((cut + SEAM_CONTEXT_SECONDS) * rate))
        reader.setpos(first)
        frames = reader.readframes(max(0, last - first))
        with wave.open(str(target), "wb") as writer:
            writer.setnchannels(reader.getnchannels())
            writer.setsampwidth(reader.getsampwidth())
            writer.setframerate(rate)
            writer.writeframes(frames)
    return first / rate


def splice_seam[W: PlacedWord](words: Sequence[W], heard: Sequence[W], cut: float) -> list[W]:
    """``words`` with the part around ``cut`` replaced by the second hearing."""
    left = _changeover(
        words,
        heard,
        [
            index
            for index in range(len(words) - 2, -1, -1)
            if cut - SEAM_REACH_SECONDS - SEAM_ANCHOR_SECONDS
            <= words[index + 1].word.end
            <= cut - SEAM_REACH_SECONDS
        ],
    )
    right = _changeover(
        words,
        heard,
        [
            index
            for index in range(len(words) - 1)
            if cut + SEAM_REACH_SECONDS
            <= words[index].word.start
            <= cut + SEAM_REACH_SECONDS + SEAM_ANCHOR_SECONDS
        ],
    )
    if left is None or right is None:
        return list(words)
    # Both pairs are the same in the two hearings: change over inside them.
    start, heard_start = left[0] + 1, left[1] + 1
    end, heard_end = right[0] + 1, right[1] + 1
    if start > end or heard_start > heard_end:
        return list(words)
    before = [item.word.text for item in words[start:end]]
    after = [item.word.text for item in heard[heard_start:heard_end]]
    if before == after:
        return list(words)
    return [*words[:start], *heard[heard_start:heard_end], *words[end:]]


def _changeover[W: PlacedWord](
    words: Sequence[W], heard: Sequence[W], candidates: list[int]
) -> tuple[int, int] | None:
    """The first candidate whose word and next word both hearings have alike.

    In a repetition ("ja, ja, ja") several pairs match; the closest in time is the same one.
    """
    for index in candidates:
        first, second = words[index].word, words[index + 1].word
        matches: list[tuple[float, int]] = []
        for other in range(len(heard) - 1):
            one, two = heard[other].word, heard[other + 1].word
            shifts = (abs(one.start - first.start), abs(two.start - second.start))
            if (one.text, two.text) == (first.text, second.text) and max(
                shifts
            ) <= _MAX_SHIFT_SECONDS:
                matches.append((sum(shifts), other))
        if matches:
            return index, min(matches)[1]
    return None
