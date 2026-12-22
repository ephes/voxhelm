"""Cuts transcript segments where the speaker changes."""

from __future__ import annotations

import heapq
import math
from bisect import bisect_right
from dataclasses import replace
from typing import Sequence

from transcriptions.diarization import SpeakerTurn, normalize_speaker_turns
from transcriptions.known_speakers.diarization_labels import summarize_raw_labels
from transcriptions.known_speakers.segments import KnownSpeakerSegment
from transcriptions.types import TranscriptionResult, TranscriptionSegment

# Pieces smaller than this are folded into a neighbour: word timings are too
# coarse to trust a single word or a sliver of time.
RESEGMENT_MIN_PIECE_WORDS = 2
RESEGMENT_MIN_PIECE_SECONDS = 0.3
# Track turn label for a diarization turn no known speaker is tied to.
UNMAPPED_TURN_PREFIX = "unmapped:"


def _turn_speaker_at(time: float, turns: Sequence[SpeakerTurn], starts: Sequence[float]) -> str:
    return turns[max(bisect_right(starts, time) - 1, 0)].speaker


def split_segment_at_turns(
    segment: TranscriptionSegment,
    turns: Sequence[SpeakerTurn],
    turn_starts: Sequence[float],
) -> list[TranscriptionSegment]:
    """Split one segment where its words fall into different speaker turns.

    Returns the segment itself when it has no word timings or stays in one
    turn. Pieces of fewer than ``RESEGMENT_MIN_PIECE_WORDS`` words or shorter
    than ``RESEGMENT_MIN_PIECE_SECONDS`` are folded into a neighbour. A piece
    starts at its first word, except the first, which keeps the segment start;
    it ends where the next piece starts, and the last keeps the segment end.
    """
    if not segment.words or len(turns) < 2:
        return [segment]
    # Each node owns a contiguous word range. Folding changes links/ranges,
    # never copies accumulated words. Only the affected node needs rechecking.
    speakers: list[str] = []
    first: list[int] = []
    stop: list[int] = []
    for index, word in enumerate(segment.words):
        speaker = _turn_speaker_at((word.start + word.end) / 2, turns, turn_starts)
        if speakers and speakers[-1] == speaker:
            stop[-1] = index + 1
        else:
            speakers.append(speaker)
            first.append(index)
            stop.append(index + 1)
    previous = [index - 1 for index in range(len(speakers))]
    following = [index + 1 for index in range(len(speakers))]
    following[-1] = -1

    def merge(left: int, right: int, speaker: str) -> int:
        stop[left] = stop[right]
        speakers[left] = speaker
        following[left] = following[right]
        if following[right] != -1:
            previous[following[right]] = left
        return left

    def bounds(node: int) -> tuple[float, float]:
        start = segment.start if node == 0 else segment.words[first[node]].start
        end = segment.end if following[node] == -1 else segment.words[first[following[node]]].start
        return start, end

    node = 0
    while node != -1 and following[0] != -1:
        start, end = bounds(node)
        small = (
            stop[node] - first[node] < RESEGMENT_MIN_PIECE_WORDS
            or segment.words[stop[node] - 1].end - segment.words[first[node]].start
            < RESEGMENT_MIN_PIECE_SECONDS
            or end - start < RESEGMENT_MIN_PIECE_SECONDS
        )
        if not small:
            node = following[node]
            continue
        if previous[node] != -1:
            node = merge(previous[node], node, speakers[previous[node]])
        else:
            node = merge(node, following[node], speakers[following[node]])
        left = previous[node]
        if left != -1 and speakers[left] == speakers[node]:
            node = merge(left, node, speakers[node])
        right = following[node]
        if right != -1 and speakers[right] == speakers[node]:
            node = merge(node, right, speakers[node])
    if following[0] == -1:
        return [segment]
    split: list[TranscriptionSegment] = []
    node = 0
    while node != -1:
        start, end = bounds(node)
        words = segment.words[first[node] : stop[node]]
        split.append(
            TranscriptionSegment(
                id=segment.id,
                start=start,
                end=end,
                text=" ".join(word.text for word in words),
                speaker=segment.speaker,
                words=tuple(words),
            )
        )
        node = following[node]
    return split


def unmapped_label_turns(
    segments: Sequence[KnownSpeakerSegment],
    raw_turns: list[SpeakerTurn],
) -> list[SpeakerTurn]:
    """Diarization turns of the labels no known speaker is tied to.

    Empty when no label is tied to a known speaker at all, because then
    nothing tells a guest apart from a known speaker the vote missed.
    """
    labels = summarize_raw_labels(segments, raw_turns)
    unmapped = {label for label, entry in labels.items() if entry["speaker"] is None}
    if not unmapped or len(unmapped) == len(labels):
        return []
    return [turn for turn in normalize_speaker_turns(raw_turns) if turn.speaker in unmapped]


def resolve_overlapping_turns(turns: Sequence[SpeakerTurn]) -> list[SpeakerTurn]:
    """Contiguous, non-overlapping turns from turns that may overlap.

    Where turns overlap, the one that started last holds the time until it
    ends; then the one it interrupted holds it again. Adjacent pieces of the
    same speaker are joined.
    """
    ordered = sorted(turns, key=lambda turn: (turn.start, turn.end, turn.speaker))
    bounds = sorted({turn.start for turn in ordered} | {turn.end for turn in ordered})
    resolved: list[SpeakerTurn] = []
    # Max latest-start/speaker precedence via a min heap of negative ranks.
    # Expired entries are removed lazily; each turn is pushed/popped once.
    ranks = {speaker: rank for rank, speaker in enumerate(sorted({t.speaker for t in ordered}))}
    active: list[tuple[float, int, float, int]] = []
    position = 0
    for left, right in zip(bounds, bounds[1:], strict=False):
        while position < len(ordered) and ordered[position].start <= left:
            turn = ordered[position]
            heapq.heappush(active, (-turn.start, -ranks[turn.speaker], turn.end, position))
            position += 1
        while active and active[0][2] <= left:
            heapq.heappop(active)
        if not active:
            continue
        speaker = ordered[active[0][3]].speaker
        if resolved and resolved[-1].speaker == speaker and resolved[-1].end == left:
            resolved[-1] = SpeakerTurn(start=resolved[-1].start, end=right, speaker=speaker)
        else:
            resolved.append(SpeakerTurn(start=left, end=right, speaker=speaker))
    return resolved


def overlay_unmapped_turns(
    turns: Sequence[SpeakerTurn],
    unmapped: Sequence[SpeakerTurn],
) -> list[SpeakerTurn]:
    """The track turns with the unmapped diarization turns cut in.

    Each unmapped turn replaces the track over its span and keeps its own
    label, so ``split_segment_at_turns`` treats it as a speaker of its own.
    Overlapping unmapped turns are resolved first, and without track turns
    the rest of the file is one neutral turn.
    """
    unmapped = resolve_overlapping_turns(unmapped)
    if not turns:
        turns = [SpeakerTurn(start=0.0, end=math.inf, speaker="")]
    pieces: list[SpeakerTurn] = []
    ends = [turn.end for turn in unmapped]
    for turn in turns:
        start = turn.start
        index = bisect_right(ends, start)
        while index < len(unmapped) and unmapped[index].start < turn.end:
            other = unmapped[index]
            index += 1
            if other.start > start:
                pieces.append(SpeakerTurn(start=start, end=other.start, speaker=turn.speaker))
            start = max(start, other.end)
        if start < turn.end:
            pieces.append(SpeakerTurn(start=start, end=turn.end, speaker=turn.speaker))
    pieces.extend(
        SpeakerTurn(start=turn.start, end=turn.end, speaker=UNMAPPED_TURN_PREFIX + turn.speaker)
        for turn in unmapped
    )
    return sorted(pieces, key=lambda turn: turn.start)


def resegment_result(
    result: TranscriptionResult,
    turns: Sequence[SpeakerTurn],
) -> tuple[TranscriptionResult, int]:
    """Re-cut every segment at speaker changes and renumber the segments.

    Returns the new result and the number of segments that came out of a
    split. The transcript text is unchanged.
    """
    turn_starts = [turn.start for turn in turns]
    segments: list[TranscriptionSegment] = []
    from_split = 0
    for segment in result.segments:
        pieces = split_segment_at_turns(segment, turns, turn_starts)
        if len(pieces) > 1:
            from_split += len(pieces)
        for piece in pieces:
            segments.append(
                TranscriptionSegment(
                    id=len(segments),
                    start=piece.start,
                    end=piece.end,
                    text=piece.text,
                    speaker=piece.speaker,
                    words=piece.words,
                )
            )
    resegmented = replace(result, segments=segments)
    return resegmented, from_split
