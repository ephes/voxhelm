"""Ties the labels of the anonymous diarization to known speakers."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from transcriptions.diarization import (
    SpeakerTurn,
    SpeakerTurnIndex,
    normalize_speaker_turns,
    overlapping_turns,
)
from transcriptions.known_speakers.segments import KnownSpeakerSegment

# A second diarization label overlapping the segment this long means the
# diarization does not see one speaker, so it corroborates nothing.
TURN_CORROBORATION_MAX_OTHER_SECONDS = 0.3
# A diarization label stands for a known speaker only when enough confident
# single-speaker segments agree on it.
TURN_CORROBORATION_MIN_VOTES = 5
TURN_CORROBORATION_MIN_SHARE = 0.9


def raw_turn_overlaps(
    start: float, end: float, turns: Sequence[SpeakerTurn] | SpeakerTurnIndex
) -> dict[str, float]:
    """Seconds of each diarization label inside ``start``-``end`` (none for non-finite)."""
    overlaps: dict[str, float] = {}
    if not (math.isfinite(start) and math.isfinite(end)):
        return overlaps
    for _index, turn in overlapping_turns(turns, start, end):
        overlap = min(end, turn.end) - max(start, turn.start)
        if overlap > 0:
            overlaps[turn.speaker] = overlaps.get(turn.speaker, 0.0) + overlap
    return overlaps


def single_raw_label(overlaps: Mapping[str, float]) -> str | None:
    """The diarization label of a segment, or None unless it is the only one.

    Other labels may overlap for less than ``TURN_CORROBORATION_MAX_OTHER_SECONDS``
    in total; more than that and the diarization sees a second speaker.
    """
    if not overlaps:
        return None
    # Stable: longest overlap first, then label for deterministic ties.
    label, seconds = min(overlaps.items(), key=lambda item: (-item[1], item[0]))
    if sum(overlaps.values()) - seconds >= TURN_CORROBORATION_MAX_OTHER_SECONDS:
        return None
    return label


def map_raw_labels_to_speakers(votes: Mapping[str, Mapping[str, int]]) -> dict[str, str]:
    """Map diarization labels to known speakers from confident-segment votes.

    A label is mapped only when at least ``TURN_CORROBORATION_MIN_VOTES``
    confident single-speaker segments carry it and
    ``TURN_CORROBORATION_MIN_SHARE`` of them name the same known speaker.
    """
    mapping: dict[str, str] = {}
    for label, speaker_votes in votes.items():
        total = sum(speaker_votes.values())
        speaker, count = min(speaker_votes.items(), key=lambda item: (-item[1], item[0]))
        if total >= TURN_CORROBORATION_MIN_VOTES and count >= TURN_CORROBORATION_MIN_SHARE * total:
            mapping[label] = speaker
    return mapping


def raw_labels_are_known(
    overlaps: Mapping[str, float],
    label_speakers: Mapping[str, str],
) -> bool:
    """True when every diarization label on a segment belongs to a known speaker.

    Labels overlapping for less than ``TURN_CORROBORATION_MAX_OTHER_SECONDS``
    are ignored unless nothing overlaps longer, in which case the longest one
    counts. A segment without any diarization turn is not known. This keeps
    the speaker track, which only compares against the known references, from
    naming the speech of someone who has no reference, such as a guest.
    """
    if not overlaps:
        return False
    labels = [
        label
        for label, seconds in overlaps.items()
        if seconds >= TURN_CORROBORATION_MAX_OTHER_SECONDS
    ]
    if not labels:
        labels = [min(overlaps.items(), key=lambda item: (-item[1], item[0]))[0]]
    return all(label in label_speakers for label in labels)


def summarize_raw_labels(
    segments: Sequence[KnownSpeakerSegment],
    raw_turns: list[SpeakerTurn],
) -> dict[str, dict[str, Any]]:
    """Each diarization label with its seconds of speech and its known speaker.

    The speaker is the one the label is tied to by the vote described under
    "Turn corroboration" (``None`` when it is tied to nobody). The vote counts
    the segments the whole-segment rules accepted with a single label, which
    are exactly the confident segments without an accept reason. A consumer
    can use this to name a label no known speaker is tied to, such as a guest
    without a reference.
    """
    turns = normalize_speaker_turns(raw_turns) if raw_turns else []
    turn_index = SpeakerTurnIndex(turns)
    seconds: dict[str, float] = {}
    for turn in turns:
        seconds[turn.speaker] = seconds.get(turn.speaker, 0.0) + turn.end - turn.start
    votes: dict[str, dict[str, int]] = {}
    for segment in segments:
        if segment.speaker_uncertain or segment.speaker_accept_reason or not segment.speaker:
            continue
        label = single_raw_label(raw_turn_overlaps(segment.start, segment.end, turn_index))
        if label is not None:
            speaker_votes = votes.setdefault(label, {})
            speaker_votes[segment.speaker] = speaker_votes.get(segment.speaker, 0) + 1
    label_speakers = map_raw_labels_to_speakers(votes)
    return {
        label: {"speaker": label_speakers.get(label), "seconds": round(total, 3)}
        for label, total in seconds.items()
    }
