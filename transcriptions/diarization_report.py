"""What a job's result metadata says about its anonymous diarization.

Two additive fields next to the diarization option: ``exclusive_turns``, pyannote's turns
without overlaps, and ``quality``, the speech per label with warnings about a suspicious
clustering. Neither changes a transcript: segments keep the label chosen from the regular,
possibly overlapping turns. Both use the transcript's ``Speaker N`` labels.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, TypeGuard

from transcriptions.diarization import (
    Diarization,
    DiarizationParams,
    normalize_speaker_turns,
    speaker_labels,
)

# django-cast reads at most 1 MiB of a job response, which also holds the transcript text.
# Turns that would take text and turns beyond this are left out; the rest stays for the other
# metadata. Measured with 6 bytes for a non-ASCII letter: a control plane older than the
# worker writes the response that way.
MAX_TEXT_AND_TURNS_BYTES = 900 * 1024
# The control plane's bound on a worker's list, at most about 520 KB.
MAX_EXCLUSIVE_TURNS = 8000
# A label with less of the speech than this is usually noise or a split-off voice, while
# two people may share another label (specs/diarization-quality-research.md).
MIN_SPEAKER_SHARE = 0.02

WARNING_IMBALANCED = "imbalanced_speaker_clusters"
WARNING_SPEAKER_COUNT = "speaker_count_mismatch"
QUALITY_WARNINGS = (WARNING_IMBALANCED, WARNING_SPEAKER_COUNT)

SPEAKER_LABEL_RE = re.compile(r"Speaker [1-9][0-9]{0,2}")


def build_diarization_report(
    diarization: Diarization, params: DiarizationParams, *, text: str
) -> dict[str, Any]:
    """The metadata fields of one diarization; empty when it has no usable turn.

    ``text`` is the transcript that shares the job response with them.
    """
    turns = normalize_speaker_turns(diarization.turns)
    if not turns:
        return {}
    speakers: dict[str, dict[str, Any]] = {}
    for turn in turns:
        speaker = speakers.setdefault(turn.speaker, {"seconds": 0.0, "turns": 0})
        speaker["seconds"] += turn.end - turn.start
        speaker["turns"] += 1
    report: dict[str, Any] = {
        "quality": {
            "speaker_count": len(speakers),
            "speakers": {
                label: {"seconds": round(speaker["seconds"], 3), "turns": speaker["turns"]}
                for label, speaker in speakers.items()
            },
            "warnings": quality_warnings(
                [speaker["seconds"] for speaker in speakers.values()], params
            ),
        }
    }
    exclusive = exclusive_turns(diarization)
    if exclusive is not None and _fits_response(text, exclusive):
        report["exclusive_turns"] = exclusive
    return report


def quality_warnings(seconds: list[float], params: DiarizationParams) -> list[str]:
    count = len(seconds)
    warnings = []
    if min(seconds) < MIN_SPEAKER_SHARE * sum(seconds):
        warnings.append(WARNING_IMBALANCED)
    if (
        (params.num_speakers is not None and count != params.num_speakers)
        or (params.min_speakers is not None and count < params.min_speakers)
        or (params.max_speakers is not None and count > params.max_speakers)
    ):
        warnings.append(WARNING_SPEAKER_COUNT)
    return warnings


def exclusive_turns(diarization: Diarization) -> list[dict[str, Any]] | None:
    """Ordered turns that never overlap, or None when the backend has none."""
    if diarization.exclusive_turns is None:
        return None
    # The labels are numbered by the regular turns, as in the transcript.
    labels = speaker_labels(diarization.turns)
    turns: list[dict[str, Any]] = []
    previous_end = 0.0
    for turn in sorted(diarization.exclusive_turns, key=lambda item: (item.start, item.end)):
        label = labels.get(turn.speaker.strip())
        if label is None or not (math.isfinite(turn.start) and math.isfinite(turn.end)):
            continue
        start, end = max(round(turn.start, 3), previous_end), round(turn.end, 3)
        if end <= start:
            continue
        turns.append({"start": start, "end": end, "speaker": label})
        previous_end = end
    return turns


def _fits_response(text: str, turns: list[dict[str, Any]]) -> bool:
    return (
        len(turns) <= MAX_EXCLUSIVE_TURNS
        and len(json.dumps(text)) + len(json.dumps(turns)) <= MAX_TEXT_AND_TURNS_BYTES
    )


def sanitize_diarization_report(value: object) -> dict[str, Any]:
    """The fields of a remote worker's report that hold what they promise.

    A malformed field is left out; the diagnostics must not cost a finished transcript.
    """
    if not isinstance(value, dict):
        return {}
    report: dict[str, Any] = {}
    quality = _sanitize_quality(value.get("quality"))
    if quality is not None:
        report["quality"] = quality
    turns = _sanitize_exclusive_turns(value.get("exclusive_turns"))
    if turns is not None:
        report["exclusive_turns"] = turns
    return report


def _sanitize_quality(value: object) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    raw_speakers, warnings = value.get("speakers"), value.get("warnings")
    if not isinstance(raw_speakers, dict) or not raw_speakers or not isinstance(warnings, list):
        return None
    speakers: dict[str, dict[str, Any]] = {}
    for label, entry in raw_speakers.items():
        if not _is_speaker_label(label) or not isinstance(entry, dict):
            return None
        seconds, turns = entry.get("seconds"), entry.get("turns")
        if not _is_time(seconds) or not isinstance(turns, int) or not _is_time(turns):
            return None
        speakers[label] = {"seconds": seconds, "turns": turns}
    return {
        "speaker_count": len(speakers),
        "speakers": speakers,
        "warnings": [warning for warning in QUALITY_WARNINGS if warning in warnings],
    }


def _sanitize_exclusive_turns(value: object) -> list[dict[str, Any]] | None:
    if not isinstance(value, list) or len(value) > MAX_EXCLUSIVE_TURNS:
        return None
    turns: list[dict[str, Any]] = []
    previous_end = 0.0
    for turn in value:
        if not isinstance(turn, dict) or not _is_speaker_label(turn.get("speaker")):
            return None
        start, end = turn.get("start"), turn.get("end")
        if not (_is_time(start) and _is_time(end)) or not previous_end <= start < end:
            return None
        turns.append({"start": start, "end": end, "speaker": turn["speaker"]})
        previous_end = end
    return turns


def _is_speaker_label(value: object) -> bool:
    return isinstance(value, str) and SPEAKER_LABEL_RE.fullmatch(value) is not None


def _is_time(value: object) -> TypeGuard[float]:
    """A non-negative finite number a stored JSON document can hold."""
    return (
        isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value < 1_000_000
    )
