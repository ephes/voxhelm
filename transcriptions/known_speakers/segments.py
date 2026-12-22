"""One reviewed transcript segment, as the ``speakers`` sidecar carries it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from transcriptions.known_speakers.voiceprints import SpeakerCandidate

MIXED_SPEAKERS_REASON = "mixed_speakers"
TURN_CORROBORATED_REASON = "turn_corroborated"
SPEAKER_TRACK_REASON = "speaker_track"
EPISODE_VOICEPRINT_REASON = "episode_voiceprint"
KNOWN_SPEAKER_SOURCE = "known_speaker_voiceprint"


@dataclass(frozen=True)
class MixedWindow:
    """A sub-window that clearly belongs to another speaker than its segment."""

    start: float
    end: float
    speaker: str
    similarity: float
    margin: float


@dataclass(frozen=True)
class KnownSpeakerSegment:
    """Full reviewable per-segment result emitted in the sidecar artifact."""

    index: int
    start: float
    end: float
    speaker: str | None
    speaker_source: str
    speaker_confidence: float
    speaker_margin: float
    speaker_candidates: list[SpeakerCandidate]
    speaker_uncertain: bool
    raw_diarization_speaker: str | None
    speaker_uncertain_reason: str | None = None
    speaker_mixed_windows: list[MixedWindow] = field(default_factory=list)
    speaker_accept_reason: str | None = None
    speaker_episode_candidates: list[dict[str, Any]] = field(default_factory=list)
    raw_diarization_overlap_speaker: str | None = None
    # Distinguishes a relabelled cue with no original turn from an unchanged cue.
    episode_relabelled: bool = False


def serialize_known_speaker_segments(segments: list[KnownSpeakerSegment]) -> list[dict[str, Any]]:
    return [serialize_known_speaker_segment(segment) for segment in segments]


def serialize_known_speaker_segment(segment: KnownSpeakerSegment) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "index": segment.index,
        "start": segment.start,
        "end": segment.end,
        "speaker": segment.speaker,
        "speaker_source": segment.speaker_source,
        "speaker_confidence": segment.speaker_confidence,
        "speaker_margin": segment.speaker_margin,
        "speaker_candidates": [
            {"speaker": candidate.speaker, "similarity": round(candidate.similarity, 6)}
            for candidate in segment.speaker_candidates
        ],
        "speaker_uncertain": segment.speaker_uncertain,
        "raw_diarization_speaker": segment.raw_diarization_speaker,
    }
    # Additive, optional fields: only present on segments the mixed veto caught.
    if segment.speaker_mixed_windows:
        payload["speaker_uncertain_reason"] = segment.speaker_uncertain_reason
        payload["speaker_mixed_windows"] = [
            {
                "start": window.start,
                "end": window.end,
                "speaker": window.speaker,
                "similarity": window.similarity,
                "margin": window.margin,
            }
            for window in segment.speaker_mixed_windows
        ]
    # Also additive: only present on segments accepted by turn corroboration or
    # by the speaker track or episode voiceprints.
    if segment.speaker_accept_reason:
        payload["speaker_accept_reason"] = segment.speaker_accept_reason
    if segment.speaker_episode_candidates:
        payload["speaker_episode_candidates"] = segment.speaker_episode_candidates
    if segment.episode_relabelled:
        payload["raw_diarization_overlap_speaker"] = segment.raw_diarization_overlap_speaker
    return payload
