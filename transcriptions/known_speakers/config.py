"""Strategies, thresholds and errors of known-speaker diarization."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping

KNOWN_SPEAKER_STRATEGY = "pyannote_known_speaker"
ANONYMOUS_STRATEGY = "pyannote"
DIARIZATION_STRATEGIES = frozenset({ANONYMOUS_STRATEGY, KNOWN_SPEAKER_STRATEGY})
DEFAULT_KNOWN_SPEAKER_EMBEDDING_MODEL = "pyannote/wespeaker-voxceleb-resnet34-LM"
DEFAULT_MIN_SEGMENT_DURATION = 1.5
DEFAULT_AUTO_ACCEPT_MARGIN = 0.15
DEFAULT_MIN_TOP_SIMILARITY = 0.55
# Mixed-segment veto. Measured on Django Chat episode 206 (see
# specs/2026-10-12_mixed_speaker_segments.md): 1.5s windows separate a 1.5s
# interjection from the surrounding speaker, 1.0s windows are too noisy. Short
# windows score lower than whole segments, so the veto has its own similarity
# floor instead of reusing ``min_top_similarity``; the floor also keeps
# music/silence windows, which score near zero for everyone, from counting.
DEFAULT_MIXED_WINDOW_DURATION = 1.5
DEFAULT_MIXED_WINDOW_HOP = 0.75
DEFAULT_MIXED_WINDOW_MARGIN = 0.15
DEFAULT_MIXED_WINDOW_MIN_SIMILARITY = 0.30
# Lower bound for the hop so a tiny configured value cannot turn one segment
# into an unbounded number of embeddings.
MIN_MIXED_WINDOW_HOP = 0.1
# Shortest sub-window worth embedding. The embedding model rejects slices of a
# few milliseconds, and well under half a second it has no speaker evidence.
MIN_MIXED_WINDOW_DURATION = 0.5
# Turn corroboration. A segment that misses only ``min_top_similarity`` is still
# accepted when the anonymous diarization independently puts one speaker on it
# and that diarization label belongs to the same known speaker in this job.
# Measured on Django Chat episodes 205 and 206 (see
# specs/2026-10-12_mixed_speaker_segments.md).
DEFAULT_TURN_CORROBORATED_MIN_SIMILARITY = 0.35
# Re-cutting at speaker changes. Whisper cuts long, unpunctuated segments by
# time, so one segment often holds two speakers. A sliding-window speaker track
# over the whole file (windows of ``mixed_window_duration`` every
# ``resegment_hop`` seconds, judged by the veto's thresholds) locates the
# changes, and segments with word timings are split there. Measured on Django
# Chat episodes 205 and 206 (see specs/2026-10-12_mixed_speaker_segments.md).
DEFAULT_RESEGMENT_HOP = 0.25
DEFAULT_SHORT_SEGMENT_MARGIN = 0.15
KNOWN_SPEAKER_NUMBER_OPTIONS = (
    "min_segment_duration",
    "auto_accept_margin",
    "min_top_similarity",
    "mixed_window_duration",
    "mixed_window_hop",
    "mixed_window_margin",
    "mixed_window_min_similarity",
    "turn_corroborated_min_similarity",
    "resegment_hop",
    "short_segment_margin",
)


class KnownSpeakerError(RuntimeError):
    """Base error for known-speaker postprocessing failures."""


class KnownSpeakerConfigurationError(KnownSpeakerError):
    """Raised when known-speaker settings or references are invalid."""


class NoUsableReferenceAudioError(KnownSpeakerConfigurationError):
    """No known speaker has any reference audio; another attempt finds the same."""


class KnownSpeakerBackendUnavailableError(KnownSpeakerError):
    """Raised when the configured embedding backend cannot be used."""


@dataclass(frozen=True)
class KnownSpeakerConfig:
    """Tunable thresholds for known-speaker classification.

    The defaults come from the diarization-quality research: WeSpeaker had the
    best margin separation, and duration >=1.5s, margin >=0.15, top similarity
    >=0.55 was the recommended conservative auto-accept policy.

    The ``mixed_window_*`` options drive the mixed-segment veto;
    ``mixed_window_duration=0`` turns it off. ``turn_corroborated_min_similarity``
    is the lower similarity floor for segments the anonymous diarization
    corroborates; ``0`` turns that off. ``resegment_hop`` is the step of the
    speaker track used to re-cut segments at speaker changes; ``0`` turns the
    re-cut off, and it is also off while the veto is off. ``short_segment_margin``
    is the required separation between episode profiles on a second pass over
    uncertain short cues; its default is 0.15 and ``0`` disables that pass.
    """

    embedding_model: str = DEFAULT_KNOWN_SPEAKER_EMBEDDING_MODEL
    min_segment_duration: float = DEFAULT_MIN_SEGMENT_DURATION
    auto_accept_margin: float = DEFAULT_AUTO_ACCEPT_MARGIN
    min_top_similarity: float = DEFAULT_MIN_TOP_SIMILARITY
    mixed_window_duration: float = DEFAULT_MIXED_WINDOW_DURATION
    mixed_window_hop: float = DEFAULT_MIXED_WINDOW_HOP
    mixed_window_margin: float = DEFAULT_MIXED_WINDOW_MARGIN
    mixed_window_min_similarity: float = DEFAULT_MIXED_WINDOW_MIN_SIMILARITY
    turn_corroborated_min_similarity: float = DEFAULT_TURN_CORROBORATED_MIN_SIMILARITY
    resegment_hop: float = DEFAULT_RESEGMENT_HOP
    short_segment_margin: float = DEFAULT_SHORT_SEGMENT_MARGIN


def known_speaker_config_from_mapping(config_data: Mapping[str, Any]) -> KnownSpeakerConfig:
    """Build a config from a stored/claimed ``diarization.known_speaker`` mapping."""
    defaults = asdict(KnownSpeakerConfig())
    config = KnownSpeakerConfig(
        **{key: config_data.get(key, value) for key, value in defaults.items()}
    )
    return validate_known_speaker_config(config)


def validate_known_speaker_config(config: KnownSpeakerConfig) -> KnownSpeakerConfig:
    """One typed numeric domain for API, stored jobs and direct callers."""
    values = asdict(config)
    if not isinstance(config.embedding_model, str) or not config.embedding_model.strip():
        raise KnownSpeakerConfigurationError("embedding_model must be a nonempty string.")
    values["embedding_model"] = config.embedding_model.strip()
    for name in KNOWN_SPEAKER_NUMBER_OPTIONS:
        raw = values[name]
        try:
            number = float(raw)
        except TypeError, ValueError, OverflowError:
            raise KnownSpeakerConfigurationError(f"{name} must be a finite number.") from None
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(number):
            raise KnownSpeakerConfigurationError(f"{name} must be a finite number.")
        maximum = math.inf if "margin" in name or "similarity" in name else 600
        if not 0 <= number <= maximum:
            raise KnownSpeakerConfigurationError(f"{name} must be between 0 and {maximum}.")
        minimum = (
            MIN_MIXED_WINDOW_DURATION
            if name == "mixed_window_duration"
            else MIN_MIXED_WINDOW_HOP
            if name in {"mixed_window_hop", "resegment_hop"}
            else 0
        )
        if number < minimum and (number != 0 or name == "mixed_window_hop"):
            raise KnownSpeakerConfigurationError(f"{name} must be at least {minimum} (or 0 off).")
        values[name] = number
    return KnownSpeakerConfig(**values)


def resegmentation_enabled(config: KnownSpeakerConfig) -> bool:
    """True when segments should be re-cut at speaker changes."""
    return config.resegment_hop > 0 and config.mixed_window_duration > 0
