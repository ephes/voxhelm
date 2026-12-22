"""Known-speaker voiceprint postprocessor.

Anonymous pyannote diarization clusters voices but cannot reliably recover a
specific known speaker in mono, similar-voice, crosstalk-heavy podcast audio.
Diarization-quality research on real Python Podcast material showed that
classifying transcript segments directly against contributor reference
voiceprints is much stronger: about 95% accuracy over all segments and 99%+
over segments long enough for a stable embedding, compared with about 77-87%
for tuned anonymous pyannote.

This module implements that path. It computes one normalized centroid per known
speaker from reviewed reference audio, embeds each mastered-mono transcript
segment, and assigns the nearest speaker by cosine similarity. It emits the
top candidate, full candidate list, confidence, margin, an uncertainty flag,
and the raw anonymous diarization label so the consumer can review uncertain
segments instead of silently trusting them.

One embedding per segment hides a second voice: a segment with a short
interjection from another speaker still classifies confidently as the main
speaker. Confident segments are therefore re-checked with sliding sub-windows,
and a segment in which a window clearly belongs to a different known speaker is
downgraded to uncertain (see ``find_mixed_windows``).

The heavy embedding model is loaded lazily through ``importlib`` and hidden
behind :class:`KnownSpeakerEmbeddingBackendProtocol`, mirroring the diarization
backend, so the classification logic stays testable without torch/pyannote.
"""

from __future__ import annotations

import gc
import heapq
import importlib
import logging
import math
import os
import selectors
import subprocess
import sys
import tempfile
import unicodedata
import wave
from bisect import bisect_left, bisect_right
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from threading import Event, Lock
from time import monotonic
from typing import Any, Mapping, Protocol, Sequence

from django.conf import settings

from lane_scheduler import LANE_NON_INTERACTIVE, InferenceCancelled, admit_local_inference
from transcriptions.backends.cohere import clear_exception_frames
from transcriptions.diarization import (
    SpeakerTurn,
    SpeakerTurnIndex,
    choose_speaker_for_segment,
    normalize_speaker_turns,
    overlapping_turns,
    release_pyannote_pipelines,
    resolve_pyannote_device,
)
from transcriptions.types import TranscriptionResult, TranscriptionSegment

LOGGER = logging.getLogger(__name__)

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
MIXED_SPEAKERS_REASON = "mixed_speakers"
# Turn corroboration. A segment that misses only ``min_top_similarity`` is still
# accepted when the anonymous diarization independently puts one speaker on it
# and that diarization label belongs to the same known speaker in this job.
# Measured on Django Chat episodes 205 and 206 (see
# specs/2026-10-12_mixed_speaker_segments.md).
DEFAULT_TURN_CORROBORATED_MIN_SIMILARITY = 0.35
# A second diarization label overlapping the segment this long means the
# diarization does not see one speaker, so it corroborates nothing.
TURN_CORROBORATION_MAX_OTHER_SECONDS = 0.3
# A diarization label stands for a known speaker only when enough confident
# single-speaker segments agree on it.
TURN_CORROBORATION_MIN_VOTES = 5
TURN_CORROBORATION_MIN_SHARE = 0.9
TURN_CORROBORATED_REASON = "turn_corroborated"
# Re-cutting at speaker changes. Whisper cuts long, unpunctuated segments by
# time, so one segment often holds two speakers. A sliding-window speaker track
# over the whole file (windows of ``mixed_window_duration`` every
# ``resegment_hop`` seconds, judged by the veto's thresholds) locates the
# changes, and segments with word timings are split there. Measured on Django
# Chat episodes 205 and 206 (see specs/2026-10-12_mixed_speaker_segments.md).
DEFAULT_RESEGMENT_HOP = 0.25
# A speaker run needs this many clear frames before it counts as a turn.
RESEGMENT_MIN_RUN_FRAMES = 2
# Pieces smaller than this are folded into a neighbour: word timings are too
# coarse to trust a single word or a sliver of time.
RESEGMENT_MIN_PIECE_WORDS = 2
RESEGMENT_MIN_PIECE_SECONDS = 0.3
# Windows centred this close to a segment edge overlap the neighbouring
# speaker, so they are not held against the segment.
TRACK_EDGE_SECONDS = 0.4
# Segments of ``TRACK_SHARE_MIN_SECONDS`` and more need this share of clear
# frames for their speaker; shorter ones need a single clear frame.
TRACK_MIN_CLEAR_SHARE = 0.3
TRACK_SHARE_MIN_SECONDS = 2.5
SPEAKER_TRACK_REASON = "speaker_track"
# Track turn label for a diarization turn no known speaker is tied to.
UNMAPPED_TURN_PREFIX = "unmapped:"

DEFAULT_SHORT_SEGMENT_MARGIN = 0.15
EPISODE_VOICEPRINT_REASON = "episode_voiceprint"
EPISODE_MAX_SEGMENTS = 150
EPISODE_MIN_SEGMENTS = 5
EPISODE_MIN_SECONDS = 3.0
EPISODE_UNTIED_MIN_SECONDS = 30.0
EPISODE_CANDIDATE_MIN_SECONDS = 0.3
EPISODE_CANDIDATE_MAX_SECONDS = 2.5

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

# Reference centroids are built from a handful of clean, spaced windows rather
# than the whole clip, matching the research spike's 16 high-energy 5s windows.
REFERENCE_WINDOW_SECONDS = 5.0
REFERENCE_MAX_WINDOWS = 16
MAX_TRACK_FRAMES = 32_768
SAMPLE_RATE = 16_000
# Ten minutes of mono PCM16 (19.2 MB), before float32 conversion (38.4 MB).
REFERENCE_MAX_FRAMES = 600 * SAMPLE_RATE
DECODE_DIAGNOSTIC_MAX_BYTES = 64 * 1024

KNOWN_SPEAKER_SOURCE = "known_speaker_voiceprint"


class KnownSpeakerError(RuntimeError):
    """Base error for known-speaker postprocessing failures."""


class KnownSpeakerConfigurationError(KnownSpeakerError):
    """Raised when known-speaker settings or references are invalid."""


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


def normalized_speaker_name(name: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", name).split()).casefold()


def resegmentation_enabled(config: KnownSpeakerConfig) -> bool:
    """True when segments should be re-cut at speaker changes."""
    return config.resegment_hop > 0 and config.mixed_window_duration > 0


@dataclass(frozen=True)
class ReferenceAudio:
    """A decoded reference window set for one known speaker.

    ``windows`` is a list of mono float32 sample arrays, already sliced and
    selected by the caller. The classification core only needs decoded windows
    and never touches the filesystem.
    """

    speaker_id: str
    name: str
    windows: list[Any]


@dataclass(frozen=True)
class SpeakerCandidate:
    speaker: str
    similarity: float


@dataclass(frozen=True)
class SegmentClassification:
    """Per-segment known-speaker classification, before the accept decision."""

    top_speaker: str
    top_similarity: float
    margin: float
    candidates: list[SpeakerCandidate]


@dataclass(frozen=True)
class MixedWindow:
    """A sub-window that clearly belongs to another speaker than its segment."""

    start: float
    end: float
    speaker: str
    similarity: float
    margin: float


@dataclass(frozen=True)
class TrackFrame:
    """One window of the sliding speaker track, located by its centre."""

    center: float
    speaker: str
    similarity: float
    margin: float
    clear: bool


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


@dataclass(frozen=True)
class KnownSpeakerOutcome:
    result: TranscriptionResult
    segments: list[KnownSpeakerSegment]
    summary: dict[str, Any]


class KnownSpeakerEmbeddingBackendProtocol(Protocol):
    @property
    def embedding_version(self) -> str: ...

    def embed(self, samples: Any, sample_rate: int) -> list[float]: ...


class UnavailableKnownSpeakerEmbeddingBackend:
    embedding_version = "unavailable"

    def embed(self, samples: Any, sample_rate: int) -> list[float]:
        del samples, sample_rate
        raise KnownSpeakerBackendUnavailableError(
            "Known-speaker diarization was requested, but no embedding backend is "
            "configured. Set VOXHELM_DIARIZATION_BACKEND=pyannote and configure the "
            "Hugging Face token first."
        )


# --------------------------------------------------------------------------- #
# Pure embedding math (no numpy/torch dependency, fully unit-testable).
# --------------------------------------------------------------------------- #


def validate_embedding(vector: Sequence[float]) -> None:
    if len(vector) == 0 or any(not math.isfinite(value) for value in vector):
        raise KnownSpeakerError("Embedding must be nonempty and contain only finite coordinates.")


def l2_normalize(vector: Sequence[float]) -> list[float]:
    validate_embedding(vector)
    scale = max(abs(value) for value in vector)
    if scale == 0.0:
        return [0.0 for _ in vector]
    scaled = [value / scale for value in vector]
    norm = math.hypot(*scaled)
    return [value / norm for value in scaled]


def average_vectors(vectors: Sequence[Sequence[float]]) -> list[float]:
    if not vectors:
        raise KnownSpeakerConfigurationError("Cannot average an empty set of embeddings.")
    length = len(vectors[0])
    for vector in vectors:
        validate_embedding(vector)
        if len(vector) != length:
            raise KnownSpeakerConfigurationError("Embeddings have inconsistent dimensions.")
    # Scale before summing to keep finite backend coordinates from overflowing.
    scale = max(abs(value) for vector in vectors for value in vector)
    if scale == 0.0:
        return [0.0] * length
    count = len(vectors)
    return [
        (math.fsum(vector[index] / scale for vector in vectors) / count) * scale
        for index in range(length)
    ]


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise KnownSpeakerConfigurationError("Cannot compare embeddings of different dimensions.")
    return _unit_dot_product(l2_normalize(left), l2_normalize(right))


def _unit_dot_product(left: Sequence[float], right: Sequence[float]) -> float:
    return max(-1.0, min(1.0, math.fsum(a * b for a, b in zip(left, right, strict=True))))


def build_centroid(embeddings: Sequence[Sequence[float]]) -> list[float]:
    """Average then L2-normalize per-window embeddings into one centroid."""
    return l2_normalize(average_vectors(embeddings))


def classify_embedding(
    embedding: Sequence[float],
    centroids: Mapping[str, Sequence[float]],
) -> SegmentClassification:
    if not centroids:
        raise KnownSpeakerConfigurationError("Cannot classify without speaker centroids.")
    probe_unit = l2_normalize(embedding)
    scored = []
    for name, centroid in centroids.items():
        if len(probe_unit) != len(centroid):
            raise KnownSpeakerConfigurationError(
                "Cannot compare embeddings of different dimensions."
            )
        similarity = _unit_dot_product(probe_unit, l2_normalize(centroid))
        scored.append(SpeakerCandidate(speaker=name, similarity=similarity))
    # Stable: highest similarity first, then speaker name for deterministic ties.
    scored.sort(key=lambda candidate: (-candidate.similarity, candidate.speaker))
    top = scored[0]
    second_similarity = scored[1].similarity if len(scored) > 1 else 0.0
    margin = top.similarity - second_similarity
    return SegmentClassification(
        top_speaker=top.speaker,
        top_similarity=top.similarity,
        margin=margin,
        candidates=scored,
    )


def is_confident(
    classification: SegmentClassification,
    *,
    duration: float,
    config: KnownSpeakerConfig,
) -> bool:
    """Conservative auto-accept policy from the research recommendation."""
    return (
        duration >= config.min_segment_duration
        and classification.top_similarity >= config.min_top_similarity
        and classification.margin >= config.auto_accept_margin
    )


def mixed_window_bounds(
    start: float,
    end: float,
    *,
    config: KnownSpeakerConfig,
) -> list[tuple[float, float]]:
    """Sliding sub-window bounds inside a segment for the mixed-segment veto.

    Empty when the veto is off or the segment is not longer than one window,
    since a single window would only repeat the whole-segment classification.
    A last window is aligned to the segment end so the tail is always covered.
    Window duration and hop are raised to their minimums, because claimed and
    stored configs do not pass through the API validation.
    """
    if config.mixed_window_duration <= 0:
        return []
    size = max(config.mixed_window_duration, MIN_MIXED_WINDOW_DURATION)
    if end - start <= size:
        return []
    hop = max(config.mixed_window_hop, MIN_MIXED_WINDOW_HOP)
    last_start = end - size
    bounds: list[tuple[float, float]] = []
    index = 0
    while start + index * hop < last_start:
        window_start = start + index * hop
        bounds.append((window_start, window_start + size))
        index += 1
    bounds.append((last_start, end))
    return bounds


def find_mixed_windows(
    *,
    segment_start: float,
    segment_end: float,
    segment_speaker: str,
    job_audio_samples: Any,
    centroids: Mapping[str, Sequence[float]],
    config: KnownSpeakerConfig,
    backend: KnownSpeakerEmbeddingBackendProtocol,
    cancel_event: Event | None = None,
) -> list[MixedWindow]:
    """Return the sub-windows that clearly belong to a different known speaker.

    A window counts only when its top speaker differs from the segment's, its
    margin reaches ``mixed_window_margin`` and its top similarity reaches
    ``mixed_window_min_similarity``. Ambiguous or non-speech windows are
    ignored, so they neither confirm nor veto the segment.
    """
    mixed: list[MixedWindow] = []
    min_samples = int(MIN_MIXED_WINDOW_DURATION * SAMPLE_RATE)
    for window_start, window_end in mixed_window_bounds(segment_start, segment_end, config=config):
        window = slice_samples(job_audio_samples, SAMPLE_RATE, window_start, window_end)
        # ASR timestamps can run past the end of the audio; a clipped sliver is
        # no evidence and too short for the embedding model.
        if len(window) < min_samples:
            continue
        classification = classify_embedding(_embed(backend, window, cancel_event), centroids)
        if (
            classification.top_speaker != segment_speaker
            and classification.margin >= config.mixed_window_margin
            and classification.top_similarity >= config.mixed_window_min_similarity
        ):
            mixed.append(
                MixedWindow(
                    start=round(window_start, 3),
                    end=round(window_end, 3),
                    speaker=classification.top_speaker,
                    similarity=round(classification.top_similarity, 6),
                    margin=round(classification.margin, 6),
                )
            )
    return mixed


def select_reference_window_bounds(
    num_samples: int,
    sample_rate: int,
    *,
    window_seconds: float = REFERENCE_WINDOW_SECONDS,
    max_windows: int = REFERENCE_MAX_WINDOWS,
) -> list[tuple[int, int]]:
    """Pick up to ``max_windows`` evenly spaced sample windows over the clip.

    Returns half-open ``(start_sample, end_sample)`` bounds. A clip shorter than
    one window yields a single window covering the whole clip.
    """
    if num_samples <= 0:
        return []
    window_samples = max(int(window_seconds * sample_rate), 1)
    if num_samples <= window_samples:
        return [(0, num_samples)]
    count = min(max_windows, num_samples // window_samples)
    if count <= 1:
        return [(0, window_samples)]
    last_start = num_samples - window_samples
    step = last_start / (count - 1)
    bounds: list[tuple[int, int]] = []
    seen: set[int] = set()
    for index in range(count):
        start = int(round(index * step))
        start = max(0, min(start, last_start))
        if start in seen:
            continue
        seen.add(start)
        bounds.append((start, start + window_samples))
    return bounds


# --------------------------------------------------------------------------- #
# Audio decoding + embedding extraction (numpy/torch via the backend).
# --------------------------------------------------------------------------- #


def _run_audio_decode(
    argv: list[str], *, timeout: float, diagnostic_limit: int | None = None
) -> None:
    """Drain both decoder pipes without retaining diagnostics, with byte/deadline caps."""
    deadline = monotonic() + timeout
    with subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        assert process.stdout is not None and process.stderr is not None
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                selector.register(process.stderr, selectors.EVENT_READ)
                received = 0
                while selector.get_map():
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(argv, timeout)
                    for key, _ in selector.select(remaining):
                        chunk = os.read(
                            key.fd,
                            min(8192, diagnostic_limit - received + 1)
                            if diagnostic_limit is not None
                            else 8192,
                        )
                        if not chunk:
                            selector.unregister(key.fileobj)
                            continue
                        if diagnostic_limit is None:
                            continue
                        received += len(chunk)
                        if received > diagnostic_limit:
                            raise KnownSpeakerError(
                                "Reference or segment audio decode exceeded "
                                "the diagnostic byte limit."
                            )
                result = process.wait(timeout=max(0, deadline - monotonic()))
                if result:
                    raise subprocess.CalledProcessError(result, argv)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()


def decode_mono_16k(
    audio_path: Path,
    *,
    start: float | None = None,
    end: float | None = None,
    max_frames: int | None = None,
) -> Any:
    """Decode mono float32 PCM; reference callers supply a decoded-frame allowance."""
    numpy = importlib.import_module("numpy")
    duration_args: list[str] = []
    frame_count = None
    if max_frames is not None and max_frames < 1:
        raise ValueError("Decoded frame allowance must be positive.")
    if start is not None and end is not None:
        first = max(int(round(start * SAMPLE_RATE)), 0)
        last = max(int(round(end * SAMPLE_RATE)), 0)
        if last <= first:
            return numpy.zeros(0, dtype="float32")
        duration_args = ["-ss", str(first / SAMPLE_RATE)]
        frame_count = last - first
    if max_frames is not None:
        # One extra sample distinguishes an oversized clip from an exact fit,
        # while also bounding the temporary PCM file, even for compressed inputs.
        frame_count = min(frame_count, max_frames + 1) if frame_count else max_frames + 1
    if frame_count is not None:
        duration_args += ["-t", str(frame_count / SAMPLE_RATE)]
    with tempfile.TemporaryDirectory(prefix="voxhelm-known-speaker-") as temp_dir:
        wav_path = Path(temp_dir) / "audio.wav"
        try:
            _run_audio_decode(
                [
                    settings.VOXHELM_FFMPEG_BIN,
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-nostats",
                    "-y",
                    "-i",
                    str(audio_path),
                    *duration_args,
                    "-ac",
                    "1",
                    "-ar",
                    str(SAMPLE_RATE),
                    "-f",
                    "wav",
                    str(wav_path),
                ],
                timeout=settings.VOXHELM_AUDIO_DECODE_TIMEOUT_SECONDS,
                diagnostic_limit=DECODE_DIAGNOSTIC_MAX_BYTES if max_frames is not None else None,
            )
        except subprocess.TimeoutExpired as exc:
            raise KnownSpeakerError(
                "Reference or segment audio decode exceeded the configured decode deadline."
            ) from exc
        except (OSError, subprocess.CalledProcessError) as exc:
            raise KnownSpeakerError("Could not decode reference or segment audio.") from exc
        with wave.open(str(wav_path), "rb") as wav_file:
            if (wav_file.getnchannels(), wav_file.getsampwidth(), wav_file.getframerate()) != (
                1,
                2,
                SAMPLE_RATE,
            ):
                raise KnownSpeakerError("Decoded known-speaker audio was not 16-bit mono PCM WAV.")
            frames_count = wav_file.getnframes()
            if max_frames is not None and frames_count > max_frames:
                raise KnownSpeakerError("Known-speaker reference exceeded the decoded frame limit.")
            frames = wav_file.readframes(frames_count)
    return numpy.frombuffer(frames, dtype=numpy.dtype("<i2")).astype("float32") / 32768.0


def slice_samples(samples: Any, sample_rate: int, start: float, end: float) -> Any:
    start_index = max(int(round(start * sample_rate)), 0)
    end_index = min(int(round(end * sample_rate)), len(samples))
    if end_index <= start_index:
        return samples[0:0]
    return samples[start_index:end_index]


def pad_to_min_duration(samples: Any, sample_rate: int, min_duration: float) -> Any:
    numpy = importlib.import_module("numpy")
    min_samples = max(int(round(min_duration * sample_rate)), 1)
    if len(samples) >= min_samples:
        return samples
    if len(samples) == 0:
        return numpy.zeros(min_samples, dtype="float32")
    pad = min_samples - len(samples)
    return numpy.concatenate([samples, numpy.zeros(pad, dtype="float32")])


def extract_reference_windows(samples: Any, sample_rate: int) -> list[Any]:
    """Slice decoded reference audio into spaced, non-empty embedding windows."""
    bounds = select_reference_window_bounds(len(samples), sample_rate)
    windows: list[Any] = []
    for start_index, end_index in bounds:
        window = samples[start_index:end_index]
        if len(window) > 0:
            windows.append(window)
    return windows


def check_known_speaker_cancellation(cancel_event: Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise InferenceCancelled("Known-speaker postprocessing was cancelled.")


def _embed(
    backend: KnownSpeakerEmbeddingBackendProtocol, samples: Any, cancel_event: Event | None
) -> list[float]:
    check_known_speaker_cancellation(cancel_event)
    embedding = backend.embed(samples, SAMPLE_RATE)
    check_known_speaker_cancellation(cancel_event)
    return embedding


def speaker_track_hop(job_audio_samples: Any, config: KnownSpeakerConfig) -> float:
    """Return the track step that keeps the track within ``MAX_TRACK_FRAMES``.

    The configured hop is used while it fits. Longer audio widens the step just
    enough that at most ``MAX_TRACK_FRAMES`` windows (one embedding each) cover
    the file, so a long episode gets a coarser track instead of failing after
    transcription. Only the sample count is read; no audio is sliced.
    """
    size = max(config.mixed_window_duration, MIN_MIXED_WINDOW_DURATION)
    hop = max(config.resegment_hop, MIN_MIXED_WINDOW_HOP)
    span = len(job_audio_samples) / SAMPLE_RATE - size
    if MAX_TRACK_FRAMES <= 1 or span <= 0:
        return hop
    # Frames are at index * hop for index * hop <= span: floor(span / hop) + 1.
    return max(hop, span / (MAX_TRACK_FRAMES - 1))


def build_speaker_centroids(
    references: Sequence[ReferenceAudio],
    backend: KnownSpeakerEmbeddingBackendProtocol,
    cancel_event: Event | None = None,
) -> dict[str, list[float]]:
    """Compute one normalized centroid per named speaker from reference windows.

    References for the same speaker name are merged so a contributor can supply
    multiple clips or source ranges.
    """
    names: dict[str, str] = {}
    identities: dict[str, str] = {}
    for reference in references:
        normalized = normalized_speaker_name(reference.name)
        if (
            not normalized
            or not reference.speaker_id
            or names.get(normalized, reference.speaker_id) != reference.speaker_id
            or identities.get(reference.speaker_id, reference.name) != reference.name
        ):
            raise KnownSpeakerConfigurationError("Known-speaker name/identity collision.")
        names[normalized] = reference.speaker_id
        identities[reference.speaker_id] = reference.name
    embeddings_by_name: dict[str, list[list[float]]] = {}
    for reference in references:
        for window in reference.windows:
            if len(window) == 0:
                continue
            embeddings_by_name.setdefault(reference.name, []).append(
                _embed(backend, window, cancel_event)
            )
    centroids: dict[str, list[float]] = {}
    for name, embeddings in embeddings_by_name.items():
        if embeddings:
            centroids[name] = build_centroid(embeddings)
    if not centroids:
        raise KnownSpeakerConfigurationError(
            "No usable known-speaker reference audio produced an embedding."
        )
    return centroids


def build_speaker_track(
    *,
    job_audio_samples: Any,
    centroids: Mapping[str, Sequence[float]],
    config: KnownSpeakerConfig,
    backend: KnownSpeakerEmbeddingBackendProtocol,
    cancel_event: Event | None = None,
) -> list[TrackFrame]:
    """Classify a sliding window over the whole file against the centroids.

    A frame is clear when it meets the mixed-segment veto's margin and
    similarity thresholds; music, silence and overlapping speech are not.
    """
    check_known_speaker_cancellation(cancel_event)
    size = max(config.mixed_window_duration, MIN_MIXED_WINDOW_DURATION)
    hop = speaker_track_hop(job_audio_samples, config)
    total = len(job_audio_samples) / SAMPLE_RATE
    frames: list[TrackFrame] = []
    index = 0
    # The frame cap also guards against floating-point rounding in the hop.
    while index < MAX_TRACK_FRAMES and index * hop + size <= total:
        start = index * hop
        window = slice_samples(job_audio_samples, SAMPLE_RATE, start, start + size)
        classification = classify_embedding(_embed(backend, window, cancel_event), centroids)
        frames.append(
            TrackFrame(
                center=start + size / 2,
                speaker=classification.top_speaker,
                similarity=classification.top_similarity,
                margin=classification.margin,
                clear=(
                    classification.margin >= config.mixed_window_margin
                    and classification.top_similarity >= config.mixed_window_min_similarity
                ),
            )
        )
        index += 1
    return frames


def track_turns(frames: Sequence[TrackFrame]) -> list[SpeakerTurn]:
    """Turn the speaker track into contiguous turns covering the whole file.

    Clear frames of one speaker form a run; runs of fewer than
    ``RESEGMENT_MIN_RUN_FRAMES`` clear frames are dropped. Between two runs of
    different speakers the boundary is the last place where the top speaker
    flips from the earlier to the later one, or the middle of the gap. The
    first turn starts at 0 and the last one never ends.
    """
    runs: list[list[Any]] = []  # [first index, last index, speaker, clear frames]
    for index, frame in enumerate(frames):
        if not frame.clear:
            continue
        if runs and runs[-1][2] == frame.speaker:
            runs[-1][1] = index
            runs[-1][3] += 1
        else:
            runs.append([index, index, frame.speaker, 1])
    merged: list[list[Any]] = []
    for run in runs:
        if run[3] < RESEGMENT_MIN_RUN_FRAMES:
            continue
        if merged and merged[-1][2] == run[2]:
            merged[-1][1] = run[1]
        else:
            merged.append(run)
    turns: list[SpeakerTurn] = []
    start = 0.0
    for position, run in enumerate(merged):
        if position + 1 == len(merged):
            turns.append(SpeakerTurn(start=start, end=math.inf, speaker=run[2]))
            break
        following = merged[position + 1]
        cut = (frames[run[1]].center + frames[following[0]].center) / 2
        for index in range(run[1], following[0]):
            if frames[index].speaker == run[2] and frames[index + 1].speaker == following[2]:
                cut = (frames[index].center + frames[index + 1].center) / 2
        turns.append(SpeakerTurn(start=start, end=cut, speaker=run[2]))
        start = cut
    return turns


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


def track_speaker_for_segment(
    start: float,
    end: float,
    frames: Sequence[TrackFrame],
    centers: Sequence[float],
) -> str | None:
    """The speaker the track supports for ``start``-``end``, or None.

    Only frames centred inside the segment count, without those closer than
    ``TRACK_EDGE_SECONDS`` to an edge when the segment is long enough. All
    clear frames must name the same speaker, and there must be at least one;
    segments of ``TRACK_SHARE_MIN_SECONDS`` and more also need
    ``TRACK_MIN_CLEAR_SHARE`` of their frames to be clear.
    """
    duration = end - start
    if duration <= 0 or not frames:
        return None
    if duration > 2 * TRACK_EDGE_SECONDS:
        start, end = start + TRACK_EDGE_SECONDS, end - TRACK_EDGE_SECONDS
    first = bisect_left(centers, start)
    stop = min(bisect_right(centers, end), len(frames))
    speaker = None
    clear_count = 0
    for index in range(first, stop):
        frame = frames[index]
        if not frame.clear:
            continue
        if speaker is not None and frame.speaker != speaker:
            return None
        speaker = frame.speaker
        clear_count += 1
    if duration >= TRACK_SHARE_MIN_SECONDS and clear_count < TRACK_MIN_CLEAR_SHARE * (stop - first):
        return None
    return speaker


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


def is_turn_corroboration_candidate(
    classification: SegmentClassification,
    *,
    duration: float,
    config: KnownSpeakerConfig,
) -> bool:
    """True when the segment misses only ``min_top_similarity``, above the floor."""
    return (
        config.turn_corroborated_min_similarity > 0
        and duration >= config.min_segment_duration
        and classification.margin >= config.auto_accept_margin
        and config.turn_corroborated_min_similarity
        <= classification.top_similarity
        < config.min_top_similarity
    )


def classify_segments(
    result: TranscriptionResult,
    *,
    job_audio_samples: Any,
    centroids: dict[str, list[float]],
    raw_turns: list[SpeakerTurn],
    config: KnownSpeakerConfig,
    backend: KnownSpeakerEmbeddingBackendProtocol,
    track_frames: Sequence[TrackFrame] = (),
    cancel_event: Event | None = None,
) -> list[KnownSpeakerSegment]:
    """Classify every transcript segment against the known-speaker centroids.

    ``track_frames`` is the speaker track of the re-cut, when it ran. A segment
    that is still uncertain after the whole-segment rules, and that the veto
    did not flag, takes the speaker the track supports for it, provided the
    anonymous diarization puts only known speakers on it.
    """
    track_centers = [frame.center for frame in track_frames]
    normalized_raw_turns = normalize_speaker_turns(raw_turns) if raw_turns else []
    raw_turn_index = SpeakerTurnIndex(normalized_raw_turns)

    def mixed_windows_for(segment: Any, speaker: str) -> list[MixedWindow]:
        return find_mixed_windows(
            segment_start=segment.start,
            segment_end=segment.end,
            segment_speaker=speaker,
            job_audio_samples=job_audio_samples,
            centroids=centroids,
            config=config,
            backend=backend,
            cancel_event=cancel_event,
        )

    classifications: list[SegmentClassification] = []
    confident_flags: list[bool] = []
    mixed_by_index: list[list[MixedWindow]] = []
    single_labels: list[str | None] = []
    overlaps_by_index: list[dict[str, float]] = []
    label_votes: dict[str, dict[str, int]] = {}
    for segment in result.segments:
        duration = max(segment.end - segment.start, 0.0)
        window = slice_samples(job_audio_samples, SAMPLE_RATE, segment.start, segment.end)
        window = pad_to_min_duration(window, SAMPLE_RATE, config.min_segment_duration)
        embedding = _embed(backend, window, cancel_event)
        classification = classify_embedding(embedding, centroids)
        confident = is_confident(classification, duration=duration, config=config)
        mixed_windows: list[MixedWindow] = []
        if confident:
            # Only segments that would be auto-accepted need the extra embeddings.
            mixed_windows = mixed_windows_for(segment, classification.top_speaker)
            confident = not mixed_windows
        overlaps = raw_turn_overlaps(segment.start, segment.end, raw_turn_index)
        single_label = single_raw_label(overlaps)
        if confident and single_label is not None:
            speaker_votes = label_votes.setdefault(single_label, {})
            speaker_votes[classification.top_speaker] = (
                speaker_votes.get(classification.top_speaker, 0) + 1
            )
        classifications.append(classification)
        confident_flags.append(confident)
        mixed_by_index.append(mixed_windows)
        single_labels.append(single_label)
        overlaps_by_index.append(overlaps)

    label_speakers = map_raw_labels_to_speakers(label_votes)
    segments: list[KnownSpeakerSegment] = []
    for index, segment in enumerate(result.segments):
        check_known_speaker_cancellation(cancel_event)
        classification = classifications[index]
        confident = confident_flags[index]
        mixed_windows = mixed_by_index[index]
        single_label = single_labels[index]
        corroborated = False
        if (
            not confident
            and single_label is not None
            and label_speakers.get(single_label) == classification.top_speaker
            and is_turn_corroboration_candidate(
                classification,
                duration=max(segment.end - segment.start, 0.0),
                config=config,
            )
        ):
            # The mixed-segment veto applies to these as to any accepted segment.
            mixed_windows = mixed_windows_for(segment, classification.top_speaker)
            corroborated = not mixed_windows
            confident = corroborated
        speaker = classification.top_speaker
        accept_reason = TURN_CORROBORATED_REASON if corroborated else None
        if (
            not confident
            and not mixed_windows
            and raw_labels_are_known(overlaps_by_index[index], label_speakers)
        ):
            duration = max(segment.end - segment.start, 0.0)
            track_speaker = track_speaker_for_segment(
                segment.start, segment.end, track_frames, track_centers
            )
            # A long enough segment whose own embedding clearly names someone
            # else is a contradiction the track does not get to settle.
            contradicted = (
                track_speaker != classification.top_speaker
                and duration >= config.min_segment_duration
                and classification.margin >= config.auto_accept_margin
            )
            if track_speaker is not None and not contradicted:
                # The veto was only run for segments the whole-segment rules
                # accepted; it applies to a track acceptance just the same.
                mixed_windows = mixed_windows_for(segment, track_speaker)
                if not mixed_windows:
                    speaker = track_speaker
                    accept_reason = SPEAKER_TRACK_REASON
                    confident = True
        raw_label = None
        if normalized_raw_turns:
            raw_label = choose_speaker_for_segment(
                segment_start=segment.start,
                segment_end=segment.end,
                turns=raw_turn_index,
            )
        segments.append(
            KnownSpeakerSegment(
                index=index,
                start=segment.start,
                end=segment.end,
                speaker=speaker if confident else None,
                speaker_source=KNOWN_SPEAKER_SOURCE,
                speaker_confidence=round(classification.top_similarity, 6),
                speaker_margin=round(classification.margin, 6),
                speaker_candidates=classification.candidates,
                speaker_uncertain=not confident,
                raw_diarization_speaker=raw_label,
                speaker_uncertain_reason=MIXED_SPEAKERS_REASON if mixed_windows else None,
                speaker_mixed_windows=mixed_windows,
                speaker_accept_reason=accept_reason,
            )
        )
    return segments


def tile_to_min_duration(samples: Any, sample_rate: int = SAMPLE_RATE) -> Any:
    """Repeat the cue's own audio to 1.5 s; never add silence or neighbour audio."""
    minimum = int(DEFAULT_MIN_SEGMENT_DURATION * sample_rate)
    if len(samples) == 0 or len(samples) >= minimum:
        return samples
    numpy = importlib.import_module("numpy")
    return numpy.tile(samples, math.ceil(minimum / len(samples)))[:minimum]


def build_episode_centroids(
    segments: Sequence[KnownSpeakerSegment],
    *,
    job_audio_samples: Any,
    reference_centroids: Mapping[str, Sequence[float]],
    raw_turns: list[SpeakerTurn],
    backend: KnownSpeakerEmbeddingBackendProtocol,
    cancel_event: Event | None = None,
) -> dict[str, list[float]]:
    """Bounded episode profiles, keyed by speaker:/label: to keep identities distinct."""
    labels = summarize_raw_labels(segments, raw_turns)
    turn_index = SpeakerTurnIndex(normalize_speaker_turns(raw_turns) if raw_turns else [])
    selected_by_identity: dict[str, list[KnownSpeakerSegment]] = {}
    for speaker in sorted(reference_centroids):
        selected_by_identity[f"speaker:{speaker}"] = sorted(
            (
                segment
                for segment in segments
                if not segment.speaker_uncertain
                and segment.speaker == speaker
                and not segment.speaker_accept_reason
                and not segment.speaker_mixed_windows
                and segment.end - segment.start >= EPISODE_MIN_SECONDS
            ),
            key=lambda segment: (-segment.speaker_margin, segment.index),
        )[:EPISODE_MAX_SEGMENTS]
    for label, entry in sorted(labels.items()):
        if entry["speaker"] is not None:
            continue
        selected_by_identity[f"label:{label}"] = sorted(
            (
                segment
                for segment in segments
                if segment.speaker_uncertain
                and segment.speaker_uncertain_reason != MIXED_SPEAKERS_REASON
                and not segment.speaker_mixed_windows
                and segment.end - segment.start >= EPISODE_MIN_SECONDS
                and single_raw_label(raw_turn_overlaps(segment.start, segment.end, turn_index))
                == label
            ),
            key=lambda segment: (-(segment.end - segment.start), segment.index),
        )[:EPISODE_MAX_SEGMENTS]
    profiles = {}
    for identity, selected in selected_by_identity.items():
        check_known_speaker_cancellation(cancel_event)
        if len(selected) < EPISODE_MIN_SEGMENTS:
            continue
        vectors = []
        for segment in selected:
            window = slice_samples(job_audio_samples, SAMPLE_RATE, segment.start, segment.end)
            if len(window):
                vectors.append(_embed(backend, window, cancel_event))
        if len(vectors) >= EPISODE_MIN_SEGMENTS:
            profiles[identity] = build_centroid(vectors)
    return profiles


def episode_candidates(classification: SegmentClassification) -> list[dict[str, Any]]:
    candidates = []
    for candidate in classification.candidates:
        kind, name = candidate.speaker.split(":", 1)
        candidates.append({kind: name, "similarity": round(candidate.similarity, 6)})
    return candidates


def apply_episode_voiceprints(
    segments: list[KnownSpeakerSegment],
    *,
    job_audio_samples: Any,
    reference_centroids: dict[str, list[float]],
    raw_turns: list[SpeakerTurn],
    config: KnownSpeakerConfig,
    backend: KnownSpeakerEmbeddingBackendProtocol,
    cancel_event: Event | None = None,
) -> tuple[list[KnownSpeakerSegment], str | None]:
    """Second opinion only on uncertain short cues, using this episode's voices."""
    if config.short_segment_margin == 0:
        return segments, "disabled"
    # Without anonymous turns an unreferenced guest cannot be detected, so no
    # guest profile could compete with the hosts for the guest's interjections.
    if not raw_turns or not normalize_speaker_turns(raw_turns):
        return segments, "no_raw_turns"
    labels = summarize_raw_labels(segments, raw_turns)
    episode_centroids = build_episode_centroids(
        segments,
        job_audio_samples=job_audio_samples,
        reference_centroids=reference_centroids,
        raw_turns=raw_turns,
        backend=backend,
        cancel_event=cancel_event,
    )
    if any(
        entry["speaker"] is None
        and entry["seconds"] >= EPISODE_UNTIED_MIN_SECONDS
        and f"label:{label}" not in episode_centroids
        for label, entry in labels.items()
    ):
        return segments, "unresolved_label"
    if len(episode_centroids) < 2:
        return segments, "too_few_centroids"
    updated = []
    for segment in segments:
        check_known_speaker_cancellation(cancel_event)
        if (
            not segment.speaker_uncertain
            or segment.speaker_uncertain_reason == MIXED_SPEAKERS_REASON
            or segment.speaker_mixed_windows
            or not EPISODE_CANDIDATE_MIN_SECONDS
            <= segment.end - segment.start
            <= EPISODE_CANDIDATE_MAX_SECONDS
        ):
            updated.append(segment)
            continue
        samples = slice_samples(job_audio_samples, SAMPLE_RATE, segment.start, segment.end)
        if not len(samples):
            updated.append(segment)
            continue
        classification = classify_embedding(
            _embed(backend, tile_to_min_duration(samples), cancel_event), episode_centroids
        )
        if classification.margin < config.short_segment_margin:
            updated.append(segment)
            continue
        candidates = episode_candidates(classification)
        kind, winner = classification.top_speaker.split(":", 1)
        if kind == "label":
            relabelled = winner != segment.raw_diarization_speaker
            updated.append(
                replace(
                    segment,
                    raw_diarization_speaker=winner,
                    raw_diarization_overlap_speaker=segment.raw_diarization_speaker
                    if relabelled
                    else None,
                    episode_relabelled=relabelled,
                    speaker_episode_candidates=candidates,
                )
            )
            continue
        mixed = find_mixed_windows(
            segment_start=segment.start,
            segment_end=segment.end,
            segment_speaker=winner,
            job_audio_samples=job_audio_samples,
            centroids=reference_centroids,
            config=config,
            backend=backend,
            cancel_event=cancel_event,
        )
        if mixed:
            updated.append(
                replace(
                    segment,
                    speaker_uncertain_reason=MIXED_SPEAKERS_REASON,
                    speaker_mixed_windows=mixed,
                    speaker_episode_candidates=candidates,
                )
            )
        else:
            updated.append(
                replace(
                    segment,
                    speaker=winner,
                    speaker_uncertain=False,
                    speaker_accept_reason=EPISODE_VOICEPRINT_REASON,
                    speaker_episode_candidates=candidates,
                )
            )
    return updated, None


def summarize_known_speaker(
    segments: list[KnownSpeakerSegment],
    *,
    centroids: dict[str, list[float]],
    config: KnownSpeakerConfig,
    embedding_version: str,
    raw_turns: list[SpeakerTurn],
    resegmented_segment_count: int = 0,
    track_hop: float | None = None,
    episode_voiceprint_skipped: str | None = None,
) -> dict[str, Any]:
    total = len(segments)
    confident = sum(1 for segment in segments if not segment.speaker_uncertain)
    mixed = sum(1 for segment in segments if segment.speaker_mixed_windows)
    corroborated = sum(
        1 for segment in segments if segment.speaker_accept_reason == TURN_CORROBORATED_REASON
    )
    tracked = sum(
        1 for segment in segments if segment.speaker_accept_reason == SPEAKER_TRACK_REASON
    )
    per_speaker: dict[str, int] = {}
    for segment in segments:
        if segment.speaker:
            per_speaker[segment.speaker] = per_speaker.get(segment.speaker, 0) + 1
    margins = sorted(segment.speaker_margin for segment in segments)
    return {
        "strategy": KNOWN_SPEAKER_STRATEGY,
        "embedding_model": config.embedding_model,
        "embedding_version": embedding_version,
        "known_speakers": sorted(centroids),
        "min_segment_duration": config.min_segment_duration,
        "auto_accept_margin": config.auto_accept_margin,
        "min_top_similarity": config.min_top_similarity,
        "mixed_window_duration": config.mixed_window_duration,
        "mixed_window_hop": config.mixed_window_hop,
        "mixed_window_margin": config.mixed_window_margin,
        "mixed_window_min_similarity": config.mixed_window_min_similarity,
        "turn_corroborated_min_similarity": config.turn_corroborated_min_similarity,
        "resegment_hop": config.resegment_hop,
        "speaker_track_hop": track_hop,
        "short_segment_margin": config.short_segment_margin,
        "episode_voiceprint_segment_count": sum(
            segment.speaker_accept_reason == EPISODE_VOICEPRINT_REASON for segment in segments
        ),
        "episode_voiceprint_relabelled_count": sum(
            segment.episode_relabelled for segment in segments
        ),
        "episode_voiceprint_skipped": episode_voiceprint_skipped,
        "segment_count": total,
        "confident_segment_count": confident,
        "uncertain_segment_count": total - confident,
        "mixed_segment_count": mixed,
        "turn_corroborated_segment_count": corroborated,
        "resegmented_segment_count": resegmented_segment_count,
        "speaker_track_segment_count": tracked,
        "confident_speaker_distribution": per_speaker,
        "margin_median": _median(margins),
        "raw_diarization_available": bool(raw_turns),
        "raw_diarization_labels": summarize_raw_labels(segments, raw_turns),
    }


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


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    middle = len(values) // 2
    if len(values) % 2 == 1:
        return values[middle]
    return (values[middle - 1] + values[middle]) / 2.0


def serialize_known_speaker_segments(segments: list[KnownSpeakerSegment]) -> list[dict[str, Any]]:
    return [_serialize_known_speaker_segment(segment) for segment in segments]


def _serialize_known_speaker_segment(segment: KnownSpeakerSegment) -> dict[str, Any]:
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


def build_speakers_artifact(outcome: KnownSpeakerOutcome) -> dict[str, Any]:
    return {
        "version": 1,
        "summary": outcome.summary,
        "segments": serialize_known_speaker_segments(outcome.segments),
    }


def run_known_speaker_postprocess(
    result: TranscriptionResult,
    *,
    references: Sequence[ReferenceAudio],
    job_audio_samples: Any,
    raw_turns: list[SpeakerTurn],
    config: KnownSpeakerConfig,
    backend: KnownSpeakerEmbeddingBackendProtocol,
    cancel_event: Event | None = None,
) -> KnownSpeakerOutcome:
    """Classify transcript segments against known-speaker references.

    ``references`` carry already-windowed reference audio; ``job_audio_samples``
    is the decoded mastered-mono job audio. ``raw_turns`` are the anonymous
    pyannote turns kept as a fallback/debug signal and recorded per segment.

    Known-speaker results are *suggestions*: the public Podlove/DOTe/VTT
    artifacts are intentionally left unlabeled so the consumer applies speaker
    identity only after review/approval. The per-segment candidates, confidence,
    margin, uncertainty, and raw labels live in the ``speakers`` sidecar.
    """
    config = validate_known_speaker_config(config)
    check_known_speaker_cancellation(cancel_event)
    if not references:
        raise KnownSpeakerConfigurationError(
            "Known-speaker diarization requires at least one speaker reference."
        )
    centroids = build_speaker_centroids(references, backend, cancel_event=cancel_event)
    track_frames: list[TrackFrame] = []
    turns: list[SpeakerTurn] = []
    resegmented_segment_count = 0
    track_hop: float | None = None
    transcribed = result
    # Without word timings nothing can be re-cut, and the track would only be
    # a second opinion on Whisper's own segments, so it is skipped as well.
    if resegmentation_enabled(config) and any(segment.words for segment in result.segments):
        track_hop = speaker_track_hop(job_audio_samples, config)
        track_frames = build_speaker_track(
            job_audio_samples=job_audio_samples,
            centroids=centroids,
            config=config,
            backend=backend,
            cancel_event=cancel_event,
        )
        turns = track_turns(track_frames)
        result, resegmented_segment_count = resegment_result(transcribed, turns)
    segments = classify_segments(
        result,
        job_audio_samples=job_audio_samples,
        centroids=centroids,
        raw_turns=raw_turns,
        config=config,
        backend=backend,
        cancel_event=cancel_event,
        track_frames=track_frames,
    )
    unmapped = unmapped_label_turns(segments, raw_turns) if track_frames else []
    if unmapped:
        # The track cannot see a change to someone without a reference, so the
        # re-cut is repeated with the diarization turns of those labels cut in.
        result, resegmented_segment_count = resegment_result(
            transcribed, overlay_unmapped_turns(turns, unmapped)
        )
        segments = classify_segments(
            result,
            job_audio_samples=job_audio_samples,
            centroids=centroids,
            raw_turns=raw_turns,
            config=config,
            backend=backend,
            cancel_event=cancel_event,
            track_frames=track_frames,
        )
    check_known_speaker_cancellation(cancel_event)
    segments, episode_skipped = apply_episode_voiceprints(
        segments,
        job_audio_samples=job_audio_samples,
        reference_centroids=centroids,
        raw_turns=raw_turns,
        config=config,
        backend=backend,
        cancel_event=cancel_event,
    )
    summary = summarize_known_speaker(
        segments,
        centroids=centroids,
        config=config,
        embedding_version=backend.embedding_version,
        raw_turns=raw_turns,
        resegmented_segment_count=resegmented_segment_count,
        track_hop=track_hop,
        episode_voiceprint_skipped=episode_skipped,
    )
    # Public transcript artifacts stay unlabeled; suggestions ride the sidecar.
    # They carry the re-cut segments, so sidecar and transcript stay aligned.
    return KnownSpeakerOutcome(result=result, segments=segments, summary=summary)


# --------------------------------------------------------------------------- #
# pyannote embedding backend (lazy heavy dependency, mirrors diarization).
# --------------------------------------------------------------------------- #


class PyannoteEmbeddingBackend:
    def __init__(self, *, model_name: str, auth_token: str, device_name: str = "auto") -> None:
        self.model_name = model_name
        self.auth_token = auth_token
        self.device_name = device_name
        self._inference: Any | None = None

    @property
    def embedding_version(self) -> str:
        return self.model_name

    def embed(self, samples: Any, sample_rate: int) -> list[float]:
        torch = importlib.import_module("torch")
        numpy = importlib.import_module("numpy")
        inference = self._load_inference()
        waveform = torch.from_numpy(numpy.ascontiguousarray(samples)).unsqueeze(0)
        vector = inference({"waveform": waveform, "sample_rate": sample_rate})
        return [float(value) for value in numpy.asarray(vector).reshape(-1)]

    def _load_inference(self) -> Any:
        if self._inference is not None:
            return self._inference
        if not self.auth_token:
            raise KnownSpeakerConfigurationError(
                "VOXHELM_HUGGINGFACE_TOKEN must be set to extract known-speaker embeddings."
            )
        try:
            pyannote_audio = importlib.import_module("pyannote.audio")
        except ModuleNotFoundError as exc:
            missing = exc.name or "pyannote.audio"
            raise KnownSpeakerBackendUnavailableError(
                f"{missing} is not installed. Install the pyannote.audio stack before "
                "requesting known-speaker diarization."
            ) from exc
        model_cls = getattr(pyannote_audio, "Model", None)
        inference_cls = getattr(pyannote_audio, "Inference", None)
        if model_cls is None or inference_cls is None:
            raise KnownSpeakerBackendUnavailableError(
                "pyannote.audio does not expose Model/Inference; check the installed version."
            )
        try:
            model = model_cls.from_pretrained(self.model_name, token=self.auth_token)
        except TypeError:
            model = model_cls.from_pretrained(self.model_name, use_auth_token=self.auth_token)
        if model is None:
            raise KnownSpeakerBackendUnavailableError(
                f"pyannote.audio could not load embedding model '{self.model_name}'."
            )
        inference = inference_cls(model, window="whole")
        inference.to(resolve_pyannote_device(self.device_name))
        self._inference = inference
        return inference


_EMBEDDING_LOCK = Lock()


@lru_cache(maxsize=4)
def get_pyannote_embedding_backend(
    *,
    model_name: str,
    auth_token: str,
    device_name: str,
) -> PyannoteEmbeddingBackend:
    return PyannoteEmbeddingBackend(
        model_name=model_name,
        auth_token=auth_token,
        device_name=device_name,
    )


def release_speaker_models() -> bool:
    """Drop the cached pyannote pipelines and embedding models, free device memory.

    For long-lived workers (remote worker, local job worker): kept between
    jobs, torch's cached MPS buffers grew with every job (7.6, 8.6, 10.2 GB
    held after three long episodes on the Studio; 0.5-2.8 GB after a release).
    The next job loads the models again from the local model cache (no
    measurable cost against minutes of diarization). Returns whether anything
    was cached; the device cache is emptied either way.
    """
    released = release_pyannote_pipelines()
    with _EMBEDDING_LOCK:
        released = get_pyannote_embedding_backend.cache_info().currsize > 0 or released
        get_pyannote_embedding_backend.cache_clear()
    gc.collect()
    # Without an imported torch this process holds no torch device buffers.
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            mps_backend = getattr(torch.backends, "mps", None)
            if mps_backend is not None and mps_backend.is_available():
                torch.mps.empty_cache()
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
        except Exception:
            # Freeing the cache must not decide the job's outcome; a device
            # error surfacing here would replace a result or the real failure.
            LOGGER.warning("could not empty the torch device cache", exc_info=True)
    return released


@contextmanager
def speaker_models_released() -> Iterator[None]:
    """Release the speaker models when the block ends, also after a failure."""
    try:
        yield
    except BaseException as exc:
        # The traceback's frames (pipeline call, embedding loop) still hold the
        # models and their tensors; drop their locals so the release frees them.
        clear_exception_frames(exc)
        release_speaker_models()
        raise
    release_speaker_models()


def build_known_speaker_backend(
    *,
    backend_name: str,
    embedding_model: str,
) -> KnownSpeakerEmbeddingBackendProtocol:
    normalized = backend_name.strip().lower()
    if normalized in {"", "none"}:
        return UnavailableKnownSpeakerEmbeddingBackend()
    if normalized == "pyannote":
        return get_pyannote_embedding_backend(
            model_name=embedding_model,
            auth_token=settings.VOXHELM_HUGGINGFACE_TOKEN,
            device_name=settings.VOXHELM_PYANNOTE_DEVICE,
        )
    raise KnownSpeakerConfigurationError(
        f"Unsupported diarization backend '{backend_name}'. Supported values: none, pyannote."
    )


def get_known_speaker_backend(embedding_model: str) -> KnownSpeakerEmbeddingBackendProtocol:
    return build_known_speaker_backend(
        backend_name=settings.VOXHELM_DIARIZATION_BACKEND,
        embedding_model=embedding_model,
    )


def embed_under_inference_lane(
    fn: Any,
) -> Any:
    """Run an embedding-heavy callable under the non-interactive inference lane."""
    with admit_local_inference(LANE_NON_INTERACTIVE):
        with _EMBEDDING_LOCK:
            return fn()


__all__ = [
    "ANONYMOUS_STRATEGY",
    "DIARIZATION_STRATEGIES",
    "KNOWN_SPEAKER_NUMBER_OPTIONS",
    "KNOWN_SPEAKER_STRATEGY",
    "MIN_MIXED_WINDOW_DURATION",
    "MIN_MIXED_WINDOW_HOP",
    "MIXED_SPEAKERS_REASON",
    "KnownSpeakerBackendUnavailableError",
    "KnownSpeakerConfig",
    "KnownSpeakerConfigurationError",
    "KnownSpeakerError",
    "KnownSpeakerOutcome",
    "KnownSpeakerSegment",
    "MixedWindow",
    "ReferenceAudio",
    "SpeakerCandidate",
    "build_known_speaker_backend",
    "build_speakers_artifact",
    "classify_embedding",
    "decode_mono_16k",
    "extract_reference_windows",
    "find_mixed_windows",
    "get_known_speaker_backend",
    "is_confident",
    "known_speaker_config_from_mapping",
    "mixed_window_bounds",
    "release_speaker_models",
    "run_known_speaker_postprocess",
    "select_reference_window_bounds",
    "speaker_models_released",
    "slice_samples",
]
