"""A sliding window over the whole file: who speaks when, among the known speakers."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from threading import Event
from typing import Any, Mapping, Sequence

from transcriptions.diarization import SpeakerTurn
from transcriptions.known_speakers.config import (
    MIN_MIXED_WINDOW_DURATION,
    MIN_MIXED_WINDOW_HOP,
    KnownSpeakerConfig,
)
from transcriptions.known_speakers.samples import SAMPLE_RATE, slice_samples
from transcriptions.known_speakers.voiceprints import (
    KnownSpeakerEmbeddingBackendProtocol,
    check_known_speaker_cancellation,
    classify_embedding,
    embed_samples,
)

# A speaker run needs this many clear frames before it counts as a turn.
RESEGMENT_MIN_RUN_FRAMES = 2
# Windows centred this close to a segment edge overlap the neighbouring
# speaker, so they are not held against the segment.
TRACK_EDGE_SECONDS = 0.4
# Segments of ``TRACK_SHARE_MIN_SECONDS`` and more need this share of clear
# frames for their speaker; shorter ones need a single clear frame.
TRACK_MIN_CLEAR_SHARE = 0.3
TRACK_SHARE_MIN_SECONDS = 2.5
MAX_TRACK_FRAMES = 32_768


@dataclass(frozen=True)
class TrackFrame:
    """One window of the sliding speaker track, located by its centre."""

    center: float
    speaker: str
    similarity: float
    margin: float
    clear: bool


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
        classification = classify_embedding(embed_samples(backend, window, cancel_event), centroids)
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
