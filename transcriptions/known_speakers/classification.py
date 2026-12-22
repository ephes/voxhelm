"""Names the speaker of each segment, or leaves it uncertain.

One embedding per segment hides a second voice: a segment with a short interjection from
another speaker still classifies confidently as the main speaker. Confident segments are
therefore re-checked with sliding sub-windows, and a segment in which a window clearly
belongs to a different known speaker is downgraded to uncertain (``find_mixed_windows``).
"""

from __future__ import annotations

from threading import Event
from typing import Any, Mapping, Sequence

from transcriptions.diarization import (
    SpeakerTurn,
    SpeakerTurnIndex,
    choose_speaker_for_segment,
    normalize_speaker_turns,
)
from transcriptions.known_speakers.config import (
    MIN_MIXED_WINDOW_DURATION,
    MIN_MIXED_WINDOW_HOP,
    KnownSpeakerConfig,
)
from transcriptions.known_speakers.diarization_labels import (
    map_raw_labels_to_speakers,
    raw_labels_are_known,
    raw_turn_overlaps,
    single_raw_label,
)
from transcriptions.known_speakers.samples import SAMPLE_RATE, pad_to_min_duration, slice_samples
from transcriptions.known_speakers.segments import (
    KNOWN_SPEAKER_SOURCE,
    MIXED_SPEAKERS_REASON,
    SPEAKER_TRACK_REASON,
    TURN_CORROBORATED_REASON,
    KnownSpeakerSegment,
    MixedWindow,
)
from transcriptions.known_speakers.speaker_track import TrackFrame, track_speaker_for_segment
from transcriptions.known_speakers.voiceprints import (
    KnownSpeakerEmbeddingBackendProtocol,
    SegmentClassification,
    check_known_speaker_cancellation,
    classify_embedding,
    embed_samples,
)
from transcriptions.types import TranscriptionResult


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
        classification = classify_embedding(embed_samples(backend, window, cancel_event), centroids)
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
        embedding = embed_samples(backend, window, cancel_event)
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
