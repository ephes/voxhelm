"""Second pass over uncertain short cues with voices taken from the episode itself."""

from __future__ import annotations

from dataclasses import replace
from threading import Event
from typing import Any, Mapping, Sequence

from transcriptions.diarization import SpeakerTurn, SpeakerTurnIndex, normalize_speaker_turns
from transcriptions.known_speakers.classification import find_mixed_windows
from transcriptions.known_speakers.config import KnownSpeakerConfig
from transcriptions.known_speakers.diarization_labels import (
    raw_turn_overlaps,
    single_raw_label,
    summarize_raw_labels,
)
from transcriptions.known_speakers.samples import SAMPLE_RATE, slice_samples, tile_to_min_duration
from transcriptions.known_speakers.segments import (
    EPISODE_VOICEPRINT_REASON,
    MIXED_SPEAKERS_REASON,
    KnownSpeakerSegment,
)
from transcriptions.known_speakers.voiceprints import (
    KnownSpeakerEmbeddingBackendProtocol,
    SegmentClassification,
    build_centroid,
    check_known_speaker_cancellation,
    classify_embedding,
    embed_samples,
)

EPISODE_MAX_SEGMENTS = 150
EPISODE_MIN_SEGMENTS = 5
EPISODE_MIN_SECONDS = 3.0
EPISODE_UNTIED_MIN_SECONDS = 30.0
EPISODE_CANDIDATE_MIN_SECONDS = 0.3
EPISODE_CANDIDATE_MAX_SECONDS = 2.5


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
                vectors.append(embed_samples(backend, window, cancel_event))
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
            embed_samples(backend, tile_to_min_duration(samples), cancel_event), episode_centroids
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
