"""The known-speaker pass over a finished transcript, from references to sidecar.

Anonymous pyannote diarization clusters voices but cannot reliably recover a specific
known speaker in mono, similar-voice, crosstalk-heavy podcast audio. Classifying
transcript segments directly against contributor reference voiceprints is much stronger:
about 95% accuracy over all segments and 99%+ over segments long enough for a stable
embedding, compared with about 77-87% for tuned anonymous pyannote.

The pass computes one normalized centroid per known speaker from reviewed reference
audio, embeds each transcript segment and assigns the nearest speaker by cosine
similarity. The sidecar keeps candidates, confidence, margin, an uncertainty flag and the
anonymous label, so the consumer can review uncertain segments.
"""

from __future__ import annotations

from dataclasses import dataclass
from threading import Event
from typing import Any, Sequence

from transcriptions.diarization import SpeakerTurn
from transcriptions.known_speakers.classification import classify_segments
from transcriptions.known_speakers.config import (
    KNOWN_SPEAKER_STRATEGY,
    KnownSpeakerConfig,
    KnownSpeakerConfigurationError,
    resegmentation_enabled,
    validate_known_speaker_config,
)
from transcriptions.known_speakers.diarization_labels import summarize_raw_labels
from transcriptions.known_speakers.episode_voiceprints import apply_episode_voiceprints
from transcriptions.known_speakers.recut import (
    overlay_unmapped_turns,
    resegment_result,
    unmapped_label_turns,
)
from transcriptions.known_speakers.segments import (
    EPISODE_VOICEPRINT_REASON,
    SPEAKER_TRACK_REASON,
    TURN_CORROBORATED_REASON,
    KnownSpeakerSegment,
    serialize_known_speaker_segments,
)
from transcriptions.known_speakers.speaker_track import (
    TrackFrame,
    build_speaker_track,
    speaker_track_hop,
    track_turns,
)
from transcriptions.known_speakers.voiceprints import (
    KnownSpeakerEmbeddingBackendProtocol,
    ReferenceAudio,
    build_speaker_centroids,
    check_known_speaker_cancellation,
)
from transcriptions.types import TranscriptionResult


@dataclass(frozen=True)
class KnownSpeakerOutcome:
    result: TranscriptionResult
    segments: list[KnownSpeakerSegment]
    summary: dict[str, Any]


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


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    middle = len(values) // 2
    if len(values) % 2 == 1:
        return values[middle]
    return (values[middle - 1] + values[middle]) / 2.0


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
