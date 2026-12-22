"""Embeddings and centroids: whose voice a slice of audio is closest to.

Plain Python on lists of floats; the embedding model hides behind
``KnownSpeakerEmbeddingBackendProtocol``.
"""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass
from threading import Event
from typing import Any, Mapping, Protocol, Sequence

from lane_scheduler import InferenceCancelled
from transcriptions.known_speakers.config import KnownSpeakerConfigurationError, KnownSpeakerError
from transcriptions.known_speakers.samples import SAMPLE_RATE


def normalized_speaker_name(name: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", name).split()).casefold()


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


class KnownSpeakerEmbeddingBackendProtocol(Protocol):
    @property
    def embedding_version(self) -> str: ...

    def embed(self, samples: Any, sample_rate: int) -> list[float]: ...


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


def check_known_speaker_cancellation(cancel_event: Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise InferenceCancelled("Known-speaker postprocessing was cancelled.")


def embed_samples(
    backend: KnownSpeakerEmbeddingBackendProtocol, samples: Any, cancel_event: Event | None
) -> list[float]:
    check_known_speaker_cancellation(cancel_event)
    embedding = backend.embed(samples, SAMPLE_RATE)
    check_known_speaker_cancellation(cancel_event)
    return embedding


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
                embed_samples(backend, window, cancel_event)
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
