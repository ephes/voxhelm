"""What a transcription job publishes: the artifact contract, its rendering, its metadata.

One table for the local executor, the remote worker that uploads the artifacts, and the
control plane that checks a worker's manifest. The worker imports this module before
``django.setup()``: kinds are the plain values of ``JobArtifact.Kind``, not the enum.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any

from transcriptions import formats
from transcriptions.chapter_windows import (
    CHAPTER_WINDOWS_ARTIFACT_FORMAT,
    CHAPTER_WINDOWS_ARTIFACT_NAME,
    CHAPTER_WINDOWS_CONTENT_TYPE,
)
from transcriptions.coverage import coverage_metadata
from transcriptions.profiles import (
    WORDS_ARTIFACT_FORMAT,
    WORDS_ARTIFACT_NAME,
    WORDS_CONTENT_TYPE,
    ProfileTranscription,
)
from transcriptions.service import TranscriptionResult


@dataclass(frozen=True)
class OutputArtifact:
    """An artifact the producer can fetch; its name, format and content type are fixed."""

    name: str
    kind: str
    format: str
    content_type: str


TRANSCRIPT_ARTIFACTS = {
    artifact.format: artifact
    for artifact in (
        OutputArtifact("transcript.txt", "transcript_text", "text", "text/plain; charset=utf-8"),
        OutputArtifact("transcript.json", "transcript_json", "json", "application/json"),
        OutputArtifact("transcript.vtt", "transcript_vtt", "vtt", "text/vtt; charset=utf-8"),
        OutputArtifact("transcript.dote.json", "transcript_dote", "dote", "application/json"),
        OutputArtifact(
            "transcript.podlove.json", "transcript_podlove", "podlove", "application/json"
        ),
    )
}
SPEAKERS_ARTIFACT = OutputArtifact(
    "transcript.speakers.json", "transcript_speakers", "speakers", "application/json"
)
WORDS_ARTIFACT = OutputArtifact(
    WORDS_ARTIFACT_NAME, "words", WORDS_ARTIFACT_FORMAT, WORDS_CONTENT_TYPE
)
CHAPTER_WINDOWS_ARTIFACT = OutputArtifact(
    CHAPTER_WINDOWS_ARTIFACT_NAME,
    "chapter_windows",
    CHAPTER_WINDOWS_ARTIFACT_FORMAT,
    CHAPTER_WINDOWS_CONTENT_TYPE,
)
# Every artifact above by its ``JobArtifact.Kind`` value.
PUBLISHED_ARTIFACTS = {
    artifact.kind: artifact
    for artifact in (
        *TRANSCRIPT_ARTIFACTS.values(),
        SPEAKERS_ARTIFACT,
        WORDS_ARTIFACT,
        CHAPTER_WINDOWS_ARTIFACT,
    )
}
TRANSCRIPT_FORMATS = tuple(TRANSCRIPT_ARTIFACTS)
DEFAULT_TRANSCRIPT_FORMATS = ("text", "json")


def render_outputs(
    result: TranscriptionResult,
    *,
    output_formats: Iterable[str],
    encode_json: Callable[[dict[str, Any]], bytes],
    speakers: dict[str, Any] | None = None,
    profile_run: ProfileTranscription | None = None,
) -> Iterator[tuple[OutputArtifact, bytes]]:
    """Render the job's artifacts one after the other, transcripts first.

    ``encode_json`` lays out the transcript and speaker JSON; the profile's documents are
    compact everywhere. Invalid timestamps fail before the first artifact is handed out.
    """
    formats.validate_timestamps(result)
    for output_format in output_formats:
        yield (
            TRANSCRIPT_ARTIFACTS[output_format],
            render_transcript(output_format, result, encode_json=encode_json),
        )
    if speakers is not None:
        yield SPEAKERS_ARTIFACT, encode_json(speakers)
    if profile_run is not None:
        yield WORDS_ARTIFACT, _compact_json(profile_run.words_document())
        chapter_windows = profile_run.chapter_windows_document()
        if chapter_windows is not None:
            yield CHAPTER_WINDOWS_ARTIFACT, _compact_json(chapter_windows)


def render_transcript(
    output_format: str,
    result: TranscriptionResult,
    *,
    encode_json: Callable[[dict[str, Any]], bytes],
) -> bytes:
    if output_format == "text":
        return formats.render_text(result).encode("utf-8")
    if output_format == "vtt":
        return formats.render_vtt(result).encode("utf-8")
    render_document = {
        "json": formats.render_verbose_json,
        "dote": formats.render_dote,
        "podlove": formats.render_podlove,
    }[output_format]
    return encode_json(render_document(result))


def _compact_json(document: dict[str, Any]) -> bytes:
    return json.dumps(document, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def transcript_metadata(
    result: TranscriptionResult,
    *,
    requested_model: str,
    backend: str,
    model: str,
    language: str,
    processing_seconds: float,
    profile_run: ProfileTranscription | None = None,
) -> dict[str, Any]:
    """Result metadata of any transcription; ``backend``, ``model`` and ``language`` are
    the requested values, used where the result does not name its own."""
    metadata: dict[str, Any] = {
        "backend": result.backend_name or backend,
        "requested_model": requested_model,
        "model": result.model_name or model,
        "language": result.language or language,
        "duration_seconds": max((segment.end for segment in result.segments), default=0.0),
        "processing_seconds": processing_seconds,
        **coverage_metadata(result.coverage),
    }
    if profile_run is not None:
        metadata["profile"] = profile_run.identity
        if profile_run.chapter_windows is not None:
            metadata["chapter_windows"] = profile_run.chapter_windows.metadata_record()
    return metadata
