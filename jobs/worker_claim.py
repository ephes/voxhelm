"""Runs one claimed job on a remote worker: input, transcription, speakers, uploads.

The counterpart in the control plane is ``jobs.local_execution``.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from threading import Event
from time import monotonic, sleep
from typing import Any

from django.conf import settings

from jobs.artifacts import get_artifact_store_for_identity, is_transient_store_error
from jobs.diarization_run import (
    DiarizationOutcome,
    diarization_enabled,
    diarization_strategy,
    load_known_speaker_references,
    run_diarization,
    wants_word_timestamps,
)
from jobs.media import (
    DownloadedMedia,
    detect_media_suffix,
    download_allowed_media,
    extract_audio_from_video,
    is_video_path,
    reserve_temp_media_path,
)
from jobs.transcript_outputs import (
    DEFAULT_TRANSCRIPT_FORMATS,
    TRANSCRIPT_FORMATS,
    OutputArtifact,
    render_outputs,
    transcript_metadata,
)
from jobs.worker_client import (
    COMPLETION_RETRY_DELAYS_SECONDS,
    LeaseHeartbeater,
    WorkerClient,
    WorkerConfig,
    WorkerError,
)
from lane_scheduler import LANE_NON_INTERACTIVE, admit_local_inference
from transcriptions.backends.cohere import COHERE_BACKEND_NAME, release_cohere_models
from transcriptions.cancellation import raise_if_cancelled
from transcriptions.chapter_windows import parse_chapter_marks
from transcriptions.known_speakers.config import KNOWN_SPEAKER_STRATEGY
from transcriptions.known_speakers.voiceprints import ReferenceAudio
from transcriptions.profiles import (
    ProfileTranscription,
    get_transcription_profile,
    run_profile_transcription,
)
from transcriptions.resident_models import clear_exception_frames
from transcriptions.routing import build_backend_service
from transcriptions.sanitizer import sanitize_result
from transcriptions.types import BackendUnavailableError, TranscribeParams, TranscriptionResult

LOGGER = logging.getLogger("voxhelm.remote_worker")


# Kept for the operator, not published to the producer.
EXTRACTED_AUDIO = OutputArtifact("extracted-audio.wav", "extracted_audio", "wav", "audio/wav")


def process_claim(
    claim: dict[str, Any],
    *,
    config: WorkerConfig,
    client: WorkerClient,
) -> None:
    job_id = require_string(claim.get("id"), "claim.id")
    lease_token = require_string(claim.get("lease_token"), "claim.lease_token")
    started = monotonic()
    cleanup_paths: list[Path] = []

    with LeaseHeartbeater(
        client=client,
        job_id=job_id,
        lease_token=lease_token,
        interval_seconds=config.heartbeat_interval_seconds,
    ) as heartbeater:
        try:
            heartbeater.update(phase="materialize_input")
            formats = claim_output_formats(claim)
            media = materialize_input(claim)
            cleanup_paths.append(media.path)

            heartbeater.check_ownership()
            store = get_artifact_store_for_identity(claim_artifact_store_identity(claim))
            artifact_prefix = require_string(claim.get("artifact_prefix"), "claim.artifact_prefix")
            artifacts = [
                upload_artifact(
                    store,
                    artifact_prefix,
                    OutputArtifact(
                        source_artifact_name(media), "source", "source", media.content_type
                    ),
                    media.path,
                    exposed=False,
                )
            ]

            audio_path = media.path
            if is_video_path(media.path, content_type=media.content_type):
                heartbeater.update(phase="extract_audio")
                audio_path = extract_audio_from_video(source_path=media.path)
                cleanup_paths.append(audio_path)
                heartbeater.check_ownership()
                artifacts.append(
                    upload_artifact(
                        store, artifact_prefix, EXTRACTED_AUDIO, audio_path, exposed=False
                    )
                )

            diarization = claim_diarization(claim)
            references: list[ReferenceAudio] = []
            if diarization_enabled(diarization):
                references = load_known_speaker_references(
                    diarization,
                    fetched=(
                        {str(claim["input"]["url"]).strip(): media.path}
                        if media.source_kind == "url"
                        else {}
                    ),
                )

            heartbeater.update(phase="transcribe")
            profile_run: ProfileTranscription | None = None
            if claim.get("profile") is not None:
                profile_run = transcribe_claim_profile(
                    claim=claim, audio_path=audio_path, cancel_event=heartbeater.cancel_event
                )
                result = profile_run.result
            else:
                result = transcribe_claim_audio(
                    claim=claim, audio_path=audio_path, cancel_event=heartbeater.cancel_event
                )

            diarized: DiarizationOutcome | None = None
            if diarization_enabled(diarization):
                known_speaker = diarization_strategy(diarization) == KNOWN_SPEAKER_STRATEGY
                heartbeater.update(
                    phase="known_speaker_diarization" if known_speaker else "diarization"
                )
                diarized = run_diarization(
                    diarization,
                    audio_path=audio_path,
                    result=result,
                    references=references,
                    cancel_event=heartbeater.cancel_event,
                )
                result = diarized.result

            heartbeater.update(phase="render_artifacts")
            artifacts.extend(
                upload_transcript_outputs(
                    store=store,
                    artifact_prefix=artifact_prefix,
                    formats=formats,
                    result=result,
                    speakers=diarized.speakers if diarized is not None else None,
                    profile_run=profile_run,
                    check_ownership=heartbeater.check_ownership,
                )
            )

            heartbeater.update(phase="complete")
            client.complete_job(
                job_id=job_id,
                lease_token=lease_token,
                result_text=result.text,
                result_metadata=build_result_metadata(
                    claim=claim,
                    media=media,
                    result=result,
                    processing_seconds=round(monotonic() - started, 3),
                    diarized=diarized,
                    profile_run=profile_run,
                ),
                artifacts=artifacts,
            )
            LOGGER.info("completed remote job job_id=%s worker_id=%s", job_id, config.worker_id)
        finally:
            cleanup_temp_paths(cleanup_paths)


def materialize_input(claim: dict[str, Any]) -> DownloadedMedia:
    raw_input = claim.get("input")
    if not isinstance(raw_input, dict):
        raise WorkerError("Claim did not include an input object.")
    input_kind = raw_input.get("kind")
    if input_kind == "url":
        source_url = require_string(raw_input.get("url"), "claim.input.url")
        return download_allowed_media(source_url=source_url)
    if input_kind == "upload":
        return materialize_staged_upload(raw_input)
    raise WorkerError(f"Unsupported remote input kind '{input_kind}'.")


def materialize_staged_upload(raw_input: dict[str, Any]) -> DownloadedMedia:
    staged = raw_input.get("staged_artifact")
    if not isinstance(staged, dict):
        raise WorkerError("Upload claims must include staged_artifact.")
    storage_key = require_string(
        staged.get("storage_key"),
        "claim.input.staged_artifact.storage_key",
    )
    filename = safe_source_name(str(raw_input.get("filename") or "input"))
    content_type = str(raw_input.get("content_type") or "application/octet-stream")
    suffix = detect_media_suffix(filename, content_type)
    if not suffix:
        raise WorkerError("Staged upload has an unsupported media type.")
    expected_size = raw_input.get("size_bytes")
    if expected_size is not None and (
        isinstance(expected_size, bool) or not isinstance(expected_size, int) or expected_size < 0
    ):
        raise WorkerError("claim.input.size_bytes must be a non-negative integer.")
    destination = reserve_temp_media_path(suffix=suffix)
    try:
        store = get_artifact_store_for_identity(optional_dict(staged.get("storage_identity")))
        store.download_file(key=storage_key, destination_path=destination)
        if expected_size is not None:
            actual_size = destination.stat().st_size
            if actual_size != expected_size:
                raise WorkerError(
                    f"Staged upload size mismatch: expected {expected_size} bytes, "
                    f"got {actual_size}."
                )
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    return DownloadedMedia(
        path=destination,
        content_type=content_type,
        source_name=filename,
        source_kind="upload",
    )


def transcribe_claim_audio(
    *, claim: dict[str, Any], audio_path: Path, cancel_event: Event | None = None
) -> TranscriptionResult:
    """Run the claimed backend, then its fallbacks; a lost lease (``cancel_event``) stops it."""
    targets = [
        (
            require_string(claim.get("backend"), "claim.backend"),
            require_string(claim.get("model"), "claim.model"),
        ),
        *claim_fallback_targets(claim),
    ]
    language = optional_string(claim.get("language"))
    word_timestamps = wants_word_timestamps(claim_diarization(claim))
    unavailable_errors: list[str] = []
    result: TranscriptionResult | None = None
    # The STT child shares the GPU with other inference on this host, so it is
    # admitted like the local path and the embedding step.
    cohere_claimed = any(backend_name == COHERE_BACKEND_NAME for backend_name, _ in targets)
    with admit_local_inference(LANE_NON_INTERACTIVE, cancel_event=cancel_event):
        try:
            for backend_name, model_name in targets:
                raise_if_cancelled(cancel_event)
                service = build_backend_service(backend_name=backend_name, model_name=model_name)
                try:
                    result = service.transcribe(
                        audio_path,
                        TranscribeParams(
                            request_model=model_name,
                            prompt=None,
                            language=language,
                            word_timestamps=word_timestamps,
                            segment_timings=True,
                            cancel_event=cancel_event,
                        ),
                    )
                except BackendUnavailableError as exc:
                    LOGGER.warning(
                        "stt backend unavailable backend=%s detail=%s", backend_name, exc
                    )
                    unavailable_errors.append(f"{backend_name}: {exc}")
                    continue
                break
        except BaseException as exc:
            if cohere_claimed:
                # The traceback's frames (Cohere's transcribe and generate) still
                # hold the model; drop their locals so the release frees it.
                clear_exception_frames(exc)
                release_cohere_after_job()
            raise
        if cohere_claimed:
            release_cohere_after_job()
    if result is None:
        joined = "; ".join(unavailable_errors)
        raise WorkerError(f"No claimed STT backend is available on this worker. {joined}")
    # Mirror the local transcribe_audio path: sanitize before diarization and
    # artifact rendering so remote_pull workers emit the same clean transcripts.
    return sanitize_result(
        result,
        enabled=settings.VOXHELM_SANITIZE_TRANSCRIPT,
        repeat_threshold=settings.VOXHELM_SANITIZE_REPEAT_THRESHOLD,
    )


def release_cohere_after_job() -> None:
    """Not resident between jobs: on studio the control service keeps its own
    copy of Cohere for dictation."""
    if release_cohere_models():
        LOGGER.info("cohere model released")


def transcribe_claim_profile(
    *, claim: dict[str, Any], audio_path: Path, cancel_event: Event | None = None
) -> ProfileTranscription:
    """Run the claim's profile with its fixed settings; never another engine.

    The claim's ``fallbacks`` are ignored for a profile. A missing Parakeet CLI or model,
    or a missing ``whisper-cli``, turbo model or ffprobe for the drift check and the chapter
    windows, raises ``BackendUnavailableError``, which fails the attempt as retryable: the
    job goes back to the queue and only a worker that advertises the profile claims it
    again. Chapter marks the worker cannot use (``ChapterMarkError``) fail it for good.
    """
    profile = get_transcription_profile(require_string(claim.get("profile"), "claim.profile"))
    chapter_marks_ms = parse_chapter_marks(claim.get("chapter_marks_ms"))
    with admit_local_inference(LANE_NON_INTERACTIVE, cancel_event=cancel_event):
        return run_profile_transcription(
            profile,
            audio_path,
            language_hint=optional_string(claim.get("language")),
            chapter_marks_ms=chapter_marks_ms,
            cancel_event=cancel_event,
        )


def claim_fallback_targets(claim: dict[str, Any]) -> list[tuple[str, str]]:
    """The claim's ``fallbacks``: backends to try, in order, if the claimed one is unavailable."""
    raw_fallbacks = claim.get("fallbacks")
    if raw_fallbacks is None:
        return []
    if not isinstance(raw_fallbacks, list):
        raise WorkerError("claim.fallbacks must be a list.")
    targets: list[tuple[str, str]] = []
    for entry in raw_fallbacks:
        if not isinstance(entry, dict):
            raise WorkerError("claim.fallbacks entries must be objects.")
        targets.append(
            (
                require_string(entry.get("backend"), "claim.fallbacks.backend"),
                require_string(entry.get("model"), "claim.fallbacks.model"),
            )
        )
    return targets


def upload_transcript_outputs(
    *,
    store: Any,
    artifact_prefix: str,
    formats: list[str],
    result: TranscriptionResult,
    speakers: dict[str, Any] | None = None,
    profile_run: ProfileTranscription | None = None,
    check_ownership: Callable[[], None] = lambda: None,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    outputs = render_outputs(
        result,
        output_formats=formats,
        encode_json=json_bytes,
        speakers=speakers,
        profile_run=profile_run,
    )
    while True:
        # Before the next rendering, which happens in next(), and before its upload.
        check_ownership()
        output = next(outputs, None)
        if output is None:
            return entries
        artifact, data = output
        check_ownership()
        entries.append(
            upload_result_artifact(
                store, artifact_prefix, artifact, data, check_ownership=check_ownership
            )
        )


def upload_result_artifact(
    store: Any,
    artifact_prefix: str,
    artifact: OutputArtifact,
    data: bytes,
    *,
    check_ownership: Callable[[], None],
) -> dict[str, Any]:
    """Upload a finished result, waiting out a short outage of the store.

    Failing here would throw the whole transcription away, so it gets the same pauses
    as the completion request.
    """
    for delay in COMPLETION_RETRY_DELAYS_SECONDS:
        try:
            return upload_artifact(store, artifact_prefix, artifact, data, exposed=True)
        except Exception as exc:
            if not is_transient_store_error(exc):
                raise
            LOGGER.warning(
                "retrying result upload artifact=%s error=%s", artifact.name, type(exc).__name__
            )
        sleep(delay)
        check_ownership()
    return upload_artifact(store, artifact_prefix, artifact, data, exposed=True)


def upload_artifact(
    store: Any,
    artifact_prefix: str,
    artifact: OutputArtifact,
    content: Path | bytes,
    *,
    exposed: bool,
) -> dict[str, Any]:
    """Store one artifact and describe it for the completion's manifest."""
    key = f"{artifact_prefix.rstrip('/')}/{artifact.name}"
    if isinstance(content, bytes):
        stored = store.put_bytes(key=key, data=content, content_type=artifact.content_type)
    else:
        stored = store.put_file(key=key, source_path=content, content_type=artifact.content_type)
    return {
        "name": artifact.name,
        "kind": artifact.kind,
        "format": artifact.format,
        "storage_backend": stored.backend,
        "storage_key": stored.key,
        "content_type": artifact.content_type,
        "size_bytes": stored.size_bytes,
        "exposed": exposed,
    }


def build_result_metadata(
    *,
    claim: dict[str, Any],
    media: DownloadedMedia,
    result: TranscriptionResult,
    processing_seconds: float,
    diarized: DiarizationOutcome | None = None,
    profile_run: ProfileTranscription | None = None,
) -> dict[str, Any]:
    metadata = transcript_metadata(
        result,
        requested_model=claim.get("requested_model") or "auto",
        backend=claim.get("backend") or "",
        model=claim.get("model") or "",
        language=claim.get("language") or "",
        processing_seconds=processing_seconds,
        profile_run=profile_run,
    ) | {
        "source_name": media.source_name,
        "source_content_type": media.content_type,
    }
    if diarized is not None:
        metadata["diarization"] = diarized.metadata
    return metadata


def claim_artifact_store_identity(claim: dict[str, Any]) -> dict[str, Any] | None:
    value = claim.get("artifact_store") or claim.get("artifact_store_identity")
    return optional_dict(value)


def claim_output_formats(claim: dict[str, Any]) -> list[str]:
    output = claim.get("output")
    if not isinstance(output, dict):
        return list(DEFAULT_TRANSCRIPT_FORMATS)
    formats = output.get("formats")
    if not isinstance(formats, list):
        return list(DEFAULT_TRANSCRIPT_FORMATS)
    output_formats = [str(output_format) for output_format in formats]
    for output_format in output_formats:
        if output_format not in TRANSCRIPT_FORMATS:
            raise WorkerError(f"Unsupported transcript output format '{output_format}'.")
    return output_formats


def claim_diarization(claim: dict[str, Any]) -> dict[str, Any]:
    output = claim.get("output")
    if not isinstance(output, dict):
        return {"enabled": False}
    diarization = output.get("diarization")
    return diarization if isinstance(diarization, dict) else {"enabled": False}


def source_artifact_name(media: DownloadedMedia) -> str:
    suffix = media.path.suffix.lower() or detect_media_suffix(media.source_name, media.content_type)
    if not suffix:
        suffix = ".bin"
    return f"source{suffix}"


def safe_source_name(value: str) -> str:
    return Path(value).name or "input"


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")


def cleanup_temp_paths(paths: Sequence[Path]) -> None:
    for path in paths:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            LOGGER.warning("could not remove temporary file path=%s", path)


def require_string(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise WorkerError(f"{field_name} must be a non-empty string.")
    return value.strip()


def optional_string(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()


def optional_dict(value: object) -> dict[str, Any] | None:
    return value if isinstance(value, dict) else None
