"""Runs jobs in the control plane: Django tasks and the operator console's direct transcriptions."""

from __future__ import annotations

import logging
from contextlib import suppress
from pathlib import Path
from time import monotonic
from typing import Any

from django.conf import settings
from django.utils import timezone

from jobs.diarization_run import (
    DiarizationOutcome,
    diarization_enabled,
    load_known_speaker_references,
    public_diarization_payload,
    run_diarization,
    wants_word_timestamps,
)
from jobs.job_state import initialize_running_job, mark_job_failed, mark_job_succeeded
from jobs.local_artifacts import (
    persist_synthesis_output_artifacts,
    publish_transcript_outputs,
    store_extracted_audio_artifact,
    store_job_input_artifact,
)
from jobs.media import (
    DownloadedMedia,
    download_allowed_media,
    extract_audio_from_video,
    is_video_path,
)
from jobs.models import Job, StagedMedia
from jobs.payloads import optional_string
from jobs.requests import DEFAULT_SPEECH_OUTPUT_FORMATS
from jobs.staging import delete_staged_media, materialize_staged_media
from jobs.transcript_outputs import TRANSCRIPT_FORMATS, transcript_metadata
from lane_scheduler import LANE_NON_INTERACTIVE, admit_local_inference
from synthesis.service import (
    ExportedAudio,
    SynthesisResult,
    SynthesizeParams,
    cleanup_paths,
    export_audio,
    synthesize_text,
)
from transcriptions.chapter_windows import ChapterMarkError, parse_chapter_marks
from transcriptions.known_speakers.voiceprints import ReferenceAudio
from transcriptions.profiles import (
    ProfileTranscription,
    get_transcription_profile,
    run_profile_transcription,
)
from transcriptions.routing import job_backend_for_model
from transcriptions.service import transcribe_audio
from transcriptions.types import TranscribeParams, TranscriptionResult

_LOGGER = logging.getLogger(__name__)


def create_operator_sync_transcription(
    *,
    operator,
    source_path: Path,
    source_name: str,
    input_data: dict[str, Any],
    language: str | None,
    prompt: str | None = None,
    request_model: str = "gpt-4o-mini-transcribe",
) -> Job:
    job = Job.objects.create(
        producer=settings.VOXHELM_OPERATOR_PRODUCER_LABEL,
        operator=operator,
        task_ref="",
        job_type=Job.JobType.TRANSCRIBE,
        lane=Job.Lane.BATCH,
        dispatch_mode=Job.DispatchMode.SYNC,
        execution_mode=Job.ExecutionMode.DJANGO_TASKS,
        priority=Job.Priority.NORMAL,
        backend="auto",
        model=request_model,
        language=language or "",
        input_data=input_data,
        output_data={"formats": list(TRANSCRIPT_FORMATS)},
        context_data={"source_name": source_name},
        state=Job.State.RUNNING,
        started_at=timezone.now(),
    )
    started = monotonic()
    try:
        result = transcribe_audio(
            source_path,
            TranscribeParams(
                request_model=request_model,
                prompt=prompt,
                language=language,
                segment_timings=True,
                backend=job_backend_for_model(request_model),
            ),
        )
        metadata = local_transcript_metadata(
            result,
            requested_model=request_model,
            requested_language=language,
            processing_seconds=round(monotonic() - started, 3),
        ) | {
            "source_kind": str(input_data.get("kind") or ""),
            "source_name": source_name,
            "source_url": str(input_data.get("url") or ""),
            "source_content_type": str(input_data.get("content_type") or ""),
        }
        publish_transcript_outputs(job=job, result=result)
        succeeded = mark_job_succeeded(job=job, metadata=metadata, result_text=result.text)
    except Exception as exc:
        mark_job_failed(job=job, exc=exc)
        raise
    if not succeeded:
        raise RuntimeError("The transcription job could not be marked as succeeded.")
    return job


def execute_transcription_job(*, job_id: str, task_result_id: str) -> dict[str, Any]:
    job = initialize_running_job(job_id=job_id, task_result_id=task_result_id)
    if job is None:
        return {"job_id": job_id, "execution": "not_claimed"}
    media: DownloadedMedia | None = None
    staged_media: StagedMedia | None = None
    extracted_audio_path: Path | None = None
    started = monotonic()
    try:
        media, staged_media = prepare_transcription_input_media(job=job)
        store_job_input_artifact(job=job, media=media)
        if staged_media is not None:
            delete_staged_media(staged=staged_media, missing_ok=True)
            staged_media = None

        audio_path = media.path
        if is_video_path(media.path, content_type=media.content_type):
            extracted_audio_path = extract_audio_from_video(source_path=media.path)
            store_extracted_audio_artifact(job=job, audio_path=extracted_audio_path)
            audio_path = extracted_audio_path

        diarization = job.diarization_option
        references: list[ReferenceAudio] = []
        if diarization_enabled(diarization):
            references = load_known_speaker_references(
                diarization,
                fetched=(
                    {str(job.input_data["url"]): media.path} if media.source_kind == "url" else {}
                ),
            )
        profile_run: ProfileTranscription | None = None
        if job.profile:
            profile_run = run_profile_for_job(job=job, audio_path=audio_path)
            result = profile_run.result
        else:
            result = transcribe_audio(
                audio_path,
                TranscribeParams(
                    request_model=job.model or "auto",
                    prompt=None,
                    language=job.language or None,
                    word_timestamps=wants_word_timestamps(diarization),
                    segment_timings=True,
                    backend=job_backend_for_model(job.model or "auto"),
                ),
            )
        diarized: DiarizationOutcome | None = None
        if diarization_enabled(diarization):
            diarized = run_diarization(
                diarization,
                audio_path=audio_path,
                result=result,
                references=references,
            )
            result = diarized.result
        metadata = local_transcript_metadata(
            result,
            requested_model=job.model,
            requested_language=job.language or None,
            processing_seconds=round(monotonic() - started, 3),
            profile_run=profile_run,
        ) | {
            "source_kind": media.source_kind,
            "source_name": media.source_name,
            "source_url": media.source_url,
            "source_content_type": media.content_type,
        }
        if diarized is not None:
            metadata["diarization"] = public_diarization_payload(diarization) | diarized.metadata
        publish_transcript_outputs(
            job=job,
            result=result,
            speakers=diarized.speakers if diarized is not None else None,
            profile_run=profile_run,
        )
        if not mark_job_succeeded(job=job, metadata=metadata, result_text=result.text):
            return {"job_id": job_id, "execution": "not_claimed"}
        if job.profile:
            # The task backend keeps the return value (django_tasks_db: DBTaskResult) beyond
            # the job's deletion; a profile transcript must only live in the job and its
            # artifacts.
            return {"job_id": str(job.id), "profile": job.profile}
        return {"job_id": str(job.id), "text": result.text, "metadata": metadata}
    except Exception as exc:
        mark_job_failed(job=job, exc=exc)
        raise
    finally:
        for path, stage in (
            (media.path if media is not None else None, "input media"),
            (extracted_audio_path, "extracted audio"),
        ):
            if path is not None:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    _warn_local_transcription_cleanup(stage)
        if staged_media is not None:
            try:
                delete_staged_media(staged=staged_media, missing_ok=False)
            except Exception:
                _warn_local_transcription_cleanup("staged media")


def _warn_local_transcription_cleanup(stage: str) -> None:
    # A failing log sink must not replace the outcome or interrupt cleanup.
    with suppress(Exception):
        _LOGGER.warning("Local transcription cleanup failed for %s.", stage)


def run_profile_for_job(*, job: Job, audio_path: Path) -> ProfileTranscription:
    """Run the job's profile under lane admission; never another engine.

    The drift check and the chapter windows run inside the same admission. A missing
    Parakeet CLI or model, a missing ``whisper-cli``, turbo model or ffprobe raises
    ``BackendUnavailableError`` and fails the job, as does a chapter mark after the
    media's end (``ChapterMarkError``).
    """
    profile = get_transcription_profile(job.profile)
    with admit_local_inference(LANE_NON_INTERACTIVE):
        return run_profile_transcription(
            profile,
            audio_path,
            language_hint=job.language or None,
            chapter_marks_ms=job_chapter_marks(job),
        )


def job_chapter_marks(job: Job) -> list[int] | None:
    """The job's stored chapter marks (checked again: the row is read back from SQLite)."""
    try:
        return parse_chapter_marks((job.output_data or {}).get("chapter_marks_ms"))
    except ChapterMarkError as exc:
        raise RuntimeError(f"Stored chapter marks are invalid: {exc}") from exc


def prepare_transcription_input_media(*, job: Job) -> tuple[DownloadedMedia, StagedMedia | None]:
    input_kind = str(job.input_data.get("kind") or "")
    if input_kind == "url":
        return download_allowed_media(source_url=str(job.input_data["url"])), None
    if input_kind == "upload":
        try:
            staged_media = StagedMedia.objects.get(
                id=str(job.input_data["upload_id"]),
                producer=job.producer,
                claimed_by_job=job,
            )
        except StagedMedia.DoesNotExist as exc:
            raise RuntimeError(
                "Failed to materialize staged input: upload handle is missing."
            ) from exc
        return materialize_staged_media(staged=staged_media), staged_media
    raise RuntimeError(f"Unsupported transcription input kind '{input_kind}'.")


def execute_synthesis_job(*, job_id: str, task_result_id: str) -> dict[str, Any]:
    job = initialize_running_job(job_id=job_id, task_result_id=task_result_id)
    if job is None:
        return {"job_id": job_id, "execution": "not_claimed"}
    result = None
    exports: list[ExportedAudio] = []
    started = monotonic()
    try:
        result = synthesize_text(
            str(job.input_data["text"]),
            SynthesizeParams(
                request_model=job.model or "auto",
                voice=optional_string(job.input_data.get("voice")),
                language=job.language or None,
                speed=float(job.input_data.get("speed") or 1.0),
            ),
        )
        for output_format in job.output_data.get("formats", list(DEFAULT_SPEECH_OUTPUT_FORMATS)):
            exports.append(export_audio(result, output_format=output_format))

        metadata = build_synthesis_result_metadata(
            job=job,
            result=result,
            processing_seconds=round(monotonic() - started, 3),
        )
        persist_synthesis_output_artifacts(job=job, exports=exports)
        if not mark_job_succeeded(job=job, metadata=metadata, result_text=""):
            return {"job_id": job_id, "execution": "not_claimed"}
        return {"job_id": str(job.id), "metadata": metadata}
    except Exception as exc:
        mark_job_failed(job=job, exc=exc)
        raise
    finally:
        cleanup_targets = [
            export.path for export in exports if result is None or export.path != result.audio_path
        ]
        if result is not None:
            cleanup_targets.append(result.audio_path)
        cleanup_paths(*cleanup_targets)


def build_synthesis_result_metadata(
    *,
    job: Job,
    result: SynthesisResult,
    processing_seconds: float,
) -> dict[str, Any]:
    return {
        "backend": result.backend_name or settings.VOXHELM_TTS_BACKEND,
        "requested_model": job.model or "auto",
        "model": result.model_name or job.model or "auto",
        "voice": result.voice_name,
        "language": result.language or job.language or "",
        "duration_seconds": result.duration_seconds,
        "processing_seconds": processing_seconds,
    }


def local_transcript_metadata(
    result: TranscriptionResult,
    *,
    requested_model: str,
    requested_language: str | None,
    processing_seconds: float,
    profile_run: ProfileTranscription | None = None,
) -> dict[str, Any]:
    return transcript_metadata(
        result,
        requested_model=requested_model or "auto",
        backend=settings.VOXHELM_STT_BACKEND,
        model=requested_model or "auto",
        language=requested_language or "",
        processing_seconds=processing_seconds,
        profile_run=profile_run,
    )
