"""Stores what a locally executed job produces, without losing or orphaning an object."""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Callable
from functools import partial
from pathlib import Path
from time import sleep
from typing import Any

from django.conf import settings
from django.db import transaction

from jobs.artifacts import (
    StoredArtifact,
    current_artifact_store_identity,
    get_artifact_store,
    is_transient_store_error,
)
from jobs.job_state import acquire_sqlite_write_lock
from jobs.media import DownloadedMedia
from jobs.models import Job, JobArtifact, PendingArtifactDeletion
from jobs.retention import process_pending_artifact_deletion
from jobs.transcript_outputs import DEFAULT_TRANSCRIPT_FORMATS, TRANSCRIPT_FORMATS, render_outputs
from synthesis.service import ExportedAudio
from transcriptions.errors import ApiError
from transcriptions.profiles import ProfileTranscription
from transcriptions.types import TranscriptionResult

LOGGER = logging.getLogger(__name__)

# The remote worker's pauses (jobs.worker_client.COMPLETION_RETRY_DELAYS_SECONDS).
STORE_RETRY_DELAYS_SECONDS = (1, 5, 15, 30, 60)


def publish_transcript_outputs(
    *,
    job: Job,
    result: TranscriptionResult,
    speakers: dict[str, Any] | None = None,
    profile_run: ProfileTranscription | None = None,
) -> None:
    requested = job.output_data.get("formats", list(DEFAULT_TRANSCRIPT_FORMATS))
    outputs = render_outputs(
        result,
        output_formats=[name for name in TRANSCRIPT_FORMATS if name in requested],
        encode_json=lambda document: json.dumps(document, ensure_ascii=True, indent=2).encode(),
        speakers=speakers,
        profile_run=profile_run,
    )
    for artifact, payload in outputs:
        replace_artifact(
            job=job,
            name=artifact.name,
            kind=artifact.kind,
            format_name=artifact.format,
            content_type=artifact.content_type,
            payload=payload,
            exposed=True,
        )


def persist_synthesis_output_artifacts(*, job: Job, exports: list[ExportedAudio]) -> None:
    kind_map = {
        "wav": JobArtifact.Kind.SPEECH_WAV,
        "mp3": JobArtifact.Kind.SPEECH_MP3,
        "ogg": JobArtifact.Kind.SPEECH_OGG,
    }
    for exported in exports:
        replace_artifact(
            job=job,
            name=f"speech.{exported.format_name}",
            kind=kind_map[exported.format_name],
            format_name=exported.format_name,
            content_type=exported.content_type,
            source_path=exported.path,
            exposed=True,
        )


def store_job_input_artifact(*, job: Job, media: DownloadedMedia) -> None:
    replace_artifact(
        job=job,
        name=media.source_name or "input",
        kind=JobArtifact.Kind.SOURCE,
        format_name="source",
        content_type=media.content_type or "application/octet-stream",
        source_path=media.path,
        exposed=False,
    )


def store_extracted_audio_artifact(*, job: Job, audio_path: Path) -> None:
    replace_artifact(
        job=job,
        name="extracted-audio.wav",
        kind=JobArtifact.Kind.EXTRACTED_AUDIO,
        format_name="wav",
        content_type="audio/wav",
        source_path=audio_path,
        exposed=False,
    )


def replace_artifact(
    *,
    job: Job,
    name: str,
    kind: str,
    format_name: str,
    content_type: str,
    exposed: bool,
    payload: bytes | None = None,
    source_path: Path | None = None,
) -> JobArtifact:
    identity = current_artifact_store_identity()
    store = get_artifact_store()
    key = build_artifact_key(job=job, name=name)
    try:
        if source_path is not None:
            put = partial(
                store.put_file, key=key, source_path=source_path, content_type=content_type
            )
        else:
            assert payload is not None
            put = partial(store.put_bytes, key=key, data=payload, content_type=content_type)
        stored = store_object(put, job=job, name=name)
        with transaction.atomic():
            acquire_sqlite_write_lock()
            current = Job.objects.select_for_update().get(pk=job.pk)
            if job.execution_mode == Job.ExecutionMode.DJANGO_TASKS and job.django_task_id:
                if (
                    current.state != Job.State.RUNNING
                    or current.django_task_id != job.django_task_id
                ):
                    raise RuntimeError("Local task no longer owns artifact publication.")
            previous = JobArtifact.objects.filter(job=job, name=name).first()
            artifact, _ = JobArtifact.objects.update_or_create(
                job=job,
                name=name,
                defaults={
                    "kind": kind,
                    "format": format_name,
                    "storage_backend": stored.backend,
                    "storage_key": stored.key,
                    "storage_identity": identity,
                    "content_type": content_type,
                    "size_bytes": stored.size_bytes,
                    "exposed": exposed,
                },
            )
            if previous is not None:
                pending = PendingArtifactDeletion.objects.create(
                    job_id=job.id,
                    kind=previous.kind,
                    storage_backend=previous.storage_backend,
                    storage_key=previous.storage_key,
                    storage_identity=previous.storage_identity or identity,
                )
                transaction.on_commit(partial(process_pending_artifact_deletion, pending.pk))
        return artifact
    except Exception:
        pending = PendingArtifactDeletion.objects.create(
            job_id=job.id,
            kind=kind,
            storage_backend=store.backend_name,
            storage_key=key,
            storage_identity=identity,
        )
        process_pending_artifact_deletion(pending.pk)
        raise


def store_object(put: Callable[[], StoredArtifact], *, job: Job, name: str) -> StoredArtifact:
    """Store an object, waiting out a short outage of the store.

    A local job has no second attempt, so failing here would lose its finished result. The
    operator console does not wait, its browser does; it gets an error it can show.
    """
    interactive = job.dispatch_mode == Job.DispatchMode.SYNC
    for delay in () if interactive else STORE_RETRY_DELAYS_SECONDS:
        try:
            return put()
        except Exception as exc:
            if not is_transient_store_error(exc):
                raise
            LOGGER.warning(
                "retrying artifact upload job_id=%s artifact=%s error=%s",
                job.pk,
                name,
                type(exc).__name__,
            )
        sleep(delay)
    try:
        return put()
    except Exception as exc:
        if interactive and is_transient_store_error(exc):
            raise ApiError(
                "The artifact store cannot be reached. Try again later.",
                status=503,
                error_type="server_error",
            ) from exc
        raise


def build_artifact_key(*, job: Job, name: str) -> str:
    safe_name = name.replace("/", "-")
    prefix = settings.VOXHELM_ARTIFACT_PREFIX.strip("/")
    return f"{prefix}/jobs/{job.id}/allocation-{uuid.uuid4().hex}/{safe_name}"
