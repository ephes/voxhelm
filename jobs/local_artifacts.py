"""Stores what a locally executed job produces, without losing or orphaning an object."""

from __future__ import annotations

import json
import uuid
from functools import partial
from pathlib import Path
from typing import Any

from django.conf import settings
from django.db import transaction

from jobs.artifacts import current_artifact_store_identity, get_artifact_store
from jobs.job_state import acquire_sqlite_write_lock
from jobs.media import (
    DownloadedMedia,
)
from jobs.models import Job, JobArtifact, PendingArtifactDeletion
from jobs.retention import process_pending_artifact_deletion
from jobs.transcript_outputs import (
    DEFAULT_TRANSCRIPT_FORMATS,
    TRANSCRIPT_FORMATS,
    render_outputs,
)
from synthesis.service import (
    ExportedAudio,
)
from transcriptions.profiles import (
    ProfileTranscription,
)
from transcriptions.service import (
    TranscriptionResult,
)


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
            stored = store.put_file(key=key, source_path=source_path, content_type=content_type)
        else:
            assert payload is not None
            stored = store.put_bytes(key=key, data=payload, content_type=content_type)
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


def build_artifact_key(*, job: Job, name: str) -> str:
    safe_name = name.replace("/", "-")
    prefix = settings.VOXHELM_ARTIFACT_PREFIX.strip("/")
    return f"{prefix}/jobs/{job.id}/allocation-{uuid.uuid4().hex}/{safe_name}"
