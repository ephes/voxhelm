"""Turns a job submission into a stored job, or finds the one a retry already created."""

from __future__ import annotations

from typing import Any

from django.conf import settings
from django.db import IntegrityError, transaction

from jobs.artifacts import current_artifact_store_identity
from jobs.job_state import acquire_sqlite_write_lock, reconcile_job_state
from jobs.models import Job, StagedMedia
from jobs.remote_leases import reconcile_remote_job_state
from jobs.requests import (
    JobRequest,
    existing_job_matches_request,
    job_request_fingerprint,
    parse_job_request,
    validate_job_request_media_urls,
)
from jobs.staging import (
    StagedMediaAlreadyClaimed,
    claim_staged_media_for_job,
    cleanup_expired_staged_media,
    get_staged_media_for_submission,
    release_staged_media_claims_for_job,
)
from jobs.tasks import run_synthesis_job, run_transcription_job
from transcriptions.errors import ApiError

PRIORITY_TO_TASK_PRIORITY = {
    Job.Priority.LOW: -10,
    Job.Priority.NORMAL: 0,
    Job.Priority.HIGH: 10,
}
# Attempts to insert a task_ref job when a concurrent identical submission races us. One retry
# covers the case where the winning job failed between our insert and the follow-up lookup.
TASK_REF_CREATE_ATTEMPTS = 2


def create_job_from_payload(*, producer: str, payload: dict[str, Any]) -> tuple[Job, bool]:
    return create_job_from_payload_for_actor(producer=producer, payload=payload, operator=None)


def create_job_from_payload_for_actor(
    *,
    producer: str,
    payload: dict[str, Any],
    operator,
) -> tuple[Job, bool]:
    request = parse_job_request(payload)
    execution_mode = execution_mode_for_request(request)
    existing = find_reusable_job(producer=producer, request=request)
    if existing is not None:
        return existing, False
    validate_job_request_media_urls(request)

    if request.job_type == Job.JobType.TRANSCRIBE and request.input_data.get("kind") == "upload":
        cleanup_expired_staged_media(exclude_upload_id=str(request.input_data["upload_id"]))

    request_fingerprint = job_request_fingerprint(request) if request.task_ref else ""
    for attempt in range(1, TASK_REF_CREATE_ATTEMPTS + 1):
        try:
            job = insert_batch_job(
                producer=producer,
                operator=operator,
                request=request,
                request_fingerprint=request_fingerprint,
                execution_mode=execution_mode,
            )
        except StagedMediaAlreadyClaimed:
            # A concurrent identical submission may have claimed the staged upload first.
            existing = find_reusable_job(producer=producer, request=request)
            if existing is not None:
                return existing, False
            raise
        except IntegrityError:
            # A concurrent submission with the same producer, task_ref and request fingerprint
            # won the race: the partial unique constraint rejected this insert and rolled the
            # whole transaction back, so nothing was enqueued for this attempt. Return the
            # winner instead. If the winner already failed in the meantime, the constraint no
            # longer applies and the next attempt can create a fresh job.
            if not request.task_ref:
                raise
            existing = find_reusable_job(producer=producer, request=request)
            if existing is not None:
                return existing, False
            if attempt == TASK_REF_CREATE_ATTEMPTS:
                raise
            continue
        break

    job.refresh_from_db()
    reconcile_job_state(job)
    return job, True


def find_reusable_job(*, producer: str, request: JobRequest) -> Job | None:
    """Return the newest non-failed job that satisfies ``request`` for this ``task_ref``."""
    if not request.task_ref:
        return None
    existing_jobs = (
        Job.objects.filter(producer=producer, task_ref=request.task_ref)
        .exclude(state=Job.State.FAILED)
        .order_by("-created_at")
    )
    for existing in existing_jobs.iterator():
        if existing_job_matches_request(existing, request):
            reconciled = reconcile_job_state(existing)
            if reconciled.state == Job.State.FAILED:
                continue
            return reconciled
    return None


def insert_batch_job(
    *,
    producer: str,
    operator,
    request: JobRequest,
    request_fingerprint: str,
    execution_mode: str,
) -> Job:
    task_callable = (
        run_synthesis_job if request.job_type == Job.JobType.SYNTHESIZE else run_transcription_job
    )
    enqueue_django_task = execution_mode == Job.ExecutionMode.DJANGO_TASKS
    with transaction.atomic():
        acquire_sqlite_write_lock()
        staged_media: StagedMedia | None = None
        input_data = request.input_data
        if request.job_type == Job.JobType.TRANSCRIBE and input_data.get("kind") == "upload":
            reconcile_remote_staged_upload_claim_for_submission(
                producer=producer,
                upload_id=str(input_data["upload_id"]),
            )
            staged_media = get_staged_media_for_submission(
                producer=producer,
                upload_id=str(input_data["upload_id"]),
            )
            validate_staged_media_backend_for_submission(staged=staged_media)
            input_data = {
                "kind": "upload",
                "upload_id": str(staged_media.id),
                "filename": staged_media.original_filename,
                "content_type": staged_media.content_type,
                "size_bytes": staged_media.size_bytes,
                "staged_storage_backend": staged_media.storage_backend,
                "staged_storage_key": staged_media.storage_key,
                "staged_storage_identity": staged_media.storage_identity,
            }
        output_data: dict[str, Any] = {"formats": request.output_formats}
        if request.job_type == Job.JobType.TRANSCRIBE:
            output_data["diarization"] = request.diarization
        if request.chapter_marks_ms:
            output_data["chapter_marks_ms"] = list(request.chapter_marks_ms)

        job = Job.objects.create(
            producer=producer,
            operator=operator,
            task_ref=request.task_ref,
            request_fingerprint=request_fingerprint,
            job_type=request.job_type,
            lane=request.lane,
            dispatch_mode=Job.DispatchMode.BATCH,
            execution_mode=execution_mode,
            priority=request.priority,
            backend=request.backend,
            model=request.model,
            language=request.language or "",
            profile=request.profile,
            input_data=input_data,
            output_data=output_data,
            context_data=request.context,
            state=Job.State.QUEUED,
            max_attempts=settings.VOXHELM_REMOTE_WORKER_MAX_ATTEMPTS,
        )
        if staged_media is not None:
            claim_staged_media_for_job(staged=staged_media, job=job)
        if enqueue_django_task:
            task_result = task_callable.using(
                priority=PRIORITY_TO_TASK_PRIORITY[Job.Priority(request.priority)],
                queue_name=settings.VOXHELM_TASK_QUEUE,
            ).enqueue(str(job.id))
            job.django_task_id = str(task_result.id)
            job.save(update_fields=["django_task_id", "updated_at"])
    return job


def reconcile_remote_staged_upload_claim_for_submission(*, producer: str, upload_id: str) -> None:
    try:
        staged = StagedMedia.objects.select_related("claimed_by_job").get(
            id=upload_id,
            producer=producer,
        )
    except StagedMedia.DoesNotExist, ValueError:
        return
    job = staged.claimed_by_job
    if job is None or job.execution_mode != Job.ExecutionMode.REMOTE_PULL:
        return
    reconcile_remote_job_state(job)
    if job.state == Job.State.FAILED:
        release_staged_media_claims_for_job(job=job)


def validate_staged_media_backend_for_submission(*, staged: StagedMedia) -> None:
    current_identity = current_artifact_store_identity()
    if (
        staged.storage_backend == current_identity.get("backend")
        and staged.storage_identity == current_identity
    ):
        return
    if not staged.storage_identity and staged.storage_backend == current_identity.get("backend"):
        return
    raise ApiError(
        "input.upload_id was staged with a different artifact store. Stage the media again."
    )


def execution_mode_for_request(request: JobRequest) -> str:
    if request.job_type != Job.JobType.TRANSCRIBE:
        return Job.ExecutionMode.DJANGO_TASKS
    mode = settings.VOXHELM_TRANSCRIPTION_EXECUTION_MODE
    if mode not in Job.ExecutionMode.values:
        accepted = ", ".join(sorted(Job.ExecutionMode.values))
        raise RuntimeError(f"VOXHELM_TRANSCRIPTION_EXECUTION_MODE must be one of: {accepted}.")
    return mode
