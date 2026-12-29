"""How a leased job proceeds and ends: job heartbeat, completion and failure."""

from __future__ import annotations

from datetime import timedelta
from typing import Any
from uuid import UUID

from django.conf import settings
from django.db import transaction
from django.db.models import Q, Value
from django.db.models.functions import Greatest
from django.utils import timezone

from jobs.job_state import isoformat_or_none, serialize_job
from jobs.models import Job, JobArtifact, PendingArtifactDeletion, StagedMedia
from jobs.payloads import optional_object, require_string
from jobs.remote_leases import (
    active_remote_lease_queryset,
    hash_lease_token,
    is_same_successful_completion,
    lease_conflict,
    requeued_job_fields,
    validate_active_lease,
)
from jobs.remote_results import (
    normalize_remote_result_metadata,
    stored_artifact_manifest,
    stored_manifest_matches_completion,
    validate_remote_artifacts,
)
from jobs.retention import drain_pending_artifact_deletions, queue_replaced_intermediate_objects
from jobs.staging import delete_staged_media, release_staged_media_claims_for_job
from transcriptions.errors import ApiError


def heartbeat_remote_work(
    *,
    worker_id: str,
    job_id: UUID,
    payload: dict[str, Any],
) -> dict[str, Any]:
    lease_token = require_lease_token(payload)
    progress = normalize_progress(payload.get("progress"))
    now = timezone.now()
    lease_expires_at = now + timedelta(seconds=settings.VOXHELM_REMOTE_WORKER_LEASE_SECONDS)
    owned = Job.objects.filter(
        id=job_id,
        execution_mode=Job.ExecutionMode.REMOTE_PULL,
        state=Job.State.RUNNING,
        assigned_worker_id=worker_id,
        lease_token_hash=hash_lease_token(lease_token),
    )
    owned.filter(lease_expires_at__gt=now).filter(
        Q(last_worker_heartbeat_at__lt=now) | Q(last_worker_heartbeat_at__isnull=True)
    ).update(
        lease_expires_at=Greatest("lease_expires_at", Value(lease_expires_at)),
        last_worker_heartbeat_at=now,
        worker_progress=progress,
    )
    # A delayed same-lease request is successful without publishing old progress.
    # Re-read all response fields together, checking ownership at response time.
    current = (
        owned.filter(lease_expires_at__gt=timezone.now())
        .values("lease_expires_at", "last_worker_heartbeat_at")
        .first()
    )
    if current is None:
        raise lease_conflict()
    return {
        "job_id": str(job_id),
        "lease_expires_at": isoformat_or_none(current["lease_expires_at"]),
        "server_time": isoformat_or_none(current["last_worker_heartbeat_at"]),
    }


def complete_remote_work(
    *,
    worker_id: str,
    job_id: UUID,
    payload: dict[str, Any],
) -> dict[str, Any]:
    lease_token = require_lease_token(payload)
    raw_artifacts = payload.get("artifacts")
    result_metadata_payload = optional_object(payload.get("result_metadata"), "result_metadata")
    result_text = require_result_text(payload.get("result_text"))
    current_job = Job.objects.get(id=job_id)
    if not is_same_successful_completion(
        job=current_job,
        worker_id=worker_id,
        lease_token=lease_token,
    ):
        validate_active_lease(job=current_job, worker_id=worker_id, lease_token=lease_token)
        validate_remote_artifacts(job=current_job, artifacts=raw_artifacts)

    staged_upload_id: str | None = None
    pending_deletions: list[PendingArtifactDeletion] = []
    response: dict[str, Any]
    with transaction.atomic():
        lock_job_for_settlement(job_id=job_id, now=timezone.now())
        job = Job.objects.get(id=job_id)
        if is_same_successful_completion(job=job, worker_id=worker_id, lease_token=lease_token):
            artifacts = validate_remote_artifacts(
                job=job,
                artifacts=raw_artifacts,
                verify_objects=False,
            )
            metadata = normalize_remote_result_metadata(
                job=job,
                worker_id=worker_id,
                result_metadata=result_metadata_payload,
                use_stored_source_metadata=True,
            )
            if (
                job.result_text == result_text
                and job.result_metadata == metadata
                and stored_manifest_matches_completion(
                    stored=stored_artifact_manifest(job), submitted=artifacts
                )
            ):
                staged_upload_id = remote_staged_upload_id(job)
                response = completion_confirmation(job)
            else:
                raise ApiError(
                    "Completion retry conflicts with the already committed result.",
                    status=409,
                    error_type="conflict_error",
                )
        else:
            validate_active_lease(job=job, worker_id=worker_id, lease_token=lease_token)
            artifacts = validate_remote_artifacts(
                job=job,
                artifacts=raw_artifacts,
                verify_objects=False,
            )
            metadata = normalize_remote_result_metadata(
                job=job,
                worker_id=worker_id,
                result_metadata=result_metadata_payload,
            )
            replaced_artifacts = list(JobArtifact.objects.filter(job=job))
            JobArtifact.objects.filter(job=job).delete()
            # D-09: replaced intermediates are queued in this transaction so a
            # failed deletion below is retried by prune_job_artifacts.
            pending_deletions = queue_replaced_intermediate_objects(
                replaced=replaced_artifacts,
                kept=artifacts,
            )
            JobArtifact.objects.bulk_create(
                [
                    JobArtifact(
                        job=job,
                        name=artifact["name"],
                        kind=artifact["kind"],
                        format=artifact["format"],
                        storage_backend=artifact["storage_backend"],
                        storage_key=artifact["storage_key"],
                        storage_identity=artifact["storage_identity"],
                        content_type=artifact["content_type"],
                        size_bytes=artifact["size_bytes"],
                        exposed=artifact["exposed"],
                    )
                    for artifact in artifacts
                ]
            )
            finished_at = timezone.now()
            updated = active_remote_lease_queryset(
                job_id=job.id,
                worker_id=worker_id,
                lease_token=lease_token,
                now=finished_at,
            ).update(
                state=Job.State.SUCCEEDED,
                result_text=result_text,
                result_metadata=metadata,
                finished_at=finished_at,
                worker_progress={},
                updated_at=finished_at,
            )
            if updated != 1:
                raise lease_conflict()
            staged_upload_id = remote_staged_upload_id(job)
            job.refresh_from_db()
            response = completion_confirmation(job)
    delete_completed_remote_staged_upload(job_id=job_id, upload_id=staged_upload_id)
    drain_pending_artifact_deletions(pending_deletions)
    return response


def completion_confirmation(job: Job) -> dict[str, Any]:
    """The finished job without its text: the worker sent it and reads at most 1 MiB."""
    return serialize_job(job, include_text=False)


def fail_remote_work(*, worker_id: str, job_id: UUID, payload: dict[str, Any]) -> dict[str, Any]:
    lease_token = require_lease_token(payload)
    retryable = payload.get("retryable")
    if not isinstance(retryable, bool):
        raise ApiError("retryable must be a boolean.")
    require_string(payload.get("error_detail"), "error_detail")
    now = timezone.now()
    with transaction.atomic():
        lock_job_for_settlement(job_id=job_id, now=now)
        job = Job.objects.get(id=job_id)
        validate_active_lease(job=job, worker_id=worker_id, lease_token=lease_token)
        will_retry = retryable and job.attempt_count < job.max_attempts
        error_detail = sanitize_remote_failure_detail(retryable=will_retry)
        if will_retry:
            updated = active_remote_lease_queryset(
                job_id=job.id,
                worker_id=worker_id,
                lease_token=lease_token,
                now=now,
            ).update(**requeued_job_fields(), error_detail=error_detail, updated_at=now)
        else:
            updated = active_remote_lease_queryset(
                job_id=job.id,
                worker_id=worker_id,
                lease_token=lease_token,
                now=now,
            ).update(
                state=Job.State.FAILED,
                error_detail=error_detail,
                finished_at=now,
                worker_progress={},
                updated_at=now,
            )
        if updated != 1:
            raise lease_conflict()
        if not will_retry:
            release_staged_media_claims_for_job(job=job)
        job.refresh_from_db()
        return serialize_job(job)


def sanitize_remote_failure_detail(*, retryable: bool) -> str:
    if retryable:
        return "Remote worker reported a retryable failure."
    return "Remote worker reported a terminal failure."


def remote_staged_upload_id(job: Job) -> str | None:
    if str(job.input_data.get("kind") or "") != "upload":
        return None
    upload_id = job.input_data.get("upload_id")
    if not isinstance(upload_id, str) or not upload_id:
        return None
    return upload_id


def lock_job_for_settlement(*, job_id: UUID, now: object) -> None:
    # Serialize duplicate completion/failure requests before artifact mutation.
    Job.objects.filter(id=job_id).update(updated_at=now)


def delete_completed_remote_staged_upload(*, job_id: UUID, upload_id: str | None) -> None:
    if upload_id is None:
        return
    staged = StagedMedia.objects.filter(id=upload_id, claimed_by_job_id=job_id).first()
    if staged is not None:
        delete_staged_media(staged=staged, missing_ok=True)


def require_lease_token(payload: dict[str, Any]) -> str:
    return require_string(payload.get("lease_token"), "lease_token")


def require_result_text(value: object) -> str:
    if not isinstance(value, str):
        raise ApiError("result_text must be a string.")
    return value


def normalize_progress(value: object) -> dict[str, str]:
    if value is None:
        return {}
    progress = optional_object(value, "progress")
    normalized: dict[str, str] = {}
    for key in ("phase", "message"):
        raw = progress.get(key)
        if isinstance(raw, str) and raw.strip():
            normalized[key] = raw.strip()[:500]
    return normalized
