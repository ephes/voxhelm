"""The lease a remote worker holds on a job: who owns it, where it stores, how it expires."""

from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Any
from uuid import UUID

from django.conf import settings
from django.db import transaction
from django.db.models import F
from django.utils import timezone

from jobs.models import Job
from jobs.staging import release_staged_media_claims_for_job
from transcriptions.errors import ApiError

EXHAUSTED_LEASE_RECONCILIATION_LIMIT = 16


def build_attempt_artifact_prefix(*, job: Job, attempt: int) -> str:
    configured_prefix = settings.VOXHELM_ARTIFACT_PREFIX.strip("/")
    job_prefix = f"jobs/{job.id}/attempt-{attempt}/"
    if configured_prefix:
        return f"{configured_prefix}/{job_prefix}"
    return job_prefix


def leased_artifact_prefix(job: Job) -> str:
    if job.leased_artifact_prefix:
        return job.leased_artifact_prefix
    return build_attempt_artifact_prefix(job=job, attempt=job.attempt_count)


def leased_artifact_store_backend(job: Job) -> str:
    backend = job.leased_artifact_store.get("backend")
    if isinstance(backend, str) and backend:
        return backend
    return settings.VOXHELM_ARTIFACT_BACKEND


def expire_exhausted_remote_leases(now: datetime) -> None:
    exhausted_jobs = Job.objects.filter(
        execution_mode=Job.ExecutionMode.REMOTE_PULL,
        state=Job.State.RUNNING,
        lease_expires_at__lte=now,
        attempt_count__gte=F("max_attempts"),
    ).order_by("lease_expires_at", "pk")[:EXHAUSTED_LEASE_RECONCILIATION_LIMIT]
    for job in exhausted_jobs:
        reconcile_remote_job_state(job)


def validate_active_lease(*, job: Job, worker_id: str, lease_token: str) -> None:
    now = timezone.now()
    if (
        job.execution_mode != Job.ExecutionMode.REMOTE_PULL
        or job.state != Job.State.RUNNING
        or job.assigned_worker_id != worker_id
        or job.lease_token_hash != hash_lease_token(lease_token)
        or job.lease_expires_at is None
        or job.lease_expires_at <= now
    ):
        raise lease_conflict()


def active_remote_lease_queryset(
    *,
    job_id: UUID,
    worker_id: str,
    lease_token: str,
    now: object,
):
    return Job.objects.filter(
        id=job_id,
        execution_mode=Job.ExecutionMode.REMOTE_PULL,
        state=Job.State.RUNNING,
        assigned_worker_id=worker_id,
        lease_token_hash=hash_lease_token(lease_token),
        lease_expires_at__gt=now,
    )


def is_same_successful_completion(*, job: Job, worker_id: str, lease_token: str) -> bool:
    return (
        job.execution_mode == Job.ExecutionMode.REMOTE_PULL
        and job.state == Job.State.SUCCEEDED
        and job.assigned_worker_id == worker_id
        and job.lease_token_hash == hash_lease_token(lease_token)
    )


def hash_lease_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def lease_conflict() -> ApiError:
    return ApiError(
        "The job is not leased to this worker with the current lease token.",
        status=409,
        error_type="conflict_error",
    )


def requeued_job_fields() -> dict[str, Any]:
    """Field values that give a leased job back to the queue."""
    return {
        "state": Job.State.QUEUED,
        "assigned_worker_id": "",
        "lease_token_hash": "",
        "lease_expires_at": None,
        "leased_artifact_prefix": "",
        "leased_artifact_store": {},
        "last_worker_heartbeat_at": None,
        "worker_progress": {},
    }


def reconcile_remote_job_state(job: Job) -> bool:
    now = timezone.now()
    if (
        job.execution_mode != Job.ExecutionMode.REMOTE_PULL
        or job.state != Job.State.RUNNING
        or job.lease_expires_at is None
        or job.lease_expires_at > now
    ):
        return False
    if job.attempt_count < job.max_attempts:
        updated = Job.objects.filter(
            id=job.id,
            execution_mode=Job.ExecutionMode.REMOTE_PULL,
            state=Job.State.RUNNING,
            lease_expires_at__lte=now,
            attempt_count__lt=F("max_attempts"),
        ).update(**requeued_job_fields(), updated_at=now)
        if updated != 1:
            job.refresh_from_db()
            return False
        for name, value in requeued_job_fields().items():
            setattr(job, name, value)
        return True

    error_detail = "Remote worker lease expired after maximum attempts."
    with transaction.atomic():
        updated = Job.objects.filter(
            id=job.id,
            execution_mode=Job.ExecutionMode.REMOTE_PULL,
            state=Job.State.RUNNING,
            lease_expires_at__lte=now,
            attempt_count__gte=F("max_attempts"),
        ).update(
            state=Job.State.FAILED,
            error_detail=error_detail,
            finished_at=now,
            worker_progress={},
            updated_at=now,
        )
        if updated == 1:
            release_staged_media_claims_for_job(job=job)
    if updated != 1:
        job.refresh_from_db()
        return False

    job.state = Job.State.FAILED
    job.error_detail = error_detail
    job.finished_at = now
    job.worker_progress = {}
    return True
