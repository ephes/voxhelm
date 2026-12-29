"""The state of a stored job: its transitions, their reconciliation and what clients see."""

from __future__ import annotations

from typing import Any

from django.db import connection
from django.db.models import Q
from django.utils import timezone
from django_tasks import default_task_backend
from django_tasks.base import TaskResultStatus
from django_tasks.exceptions import TaskResultDoesNotExist

from jobs.models import Job, JobArtifact
from jobs.remote_leases import reconcile_remote_job_state


def acquire_sqlite_write_lock() -> None:
    """Take SQLite's write lock at the start of the current transaction.

    Django opens deferred SQLite transactions. A transaction that reads first and writes later
    must upgrade its lock, and when a concurrent writer committed in between SQLite fails the
    upgrade immediately with "database is locked" instead of waiting on the busy timeout. A
    zero-row write acquires the write lock up front, so concurrent submissions queue on the busy
    timeout and the loser then observes the winner (claimed upload or unique constraint).
    """
    if connection.vendor != "sqlite":
        return
    with connection.cursor() as cursor:
        cursor.execute(f'UPDATE "{Job._meta.db_table}" SET "id" = "id" WHERE 0 = 1')


def initialize_running_job(*, job_id: str, task_result_id: str) -> Job | None:
    now = timezone.now()
    claimed = Job.objects.filter(
        Q(django_task_id=task_result_id) | Q(django_task_id=""),
        id=job_id,
        execution_mode=Job.ExecutionMode.DJANGO_TASKS,
        state=Job.State.QUEUED,
    ).update(
        state=Job.State.RUNNING,
        started_at=now,
        django_task_id=task_result_id,
        error_detail="",
        updated_at=now,
    )
    return Job.objects.get(id=job_id) if claimed == 1 else None


def local_execution_queryset(job: Job):
    return Job.objects.filter(
        id=job.id,
        execution_mode=Job.ExecutionMode.DJANGO_TASKS,
        state=Job.State.RUNNING,
        django_task_id=job.django_task_id,
    )


def mark_job_succeeded(*, job: Job, metadata: dict[str, Any], result_text: str) -> bool:
    now = timezone.now()
    updated = local_execution_queryset(job).update(
        state=Job.State.SUCCEEDED,
        result_text=result_text,
        result_metadata=metadata,
        finished_at=now,
        updated_at=now,
    )
    if updated != 1:
        return False
    job.state = Job.State.SUCCEEDED
    job.result_text = result_text
    job.result_metadata = metadata
    job.finished_at = now
    job.updated_at = now
    return True


def mark_job_failed(*, job: Job, exc: Exception) -> None:
    now = timezone.now()
    local_execution_queryset(job).update(
        state=Job.State.FAILED,
        error_detail=str(exc),
        finished_at=now,
        updated_at=now,
    )
    job.refresh_from_db()


def artifact_proxy_path(*, job: Job, artifact: JobArtifact) -> str:
    return f"/v1/jobs/{job.id}/artifacts/{artifact.name}"


def serialize_job(job: Job, *, include_text: bool = True) -> dict[str, Any]:
    reconcile_job_state(job)
    payload: dict[str, Any] = {
        "id": str(job.id),
        "state": job.state,
        "job_type": job.job_type,
        "created_at": job.created_at.isoformat().replace("+00:00", "Z"),
        "started_at": isoformat_or_none(job.started_at),
        "finished_at": isoformat_or_none(job.finished_at),
        "task_ref": job.task_ref or None,
    }
    if job.profile:
        payload["profile"] = job.profile
    if job.state == Job.State.SUCCEEDED:
        artifacts = {
            artifact.format: artifact_proxy_path(job=job, artifact=artifact)
            for artifact in job.artifacts.filter(exposed=True)
        }
        payload["result"] = {
            "artifacts": artifacts,
            "metadata": job.result_metadata,
        }
        if include_text and job.result_text:
            payload["result"]["text"] = job.result_text
    elif job.state == Job.State.FAILED:
        payload["error"] = {"message": job.error_detail}
    return payload


def isoformat_or_none(value) -> str | None:
    if value is None:
        return None
    return value.isoformat().replace("+00:00", "Z")


def reconcile_job_state(job: Job) -> Job:
    job.refresh_from_db()
    if job.execution_mode == Job.ExecutionMode.REMOTE_PULL:
        reconcile_remote_job_state(job)
        return job
    if job.state in {Job.State.SUCCEEDED, Job.State.FAILED, Job.State.CANCELED, Job.State.EXPIRED}:
        return job
    if not job.django_task_id or not default_task_backend.supports_get_result:
        return job
    task_id, prior_state = job.django_task_id, job.state
    try:
        task_result = default_task_backend.get_result(task_id)
    except TaskResultDoesNotExist:
        return job
    mapped_state = map_task_status(task_result.status)
    updates: dict[str, Any] = {}
    # Only the executor claims RUNNING and publishes success. The backend can
    # resolve a crash, but cannot preempt the execution claim or invent success.
    if mapped_state != Job.State.FAILED:
        job.refresh_from_db()
        return job
    updates["state"] = Job.State.FAILED
    if task_result.started_at and job.started_at is None:
        updates["started_at"] = task_result.started_at
    if task_result.finished_at and job.finished_at is None:
        updates["finished_at"] = task_result.finished_at
    if mapped_state == Job.State.FAILED and not job.error_detail and task_result.errors:
        updates["error_detail"] = task_result.errors[0].exception_class.__name__
    if updates:
        Job.objects.filter(
            id=job.id,
            execution_mode=Job.ExecutionMode.DJANGO_TASKS,
            django_task_id=task_id,
            state=prior_state,
        ).update(**updates, updated_at=timezone.now())
    job.refresh_from_db()
    return job


def map_task_status(status: TaskResultStatus) -> str | None:
    if status == TaskResultStatus.READY:
        return Job.State.QUEUED
    if status == TaskResultStatus.RUNNING:
        return Job.State.RUNNING
    if status == TaskResultStatus.SUCCESSFUL:
        return Job.State.SUCCEEDED
    if status == TaskResultStatus.FAILED:
        return Job.State.FAILED
    return None
