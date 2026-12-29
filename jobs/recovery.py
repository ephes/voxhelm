"""Settle local work whose process was killed before it could record an outcome.

Remote jobs recover through their lease. Local tasks and the operator console's direct
transcriptions have none: after a crash, power loss or a kill during a deploy they would
stay "running" for good, and a resubmission would return the same dead job. When the next
process of the same role starts, it puts a local task's job back into the queue once, because
not every producer submits a failed job again, and marks everything else failed.
"""

from __future__ import annotations

import fcntl
import logging
from collections.abc import Callable
from pathlib import Path
from typing import IO

from django.db import connection, transaction
from django.utils import timezone
from django_tasks.base import TaskResultStatus
from django_tasks_db.models import DBTaskResult

from jobs.job_state import acquire_sqlite_write_lock
from jobs.models import Job, StagedMedia

LOGGER = logging.getLogger(__name__)

INTERRUPTED_MESSAGE = "The job was interrupted because its process stopped. Submit it again."

# Open handles keep this process's role locks until it ends, however it ends.
_role_locks: dict[str, IO[str]] = {}


class LocalWorkInterrupted(RuntimeError):
    """The process that ran a local task ended without recording an outcome."""


def recover_unless_role_is_alive(role: str, recover: Callable[[], int]) -> None:
    """Run ``recover`` if no other process of this role is alive, then join the role.

    Every process of a role holds a shared lock on a file next to the database until it
    ends; only a process that gets the lock exclusively is alone. A failed recovery is
    logged and never keeps the process from starting.
    """
    try:
        if role in _role_locks:
            _role_locks.pop(role).close()
        lock = Path(f"{connection.settings_dict['NAME']}-{role}.lock").open("a")
        _role_locks[role] = lock
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            LOGGER.warning("Another %s process is running; skipped recovery.", role)
        else:
            count = recover()
            if count:
                LOGGER.warning("Settled %d interrupted job(s) or task(s).", count)
        finally:
            fcntl.flock(lock, fcntl.LOCK_SH)
    except Exception:
        LOGGER.exception("Could not recover interrupted local work of role %s.", role)


def settle_interrupted_tasks(*, backend_name: str, queue_names: list[str]) -> int:
    """Put the tasks a dead worker left running back into the queue, once, with their jobs.

    A second worker that died on the same task fails it: a job that takes its worker down
    with it must not do so again and again.
    """
    tasks = DBTaskResult.objects.running().filter(backend_name=backend_name)
    if "*" not in queue_names:
        tasks = tasks.filter(queue_name__in=queue_names)
    now = timezone.now()
    with transaction.atomic():
        acquire_sqlite_write_lock()
        interrupted = list(tasks)
        for task in interrupted:
            job = Job.objects.filter(
                execution_mode=Job.ExecutionMode.DJANGO_TASKS,
                django_task_id=str(task.id),
                state__in=[Job.State.QUEUED, Job.State.RUNNING],
            ).first()
            if job is not None and len(task.worker_ids) < 2 and _input_is_available(job):
                task.status = TaskResultStatus.READY
                task.started_at = None
                task.save(update_fields=["status", "started_at"])
                job.state = Job.State.QUEUED
                job.started_at = None
                job.save(update_fields=["state", "started_at", "updated_at"])
                LOGGER.warning("Put interrupted job %s back into the queue.", job.id)
                continue
            task.set_failed(LocalWorkInterrupted(INTERRUPTED_MESSAGE))
            if job is not None:
                job.state = Job.State.FAILED
                job.error_detail = INTERRUPTED_MESSAGE
                job.finished_at = now
                job.save(update_fields=["state", "error_detail", "finished_at", "updated_at"])
    return len(interrupted)


def _input_is_available(job: Job) -> bool:
    """Whether the job can start over: its staged upload is deleted once the job has read it."""
    return (
        job.input_data.get("kind") != "upload"
        or StagedMedia.objects.filter(claimed_by_job=job).exists()
    )


def fail_interrupted_direct_transcriptions() -> int:
    """Fail the operator console's direct transcriptions a dead server left running."""
    now = timezone.now()
    return Job.objects.filter(
        dispatch_mode=Job.DispatchMode.SYNC,
        execution_mode=Job.ExecutionMode.DJANGO_TASKS,
        django_task_id="",
        state=Job.State.RUNNING,
    ).update(
        state=Job.State.FAILED,
        error_detail=INTERRUPTED_MESSAGE,
        finished_at=now,
        updated_at=now,
    )
