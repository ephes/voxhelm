"""Settle local work whose process was killed before it could record an outcome.

Remote jobs recover through their lease. Local tasks and the operator console's direct
transcriptions have none: after a crash, power loss or a kill during a deploy they would
stay "running" for good, and a resubmission would return the same dead job. The next
process of the same role marks them failed when it starts.
"""

from __future__ import annotations

import fcntl
import logging
from collections.abc import Callable
from pathlib import Path
from typing import IO

from django.db import connection, transaction
from django.utils import timezone
from django_tasks_db.models import DBTaskResult

from jobs.job_state import acquire_sqlite_write_lock
from jobs.models import Job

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
                LOGGER.warning("Marked %d interrupted job(s) or task(s) as failed.", count)
        finally:
            fcntl.flock(lock, fcntl.LOCK_SH)
    except Exception:
        LOGGER.exception("Could not recover interrupted local work of role %s.", role)


def fail_interrupted_tasks(*, backend_name: str, queue_names: list[str]) -> int:
    """Fail the tasks a dead worker left running, together with their jobs."""
    tasks = DBTaskResult.objects.running().filter(backend_name=backend_name)
    if "*" not in queue_names:
        tasks = tasks.filter(queue_name__in=queue_names)
    now = timezone.now()
    with transaction.atomic():
        acquire_sqlite_write_lock()
        interrupted = list(tasks)
        for task in interrupted:
            task.set_failed(LocalWorkInterrupted(INTERRUPTED_MESSAGE))
            Job.objects.filter(
                execution_mode=Job.ExecutionMode.DJANGO_TASKS,
                django_task_id=str(task.id),
                state__in=[Job.State.QUEUED, Job.State.RUNNING],
            ).update(
                state=Job.State.FAILED,
                error_detail=INTERRUPTED_MESSAGE,
                finished_at=now,
                updated_at=now,
            )
    return len(interrupted)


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
