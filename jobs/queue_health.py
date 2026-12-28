"""Whether queued jobs still move, for ``GET /v1/health``: counts and ages only."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from django.db.models import Max
from django.utils import timezone

from jobs.models import Job


def queue_health(now: datetime | None = None) -> dict[str, int]:
    """How many jobs wait, since when, and for how long nothing has moved.

    ``stalled_seconds`` is the age of the oldest open job, but at most the time since the
    last job of its lane started or finished, or a remote worker reported on its job: neither
    a long queue that is worked through nor one long job counts as stalled. The two lanes have
    separate workers, so one cannot hide the other.
    """
    now = now or timezone.now()
    waiting: list[datetime] = []
    stalled = 0
    for mode in Job.ExecutionMode.values:
        # Synchronous jobs run in the web process and say nothing about the worker.
        lane = Job.objects.filter(execution_mode=mode, dispatch_mode=Job.DispatchMode.BATCH)
        # Queueing, and queueing again, stamps updated_at.
        queued = list(lane.filter(state=Job.State.QUEUED).values_list("updated_at", flat=True))
        running = lane.filter(state=Job.State.RUNNING)
        if mode == Job.ExecutionMode.REMOTE_PULL:
            # Back in the queue once its worker (a Mac that sleeps, say) lets the lease expire.
            expired = running.filter(lease_expires_at__lte=now)
            queued += filter(None, expired.values_list("lease_expires_at", flat=True))
            open_since = queued
        else:
            # A local job has no lease; its worker may hang in it.
            open_since = queued + [
                started for started in running.values_list("started_at", flat=True) if started
            ]
        waiting += queued
        if open_since:
            moved: dict[str, Any] = lane.aggregate(
                started=Max("started_at"),
                done=Max("finished_at"),
                # Also marks a later attempt, whose job keeps its first started_at.
                reported=Max("last_worker_heartbeat_at"),
            )
            stalled = max(stalled, _age(now, max([min(open_since), *filter(None, moved.values())])))
    return {
        "waiting": len(waiting),
        "oldest_waiting_seconds": _age(now, min(waiting)) if waiting else 0,
        "stalled_seconds": stalled,
    }


def _age(now: datetime, since: datetime) -> int:
    return max(0, int((now - since).total_seconds()))
