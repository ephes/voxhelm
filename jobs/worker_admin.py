"""Operator view of remote workers: list their state and enable or disable them.

Read-only summaries never return worker tokens; only the configured worker IDs
(the labels of ``VOXHELM_WORKER_TOKENS``) are used.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime, timedelta

from django.conf import settings
from django.db import transaction
from django.db.models import Count, Q
from django.utils import timezone

from jobs.models import Job, Worker

RECENT_WINDOW = timedelta(hours=24)
LIST_LIMIT_DEFAULT = 50
LIST_LIMIT_MAX = 1000

STATUS_DISABLED = "disabled"
STATUS_BUSY = "busy"
STATUS_NEVER_SEEN = "never-seen"
STATUS_STALE = "stale"
STATUS_OK = "ok"


class UnknownWorkerError(LookupError):
    """Neither a worker row nor a configured worker token has this ID."""


@dataclass(frozen=True)
class WorkerRow:
    worker_id: str
    hostname: str
    enabled: bool
    token_configured: bool
    last_seen_at: datetime | None
    last_seen_age_seconds: int | None
    status: str
    concurrency: int
    running: int
    expired_leases: int
    succeeded_24h: int
    failed_24h: int


@dataclass(frozen=True)
class WorkerOverview:
    rows: list[WorkerRow]
    total: int
    remaining: int
    stale_after_seconds: int
    generated_at: datetime


@dataclass(frozen=True)
class WorkerTotals:
    workers: int
    enabled: int
    disabled: int
    stale: int
    running: int
    succeeded_24h: int
    failed_24h: int


@dataclass(frozen=True)
class ToggleResult:
    worker_id: str
    enabled: bool
    changed: bool
    row_exists: bool
    token_configured: bool
    running: int


def stale_after_seconds() -> int:
    return int(settings.VOXHELM_REMOTE_WORKER_BALANCE_PEER_FRESH_SECONDS)


def configured_worker_ids() -> set[str]:
    return set(settings.VOXHELM_WORKER_TOKENS)


def worker_status(
    *, enabled: bool, running: int, last_seen_at: datetime | None, now: datetime
) -> str:
    if not enabled:
        return STATUS_DISABLED
    if running:
        # A worker sends no worker heartbeat while it processes a job; its job
        # heartbeats keep the lease alive instead.
        return STATUS_BUSY
    if last_seen_at is None:
        return STATUS_NEVER_SEEN
    if last_seen_at < now - timedelta(seconds=stale_after_seconds()):
        return STATUS_STALE
    return STATUS_OK


def job_counts(worker_ids: list[str] | None, *, now: datetime) -> dict[str, dict[str, int]]:
    """Return active/expired leases and terminal jobs of the last 24 h per worker.

    Retried attempts are not attributable: a retryable failure or an expired lease
    with attempts left re-queues the job and clears ``assigned_worker_id``. Only
    the final outcome counts, for the worker that held the last lease. ``None``
    counts every worker without an ``IN`` list.
    """

    if worker_ids is not None and not worker_ids:
        return {}
    cutoff = now - RECENT_WINDOW
    running = Q(state=Job.State.RUNNING)
    active = running & Q(lease_expires_at__gt=now)
    recent = Q(finished_at__gte=cutoff)
    succeeded = recent & Q(state=Job.State.SUCCEEDED)
    failed = recent & Q(state=Job.State.FAILED)
    jobs = Job.objects.filter(execution_mode=Job.ExecutionMode.REMOTE_PULL).exclude(
        assigned_worker_id=""
    )
    if worker_ids is not None:
        jobs = jobs.filter(assigned_worker_id__in=worker_ids)
    rows = (
        jobs.filter(running | succeeded | failed)
        .order_by()
        .values("assigned_worker_id")
        .annotate(
            running=Count("pk", filter=active),
            expired=Count("pk", filter=running & ~Q(lease_expires_at__gt=now)),
            succeeded=Count("pk", filter=succeeded),
            failed=Count("pk", filter=failed),
        )
    )
    return {row["assigned_worker_id"]: row for row in rows}


def worker_overview(
    *, limit: int | None = LIST_LIMIT_DEFAULT, after: str | None = None, now: datetime | None = None
) -> WorkerOverview:
    """Return up to ``limit`` rows strictly after the cursor, in worker ID order."""

    if limit is not None and not 1 <= limit <= LIST_LIMIT_MAX:
        raise ValueError(f"limit must be between 1 and {LIST_LIMIT_MAX}.")
    now = now or timezone.now()
    configured = configured_worker_ids()
    # One SQLite read snapshot for the worker rows and their job counts.
    with transaction.atomic():
        known_ids = set(Worker.objects.values_list("worker_id", flat=True))
        all_ids = sorted(known_ids | configured)
        start = 0 if after is None else bisect_right(all_ids, after)
        shown_ids = all_ids[start : None if limit is None else start + limit]
        if limit is None and after is None:
            workers = {worker.worker_id: worker for worker in Worker.objects.all()}
            counts = job_counts(None, now=now)
        else:
            workers = {
                worker.worker_id: worker
                for worker in Worker.objects.filter(worker_id__in=shown_ids)
            }
            counts = job_counts(shown_ids, now=now)

    rows = []
    for worker_id in shown_ids:
        worker = workers.get(worker_id)
        count = counts.get(worker_id, {})
        enabled = worker.enabled if worker is not None else True
        last_seen_at = worker.last_seen_at if worker is not None else None
        running = count.get("running", 0)
        rows.append(
            WorkerRow(
                worker_id=worker_id,
                hostname=worker.hostname if worker is not None else "",
                enabled=enabled,
                token_configured=worker_id in configured,
                last_seen_at=last_seen_at,
                last_seen_age_seconds=(
                    max(0, int((now - last_seen_at).total_seconds()))
                    if last_seen_at is not None
                    else None
                ),
                status=worker_status(
                    enabled=enabled, running=running, last_seen_at=last_seen_at, now=now
                ),
                concurrency=worker.concurrency if worker is not None else 1,
                running=running,
                expired_leases=count.get("expired", 0),
                succeeded_24h=count.get("succeeded", 0),
                failed_24h=count.get("failed", 0),
            )
        )
    return WorkerOverview(
        rows=rows,
        total=len(all_ids),
        remaining=len(all_ids) - start - len(shown_ids),
        stale_after_seconds=stale_after_seconds(),
        generated_at=now,
    )


def worker_totals(*, now: datetime | None = None) -> WorkerTotals:
    """Sums over every known or configured worker, for the operator page."""

    overview = worker_overview(limit=None, now=now)
    rows = overview.rows
    return WorkerTotals(
        workers=overview.total,
        enabled=sum(1 for row in rows if row.enabled),
        disabled=sum(1 for row in rows if not row.enabled),
        stale=sum(1 for row in rows if row.status in {STATUS_STALE, STATUS_NEVER_SEEN}),
        running=sum(row.running for row in rows),
        succeeded_24h=sum(row.succeeded_24h for row in rows),
        failed_24h=sum(row.failed_24h for row in rows),
    )


def active_lease_count(worker_id: str, *, now: datetime) -> int:
    return Job.objects.filter(
        execution_mode=Job.ExecutionMode.REMOTE_PULL,
        state=Job.State.RUNNING,
        assigned_worker_id=worker_id,
        lease_expires_at__gt=now,
    ).count()


def set_worker_enabled(worker_id: str, *, enabled: bool) -> ToggleResult:
    """Enable or disable a worker idempotently.

    Disabling only blocks new worker heartbeats and claims (HTTP 403). Leases the
    worker already holds stay valid: it may still heartbeat, complete or fail
    those jobs until they finish or the lease expires.
    """

    known = Worker.objects.filter(worker_id=worker_id).exists()
    if not known and worker_id not in configured_worker_ids():
        raise UnknownWorkerError(worker_id)
    now = timezone.now()
    changed = (
        Worker.objects.filter(worker_id=worker_id, enabled=not enabled).update(
            enabled=enabled, updated_at=now
        )
        == 1
    )
    row_exists = True
    if not changed and not enabled:
        # A configured worker that never sent a heartbeat: store it disabled so its
        # first heartbeat or claim is rejected.
        _worker, changed = Worker.objects.get_or_create(
            worker_id=worker_id, defaults={"enabled": False}
        )
        if not changed:
            changed = (
                Worker.objects.filter(worker_id=worker_id, enabled=True).update(
                    enabled=False, updated_at=now
                )
                == 1
            )
    elif not changed:
        row_exists = Worker.objects.filter(worker_id=worker_id).exists()
    return ToggleResult(
        worker_id=worker_id,
        enabled=enabled,
        changed=changed,
        row_exists=row_exists,
        token_configured=worker_id in configured_worker_ids(),
        running=active_lease_count(worker_id, now=timezone.now()),
    )
