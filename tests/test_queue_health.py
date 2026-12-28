from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from jobs.models import Job
from jobs.queue_health import queue_health

NOW = datetime(2026, 12, 28, 12, 0, tzinfo=UTC)
REMOTE = Job.ExecutionMode.REMOTE_PULL
LOCAL = Job.ExecutionMode.DJANGO_TASKS


def hours_ago(hours):
    return None if hours is None else NOW - timedelta(hours=hours)


def add_job(
    mode,
    state,
    *,
    created=24,
    queued=None,
    started=None,
    finished=None,
    lease=None,
    heartbeat=None,
    dispatch=Job.DispatchMode.BATCH,
):
    job = Job.objects.create(
        producer="synthetic",
        job_type="transcribe",
        execution_mode=mode,
        dispatch_mode=dispatch,
        state=state,
        input_data={},
        started_at=hours_ago(started),
        finished_at=hours_ago(finished),
        lease_expires_at=hours_ago(lease),
        last_worker_heartbeat_at=hours_ago(heartbeat),
    )
    Job.objects.filter(pk=job.pk).update(
        created_at=hours_ago(created),
        updated_at=hours_ago(created if queued is None else queued),
    )


def hours():
    health = queue_health(NOW)
    return (
        health["waiting"],
        health["oldest_waiting_seconds"] / 3600,
        health["stalled_seconds"] / 3600,
    )


@pytest.mark.django_db
def test_finished_jobs_leave_an_empty_queue(client):
    for state in ("succeeded", "failed", "canceled", "expired"):
        add_job(REMOTE, state, started=20, finished=19)

    assert client.get("/v1/health").json() == {
        "status": "ok",
        "queue": {"waiting": 0, "oldest_waiting_seconds": 0, "stalled_seconds": 0},
    }


@pytest.mark.django_db
def test_queue_without_a_worker_stalls(client):
    add_job(REMOTE, "succeeded", started=20, finished=19)
    add_job(REMOTE, "queued", created=5)
    add_job(REMOTE, "queued", created=3)

    assert hours() == (2, 5, 5)


@pytest.mark.django_db
def test_long_queue_that_is_worked_through_does_not_stall():
    add_job(REMOTE, "queued", created=9)
    add_job(REMOTE, "succeeded", started=2, finished=1)
    add_job(REMOTE, "running", started=0.5, lease=-0.5)

    assert hours() == (1, 9, 0.5)


@pytest.mark.django_db
def test_one_long_or_repeated_attempt_does_not_stall_the_queue_behind_it():
    # A further attempt keeps the first started_at.
    add_job(REMOTE, "running", started=8, heartbeat=0, lease=-0.25)
    add_job(REMOTE, "queued", created=9)

    assert hours() == (1, 9, 0)


@pytest.mark.django_db
def test_synchronous_work_does_not_hide_a_standing_batch_worker():
    add_job(LOCAL, "queued", created=5)
    add_job(LOCAL, "succeeded", started=1, finished=0.5, dispatch=Job.DispatchMode.SYNC)

    assert hours() == (1, 5, 5)


@pytest.mark.django_db
def test_requeued_job_waits_since_it_went_back():
    add_job(REMOTE, "queued", created=24, queued=1, started=23)

    assert hours() == (1, 1, 1)


@pytest.mark.django_db
def test_remote_job_waits_again_once_its_lease_has_expired():
    # A leased job is its worker's business; the worker's Mac may have gone to sleep.
    add_job(REMOTE, "running", started=6, lease=-0.25)
    assert hours() == (0, 0, 0)

    Job.objects.update(lease_expires_at=hours_ago(4))
    assert hours() == (1, 4, 4)


@pytest.mark.django_db
def test_hanging_local_job_stalls_although_the_remote_queue_moves():
    add_job(LOCAL, "running", started=4)
    add_job(LOCAL, "queued", created=3)
    add_job(REMOTE, "succeeded", started=0.5, finished=0)

    assert hours() == (1, 3, 4)
