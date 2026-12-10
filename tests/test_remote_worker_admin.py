from __future__ import annotations

import json
from datetime import timedelta
from io import StringIO

import pytest
from django.contrib.auth import get_user_model
from django.core.management import call_command
from django.core.management.base import CommandError
from django.utils import timezone

from jobs.models import Job, Worker
from jobs.worker_admin import worker_overview, worker_totals
from tests.test_remote_workers import (
    claim_one,
    enable_remote_workers,
    plain_capabilities,
    store_manifest_artifacts,
    submit_remote_job,
    transcript_manifest,
    worker_headers,
)


def run(*args: str) -> str:
    out = StringIO()
    call_command("remote_workers", *args, stdout=out)
    return out.getvalue()


def remote_job(worker_id: str, state: str, **fields) -> Job:
    return Job.objects.create(
        producer="archive",
        job_type=Job.JobType.TRANSCRIBE,
        execution_mode=Job.ExecutionMode.REMOTE_PULL,
        input_data={"kind": "url", "url": "https://media.example.com/a.mp3"},
        state=state,
        assigned_worker_id=worker_id,
        **fields,
    )


def worker_heartbeat(client, worker_id: str = "atlas"):
    return client.post(
        "/v1/internal/workers/heartbeat",
        data=json.dumps({"worker_id": worker_id, "capabilities": plain_capabilities()}),
        content_type="application/json",
        **worker_headers(f"{worker_id}-token"),
    )


@pytest.mark.django_db
def test_list_shows_status_leases_and_recent_outcomes_without_tokens(settings):
    enable_remote_workers(settings)
    settings.VOXHELM_REMOTE_WORKER_BALANCE_PEER_FRESH_SECONDS = 30
    now = timezone.now()
    Worker.objects.create(worker_id="atlas", hostname="atlas.lan", concurrency=2, last_seen_at=now)
    Worker.objects.create(
        worker_id="retired",
        hostname="evil\x1b[2Jhost",
        enabled=False,
        last_seen_at=now - timedelta(days=3),
    )
    Worker.objects.create(worker_id="stale", last_seen_at=now - timedelta(seconds=90))
    remote_job("atlas", Job.State.RUNNING, lease_expires_at=now + timedelta(minutes=5))
    remote_job("atlas", Job.State.RUNNING, lease_expires_at=now - timedelta(minutes=1))
    remote_job("atlas", Job.State.SUCCEEDED, finished_at=now - timedelta(hours=1))
    remote_job("atlas", Job.State.FAILED, finished_at=now - timedelta(hours=2))
    remote_job("atlas", Job.State.FAILED, finished_at=now - timedelta(hours=30))
    remote_job("stale", Job.State.FAILED, finished_at=now - timedelta(minutes=5))

    output = run("list")

    lines = output.splitlines()
    assert lines[0].startswith("Remote workers: 4 known or configured; stale after 30s")
    by_id = {line.split()[0]: line for line in lines[1:]}
    assert set(by_id) == {"atlas", "retired", "stale", "zephyr"}
    assert "status=busy" in by_id["atlas"]
    assert "running=1/2" in by_id["atlas"]
    assert "expired_leases=1" in by_id["atlas"]
    assert "succeeded_24h=1  failed_24h=1" in by_id["atlas"]
    assert "status=disabled  enabled=no" in by_id["retired"]
    assert "token=missing" in by_id["retired"]
    assert "last_seen=3d ago" in by_id["retired"]
    assert "status=stale" in by_id["stale"]
    assert "failed_24h=1" in by_id["stale"]
    assert "status=never-seen" in by_id["zephyr"]
    assert "last_seen=never" in by_id["zephyr"]
    assert "token=configured" in by_id["zephyr"]
    assert "\x1b" not in output
    assert "host='evil\\x1b[2Jhost'" in by_id["retired"]
    for token in settings.VOXHELM_WORKER_TOKENS.values():
        assert token not in output


@pytest.mark.django_db
def test_list_is_bounded(settings):
    enable_remote_workers(settings)

    output = run("list", "--limit", "1")

    assert output.splitlines()[1].startswith("atlas ")
    assert (
        "... 1 more. Continue with: python manage.py remote_workers list --limit 1 --after=atlas"
        in output
    )
    with pytest.raises(CommandError, match="between 1 and 1000"):
        run("list", "--limit", "0")
    with pytest.raises(ValueError, match="between 1 and 1000"):
        worker_overview(limit=1001)


@pytest.mark.django_db
def test_list_pages_follow_the_printed_cursor(settings):
    settings.VOXHELM_WORKER_TOKENS = {"a": "token-a", "d": "token-d"}
    Worker.objects.create(worker_id="a")
    marker = Worker.objects.create(worker_id="b%/ x")
    Worker.objects.create(worker_id="b%0")

    first = run("list", "--limit", "2").splitlines()
    assert first[0].startswith("Remote workers: 4 ")
    assert [line.split("  ")[0] for line in first[1:-1]] == ["a", marker.worker_id]
    assert first[-1].endswith("--limit 2 --after=b%25%2F%20x")
    marker.delete()
    second = run(*first[-1].split("remote_workers ")[1].split()).splitlines()
    assert second[0].startswith("Remote workers: 3 ")
    assert [line.split("  ")[0] for line in second[1:]] == ["b%0", "d"]
    assert run("list", "--after=d").splitlines()[-1] == "No workers after this cursor."


@pytest.mark.django_db
def test_overview_pages_partition_the_fleet(settings):
    settings.VOXHELM_WORKER_TOKENS = {"b": "token-b", "c": "token-c"}
    Worker.objects.create(worker_id="a")
    Worker.objects.create(worker_id="b")
    for after, expected, remaining in [(None, ["a", "b"], 1), ("b", ["c"], 0), ("c", [], 0)]:
        page = worker_overview(limit=2, after=after)
        assert [row.worker_id for row in page.rows] == expected
        assert (page.total, page.remaining) == (3, remaining)


@pytest.mark.django_db
def test_disabled_worker_gets_403_but_finishes_its_lease(client, settings):
    job = submit_remote_job(client, settings, task_ref="admin-disable-keeps-lease")
    claim = claim_one(client).json()["job"]

    output = run("disable", "atlas")

    assert "Worker atlas disabled." in output
    assert "Its worker heartbeats and claims get HTTP 403." in output
    assert "Running leases kept: 1." in output
    assert "Worker atlas was already disabled; nothing changed." in run("disable", "atlas")
    assert worker_heartbeat(client).status_code == 403
    assert claim_one(client).status_code == 403
    job_heartbeat = client.post(
        f"/v1/internal/work/{job.id}/heartbeat",
        data=json.dumps({"worker_id": "atlas", "lease_token": claim["lease_token"]}),
        content_type="application/json",
        **worker_headers(),
    )
    assert job_heartbeat.status_code == 200
    manifest = transcript_manifest(str(job.id), claim["attempt"])
    store_manifest_artifacts(settings, manifest)
    completion = client.post(
        f"/v1/internal/work/{job.id}/complete",
        data=json.dumps(
            {
                "worker_id": "atlas",
                "lease_token": claim["lease_token"],
                "result_text": "remote transcript",
                "result_metadata": {"backend": "whisper.cpp"},
                "artifacts": manifest,
            }
        ),
        content_type="application/json",
        **worker_headers(),
    )
    assert completion.status_code == 200
    assert completion.json()["state"] == "succeeded"

    assert "Worker atlas enabled" in run("enable", "atlas")
    assert "Worker atlas was already enabled; nothing changed." in run("enable", "atlas")
    assert worker_heartbeat(client).status_code == 200


@pytest.mark.django_db
def test_disable_configured_worker_before_its_first_heartbeat(client, settings):
    enable_remote_workers(settings)

    assert "has not sent a heartbeat yet" in run("enable", "zephyr")
    assert not Worker.objects.filter(worker_id="zephyr").exists()
    output = run("disable", "zephyr")

    assert "Worker zephyr disabled" in output
    assert "Running leases kept: 0." in output
    assert Worker.objects.get(worker_id="zephyr").enabled is False
    assert worker_heartbeat(client, "zephyr").status_code == 403
    assert claim_one(client, worker_id="zephyr").status_code == 403


@pytest.mark.django_db
def test_unknown_worker_is_rejected(settings):
    enable_remote_workers(settings)

    for action in ("disable", "enable"):
        with pytest.raises(CommandError, match="Unknown worker typo"):
            run(action, "typo")
    assert not Worker.objects.filter(worker_id="typo").exists()


@pytest.mark.django_db
def test_operator_page_shows_worker_totals_to_superusers_only(client, settings):
    enable_remote_workers(settings)
    now = timezone.now()
    Worker.objects.create(worker_id="atlas", last_seen_at=now)
    Worker.objects.create(worker_id="zephyr", enabled=False)
    remote_job("atlas", Job.State.FAILED, finished_at=now)
    users = get_user_model().objects
    client.force_login(users.create_user(username="staff", is_staff=True))

    body = client.get("/").content.decode()

    assert "data-worker-totals" not in body
    client.force_login(users.create_superuser(username="root", password="x"))
    response = client.get("/")
    body = response.content.decode()
    assert "data-worker-totals" in body
    assert "2 known · 1 enabled · 1 disabled · 0 stale or never seen" in body
    assert "last 24 h: 0 succeeded, 1 failed" in body
    assert "atlas-token" not in body
    assert response.context["worker_totals"] == worker_totals()


@pytest.mark.django_db
def test_totals_cover_every_worker_regardless_of_the_list_cap(settings, monkeypatch):
    from jobs import worker_admin

    enable_remote_workers(settings)
    monkeypatch.setattr(worker_admin, "LIST_LIMIT_MAX", 1)
    now = timezone.now()
    Worker.objects.create(worker_id="zz-last", enabled=False)
    remote_job("zz-last", Job.State.FAILED, finished_at=now)
    remote_job("zz-last", Job.State.RUNNING, lease_expires_at=now + timedelta(minutes=5))

    totals = worker_totals()

    assert (totals.workers, totals.enabled, totals.disabled) == (3, 2, 1)
    assert (totals.running, totals.failed_24h) == (1, 1)


@pytest.mark.django_db
def test_worker_without_token_and_long_ids_are_reported_exactly(settings):
    enable_remote_workers(settings)
    long_a = "w" * 70 + "a"
    long_b = "w" * 70 + "b"
    settings.VOXHELM_WORKER_TOKENS = {long_a: "token-a", long_b: "token-b"}
    Worker.objects.create(worker_id="retired")

    output = run("disable", "retired")

    assert "Worker retired disabled." in output
    assert "has no token for retired: every request of this worker gets HTTP 401" in output
    assert "403" not in output
    enable_output = run("enable", "retired")
    assert "HTTP 401" in enable_output
    assert "claim jobs" not in enable_output
    listing = run("list")
    assert f"\n{long_a}  " in listing
    assert f"\n{long_b}  " in listing
    assert f"Worker {long_b} disabled" in run("disable", long_b)
    assert "has no token" not in run("enable", long_b)
