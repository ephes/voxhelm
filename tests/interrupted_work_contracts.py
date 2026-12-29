"""Killed local workers and servers, with real processes and a synthetic SQLite file."""

from __future__ import annotations

import asyncio
import json
import multiprocessing
import sys

from tests.process_contracts import await_step, create_database, initialize

SUBMISSION = {
    "job_type": "synthesize",
    "priority": "normal",
    "lane": "batch",
    "backend": "auto",
    "model": "auto",
    "language": "en",
    "input": {"kind": "text", "text": "synthetic text"},
    "output": {"formats": ["wav"]},
    "task_ref": "article-1",
}


def configure(root):
    initialize(root)
    from django.conf import settings

    settings.VOXHELM_BEARER_TOKENS = {"archive": "test-token"}
    settings.ALLOWED_HOSTS = ["*"]


def run_worker(*, batch):
    from django.core.management import call_command

    call_command("db_worker", interval=0.05, startup_delay=False, reload=False, batch=batch)


def parked_worker(root, started):
    configure(root)
    from jobs import local_execution

    def park(*args, **kwargs):
        started.set()
        multiprocessing.Event().wait(60)

    local_execution.synthesize_text = park
    run_worker(batch=False)


def submit():
    from django.test import Client

    response = Client().post(
        "/v1/jobs",
        data=json.dumps(SUBMISSION),
        content_type="application/json",
        HTTP_AUTHORIZATION="Bearer test-token",
    )
    return response.status_code, response.json()


def worker_scenario(root):
    create_database(root)
    configure(root)
    from django_tasks_db.models import DBTaskResult

    from jobs.models import Job

    status, first = submit()
    assert status == 201
    ctx = multiprocessing.get_context("spawn")
    # The second worker finds the job of the first and starts it once more.
    for attempt in (1, 2):
        started = ctx.Event()
        worker = ctx.Process(target=parked_worker, args=(root, started))
        try:
            worker.start()
            await_step(started, [worker], "the worker did not start the job")
            if attempt == 2:
                # Another worker must not touch the job of a live one. This process then
                # counts as a live worker until it ends, so not earlier.
                run_worker(batch=True)
            assert Job.objects.get().state == "running", "live job was settled"
        finally:
            worker.kill()  # no Python cleanup, as after a crash
            worker.join(10)
    assert len(DBTaskResult.objects.get().worker_ids) == 2

    run_worker(batch=True)
    job = Job.objects.get(pk=first["id"])
    assert (job.state, bool(job.finished_at)) == ("failed", True), "job stayed running"
    assert "interrupted" in job.error_detail
    task = DBTaskResult.objects.get()
    assert task.status == "FAILED"
    assert task.task_result.errors[0].exception_class.__name__ == "LocalWorkInterrupted"
    status, second = submit()
    assert status == 201 and second["id"] != first["id"], "resubmission returned the dead job"


def server(root, started):
    configure(root)
    asyncio.run(serve(started, multiprocessing.Event()))


async def serve(started=None, park=None):
    from config.asgi import application

    sent: list[str] = []

    async def receive():
        if not sent:
            return {"type": "lifespan.startup"}
        if started is not None:
            started.set()
            park.wait(60)
        return {"type": "lifespan.shutdown"}

    async def send(message):
        sent.append(message["type"])

    await application({"type": "lifespan"}, receive, send)
    assert sent == ["lifespan.startup.complete", "lifespan.shutdown.complete"]


def server_scenario(root):
    create_database(root)
    configure(root)
    from jobs.models import Job

    direct = {
        "producer": "operator",
        "job_type": "transcribe",
        "dispatch_mode": "sync",
        "input_data": {"kind": "upload"},
        "state": "running",
    }
    ctx = multiprocessing.get_context("spawn")
    started = ctx.Event()
    first = ctx.Process(target=server, args=(root, started))
    try:
        first.start()
        await_step(started, [first], "the server did not start")
        job = Job.objects.create(**direct)
        asyncio.run(serve())
        job.refresh_from_db()
        assert job.state == "running", "live transcription was failed"
    finally:
        first.kill()
        first.join(10)
    # Only direct transcriptions belong to the server.
    remote = Job.objects.create(**{**direct, "execution_mode": "remote_pull"})
    batch = Job.objects.create(**{**direct, "dispatch_mode": "batch", "django_task_id": "task"})
    asyncio.run(serve())
    job.refresh_from_db()
    assert (job.state, bool(job.finished_at)) == ("failed", True)
    assert "interrupted" in job.error_detail
    for other in (remote, batch):
        other.refresh_from_db()
        assert other.state == "running"


if __name__ == "__main__":
    {"worker": worker_scenario, "server": server_scenario}[sys.argv[2]](sys.argv[1])
