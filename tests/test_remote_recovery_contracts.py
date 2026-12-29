"""Durable cleanup recovery with synthetic storage and isolated SQLite."""

import pytest

from tests.test_remote_process_contracts import run_contract


@pytest.mark.parametrize("kind", ["prefix", "staged"])
def test_retention_retries_after_delete_before_commit_process_death(tmp_path, kind):
    run_contract(tmp_path, "tests.recovery_contracts", kind)


def test_identical_completion_retry_converges_after_staged_cleanup_failure(tmp_path):
    run_contract(tmp_path, "tests.recovery_contracts", "completion")


@pytest.mark.parametrize(
    "scenario,mutation,marker",
    [
        ("prefix", "ignore_references", "referenced canary removed"),
        ("staged", "skip_missing_staged", "staged ownership did not converge"),
        ("completion", "no_idempotent_completion", "identical completion retry refused"),
    ],
)
def test_recovery_oracles_detect_counterfactual_regressions(tmp_path, scenario, mutation, marker):
    with pytest.raises(AssertionError, match=marker):
        run_contract(tmp_path, "tests.recovery_contracts", scenario, mutation=mutation)


@pytest.mark.django_db
def test_worker_replay_after_lost_success_response(client, settings, monkeypatch):
    from jobs import worker_client
    from jobs.models import JobArtifact
    from tests.test_remote_worker_cli import RecordingClient
    from tests.test_remote_workers import (
        claim_one,
        store_manifest_artifacts,
        submit_remote_job,
        transcript_manifest,
        worker_headers,
    )

    job = submit_remote_job(client, settings, task_ref="lost-success-response")
    claim = claim_one(client).json()["job"]
    manifest = transcript_manifest(str(job.pk), claim["attempt"])
    store_manifest_artifacts(settings, manifest)
    worker = worker_client.WorkerClient(config=RecordingClient().config)
    committed = []

    def send(method, path, payload):
        response = client.post(
            path, data=payload, content_type="application/json", **worker_headers()
        )
        assert response.status_code == 200
        job.refresh_from_db()
        committed.append(
            (
                job.finished_at,
                job.result_metadata,
                list(JobArtifact.objects.filter(job=job).order_by("pk").values()),
            )
        )
        if len(committed) == 1:
            raise worker_client.WorkerTransportError("lost response")
        return response.status_code, response.json()

    monkeypatch.setattr(worker, "_request", send)
    pauses: list[float] = []
    monkeypatch.setattr(worker_client, "sleep", pauses.append)
    result = worker.complete_job(
        job_id=str(job.pk),
        lease_token=claim["lease_token"],
        result_text="transcript",
        result_metadata={"backend": "whisper.cpp", "processing_seconds": 1.5},
        artifacts=manifest,
    )
    assert result["state"] == "succeeded"
    assert pauses == [worker_client.COMPLETION_RETRY_DELAYS_SECONDS[0]]
    assert len(committed) == 2 and committed[0] == committed[1]
    assert committed[0][0] and len(committed[0][2]) == len(manifest)
