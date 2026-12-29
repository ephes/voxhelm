from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from django.utils import timezone
from django_tasks.base import TaskResultStatus
from django_tasks_db.models import DBTaskResult

from jobs import job_state, local_artifacts, local_execution, recovery
from jobs.artifacts import FilesystemArtifactStore, get_artifact_store
from jobs.media import DownloadedMedia
from jobs.models import Job, JobArtifact, PendingArtifactDeletion, StagedMedia
from jobs.tasks import run_synthesis_job
from synthesis.service import SynthesisResult
from tests.test_remote_process_contracts import run_contract
from tests.test_remote_worker_cli import sample_transcription_result


def make_job(**kwargs):
    return Job.objects.create(producer="synthetic", job_type="transcribe", input_data={}, **kwargs)


@pytest.mark.django_db
@pytest.mark.parametrize("state", ["running", "succeeded", "failed", "canceled", "expired"])
@pytest.mark.parametrize(
    "executor", [local_execution.execute_transcription_job, local_execution.execute_synthesis_job]
)
def test_duplicate_local_task_does_not_restart_or_fail(state, executor):
    finished = timezone.now()
    job = make_job(
        state=state, django_task_id="expected-task", result_text="keep", finished_at=finished
    )
    result = executor(job_id=str(job.id), task_result_id="stale-task")
    job.refresh_from_db()
    assert result["execution"] == "not_claimed"
    assert (job.state, job.result_text, job.finished_at, job.django_task_id) == (
        state,
        "keep",
        finished,
        "expected-task",
    )


@pytest.mark.django_db
def test_queued_job_rejects_other_task_identity():
    job = make_job(django_task_id="expected")
    assert job_state.initialize_running_job(job_id=str(job.id), task_result_id="other") is None
    job.refresh_from_db()
    assert job.state == "queued"
    assert job.django_task_id == "expected"


@pytest.mark.django_db
def test_local_reentrant_invocation_runs_inference_and_input_once(monkeypatch, tmp_path):
    job = make_job(django_task_id="expected", output_data={"formats": ["text"]})
    media = tmp_path / "synthetic.mp3"
    media.write_bytes(b"synthetic media")
    prepared, inferred, consumed = [], [], []
    staged = SimpleNamespace()

    def prepare(**kwargs):
        prepared.append(True)
        return DownloadedMedia(
            path=media, content_type="audio/mpeg", source_name="synthetic.mp3"
        ), staged

    def infer(*args, **kwargs):
        inferred.append(True)
        if len(inferred) == 1:
            duplicate = local_execution.execute_transcription_job(
                job_id=str(job.id), task_result_id="expected"
            )
            assert duplicate["execution"] == "not_claimed"
        return sample_transcription_result()

    monkeypatch.setattr(local_execution, "prepare_transcription_input_media", prepare)
    monkeypatch.setattr(
        local_execution, "delete_staged_media", lambda **kwargs: consumed.append(True)
    )
    monkeypatch.setattr(local_execution, "transcribe_audio", infer)
    local_execution.execute_transcription_job(job_id=str(job.id), task_result_id="expected")
    job.refresh_from_db()
    assert job.state == "succeeded"
    assert prepared == inferred == consumed == [True]
    assert not media.exists()
    assert job.artifacts.filter(exposed=True).count() == 1


@pytest.mark.django_db
@pytest.mark.parametrize("job_type", [Job.JobType.TRANSCRIBE, Job.JobType.SYNTHESIZE])
@pytest.mark.parametrize("retire", ["cancel", "delete"])
def test_local_task_returns_no_receipt_after_claim_is_retired(
    monkeypatch, tmp_path, job_type, retire
):
    job = Job.objects.create(
        producer="synthetic",
        job_type=job_type,
        input_data={"text": "Synthetic speech"},
        output_data={"formats": ["text" if job_type == Job.JobType.TRANSCRIBE else "wav"]},
    )
    job_id = str(job.id)
    media = tmp_path / "synthetic.wav"
    media.write_bytes(b"synthetic media")

    if job_type == Job.JobType.TRANSCRIBE:
        execute = local_execution.execute_transcription_job
        monkeypatch.setattr(
            local_execution,
            "prepare_transcription_input_media",
            lambda **kwargs: (DownloadedMedia(path=media, content_type="audio/wav"), None),
        )
        monkeypatch.setattr(
            local_execution, "transcribe_audio", lambda *args: sample_transcription_result()
        )
    else:
        execute = local_execution.execute_synthesis_job
        monkeypatch.setattr(
            local_execution,
            "synthesize_text",
            lambda *args: SynthesisResult(media, "fake", "fake", "test", "en", 16000, 2, 1, 1.0),
        )

    publish_success = job_state.mark_job_succeeded

    def retire_before_update(**kwargs):
        running = Job.objects.filter(pk=job_id, state=Job.State.RUNNING)
        assert running.exists()
        if retire == "cancel":
            running.update(state=Job.State.CANCELED, result_metadata={"keep": True})
        else:
            running.delete()
        return publish_success(**kwargs)

    monkeypatch.setattr(local_execution, "mark_job_succeeded", retire_before_update)
    receipt = execute(job_id=job_id, task_result_id="expected")
    assert receipt == {"job_id": job_id, "execution": "not_claimed"}
    if retire == "cancel":
        job.refresh_from_db()
        assert job.state == Job.State.CANCELED
        assert job.result_metadata == {"keep": True}
        assert job.result_text == ""
    else:
        assert not Job.objects.filter(pk=job_id).exists()
    assert not media.exists()


@pytest.mark.django_db
@pytest.mark.parametrize("outcome", ["success", "inference_failure", "input_failure"])
def test_local_transcription_cleanup_preserves_outcome(monkeypatch, tmp_path, caplog, outcome):
    job = make_job(django_task_id="expected", output_data={"formats": ["text"]})
    source = tmp_path / "synthetic.mp4"
    extracted = tmp_path / "extracted.wav"
    source.write_bytes(b"synthetic video")
    extracted.write_bytes(b"synthetic audio")
    staged = SimpleNamespace()
    cleanup_order = []
    primary = RuntimeError("synthetic primary failure")
    unlink = Path.unlink

    def unlink_with_failure(path, *, missing_ok=False):
        if path == source:
            cleanup_order.append("input")
            raise PermissionError("private input path")
        if path == extracted:
            cleanup_order.append("extracted")
        return unlink(path, missing_ok=missing_ok)

    def retire_staged(*, staged, missing_ok):
        cleanup_order.append("staged")

    def fail_input(**kwargs):
        raise primary

    def infer(*args):
        if outcome == "inference_failure":
            raise primary
        return sample_transcription_result()

    def execute():
        return local_execution.execute_transcription_job(
            job_id=str(job.id), task_result_id="expected"
        )

    monkeypatch.setattr(Path, "unlink", unlink_with_failure)
    monkeypatch.setattr(
        local_execution,
        "prepare_transcription_input_media",
        lambda **kwargs: (
            DownloadedMedia(path=source, content_type="video/mp4"),
            staged if outcome == "input_failure" else None,
        ),
    )
    monkeypatch.setattr(local_execution, "extract_audio_from_video", lambda **kwargs: extracted)
    monkeypatch.setattr(local_execution, "delete_staged_media", retire_staged)
    monkeypatch.setattr(local_execution, "transcribe_audio", infer)

    if outcome == "input_failure":
        monkeypatch.setattr(local_execution, "store_job_input_artifact", fail_input)
    if outcome == "success":
        receipt = execute()
        job.refresh_from_db()
        assert job.state == Job.State.SUCCEEDED
        assert receipt == {
            "job_id": str(job.id),
            "text": job.result_text,
            "metadata": job.result_metadata,
        }
    else:
        with pytest.raises(RuntimeError) as exc_info:
            execute()
        assert exc_info.value is primary
        job.refresh_from_db()
        assert job.state == Job.State.FAILED
        assert job.error_detail == str(primary)

    if outcome == "input_failure":
        assert cleanup_order == ["input", "staged"]
    else:
        assert cleanup_order == ["input", "extracted"]
        assert not extracted.exists()
    assert "Local transcription cleanup failed for input media." in caplog.messages
    assert "private input path" not in caplog.text


@pytest.mark.django_db
@pytest.mark.parametrize("finish", ["success", "failure"])
def test_stale_local_task_cannot_publish_terminal_state(finish):
    job = make_job(state="running", django_task_id="old-task")
    Job.objects.filter(pk=job.pk).update(django_task_id="new-task", result_text="keep")
    if finish == "success":
        assert not job_state.mark_job_succeeded(
            job=job, metadata={"stale": True}, result_text="stale"
        )
    else:
        job_state.mark_job_failed(job=job, exc=ValueError("stale"))
    job.refresh_from_db()
    assert (job.state, job.django_task_id, job.result_text, job.finished_at) == (
        "running",
        "new-task",
        "keep",
        None,
    )


@pytest.mark.django_db
def test_committed_success_survives_running_backend(monkeypatch):
    job = make_job(state="running", django_task_id="expected")
    stale = Job.objects.get(pk=job.pk)
    assert job_state.mark_job_succeeded(job=job, metadata={"keep": True}, result_text="keep")
    job.refresh_from_db()
    monkeypatch.setattr(
        job_state,
        "default_task_backend",
        SimpleNamespace(
            supports_get_result=True,
            get_result=lambda _: SimpleNamespace(
                status=TaskResultStatus.RUNNING, started_at=None, finished_at=None, errors=[]
            ),
        ),
    )
    job_state.reconcile_job_state(stale)
    assert stale.state == "succeeded"
    assert stale.result_metadata == {"keep": True}
    assert stale.result_text == "keep"
    assert stale.finished_at == job.finished_at


@pytest.mark.django_db
@pytest.mark.parametrize("change", ["completion", "identity"])
def test_reconciliation_cannot_overwrite_newer_database_state(monkeypatch, change):
    job = make_job(state="running", django_task_id="expected")

    def backend_result(task_id):
        if change == "completion":
            Job.objects.filter(pk=job.pk).update(
                state="succeeded", result_text="keep", finished_at=timezone.now()
            )
        else:
            Job.objects.filter(pk=job.pk).update(django_task_id="new-task")
        return SimpleNamespace(
            status=TaskResultStatus.FAILED, started_at=None, finished_at=timezone.now(), errors=[]
        )

    monkeypatch.setattr(
        job_state,
        "default_task_backend",
        SimpleNamespace(supports_get_result=True, get_result=backend_result),
    )
    job_state.reconcile_job_state(job)
    assert job.state == ("succeeded" if change == "completion" else "running")
    assert job.django_task_id == ("expected" if change == "completion" else "new-task")


@pytest.mark.django_db
def test_backend_failure_resolves_unfinished_job(monkeypatch):
    job = make_job(state="running", django_task_id="expected")
    finished = timezone.now()
    monkeypatch.setattr(
        job_state,
        "default_task_backend",
        SimpleNamespace(
            supports_get_result=True,
            get_result=lambda _: SimpleNamespace(
                status=TaskResultStatus.FAILED, started_at=None, finished_at=finished, errors=[]
            ),
        ),
    )
    job_state.reconcile_job_state(job)
    assert job.state == "failed"
    assert job.finished_at == finished


def publish(job, payload=b"OLD", source_path=None):
    kwargs = dict(
        job=job,
        name="transcript.txt",
        kind="transcript_text",
        format_name="text",
        content_type="text/plain",
        exposed=True,
    )
    if source_path is not None:
        return local_artifacts.replace_artifact(**kwargs, source_path=source_path)
    return local_artifacts.replace_artifact(**kwargs, payload=payload)


@pytest.mark.django_db(transaction=True)
@pytest.mark.parametrize("file_upload", [False, True])
def test_artifact_database_failure_preserves_old_row_and_bytes(monkeypatch, tmp_path, file_upload):
    job = make_job()
    original = publish(job)
    original_key = original.storage_key
    source = tmp_path / "new.txt"
    source.write_bytes(b"NEW")
    called = []

    def fail(**kwargs):
        called.append(True)
        raise RuntimeError("synthetic metadata failure")

    monkeypatch.setattr(JobArtifact.objects, "update_or_create", fail)
    with pytest.raises(RuntimeError, match="metadata failure"):
        publish(job, payload=b"NEW", source_path=source if file_upload else None)
    assert called == [True]
    original.refresh_from_db()
    assert original.storage_key == original_key
    store = get_artifact_store()
    assert store.read_bytes(key=original_key) == b"OLD"
    assert store.list_keys(prefix="voxhelm/jobs/") == [original_key]
    assert not PendingArtifactDeletion.objects.exists()


@pytest.mark.django_db(transaction=True)
def test_successful_replacement_removes_only_unreferenced_previous_object():
    job = make_job()
    old = publish(job)
    old_key = old.storage_key
    new = publish(job, b"NEW")
    store = get_artifact_store()
    assert new.storage_key != old_key
    assert store.read_bytes(key=new.storage_key) == b"NEW"
    assert store.list_keys(prefix="voxhelm/jobs/") == [new.storage_key]
    # Shared references preserve the older allocation.
    other = make_job()
    shared = JobArtifact.objects.get(pk=new.pk)
    shared.pk = None
    shared.job = other
    shared.save()
    last = publish(job, b"LAST")
    assert store.read_bytes(key=new.storage_key) == b"NEW"
    assert store.read_bytes(key=last.storage_key) == b"LAST"


@pytest.mark.django_db(transaction=True)
def test_stale_publication_cleans_only_its_allocation():
    job = make_job(state="running", django_task_id="old")
    old = publish(job)
    Job.objects.filter(pk=job.pk).update(django_task_id="new")
    with pytest.raises(RuntimeError, match="no longer owns"):
        publish(job, b"STALE")
    old.refresh_from_db()
    assert get_artifact_store().read_bytes(key=old.storage_key) == b"OLD"
    assert get_artifact_store().list_keys(prefix="voxhelm/jobs/") == [old.storage_key]


@pytest.mark.django_db
def test_running_backend_cannot_consume_execution_claim(monkeypatch):
    job = make_job(django_task_id="expected")
    monkeypatch.setattr(
        job_state,
        "default_task_backend",
        SimpleNamespace(
            supports_get_result=True,
            get_result=lambda _: SimpleNamespace(
                status=TaskResultStatus.RUNNING,
                started_at=timezone.now(),
                finished_at=None,
                errors=[],
            ),
        ),
    )
    job_state.reconcile_job_state(job)
    claimed = job_state.initialize_running_job(job_id=str(job.id), task_result_id="expected")
    assert claimed is not None
    assert claimed.state == "running"


@pytest.mark.django_db(transaction=True)
def test_failed_cleanup_retries_against_recorded_store(settings, monkeypatch, tmp_path):
    from jobs.retention import drain_pending_artifact_deletions

    job = make_job()
    old = publish(job)
    # Legacy rows used an empty identity to mean the active store. Pin it now.
    old.storage_identity = {}
    old.save(update_fields=["storage_identity"])
    old_key = old.storage_key
    store = get_artifact_store()
    old_root = settings.VOXHELM_ARTIFACT_ROOT

    def fail_delete(self, **kwargs):
        raise OSError("synthetic deletion failure")

    with monkeypatch.context() as patch:
        patch.setattr(FilesystemArtifactStore, "delete", fail_delete)
        new = publish(job, b"NEW")
    assert PendingArtifactDeletion.objects.filter(storage_key=old_key).exists()
    assert store.read_bytes(key=old_key) == b"OLD"
    settings.VOXHELM_ARTIFACT_ROOT = tmp_path / "other-store"
    get_artifact_store.cache_clear()
    assert drain_pending_artifact_deletions() == {"resolved": 1, "refused": 0, "failed": 0}
    assert not (old_root / old_key).exists()
    assert (old_root / new.storage_key).read_bytes() == b"NEW"


@pytest.mark.parametrize("scenario", ["worker", "server"])
def test_killed_process_does_not_leave_its_jobs_running(tmp_path, scenario):
    run_contract(tmp_path, "tests.interrupted_work_contracts", scenario)


@pytest.mark.django_db
@pytest.mark.parametrize(
    ("input_data", "staged", "workers", "state"),
    [
        ({"kind": "url", "url": "https://example.org/a.mp3"}, False, 1, "queued"),
        ({"kind": "upload"}, True, 1, "queued"),
        ({"kind": "upload"}, False, 1, "failed"),
        ({"kind": "url", "url": "https://example.org/a.mp3"}, False, 2, "failed"),
    ],
)
def test_interrupted_job_starts_over_once_while_its_input_exists(
    input_data, staged, workers, state
):
    job = Job.objects.create(producer="synthetic", job_type="transcribe", input_data=input_data)
    if staged:
        StagedMedia.objects.create(
            producer="synthetic", claimed_by_job=job, expires_at=timezone.now()
        )
    task_id = str(run_synthesis_job.enqueue(str(job.id)).id)
    task = DBTaskResult.objects.get()
    for number in range(workers):
        task.claim(f"dead-worker-{number}")
    assert job_state.initialize_running_job(job_id=str(job.id), task_result_id=task_id)

    assert recovery.settle_interrupted_tasks(backend_name="default", queue_names=["*"]) == 1

    job.refresh_from_db()
    assert job.state == state
    waiting = DBTaskResult.objects.ready()
    if state == "failed":
        assert job.finished_at and "interrupted" in job.error_detail
        assert DBTaskResult.objects.get().status == "FAILED"
        return
    # A client that polls meanwhile sees a waiting job, and the same task may run it.
    assert str(waiting.get().id) == job.django_task_id
    assert (job.started_at, job_state.serialize_job(job)["state"]) == (None, "queued")
    assert job_state.initialize_running_job(job_id=str(job.id), task_result_id=task_id)


def test_failed_recovery_does_not_keep_a_process_from_starting(monkeypatch, tmp_path, caplog):
    monkeypatch.setitem(recovery.connection.settings_dict, "NAME", tmp_path / "db.sqlite3")
    monkeypatch.setattr(recovery, "_role_locks", {})

    def fail():
        raise RuntimeError("synthetic recovery failure")

    recovery.recover_unless_role_is_alive("synthetic", fail)
    assert "Could not recover interrupted local work of role synthetic." in caplog.text
