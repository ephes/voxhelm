"""A store that is away when a local job has finished its result."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from boto3.exceptions import S3UploadFailedError
from botocore.exceptions import ClientError, EndpointConnectionError

from jobs import local_artifacts
from jobs.artifacts import get_artifact_store
from jobs.models import Job, JobArtifact
from transcriptions.errors import ApiError


def store_answer(status: int) -> ClientError:
    return ClientError({"ResponseMetadata": {"HTTPStatusCode": status}}, "PutObject")


def failed_upload(status: int) -> S3UploadFailedError:
    """What boto3's ``upload_file`` makes of the store's answer."""
    try:
        try:
            raise store_answer(status)
        except ClientError as exc:
            raise S3UploadFailedError("Failed to upload") from exc
    except S3UploadFailedError as exc:
        return exc


UNREACHABLE = EndpointConnectionError(endpoint_url="http://store.invalid")


@pytest.fixture
def pauses(monkeypatch) -> list[float]:
    recorded: list[float] = []
    monkeypatch.setattr(local_artifacts, "sleep", recorded.append)
    return recorded


def publish(monkeypatch, tmp_path: Path, errors: list[Exception], **job: Any) -> Job:
    store = get_artifact_store()
    put_file = store.put_file

    def flaky_put_file(**kwargs: Any) -> Any:
        if errors:
            raise errors.pop(0)
        return put_file(**kwargs)

    monkeypatch.setattr(store, "put_file", flaky_put_file)
    speech = tmp_path / "speech.mp3"
    speech.write_bytes(b"finished speech")
    created = Job.objects.create(
        producer="archive",
        job_type=Job.JobType.SYNTHESIZE,
        lane=Job.Lane.BATCH,
        input_data={},
        **job,
    )
    local_artifacts.replace_artifact(
        job=created,
        name="speech.mp3",
        kind=JobArtifact.Kind.SPEECH_MP3,
        format_name="mp3",
        content_type="audio/mpeg",
        source_path=speech,
        exposed=True,
    )
    return created


@pytest.mark.django_db
def test_short_outage_keeps_the_finished_result_of_a_background_job(monkeypatch, tmp_path, pauses):
    job = publish(monkeypatch, tmp_path, [UNREACHABLE, failed_upload(503), store_answer(500)])

    assert pauses == [1, 5, 15]
    artifact = job.artifacts.get()
    assert get_artifact_store().read_bytes(key=artifact.storage_key) == b"finished speech"


@pytest.mark.django_db
def test_a_long_outage_still_fails_the_job(monkeypatch, tmp_path, pauses):
    with pytest.raises(S3UploadFailedError):
        publish(monkeypatch, tmp_path, [failed_upload(503) for _ in range(6)])
    assert pauses == [1, 5, 15, 30, 60]
    assert not JobArtifact.objects.exists()


@pytest.mark.django_db
@pytest.mark.parametrize("error", [store_answer(403), failed_upload(403), OSError("disk full")])
def test_a_refused_upload_is_not_repeated(monkeypatch, tmp_path, pauses, error):
    with pytest.raises(type(error)):
        publish(monkeypatch, tmp_path, [error])
    assert pauses == []


@pytest.mark.django_db
def test_the_operator_console_gets_an_error_it_can_show_at_once(monkeypatch, tmp_path, pauses):
    with pytest.raises(ApiError, match="store cannot be reached") as excinfo:
        publish(monkeypatch, tmp_path, [UNREACHABLE], dispatch_mode=Job.DispatchMode.SYNC)
    assert excinfo.value.status == 503
    assert pauses == []
