from __future__ import annotations

import errno
import re
import tempfile
from datetime import UTC, datetime, timedelta
from io import StringIO
from pathlib import Path
from typing import Any, cast
from uuid import UUID

import pytest
from asgiref.local import Local
from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.core.management import call_command
from django.core.management.base import CommandError
from django.db import connection
from django.db.models import QuerySet
from django.test import Client
from django.test.utils import CaptureQueriesContext
from django.utils import timezone
from django_tasks import task_backends

from jobs.artifacts import get_artifact_store
from jobs.media import DownloadedMedia
from jobs.models import Job, JobArtifact
from transcriptions.errors import TranscriptionError
from transcriptions.types import TranscribeParams, TranscriptionResult, TranscriptionSegment


class DummyBackend:
    def transcribe(self, audio_path: Path, params: TranscribeParams) -> TranscriptionResult:
        del audio_path, params
        return TranscriptionResult(
            text="Operator transcript",
            language="en",
            segments=[
                TranscriptionSegment(id=0, start=0.0, end=1.25, text="Operator"),
                TranscriptionSegment(id=1, start=1.25, end=2.5, text="transcript"),
            ],
        )


def configure_task_backend(settings, backend: str) -> None:
    settings.TASKS = {"default": {"BACKEND": backend}}
    handler = cast(Any, task_backends)
    connections = handler._connections
    handler._connections = Local(connections._thread_critical)


@pytest.mark.django_db
def test_root_renders_login_page_for_anonymous_user(client):
    response = client.get("/")

    assert response.status_code == 200
    body = response.content.decode()
    assert "Sign In" in body
    assert "Submit Transcript" not in body


@pytest.mark.django_db
def test_authenticated_root_renders_operator_home(client):
    user = get_user_model().objects.create_user(username="jochen", password="secret", is_staff=True)
    client.force_login(user)

    response = client.get("/")

    assert response.status_code == 200
    assert "Submit Transcript" in response.content.decode()


@pytest.mark.django_db
def test_login_succeeds_behind_https_proxy_with_csrf_checks(settings):
    host = "voxhelm.home.xn--wersdrfer-47a.de"
    settings.ALLOWED_HOSTS = [host, "testserver"]
    settings.CSRF_TRUSTED_ORIGINS = [f"https://{host}"]
    settings.SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")
    get_user_model().objects.create_user(username="jochen", password="secret", is_staff=True)
    client = Client(enforce_csrf_checks=True)

    response = client.get("/", HTTP_HOST=host, HTTP_X_FORWARDED_PROTO="https")

    assert response.status_code == 200
    csrf_token = response.cookies["csrftoken"].value

    response = client.post(
        "/",
        data={
            "username": "jochen",
            "password": "secret",
            "csrfmiddlewaretoken": csrf_token,
        },
        HTTP_HOST=host,
        HTTP_ORIGIN=f"https://{host}",
        HTTP_REFERER=f"https://{host}/",
        HTTP_X_FORWARDED_PROTO="https",
    )

    assert response.status_code == 302
    assert response.headers["Location"] == "/"


@pytest.mark.django_db
def test_uploaded_audio_submission_runs_sync_path(client, monkeypatch):
    user = get_user_model().objects.create_user(username="jochen", password="secret", is_staff=True)
    client.force_login(user)
    monkeypatch.setattr("transcriptions.routing.get_backend_service", lambda: DummyBackend())
    upload = SimpleUploadedFile("operator.mp3", b"mp3-bytes", content_type="audio/mpeg")

    response = client.post("/", data={"audio_file": upload, "video_url": " \t"}, follow=True)

    assert response.status_code == 200
    job = Job.objects.get(operator=user)
    assert response.redirect_chain == [(f"/?job={job.id}#selected-result", 302)]
    assert job.dispatch_mode == Job.DispatchMode.SYNC
    assert job.input_data["kind"] == "upload"
    body = response.content.decode()
    assert "Operator transcript" in body
    assert f"/transcripts/{job.id}/artifacts/by-name/transcript.dote.json" in body
    assert f"/transcripts/{job.id}/artifacts/by-name/transcript.podlove.json" in body


@pytest.mark.django_db
def test_operator_submission_redirects_without_reading_back_succeeded_job(client, monkeypatch):
    operator = get_user_model().objects.create_user(username="synthetic-operator", is_staff=True)
    client.force_login(operator)
    monkeypatch.setattr("transcriptions.routing.get_backend_service", lambda: DummyBackend())

    def fail_readback(self, *args, **kwargs):
        raise RuntimeError("Synthetic job readback failed.")

    monkeypatch.setattr(Job, "refresh_from_db", fail_readback)
    upload = SimpleUploadedFile("synthetic.mp3", b"mp3-bytes", "audio/mpeg")

    response = client.post("/", {"audio_file": upload}, follow=True)

    job = Job.objects.get(operator=operator)
    assert job.state == Job.State.SUCCEEDED
    assert response.redirect_chain == [(f"/?job={job.pk}#selected-result", 302)]
    assert "Operator transcript" in response.content.decode()
    assert f"/transcripts/{job.pk}/artifacts/by-name/transcript.txt" in response.content.decode()


@pytest.mark.django_db
def test_audio_url_submission_runs_sync_path(client, monkeypatch):
    user = get_user_model().objects.create_user(username="jochen", password="secret", is_staff=True)
    client.force_login(user)
    monkeypatch.setattr("transcriptions.routing.get_backend_service", lambda: DummyBackend())
    temp_file = Path(tempfile.NamedTemporaryFile(delete=False, suffix=".mp3").name)
    temp_file.write_bytes(b"mp3-bytes")

    def fake_download(*, source_url: str) -> Path:
        assert source_url == "https://media.example.com/episode.mp3"
        return temp_file

    monkeypatch.setattr("operators.views.download_allowed_url_to_tempfile", fake_download)

    response = client.post(
        "/",
        data={"audio_url": "https://media.example.com/episode.mp3"},
        follow=True,
    )

    assert response.status_code == 200
    job = Job.objects.get(operator=user)
    assert job.dispatch_mode == Job.DispatchMode.SYNC
    assert job.input_data["url"] == "https://media.example.com/episode.mp3"


@pytest.mark.django_db
@pytest.mark.parametrize("source", ["audio_url", "audio_file"])
@pytest.mark.parametrize("transcription_fails", [False, True])
def test_sync_submission_preserves_outcome_when_temp_cleanup_fails(
    client, monkeypatch, tmp_path, caplog, source, transcription_fails
):
    operator = get_user_model().objects.create_user(username="synthetic-operator", is_staff=True)
    client.force_login(operator)
    temp_audio = tmp_path / "synthetic.mp3"
    temp_audio.write_bytes(b"mp3-bytes")
    data: dict[str, str | SimpleUploadedFile]
    if source == "audio_url":
        data = {"audio_url": "https://media.example.test/synthetic.mp3"}
        monkeypatch.setattr(
            "operators.views.download_allowed_url_to_tempfile", lambda **_: temp_audio
        )
    else:
        data = {"audio_file": SimpleUploadedFile("synthetic.mp3", b"mp3-bytes", "audio/mpeg")}
        monkeypatch.setattr("operators.views.write_upload_to_tempfile", lambda *_, **__: temp_audio)

    unlink = Path.unlink

    def fail_audio_unlink(path, missing_ok=False):
        if path == temp_audio:
            raise PermissionError(f"Cannot remove {path}")
        return unlink(path, missing_ok=missing_ok)

    def transcribe(audio_path, params):
        assert audio_path == temp_audio
        if transcription_fails:
            raise TranscriptionError("Synthetic transcription failed.")
        return DummyBackend().transcribe(audio_path, params)

    monkeypatch.setattr(Path, "unlink", fail_audio_unlink)
    monkeypatch.setattr("jobs.local_execution.transcribe_audio", transcribe)

    response = client.post("/", data=data)

    job = Job.objects.get(operator=operator)
    if transcription_fails:
        assert job.state == Job.State.FAILED
        assert response.status_code == 200
        assert response.context["form"].non_field_errors() == ["Synthetic transcription failed."]
    else:
        assert job.state == Job.State.SUCCEEDED
        assert response.status_code == 302
        assert response.headers["Location"] == f"/?job={job.id}#selected-result"
    assert temp_audio.exists()
    assert [
        record.getMessage() for record in caplog.records if record.name == "operators.views"
    ] == ["Could not remove temporary operator transcription audio."]


@pytest.mark.django_db
def test_video_url_submission_runs_batch_path(client, settings, monkeypatch, tmp_path):
    user = get_user_model().objects.create_user(username="jochen", password="secret", is_staff=True)
    client.force_login(user)
    configure_task_backend(settings, "django_tasks.backends.immediate.ImmediateBackend")
    settings.VOXHELM_ALLOWED_URL_HOSTS = {"media.example.com"}
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"video-bytes")
    extracted_path = tmp_path / "clip.wav"
    extracted_path.write_bytes(b"wav-bytes")

    monkeypatch.setattr(
        "jobs.local_execution.download_allowed_media",
        lambda *, source_url: DownloadedMedia(
            path=video_path,
            content_type="video/mp4",
            source_url=source_url,
        ),
    )
    monkeypatch.setattr(
        "jobs.local_execution.extract_audio_from_video",
        lambda *, source_path: extracted_path,
    )
    monkeypatch.setattr("transcriptions.routing.get_backend_service", lambda: DummyBackend())

    response = client.post(
        "/",
        data={"video_url": "https://media.example.com/clip.mp4"},
        follow=True,
    )

    assert response.status_code == 200
    job = Job.objects.get(operator=user)
    assert job.dispatch_mode == Job.DispatchMode.BATCH
    assert job.producer == "__operator_ui__"
    body = response.content.decode()
    assert "Batch route" in body
    assert "Operator transcript" in body


@pytest.mark.django_db
def test_recent_transcripts_list_is_scoped_to_authenticated_operator(client):
    user_model = get_user_model()
    jochen = user_model.objects.create_user(username="jochen", password="secret", is_staff=True)
    other = user_model.objects.create_user(username="other", password="secret", is_staff=True)
    Job.objects.create(
        producer="__operator_ui__",
        operator=jochen,
        job_type=Job.JobType.TRANSCRIBE,
        lane=Job.Lane.BATCH,
        dispatch_mode=Job.DispatchMode.SYNC,
        priority=Job.Priority.NORMAL,
        backend="auto",
        model="gpt-4o-mini-transcribe",
        input_data={"kind": "upload", "filename": "jochen.mp3"},
        output_data={"formats": ["text"]},
        context_data={},
        state=Job.State.SUCCEEDED,
        result_text="Visible transcript",
    )
    Job.objects.create(
        producer="__operator_ui__",
        operator=other,
        job_type=Job.JobType.TRANSCRIBE,
        lane=Job.Lane.BATCH,
        dispatch_mode=Job.DispatchMode.SYNC,
        priority=Job.Priority.NORMAL,
        backend="auto",
        model="gpt-4o-mini-transcribe",
        input_data={"kind": "upload", "filename": "other.mp3"},
        output_data={"formats": ["text"]},
        context_data={},
        state=Job.State.SUCCEEDED,
        result_text="Hidden transcript",
    )
    client.force_login(jochen)

    response = client.get("/")

    body = response.content.decode()
    assert response.status_code == 200
    assert "jochen.mp3" in body
    assert "other.mp3" not in body


@pytest.mark.django_db
def test_recent_transcripts_break_creation_time_ties_by_primary_key(client):
    operator = get_user_model().objects.create_user(username="operator", is_staff=True)
    client.force_login(operator)
    job_ids = [UUID(int=value) for value in (8, 1, 7, 4, 10, 11, 6, 9, 2, 5, 3)]
    Job.objects.bulk_create(
        [
            Job(id=job_id, operator=operator, job_type=Job.JobType.TRANSCRIBE, input_data={})
            for job_id in job_ids
        ]
    )
    Job.objects.filter(operator=operator).update(created_at=timezone.now())
    expected_ids = sorted(job_ids, reverse=True)[:10]

    response = client.get("/")

    assert response.status_code == 200
    assert [job.pk for job in response.context["recent_jobs"]] == expected_ids
    assert response.context["selected_job"].pk == expected_ids[0]


@pytest.fixture
def selected_operator_job(client):
    operator = get_user_model().objects.create_user(username="operator", is_staff=True)
    client.force_login(operator)
    job = Job.objects.create(
        operator=operator, job_type=Job.JobType.TRANSCRIBE, input_data={}, state=Job.State.SUCCEEDED
    )
    JobArtifact.objects.bulk_create(
        [
            JobArtifact(
                job=job, name=f"intermediate-{index}", kind=JobArtifact.Kind.SOURCE, exposed=False
            )
            for index in range(20)
        ]
        + [
            JobArtifact(
                job=job, name="transcript.txt", kind=JobArtifact.Kind.TRANSCRIPT_TEXT, format="text"
            )
        ]
    )
    return job


@pytest.mark.django_db
def test_operator_upload_staging_error_renders_retry_instructions(
    client, monkeypatch, selected_operator_job
):
    def fail_write(*args, **kwargs):
        raise OSError(errno.ENOSPC, "Synthetic disk full", "/private/synthetic-upload.mp3")

    monkeypatch.setattr("operators.views.write_upload_to_tempfile", fail_write)
    upload = SimpleUploadedFile("synthetic.mp3", b"mp3-bytes", "audio/mpeg")

    response = client.post(f"/?job={selected_operator_job.pk}", {"audio_file": upload})

    assert response.status_code == 200
    body = response.content.decode()
    assert "Select the audio file again and retry." in body
    assert "/private/synthetic-upload.mp3" not in body
    assert response.context["selected_job"] == selected_operator_job
    assert list(Job.objects.all()) == [selected_operator_job]


@pytest.mark.django_db
def test_operator_page_uses_one_generation_when_selected_job_completes(
    client, monkeypatch, selected_operator_job
):
    job = selected_operator_job
    Job.objects.filter(pk=job.pk).update(state=Job.State.QUEUED)
    fetch_all = QuerySet._fetch_all
    completed = False

    def complete_after_first_job_read(queryset):
        nonlocal completed
        was_unread = queryset._result_cache is None
        fetch_all(queryset)
        if queryset.model is Job and was_unread and not completed:
            completed = True
            Job.objects.filter(pk=job.pk).update(
                state=Job.State.SUCCEEDED, result_text="Synthetic transcript"
            )

    monkeypatch.setattr(QuerySet, "_fetch_all", complete_after_first_job_read)
    response = client.get(f"/?job={job.pk}")

    assert completed
    assert response.context["selected_job"].state == response.context["recent_jobs"][0].state
    assert not response.context["selected_job_artifacts"]

    response = client.get(f"/?job={job.pk}")
    assert response.context["selected_job"].state == Job.State.SUCCEEDED
    assert response.context["recent_jobs"][0].state == Job.State.SUCCEEDED
    assert [link["format"] for link in response.context["selected_job_artifacts"]] == ["text"]


@pytest.mark.django_db
def test_operator_page_can_select_a_job_outside_recent_list(client, selected_operator_job):
    job = selected_operator_job
    Job.objects.bulk_create(
        [
            Job(operator=job.operator, job_type=Job.JobType.TRANSCRIBE, input_data={})
            for _ in range(10)
        ]
    )
    Job.objects.filter(pk=job.pk).update(created_at=timezone.now() - timedelta(days=1))

    response = client.get(f"/?job={job.pk}")

    assert len(response.context["recent_jobs"]) == 10
    assert job not in response.context["recent_jobs"]
    assert response.context["selected_job"] == job
    assert [link["format"] for link in response.context["selected_job_artifacts"]] == ["text"]


@pytest.mark.django_db
def test_successful_operator_submission_skips_selected_job_artifacts(
    client, settings, selected_operator_job
):
    settings.VOXHELM_TRANSCRIPTION_EXECUTION_MODE = "remote_pull"
    settings.VOXHELM_ALLOWED_URL_HOSTS = {"media.example.com"}

    with CaptureQueriesContext(connection) as queries:
        response = client.post(
            f"/?job={selected_operator_job.pk}", {"video_url": "https://media.example.com/clip.mp4"}
        )

    job = Job.objects.exclude(pk=selected_operator_job.pk).get()
    assert response.status_code == 302
    assert response.url == f"/?job={job.pk}#selected-result"
    assert not [query for query in queries if 'FROM "jobs_jobartifact"' in query["sql"]]


@pytest.mark.django_db
@pytest.mark.parametrize("valid_form", [False, True])
def test_rejected_operator_submission_keeps_selected_job_and_loads_only_downloads(
    client, monkeypatch, selected_operator_job, valid_form
):
    Job.objects.create(
        operator=selected_operator_job.operator, job_type=Job.JobType.TRANSCRIBE, input_data={}
    )

    def fail_submission(**kwargs):
        raise RuntimeError("Synthetic submission failure")

    monkeypatch.setattr("operators.views.handle_submission", fail_submission)
    data = {"video_url": "https://media.example.com/clip.mp4"} if valid_form else {}

    with CaptureQueriesContext(connection) as queries:
        response = client.post(f"/?job={selected_operator_job.pk}", data)

    assert response.status_code == 200
    assert response.context["form"].errors
    if valid_form:
        assert "Synthetic submission failure" in response.context["form"].non_field_errors()
    assert response.context["selected_job"] == selected_operator_job
    assert [link["format"] for link in response.context["selected_job_artifacts"]] == ["text"]
    artifact_queries = [
        query["sql"] for query in queries if 'FROM "jobs_jobartifact"' in query["sql"]
    ]
    assert len(artifact_queries) == 1
    assert '"jobs_jobartifact"."exposed"' in artifact_queries[0].split(" WHERE ", 1)[1]


@pytest.mark.django_db
def test_bootstrap_operator_command_creates_jochen_account():
    call_command("bootstrap_operator", username="jochen", password="secret")
    user = get_user_model().objects.get(username="jochen")

    assert user.is_staff is True
    assert user.check_password("secret") is True


@pytest.mark.django_db
@pytest.mark.parametrize(
    ("username", "email", "existing", "field"),
    [
        ("x" * 151, "", False, "username"),
        ("invalid username", "", False, "username"),
        ("fictional-operator", "invalid-email", False, "email"),
        ("fictional-operator", "invalid-email", True, "email"),
        ("fictional-operator", "x" * 250 + "@example.test", True, "email"),
    ],
)
def test_bootstrap_operator_rejects_invalid_login_fields(
    username, email, existing, field, django_assert_num_queries
):
    users = get_user_model().objects
    if existing:
        users.create_user(username=username, email="original@example.test", password="old")
    before = list(users.values())

    with django_assert_num_queries(0), pytest.raises(CommandError, match=field):
        call_command("bootstrap_operator", username=username, email=email, password="new")

    assert list(users.values()) == before


@pytest.mark.django_db
@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("from_environment", [False, True])
@pytest.mark.parametrize("credential", [" passphrase ", "\tpassphrase\n", "   "])
def test_bootstrap_operator_preserves_password_exactly(
    existing, from_environment, credential, monkeypatch
):
    user_model = get_user_model()
    if existing:
        user_model.objects.create_user(username="fictional-operator", password="old")
    options = {"username": " fictional-operator ", "email": " operator@example.test "}
    if from_environment:
        monkeypatch.setenv("VOXHELM_BOOTSTRAP_OPERATOR_PASSWORD", credential)
    else:
        options["password"] = credential

    call_command("bootstrap_operator", **options)

    user = user_model.objects.get(username="fictional-operator")
    assert user.email == "operator@example.test"
    assert user.check_password(credential) is True
    assert user.check_password(credential.strip()) is False
    assert user.check_password("old") is False


@pytest.mark.django_db
@pytest.mark.parametrize("credential", [" passphrase ", "   "])
def test_bootstrap_operator_password_works_through_login(client, credential):
    username = "x" * 150
    call_command("bootstrap_operator", username=username, password=credential)

    response = client.post("/", data={"username": username, "password": credential.strip()})
    assert response.status_code == 200
    assert "_auth_user_id" not in client.session

    response = client.post("/", data={"username": username, "password": credential})
    assert response.status_code == 302
    assert response.headers["Location"] == "/"
    user = get_user_model().objects.get(username=username)
    assert client.session["_auth_user_id"] == str(user.pk)


@pytest.mark.django_db
@pytest.mark.parametrize("existing", [False, True])
def test_bootstrap_operator_rejects_empty_password(existing):
    user_model = get_user_model()
    if existing:
        user_model.objects.create_user(username="fictional-operator", password="old")

    with pytest.raises(CommandError, match="A password is required"):
        call_command("bootstrap_operator", username="fictional-operator", password="")

    if existing:
        assert user_model.objects.get(username="fictional-operator").check_password("old")
    else:
        assert not user_model.objects.filter(username="fictional-operator").exists()


@pytest.mark.django_db
@pytest.mark.parametrize("terminator", ["\n", "\r\n", ""])
def test_bootstrap_operator_preserves_stdin_password_exactly(monkeypatch, terminator):
    credential = " \tfictional passphrase  "
    stdin = StringIO(credential + terminator + ("ignored\n" if terminator else ""))
    monkeypatch.setattr("sys.stdin", stdin)
    monkeypatch.setenv("VOXHELM_BOOTSTRAP_OPERATOR_PASSWORD", "environment-password")

    call_command("bootstrap_operator", "--password-stdin", username="fictional-operator")

    user = get_user_model().objects.get(username="fictional-operator")
    assert user.check_password(credential)
    assert not user.check_password(credential.strip())


@pytest.mark.django_db
@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize(
    ("stdin", "explicit_options", "message"),
    [
        ("", {}, "A password is required"),
        ("\n", {}, "A password is required"),
        ("\r\n", {}, "A password is required"),
        ("stdin-password\n", {"password": "argument-password"}, "cannot be used together"),
        ("stdin-password\n", {"password": ""}, "cannot be used together"),
    ],
)
def test_bootstrap_operator_rejects_missing_or_conflicting_stdin_password(
    monkeypatch, existing, stdin, explicit_options, message
):
    users = get_user_model().objects
    if existing:
        users.create_user(username="fictional-operator", password="old", is_active=False)
    before = list(users.values())
    monkeypatch.setattr("sys.stdin", StringIO(stdin))
    monkeypatch.setenv("VOXHELM_BOOTSTRAP_OPERATOR_PASSWORD", "environment-password")

    with pytest.raises(CommandError, match=message):
        call_command(
            "bootstrap_operator",
            username="fictional-operator",
            password_stdin=True,
            **explicit_options,
        )

    assert list(users.values()) == before


@pytest.mark.django_db
def test_root_forbids_non_staff_user(client):
    user = get_user_model().objects.create_user(
        username="jochen",
        password="secret",
        is_staff=False,
    )
    client.force_login(user)

    response = client.get("/")

    assert response.status_code == 403
    assert "staff account" in response.content.decode()


@pytest.mark.django_db
def test_operator_artifact_rejects_other_operator_job(client):
    user_model = get_user_model()
    jochen = user_model.objects.create_user(username="jochen", password="secret", is_staff=True)
    other = user_model.objects.create_user(username="other", password="secret", is_staff=True)
    job = Job.objects.create(
        producer="__operator_ui__",
        operator=other,
        job_type=Job.JobType.TRANSCRIBE,
        lane=Job.Lane.BATCH,
        dispatch_mode=Job.DispatchMode.SYNC,
        priority=Job.Priority.NORMAL,
        backend="auto",
        model="gpt-4o-mini-transcribe",
        input_data={"kind": "upload", "filename": "other.mp3"},
        output_data={"formats": ["text"]},
        context_data={},
        state=Job.State.SUCCEEDED,
        result_text="Hidden transcript",
    )
    JobArtifact.objects.create(
        job=job,
        name="transcript.txt",
        kind=JobArtifact.Kind.TRANSCRIPT_TEXT,
        format="text",
        storage_backend="filesystem",
        storage_key="voxhelm/jobs/test/transcript.txt",
        content_type="text/plain; charset=utf-8",
        size_bytes=3,
        exposed=True,
    )
    client.force_login(jochen)

    assert client.get(f"/transcripts/{job.id}/artifacts/text").status_code == 404
    assert client.get(f"/transcripts/{job.id}/artifacts/by-name/transcript.txt").status_code == 404


@pytest.mark.django_db
def test_operator_download_links_select_each_exposed_artifact_by_name(client, settings):
    operator = get_user_model().objects.create_user(username="synthetic-operator", is_staff=True)
    client.force_login(operator)
    job = Job.objects.create(
        producer="__operator_ui__",
        operator=operator,
        job_type=Job.JobType.TRANSCRIBE,
        input_data={},
        state=Job.State.SUCCEEDED,
    )
    visible_names = ["text", "alternate transcript.txt"]
    hidden_name = "hidden.txt"
    for filename in [*visible_names, hidden_name]:
        storage_key = f"voxhelm/jobs/{job.id}/{filename}"
        artifact_path = settings.VOXHELM_ARTIFACT_ROOT / storage_key
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        data = filename.encode()
        artifact_path.write_bytes(data)
        JobArtifact.objects.create(
            job=job,
            name=filename,
            kind=JobArtifact.Kind.TRANSCRIPT_TEXT,
            format="text",
            storage_backend="filesystem",
            storage_key=storage_key,
            content_type="text/plain",
            size_bytes=len(data),
            exposed=filename != hidden_name,
        )

    console = client.get(f"/?job={job.id}")
    assert console.status_code == 200
    downloads = console.context["selected_job_artifacts"]
    assert len(downloads) == 2
    assert len({download["label"] for download in downloads}) == 2
    downloaded = set()
    for download in downloads:
        assert f'href="{download["url"]}"' in console.content.decode()
        response = client.get(download["url"])
        assert response.status_code == 200
        downloaded.add(b"".join(response.streaming_content).decode())
    assert downloaded == set(visible_names)

    prefix = f"/transcripts/{job.id}/artifacts"
    assert client.get(f"{prefix}/by-name/{hidden_name}").status_code == 404
    assert client.get(f"{prefix}/text").status_code == 404
    JobArtifact.objects.filter(job=job, name=visible_names[1]).update(exposed=False)
    legacy = client.get(f"{prefix}/text")
    assert legacy.status_code == 200
    assert b"".join(legacy.streaming_content) == visible_names[0].encode()


@pytest.mark.django_db
def test_operator_artifact_uses_stored_artifact_identity(client, settings, tmp_path):
    user = get_user_model().objects.create_user(username="jochen", password="secret", is_staff=True)
    job = Job.objects.create(
        producer="__operator_ui__",
        operator=user,
        job_type=Job.JobType.TRANSCRIBE,
        lane=Job.Lane.BATCH,
        dispatch_mode=Job.DispatchMode.SYNC,
        priority=Job.Priority.NORMAL,
        backend="auto",
        model="gpt-4o-mini-transcribe",
        input_data={"kind": "upload", "filename": "jochen.mp3"},
        output_data={"formats": ["text"]},
        context_data={},
        state=Job.State.SUCCEEDED,
        result_text="Operator transcript",
    )
    storage_key = f"voxhelm/jobs/{job.id}/transcript.txt"
    old_root = settings.VOXHELM_ARTIFACT_ROOT
    (old_root / storage_key).parent.mkdir(parents=True, exist_ok=True)
    (old_root / storage_key).write_bytes(b"operator transcript")
    JobArtifact.objects.create(
        job=job,
        name="transcript.txt",
        kind=JobArtifact.Kind.TRANSCRIPT_TEXT,
        format="text",
        storage_backend="filesystem",
        storage_key=storage_key,
        storage_identity={"backend": "filesystem", "root": str(old_root.resolve())},
        content_type="text/plain; charset=utf-8",
        size_bytes=len(b"operator transcript"),
        exposed=True,
    )
    settings.VOXHELM_ARTIFACT_ROOT = tmp_path / "new-artifact-root"
    get_artifact_store.cache_clear()
    client.force_login(user)

    response = client.get(f"/transcripts/{job.id}/artifacts/text")

    assert response.status_code == 200
    assert b"".join(response.streaming_content) == b"operator transcript"


@pytest.mark.django_db
def test_form_rejects_multiple_inputs(client):
    user = get_user_model().objects.create_user(username="jochen", password="secret", is_staff=True)
    client.force_login(user)

    response = client.post(
        "/",
        data={
            "audio_url": "https://media.example.com/episode.mp3",
            "video_url": "https://media.example.com/clip.mp4",
        },
    )

    assert response.status_code == 200
    assert "Submit only one input at a time." in response.content.decode()
    assert Job.objects.count() == 0


@pytest.mark.django_db
@pytest.mark.parametrize("with_upload", [False, True])
def test_form_counts_invalid_video_url_as_submitted_input(client, with_upload):
    operator = get_user_model().objects.create_user(username="synthetic-operator", is_staff=True)
    client.force_login(operator)
    data: dict[str, str | SimpleUploadedFile] = {"video_url": "https://"}
    if with_upload:
        data["audio_file"] = SimpleUploadedFile("synthetic.mp3", b"mp3-bytes", "audio/mpeg")

    response = client.post("/", data=data)

    assert response.status_code == 200
    assert not Job.objects.exists()
    form = response.context["form"]
    assert form["video_url"].errors == ["Enter a valid URL."]
    expected = ["Submit only one input at a time."] if with_upload else []
    assert form.non_field_errors() == expected


@pytest.mark.django_db
def test_form_counts_empty_upload_as_submitted_input(client):
    operator = get_user_model().objects.create_user(username="synthetic-operator", is_staff=True)
    client.force_login(operator)
    upload = SimpleUploadedFile("empty.mp3", b"", "audio/mpeg")

    response = client.post(
        "/", data={"audio_url": "https://media.example.test/synthetic.mp3", "audio_file": upload}
    )

    assert response.status_code == 200
    assert not Job.objects.exists()
    form = response.context["form"]
    assert form["audio_file"].errors == ["The submitted file is empty."]
    assert form.non_field_errors() == ["Submit only one input at a time."]


@pytest.mark.django_db
@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        ({}, ["Provide exactly one input: audio URL, video URL, or uploaded audio file."]),
        ({"audio_url": "not a url"}, []),
    ],
)
def test_form_ignores_file_clear_checkbox_as_input(client, extra, expected):
    operator = get_user_model().objects.create_user(username="synthetic-operator", is_staff=True)
    client.force_login(operator)

    response = client.post("/", data={"audio_file-clear": "on", **extra})

    assert response.status_code == 200
    assert not Job.objects.exists()
    assert response.context["form"].non_field_errors() == expected


@pytest.mark.django_db
def test_bootstrap_operator_command_updates_existing_password(monkeypatch):
    monkeypatch.delenv("VOXHELM_BOOTSTRAP_OPERATOR_EMAIL", raising=False)
    user_model = get_user_model()
    user_model.objects.create_user(
        username="fictional-operator", email="original@example.test", password="old", is_staff=False
    )

    call_command("bootstrap_operator", username="fictional-operator", password="new")

    user = user_model.objects.get(username="fictional-operator")
    assert user.email == "original@example.test"
    assert user.is_staff is True
    assert user.check_password("new") is True


@pytest.mark.django_db
def test_logout_view_logs_user_out(client):
    user = get_user_model().objects.create_user(username="jochen", password="secret", is_staff=True)
    client.force_login(user)

    response = client.post("/logout", follow=True)

    assert response.status_code == 200
    assert "_auth_user_id" not in client.session
    assert "Sign In" in response.content.decode()


@pytest.mark.django_db
def test_invalid_job_query_parameter_is_ignored(client):
    user = get_user_model().objects.create_user(username="jochen", password="secret", is_staff=True)
    client.force_login(user)

    response = client.get("/?job=not-a-uuid")

    assert response.status_code == 200
    assert "No transcripts yet." in response.content.decode()


def create_operator_job(operator, **fields: Any) -> Job:
    defaults: dict[str, Any] = {
        "operator": operator,
        "job_type": Job.JobType.TRANSCRIBE,
        "dispatch_mode": Job.DispatchMode.BATCH,
        "input_data": {"kind": "url", "url": "https://media.example/episode.mp4"},
    }
    defaults.update(fields)
    return Job.objects.create(**defaults)


@pytest.fixture
def staff_operator(client):
    operator = get_user_model().objects.create_user(username="operator", is_staff=True)
    client.force_login(operator)
    return operator


@pytest.mark.django_db
def test_failed_job_shows_its_shortened_error_instead_of_pending_text(client, staff_operator):
    detail = "Remote worker failed: <ffmpeg> exited 1. " + "x" * 2000
    job = create_operator_job(
        staff_operator,
        state=Job.State.FAILED,
        error_detail=detail,
        started_at=timezone.now() - timedelta(minutes=2),
        finished_at=timezone.now(),
    )

    response = client.get(f"/?job={job.pk}")

    body = response.content.decode()
    assert response.status_code == 200
    assert "not finished yet" not in body
    assert "This transcript failed." in body
    assert "Remote worker failed: &lt;ffmpeg&gt; exited 1." in body
    assert "x" * 2000 not in body
    summary = response.context["selected_job_error"]
    assert len(summary) == 500
    assert summary.endswith("…")
    assert "Started " in body
    assert "Finished " in body
    assert response.context["auto_refresh_seconds"] is None
    assert 'http-equiv="refresh"' not in body


@pytest.mark.django_db
def test_failed_job_without_detail_says_so(client, staff_operator):
    job = create_operator_job(staff_operator, state=Job.State.FAILED, error_detail="  ")

    body = client.get(f"/?job={job.pk}").content.decode()

    assert "This transcript failed." in body
    assert "No error detail was recorded." in body


@pytest.mark.django_db
@pytest.mark.parametrize(
    ("state", "message"),
    [
        (Job.State.CANCELED, "This job was canceled before it produced a transcript."),
        (Job.State.EXPIRED, "This job expired before it produced a transcript."),
    ],
)
def test_terminal_unsuccessful_job_shows_its_state_without_refresh(
    client, staff_operator, state, message
):
    job = create_operator_job(staff_operator, state=state, error_detail="hidden detail")

    response = client.get(f"/?job={job.pk}")

    body = response.content.decode()
    assert message in body
    assert f'data-job-status="{state}"' in body
    assert "not finished yet" not in body
    assert "hidden detail" not in body
    assert response.context["auto_refresh_seconds"] is None
    assert "location.reload" not in body


@pytest.mark.django_db
@pytest.mark.parametrize("state", [Job.State.QUEUED, Job.State.RUNNING])
def test_pending_job_refreshes_on_get(client, staff_operator, state):
    job = create_operator_job(staff_operator, state=state)

    response = client.get(f"/?job={job.pk}")

    body = response.content.decode()
    assert response.context["auto_refresh_seconds"] == 15
    assert 'http-equiv="refresh"' not in body
    assert f'<a href="/?job={job.pk}">Reload this job</a>' in body
    assert f'var target = "/?job={job.pk}";' in body
    assert (
        '<span id="auto-refresh-note" hidden>'
        "This page refreshes every 15 seconds while the job is pending.</span>"
    ) in body
    assert "note.hidden = false;" in body
    # A navigation to the same job would jump to the top; a reload keeps the scroll position.
    assert "window.location.reload();" in body
    assert "location.replace(" not in body


@pytest.mark.django_db
def test_default_selected_pending_job_refreshes_to_its_own_url(client, staff_operator):
    job = create_operator_job(staff_operator, state=Job.State.QUEUED)

    response = client.get("/")

    assert response.context["selected_job"] == job
    assert f'var target = "/?job={job.pk}";' in response.content.decode()


@pytest.mark.django_db
def test_succeeded_job_does_not_refresh(client, staff_operator):
    job = create_operator_job(staff_operator, state=Job.State.SUCCEEDED, result_text="Done")

    response = client.get(f"/?job={job.pk}")

    assert response.context["auto_refresh_seconds"] is None
    assert "location.reload" not in response.content.decode()


@pytest.mark.django_db
def test_rejected_post_keeps_form_errors_without_refresh(client, staff_operator):
    job = create_operator_job(staff_operator, state=Job.State.RUNNING)

    response = client.post(f"/?job={job.pk}", {"language": "de"})

    body = response.content.decode()
    assert response.status_code == 200
    assert response.context["selected_job"] == job
    assert response.context["form"].errors
    assert response.context["auto_refresh_seconds"] is None
    assert "location.reload" not in body
    assert 'http-equiv="refresh"' not in body
    # With a fragment this link would only scroll, because the page already has its URL.
    assert f'href="/?job={job.pk}" aria-current="true"' in body
    assert "Reload the page to see progress." in body
    assert "Reload this job" not in body


@pytest.mark.django_db
def test_running_remote_job_shows_worker_progress(client, staff_operator):
    job = create_operator_job(
        staff_operator,
        state=Job.State.RUNNING,
        execution_mode=Job.ExecutionMode.REMOTE_PULL,
        started_at=timezone.now(),
        worker_progress={"phase": "transcribing", "message": "chunk 3/9 <b>", "extra": "x"},
    )

    response = client.get(f"/?job={job.pk}")

    body = response.content.decode()
    assert response.context["selected_job_progress"] == {
        "phase": "transcribing",
        "message": "chunk 3/9 <b>",
    }
    assert "Worker progress:" in body
    assert "chunk 3/9 &lt;b&gt;" in body
    assert "Started " in body


@pytest.mark.django_db
def test_local_job_does_not_show_worker_progress(client, staff_operator):
    job = create_operator_job(
        staff_operator, state=Job.State.RUNNING, worker_progress={"phase": "stale"}
    )

    response = client.get(f"/?job={job.pk}")

    assert response.context["selected_job_progress"] == {}
    assert "Worker progress:" not in response.content.decode()


@pytest.mark.django_db
def test_operator_cannot_see_another_operators_failed_job(client, staff_operator):
    other = get_user_model().objects.create_user(username="other", is_staff=True)
    foreign = create_operator_job(
        other, state=Job.State.FAILED, error_detail="other operator secret failure"
    )
    own = create_operator_job(staff_operator, state=Job.State.SUCCEEDED, result_text="Mine")

    response = client.get(f"/?job={foreign.pk}")

    body = response.content.decode()
    assert response.context["selected_job"] == own
    assert response.context["selected_job_error"] == ""
    assert "other operator secret failure" not in body
    assert str(foreign.pk) not in body


@pytest.mark.django_db
def test_recent_list_shows_creation_time_and_marks_selected_job(client, staff_operator):
    older = create_operator_job(staff_operator, state=Job.State.SUCCEEDED)
    newer = create_operator_job(staff_operator, state=Job.State.FAILED)
    Job.objects.filter(pk=older.pk).update(created_at=datetime(2026, 12, 1, 8, 30, 5, tzinfo=UTC))

    response = client.get(f"/?job={older.pk}")

    body = response.content.decode()
    assert "Created 2026-12-01 08:30:05 UTC" in body
    assert body.count('aria-current="true"') == 1
    assert f'href="/?job={older.pk}#selected-result" aria-current="true"' in body
    assert f'href="/?job={newer.pk}#selected-result" aria-current' not in body
    assert f'href="/?job={newer.pk}#selected-result">' in body
    assert body.count('class="badge">Selected<') == 1


@pytest.mark.django_db
def test_history_pages_search_and_selection(client, staff_operator):
    own = [
        create_operator_job(
            staff_operator,
            state=Job.State.FAILED,
            input_data=(
                {"kind": "upload", "filename": "Show & Talk.mp3"}
                if i % 2
                else {"kind": "url", "url": "https://example.test/Show & Talk.mp3"}
            ),
        )
        for i in range(25)
    ]
    other = get_user_model().objects.create_user(username="other")
    foreign = create_operator_job(other, state=Job.State.FAILED, input_data=own[0].input_data)
    off_page = create_operator_job(staff_operator, state=Job.State.RUNNING)
    with CaptureQueriesContext(connection) as queries:
        response = client.get(
            "/", {"page": 3, "q": "show & talk", "state": "failed", "job": foreign.pk}
        )
    assert response.context["recent_jobs"] == own[4::-1]
    assert response.context["selected_job"] == own[4]
    assert len([q for q in queries if 'FROM "jobs_job"' in q["sql"]]) <= 3
    previous = "?state=failed&amp;q=show+%26+talk&amp;page=2#recent-transcripts"
    assert f'href="{previous}"' in response.content.decode()
    assert str(foreign.pk) not in response.content.decode()
    response = client.get("/", {"q": "no match", "job": off_page.pk})
    assert response.context["selected_job"] == off_page
    assert "No transcripts match your filters." in response.content.decode()
    response = client.get("/", {"q": "x" * 140, "page": "bogus", "state": "bogus"})
    assert response.context["history_page"].number == 1
    assert response.context["history_params"].dict() == {"q": "x" * 128}
    response = client.get("/", {"q": "x" * 127 + " y"})
    assert response.context["history_params"].dict() == {"q": "x" * 127}


@pytest.mark.django_db
def test_links_and_forms_lead_to_existing_page_sections(client, staff_operator):
    for _ in range(11):
        create_operator_job(staff_operator, state=Job.State.SUCCEEDED)

    body = client.get("/").content.decode()

    ids = re.findall(r'id="([^"]+)"', body)
    assert len(ids) == len(set(ids))
    targets = set(re.findall(r'(?:href|action)="[^"#]*#([^"]+)"', body))
    # The sections are below each other on a phone, far below the top of the page.
    assert targets == {"submit-transcript", "selected-result", "recent-transcripts"}
    assert targets <= set(ids)


@pytest.mark.django_db
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("audio_url", "not a url"),
        ("video_url", "not a url"),
        ("audio_file", SimpleUploadedFile("notes.txt", b"x", content_type="text/plain")),
    ],
)
def test_field_error_is_linked_to_its_input(client, staff_operator, field, value):
    body = client.post("/", {field: value}).content.decode()

    described_by = re.findall(r'aria-describedby="([^"]+)"', body)
    assert described_by == [f"id_{field}_error"]
    assert body.count(f'id="{described_by[0]}"') == 1


@pytest.mark.django_db
def test_submit_form_blocks_repeated_and_oversized_submissions(client, staff_operator, settings):
    settings.VOXHELM_MAX_UPLOAD_BYTES = 5 * 1024 * 1024

    body = client.get("/").content.decode()

    assert 'form.addEventListener("submit", function () { setBusy(true); });' in body
    assert "file.files[0].size > 5242880;" in body
    assert "Uploaded file exceeded 5 MiB transcription limit." in body


@pytest.mark.django_db
def test_long_names_wrap_and_muted_text_is_readable(client, staff_operator):
    body = client.get("/").content.decode()

    panel = re.search(r"\.panel \{(.*?)\}", body, re.DOTALL)
    assert panel and "overflow-wrap: anywhere;" in panel[1]

    def luminance(rgb: list[float]) -> float:
        linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    def color(name: str) -> list[float]:
        match = re.search(rf"--{name}: #([0-9a-f]{{6}});", body)
        assert match
        return [int(match[1][i : i + 2], 16) / 255 for i in (0, 2, 4)]

    # The darkest backgrounds under muted text: the page's end and its tinted corner.
    top = [0xFB / 255, 0xF7 / 255, 0xEF / 255]
    corner = [0.12 * a + 0.88 * t for a, t in zip(color("accent"), top, strict=True)]
    for background in (color("bg"), corner):
        contrast = (luminance(background) + 0.05) / (luminance(color("muted")) + 0.05)
        assert contrast >= 4.5
