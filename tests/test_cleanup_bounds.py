import logging
from datetime import timedelta
from uuid import UUID

import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from django.db import connection
from django.test.utils import CaptureQueriesContext
from django.utils import timezone

from jobs import retention, staging
from jobs.models import Job, JobArtifact, PendingArtifactDeletion, StagedMedia


@pytest.mark.django_db
@pytest.mark.parametrize("size", [1, 40])
def test_prune_has_bounded_selection_and_resumes(size, settings, django_assert_num_queries):
    settings.VOXHELM_SOURCE_ARTIFACT_RETENTION_SECONDS = 0
    job = Job.objects.create(
        producer="synthetic",
        job_type="transcribe",
        input_data={},
        state="succeeded",
        finished_at=timezone.now(),
    )
    JobArtifact.objects.bulk_create(
        [
            JobArtifact(
                job=job,
                name=f"input-{n}.mp3",
                kind="source",
                exposed=False,
                storage_backend="filesystem",
                storage_key=f"voxhelm/jobs/{job.pk}/input-{n}.mp3",
            )
            for n in range(size)
        ]
    )
    with django_assert_num_queries(5), CaptureQueriesContext(connection) as queries:
        result = retention.prune_job_artifacts(batch_size=3, dry_run=True)
    assert len(result.deleted) == min(size, 3)
    selection = [q["sql"] for q in queries if q["sql"].startswith('SELECT "jobs_jobartifact".')]
    assert selection and all("LIMIT 4" in q for q in selection)
    cursor = None
    seen: list[UUID] = []
    while True:
        result = retention.prune_job_artifacts(batch_size=3, cursor=cursor)
        assert len(result.deleted) <= 3
        seen.extend(item.pk for item in result.deleted)
        cursor = result.next_cursor
        if not cursor:
            break
    assert len(seen) == size and len(set(seen)) == size
    assert not JobArtifact.objects.exists()


@pytest.mark.django_db
def test_failed_or_refused_pending_rows_do_not_starve_later_rows(monkeypatch):
    from uuid import uuid4

    rows = [
        PendingArtifactDeletion.objects.create(
            job_id=uuid4(),
            kind="source",
            storage_backend="filesystem",
            storage_key="unsafe" if n == 0 else f"key-{n}",
        )
        for n in range(7)
    ]
    visited = []

    def process(pk):
        visited.append(pk)
        if pk == rows[0].pk:
            return "refused"
        if pk == rows[1].pk:
            return "failed"
        PendingArtifactDeletion.objects.filter(pk=pk).delete()
        return "resolved"

    monkeypatch.setattr(retention, "process_pending_artifact_deletion", process)
    cursor = None
    for _ in range(4):
        result = retention.prune_job_artifacts(batch_size=2, cursor=cursor)
        cursor = result.next_cursor
        if not cursor:
            break
    assert visited == [row.pk for row in rows]
    assert PendingArtifactDeletion.objects.count() == 2
    retention.prune_job_artifacts(batch_size=2)
    assert visited[-2:] == [row.pk for row in rows[:2]]


@pytest.mark.django_db(transaction=True)
@pytest.mark.parametrize("size", [1, 1000])
def test_admission_deletes_only_small_batch(size, monkeypatch):
    expired = timezone.now() - timedelta(days=1)
    candidates = [
        StagedMedia(
            producer="synthetic",
            original_filename="input.mp3",
            storage_backend="filesystem",
            expires_at=expired,
            size_bytes=1,
            content_type="audio/mpeg",
        )
        for _ in range(size)
    ]
    for candidate in candidates:
        candidate.storage_key = staging.build_staged_media_key(staged=candidate)
    StagedMedia.objects.bulk_create(candidates)
    deleted = []

    def delete(*, identity, key):
        deleted.append(key)

    monkeypatch.setattr(retention, "delete_stored_object", delete)
    staged = staging.stage_uploaded_audio(
        producer="synthetic",
        upload=SimpleUploadedFile("new.mp3", b"audio", content_type="audio/mpeg"),
    )
    assert len(deleted) == min(size, 4)
    assert StagedMedia.objects.filter(expires_at=expired).count() == max(size - 4, 0)
    assert StagedMedia.objects.filter(pk=staged.pk).exists()


@pytest.mark.django_db
def test_all_maintenance_phases_are_bounded(settings):
    from jobs.models import RemoteAttemptPrefix

    job = Job.objects.create(
        producer="synthetic",
        job_type="transcribe",
        input_data={},
        profile="ad-analysis-v1",
        state="succeeded",
        finished_at=timezone.now() - timedelta(days=100),
    )
    for n in range(7):
        RemoteAttemptPrefix.objects.create(
            job_id=job.pk, attempt=n + 1, prefix=f"voxhelm/jobs/{job.pk}/attempt-{n + 1}/"
        )
        PendingArtifactDeletion.objects.create(
            job_id=job.pk,
            kind="source",
            storage_backend="filesystem",
            storage_key=f"voxhelm/jobs/{job.pk}/pending-{n}.mp3",
        )
        staged = StagedMedia(
            producer="synthetic",
            original_filename="input.mp3",
            storage_backend="filesystem",
            expires_at=timezone.now(),
            size_bytes=1,
            content_type="audio/mpeg",
        )
        staged.storage_key = staging.build_staged_media_key(staged=staged)
        staged.save()
    cursor = None
    totals = [0, 0, 0]
    for _ in range(4):
        result = retention.prune_job_artifacts(batch_size=2, cursor=cursor)
        counts = [result.pending_deleted, result.attempt_prefixes_deleted, result.staged_deleted]
        assert all(count <= 2 for count in counts)
        totals = [a + b for a, b in zip(totals, counts, strict=True)]
        cursor = result.next_cursor
    assert totals == [7, 7, 7]
    assert cursor == {}
    # The job can become eligible after its phase already exhausted this sweep.
    retention.prune_job_artifacts(batch_size=2)
    assert not Job.objects.exists()


@pytest.mark.django_db
@pytest.mark.parametrize(
    ("args", "message"),
    [
        (("--cursor", "{"), "Expecting property name"),
        (("--cursor", '{"jobs": "broken"}'), "Invalid retention cursor for jobs"),
        (("--cursor", "null"), "Invalid retention cursor"),
        (("--batch-size", "0"), "Batch size must be"),
        (("--batch-size", "-1"), "Batch size must be"),
    ],
)
def test_command_rejects_invalid_options_before_creating_progress(args, message):
    from io import StringIO

    from django.core.management import CommandError, call_command

    from jobs.models import RetentionProgress

    with pytest.raises(CommandError, match=message):
        call_command("prune_job_artifacts", *args, stdout=StringIO())
    assert not RetentionProgress.objects.exists()


@pytest.mark.django_db
def test_command_persists_cursor_through_failures_and_validates_before_deleting(monkeypatch):
    from io import StringIO
    from uuid import uuid4

    from django.core.management import CommandError, call_command

    from jobs.models import RetentionProgress

    rows = [
        PendingArtifactDeletion.objects.create(
            job_id=uuid4(), kind="source", storage_backend="filesystem", storage_key="synthetic"
        )
        for _ in range(5)
    ]
    visited = []

    def fail(pk):
        visited.append(pk)
        return "failed"

    monkeypatch.setattr(retention, "process_pending_artifact_deletion", fail)
    for _ in range(3):
        with pytest.raises(CommandError, match="Could not delete"):
            call_command("prune_job_artifacts", batch_size=2, stdout=StringIO())
    assert visited == [row.pk for row in rows]
    assert RetentionProgress.objects.get().cursor == {}
    with pytest.raises(CommandError, match="Invalid retention cursor for jobs"):
        call_command("prune_job_artifacts", cursor='{"jobs": "broken"}', stdout=StringIO())
    assert visited == [row.pk for row in rows]
    call_command("prune_job_artifacts", dry_run=True, batch_size=2, stdout=StringIO())
    assert RetentionProgress.objects.get().cursor == {}


@pytest.mark.django_db(transaction=True)
@pytest.mark.parametrize("failure", ["storage", "row_delete", "storage_and_warning"])
def test_admission_isolates_cleanup_failures_and_keeps_retry_records(monkeypatch, caplog, failure):
    from django.db import DatabaseError

    from jobs.artifacts import FilesystemArtifactStore

    expired = timezone.now() - timedelta(days=1)
    for n in range(6):
        staging.stage_uploaded_audio(
            producer="synthetic",
            upload=SimpleUploadedFile(f"old-{n}.mp3", b"audio", content_type="audio/mpeg"),
        )
    StagedMedia.objects.update(expires_at=expired)
    candidates = list(StagedMedia.objects.order_by("expires_at", "pk"))
    failed = candidates[0]
    real_delete = FilesystemArtifactStore.delete
    real_row_delete = StagedMedia.delete
    attempted = []
    warnings = []
    warning_expiries = []

    def delete_object(self, *, key):
        attempted.append(key)
        if key == failed.storage_key and failure != "row_delete":
            raise OSError("synthetic-private-storage-error https://private.invalid/path")
        return real_delete(self, key=key)

    def delete_row(self, *args, **kwargs):
        if self.pk == failed.pk and failure == "row_delete":
            raise DatabaseError("synthetic-private-row-error https://private.invalid/path")
        return real_row_delete(self, *args, **kwargs)

    class FailingWarningHandler(logging.Handler):
        def emit(self, record):
            warnings.append(record.getMessage())
            warning_expiries.append(StagedMedia.objects.get(pk=failed.pk).expires_at)
            raise RuntimeError("synthetic warning handler failure")

    with monkeypatch.context() as patch:
        patch.setattr(FilesystemArtifactStore, "delete", delete_object)
        patch.setattr(StagedMedia, "delete", delete_row)
        if failure == "storage_and_warning":
            patch.setattr(staging.logger, "handlers", [FailingWarningHandler(logging.WARNING)])
        fresh = staging.stage_uploaded_audio(
            producer="synthetic",
            upload=SimpleUploadedFile("new.mp3", b"audio", content_type="audio/mpeg"),
        )
    assert attempted == [row.storage_key for row in candidates[:4]]
    assert StagedMedia.objects.filter(pk=fresh.pk).exists()
    assert StagedMedia.objects.filter(pk=failed.pk).exists()
    # The two unattempted rows keep their expiry; the failed one is deferred behind
    # them (still expired) so it cannot starve later bounded passes.
    assert StagedMedia.objects.filter(expires_at=expired).count() == 2
    failed.refresh_from_db()
    assert expired < failed.expires_at <= timezone.now()
    if failure == "storage_and_warning":
        assert warning_expiries == [failed.expires_at]
    diagnostics = "\n".join(warnings) if failure == "storage_and_warning" else caplog.text
    assert str(failed.pk) in diagnostics
    assert "synthetic-private" not in diagnostics
    assert "private.invalid" not in diagnostics
    assert failed.storage_key not in diagnostics
    staging.cleanup_expired_staged_media()
    assert not StagedMedia.objects.filter(expires_at=expired).exists()


@pytest.mark.django_db
@pytest.mark.parametrize("record_fails", [False, True])
def test_discard_failure_logs_staged_id_without_private_detail(monkeypatch, caplog, record_fails):
    staged = staging.stage_uploaded_audio(
        producer="synthetic",
        upload=SimpleUploadedFile("discard.mp3", b"audio", content_type="audio/mpeg"),
    )

    def fail_delete(**kwargs):
        raise OSError("synthetic-private-storage-error https://private.invalid/path")

    monkeypatch.setattr(staging, "delete_staged_media", fail_delete)
    if record_fails:

        def fail_save(self, *args, **kwargs):
            raise OSError("private")

        monkeypatch.setattr(StagedMedia, "save", fail_save)
    staging.discard_unfinished_staged_media(staged=staged)
    action = "operator_recovery" if record_fails else "retry_on_expiry"
    assert f"staged={staged.id} action={action}" in caplog.text
    assert "private" not in caplog.text


@pytest.mark.django_db(transaction=True)
def test_admission_cleanup_tries_an_unreachable_store_once(monkeypatch):
    def identity(host):
        return {"backend": "s3", "endpoint_url": f"https://{host}.example.test", "bucket": "b"}

    for minutes, host in ((4, "down"), (3, "down"), (2, "healthy")):
        staged = StagedMedia(
            producer="synthetic",
            original_filename="input.mp3",
            storage_backend="s3",
            storage_identity=identity(host),
            expires_at=timezone.now() - timedelta(minutes=minutes),
            size_bytes=1,
            content_type="audio/mpeg",
        )
        staged.storage_key = staging.build_staged_media_key(staged=staged)
        staged.save()
    tried = []

    def delete(*, identity, key):
        tried.append(identity["endpoint_url"])
        if "down" in identity["endpoint_url"]:
            raise ConnectionError("synthetic outage")

    monkeypatch.setattr(retention, "delete_stored_object", delete)
    staging.cleanup_expired_staged_media()
    assert tried == ["https://down.example.test", "https://healthy.example.test"]
    assert StagedMedia.objects.count() == 2
