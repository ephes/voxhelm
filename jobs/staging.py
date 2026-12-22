from __future__ import annotations

import logging
import shutil
import uuid
from collections.abc import Iterator
from contextlib import closing, suppress
from datetime import timedelta
from pathlib import Path

from django.conf import settings
from django.db import transaction
from django.utils import timezone

from jobs.artifacts import (
    current_artifact_store_identity,
    get_artifact_store,
    get_artifact_store_for_identity,
)
from jobs.media import (
    DownloadedMedia,
    detect_media_suffix,
    is_video_path,
    reserve_temp_media_path,
    write_uploaded_media_to_tempfile,
)
from jobs.models import Job, StagedMedia
from transcriptions.errors import ApiError

logger = logging.getLogger(__name__)

ADMISSION_CLEANUP_LIMIT = 4

# A registration whose object is still uploading must not look expired to the
# cleanup of a concurrent request, however short the configured retention is.
STAGED_UPLOAD_IN_PROGRESS_SECONDS = 24 * 60 * 60


def stage_uploaded_audio(*, producer: str, upload) -> StagedMedia:
    """Store an uploaded audio file as staged media and return its row.

    The ``StagedMedia`` row is committed before the object is uploaded, so a
    upload is tracked during its in-progress lease. If the upload or the final
    row update fails, the object and the row are removed again; if
    that removal fails too, the row stays and expiry cleanup retries it.

    Must not run inside a caller's transaction: a rollback there would drop the
    row and orphan the object. The durable registration block enforces this.
    """
    cleanup_expired_staged_media(limit=ADMISSION_CLEANUP_LIMIT)
    upload_size = upload.size or 0
    limit_message = (
        "Uploaded file exceeded the configured "
        f"{settings.VOXHELM_BATCH_MAX_STAGED_UPLOAD_MIB} MiB batch staging limit."
    )
    if upload_size > settings.VOXHELM_BATCH_MAX_STAGED_UPLOAD_BYTES:
        raise ApiError(limit_message)

    content_type = (getattr(upload, "content_type", "") or "").lower()
    original_filename = Path(upload.name or "upload").name or "upload"
    suffix = detect_media_suffix(original_filename, content_type)
    if not suffix:
        raise ApiError("Unsupported uploaded media type for batch staging.")
    if is_video_path(Path(f"input{suffix}"), content_type=content_type):
        raise ApiError(
            "Batch staged uploads currently support audio only. Use URL input for video."
        )

    def bounded_chunks() -> Iterator[bytes]:
        copied = 0
        for chunk in upload.chunks():
            copied += len(chunk)
            if copied > settings.VOXHELM_BATCH_MAX_STAGED_UPLOAD_BYTES:
                raise ApiError(limit_message)
            yield chunk

    temp_path = write_uploaded_media_to_tempfile(bounded_chunks(), suffix=suffix)
    try:
        upload_size = temp_path.stat().st_size
        if upload_size == 0:
            raise ApiError("Uploaded audio file is empty.")
        store = get_artifact_store()
        upload_deadline = timezone.now() + timedelta(seconds=STAGED_UPLOAD_IN_PROGRESS_SECONDS)
        staged = StagedMedia(
            id=uuid.uuid4(),
            producer=producer,
            original_filename=original_filename,
            content_type=content_type or "application/octet-stream",
            size_bytes=upload_size,
            storage_backend=store.backend_name,
            storage_identity=current_artifact_store_identity(),
            expires_at=upload_deadline,
        )
        staged.storage_key = build_staged_media_key(staged=staged)
        with transaction.atomic(durable=True):
            staged.save(force_insert=True)
        try:
            stored = store.put_file(
                key=staged.storage_key,
                source_path=temp_path,
                content_type=staged.content_type,
            )
            if stored.size_bytes != upload_size:
                raise RuntimeError("Artifact store reported an unexpected staged upload size.")
            staged.storage_backend = stored.backend
            staged.storage_key = stored.key
            # Retention counts from the finished upload; until here the row
            # carried the in-progress expiry.
            finished_at = timezone.now()
            staged.expires_at = finished_at + timedelta(
                seconds=settings.VOXHELM_STAGED_INPUT_RETENTION_SECONDS
            )
            # Own atomic block: a failed update must leave the connection usable
            # for the compensation below even when a transaction is open.
            with transaction.atomic():
                completed = StagedMedia.objects.filter(
                    pk=staged.pk,
                    expires_at=upload_deadline,
                    expires_at__gt=finished_at,
                ).update(
                    storage_backend=staged.storage_backend,
                    storage_key=staged.storage_key,
                    expires_at=staged.expires_at,
                )
                if not completed:
                    raise ApiError("Staged upload has expired. Stage the media again.")
        except BaseException:
            discard_unfinished_staged_media(staged=staged)
            raise
        return staged
    finally:
        temp_path.unlink(missing_ok=True)


def discard_unfinished_staged_media(*, staged: StagedMedia) -> None:
    """Remove the object and row of a staging attempt that did not complete.

    Ordinary cleanup and logging failures preserve the original error. The row
    is kept, or written again if something removed it meanwhile: it is the
    record expiry cleanup uses to retry the object deletion.
    """
    try:
        delete_staged_media(staged=staged, missing_ok=False)
    except Exception:
        with suppress(Exception):
            logger.error(
                "batch_staging_cleanup_failure staged=%s action=retry_on_expiry", staged.id
            )
        try:
            staged.expires_at = timezone.now()
            staged.save()
        except Exception:
            with suppress(Exception):
                logger.error(
                    "batch_staging_cleanup_record_failure staged=%s action=operator_recovery",
                    staged.id,
                )


def cleanup_expired_staged_media(
    *, exclude_upload_id: str | None = None, limit: int = ADMISSION_CLEANUP_LIMIT
) -> None:
    from jobs.retention import StoreOutages, delete_expired_staged_upload, staged_candidates

    if limit < 1:
        raise ValueError("Cleanup limit must be positive.")
    now = timezone.now()
    expired = staged_candidates(now=now, include_profile_backstop=False)
    if exclude_upload_id:
        expired = expired.exclude(id=exclude_upload_id)
    outages = StoreOutages()
    for upload_id, identity in list(
        expired.order_by("expires_at", "pk").values_list("pk", "storage_identity")[:limit]
    ):
        if outages.covers(identity):
            continue
        try:
            delete_expired_staged_upload(
                staged_pk=upload_id, now=now, include_profile_backstop=False
            )
        except Exception as exc:
            # Leave the row for maintenance retry. Log only its public identifier:
            # storage/DB exceptions may contain private keys, URLs or credentials.
            defer_failed_staged_cleanup(upload_id)
            with suppress(Exception):
                logger.warning(
                    "Could not clean expired staged upload %s; maintenance will retry.", upload_id
                )
            outages.record(identity, exc)


def defer_failed_staged_cleanup(upload_id: uuid.UUID) -> None:
    """Move a failed row behind other expired uploads; it stays expired.

    Admission cleanup takes the oldest expiries first within a small limit, so rows
    whose deletion keeps failing would otherwise be retried forever while newer
    expired uploads are never reached.
    """
    try:
        now = timezone.now()
        StagedMedia.objects.filter(pk=upload_id, expires_at__lte=now).update(expires_at=now)
    except Exception:
        with suppress(Exception):
            logger.warning("Could not defer cleanup of expired staged upload %s.", upload_id)


class StagedMediaAlreadyClaimed(ApiError):
    """The staged upload is already attached to another job."""


def get_staged_media_for_submission(*, producer: str, upload_id: str) -> StagedMedia:
    try:
        staged = StagedMedia.objects.select_for_update().get(id=upload_id, producer=producer)
    except (StagedMedia.DoesNotExist, ValueError) as exc:
        raise ApiError("Unknown input.upload_id.") from exc
    if staged.claimed_by_job_id is not None:
        raise StagedMediaAlreadyClaimed("input.upload_id has already been attached to a job.")
    if staged.expires_at <= timezone.now():
        raise ApiError("input.upload_id has expired. Stage the media again.")
    return staged


def claim_staged_media_for_job(*, staged: StagedMedia, job: Job) -> None:
    staged.claimed_by_job = job
    staged.claimed_at = timezone.now()
    staged.save(update_fields=["claimed_by_job", "claimed_at"])


def release_staged_media_claims_for_job(*, job: Job) -> None:
    StagedMedia.objects.filter(claimed_by_job=job).update(
        claimed_by_job=None,
        claimed_at=None,
    )


def materialize_staged_media(*, staged: StagedMedia) -> DownloadedMedia:
    suffix = detect_media_suffix(staged.original_filename, staged.content_type)
    if not suffix:
        raise RuntimeError("Staged media no longer has a supported media type.")
    if is_video_path(Path(staged.original_filename), content_type=staged.content_type):
        raise RuntimeError("Uploaded video batch input is not implemented yet.")

    target_path = reserve_temp_media_path(suffix=suffix)
    try:
        store = get_artifact_store_for_identity(staged.storage_identity)
        with (
            closing(
                store.open_reader(key=staged.storage_key, expected_size_bytes=staged.size_bytes)
            ) as source,
            target_path.open("wb") as target,
        ):
            shutil.copyfileobj(source, target)
        if target_path.stat().st_size != staged.size_bytes:
            raise ValueError("Staged input copy size differs from the recorded size.")
    except Exception as exc:
        target_path.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to materialize staged input: {exc}") from exc
    return DownloadedMedia(
        path=target_path,
        content_type=staged.content_type,
        source_url="",
        source_name=staged.original_filename,
        source_kind="upload",
    )


def delete_staged_media(*, staged: StagedMedia, missing_ok: bool) -> None:
    try:
        store = get_artifact_store_for_identity(staged.storage_identity)
        try:
            store.delete(key=staged.storage_key)
        except FileNotFoundError:
            if not missing_ok:
                raise
    except Exception:
        if not missing_ok:
            raise
        with suppress(Exception):
            logger.warning("Could not remove staged upload %s; cleanup will retry.", staged.pk)
        return
    staged.delete()


def serialize_staged_media(staged: StagedMedia) -> dict[str, object]:
    return {
        "id": str(staged.id),
        "object": "staged_media",
        "filename": staged.original_filename,
        "content_type": staged.content_type,
        "size_bytes": staged.size_bytes,
        "created_at": staged.created_at.isoformat().replace("+00:00", "Z"),
        "expires_at": staged.expires_at.isoformat().replace("+00:00", "Z"),
    }


def build_staged_media_key(*, staged: StagedMedia) -> str:
    safe_name = staged.original_filename.replace("/", "-")
    prefix = settings.VOXHELM_ARTIFACT_PREFIX.strip("/")
    return f"{prefix}/staged-inputs/{staged.id}/{safe_name}"
