from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
import secrets
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import PurePosixPath
from sys import float_info
from typing import Any, cast
from uuid import UUID

from django.conf import settings
from django.core.exceptions import ValidationError
from django.db import transaction
from django.db.models import Case, Count, F, IntegerField, Q, Value, When
from django.db.models.functions import Coalesce, Greatest
from django.http import HttpRequest
from django.utils import timezone

from jobs.artifacts import (
    current_artifact_store_identity,
    get_artifact_store_for_identity,
    is_transient_store_error,
)
from jobs.media import validate_allowed_media_url
from jobs.models import (
    Job,
    JobArtifact,
    PendingArtifactDeletion,
    RemoteAttemptPrefix,
    StagedMedia,
    Worker,
)
from jobs.retention import (
    PRUNABLE_ARTIFACT_KINDS,
    drain_pending_artifact_deletions,
    queue_replaced_intermediate_objects,
)
from jobs.services import (
    DEFAULT_TRANSCRIPTION_OUTPUT_FORMATS,
    isoformat_or_none,
    job_wants_word_timestamps,
    reconcile_remote_job_state,
    serialize_job,
    transcription_diarization_enabled,
    transcription_diarization_payload,
    transcription_diarization_strategy,
    validate_known_speaker_reference_urls,
)
from jobs.staging import delete_staged_media, release_staged_media_claims_for_job
from transcriptions import windows
from transcriptions.chapter_windows import (
    CHAPTER_WINDOWS_ARTIFACT_FORMAT,
    CHAPTER_WINDOWS_ARTIFACT_NAME,
    CHAPTER_WINDOWS_CONTENT_TYPE,
    expected_chapter_windows_identity,
)
from transcriptions.errors import ApiError
from transcriptions.known_speaker import (
    ANONYMOUS_STRATEGY,
    KNOWN_SPEAKER_STRATEGY,
    KnownSpeakerConfig,
)
from transcriptions.profiles import (
    WORDS_ARTIFACT_FORMAT,
    WORDS_ARTIFACT_NAME,
    WORDS_CONTENT_TYPE,
    TranscriptionProfile,
    get_transcription_profile,
)
from transcriptions.service import (
    COHERE_BACKEND_NAME,
    cohere_supports_language,
    is_cohere_model_request,
    known_speaker_backend_chain,
    resolve_backend_name_for_model,
    resolve_model_name_for_backend,
)

TRANSCRIPT_ARTIFACTS_BY_FORMAT: dict[str, tuple[str, str]] = {
    "text": ("transcript.txt", JobArtifact.Kind.TRANSCRIPT_TEXT),
    "json": ("transcript.json", JobArtifact.Kind.TRANSCRIPT_JSON),
    "vtt": ("transcript.vtt", JobArtifact.Kind.TRANSCRIPT_VTT),
    "dote": ("transcript.dote.json", JobArtifact.Kind.TRANSCRIPT_DOTE),
    "podlove": ("transcript.podlove.json", JobArtifact.Kind.TRANSCRIPT_PODLOVE),
}
TRANSCRIPT_CONTENT_TYPES_BY_FORMAT: dict[str, str] = {
    "text": "text/plain; charset=utf-8",
    "json": "application/json",
    "vtt": "text/vtt; charset=utf-8",
    "dote": "application/json",
    "podlove": "application/json",
}
TRANSCRIPT_FORMATS_BY_KIND: dict[str, str] = {
    kind: format_name for format_name, (_name, kind) in TRANSCRIPT_ARTIFACTS_BY_FORMAT.items()
}
REMOTE_SIDE_ARTIFACT_KINDS: set[str] = {
    JobArtifact.Kind.SOURCE,
    JobArtifact.Kind.EXTRACTED_AUDIO,
    JobArtifact.Kind.TRANSCRIPT_SPEAKERS,
}
REMOTE_RESULT_METADATA_KEYS: set[str] = {
    "backend",
    "requested_model",
    "model",
    "language",
    "duration_seconds",
    "processing_seconds",
    "media_duration_seconds",
    "covered_seconds",
    "source_url",
    "source_name",
    "source_content_type",
}
REMOTE_RESULT_METADATA_STRING_KEYS: set[str] = {
    "backend",
    "requested_model",
    "model",
    "language",
    "source_name",
    "source_content_type",
}
REMOTE_RESULT_METADATA_NUMBER_KEYS: set[str] = {
    "duration_seconds",
    "processing_seconds",
    # Set by whisper.cpp runs (transcriptions/coverage.py).
    "media_duration_seconds",
    "covered_seconds",
}
REMOTE_METADATA_STRING_MAX_LENGTH = 256
REMOTE_METADATA_INTEGER_MAX = int(float_info.max)
PROFILE_IDENTITY_STRING_KEYS: set[str] = {
    "profile",
    "backend",
    "model",
    "model_repo",
    "model_revision",
    "model_sha256",
    "cli",
    "cli_version",
    "mlx_version",
}
PROFILE_SETTINGS_KEYS: set[str] = {
    "chunk_seconds",
    "overlap_seconds",
    "local_attention",
    "max_sentence_seconds",
    "decoding",
    "precision",
}
KNOWN_SPEAKER_SUMMARY_STRING_KEYS: set[str] = {
    "strategy",
    "embedding_model",
    "embedding_version",
    "episode_voiceprint_skipped",
}
KNOWN_SPEAKER_SUMMARY_INTEGER_KEYS: set[str] = {
    "segment_count",
    "confident_segment_count",
    "uncertain_segment_count",
    "mixed_segment_count",
    "turn_corroborated_segment_count",
    "resegmented_segment_count",
    "speaker_track_segment_count",
    "episode_voiceprint_segment_count",
    "episode_voiceprint_relabelled_count",
}
KNOWN_SPEAKER_SUMMARY_NUMBER_KEYS: set[str] = {
    "min_segment_duration",
    "auto_accept_margin",
    "min_top_similarity",
    "mixed_window_duration",
    "mixed_window_hop",
    "mixed_window_margin",
    "mixed_window_min_similarity",
    "turn_corroborated_min_similarity",
    "resegment_hop",
    "speaker_track_hop",
    "short_segment_margin",
    "margin_median",
}
SUMMARY_STRING_MAX_LENGTH = 256
SPEAKER_SIDECAR_CONTENT_TYPE = "application/json"
CLAIM_UPDATE_CANDIDATE_LIMIT = 10
# Bounded claim scans (see remote_claim_candidates): each scan hydrates and validates
# at most CLAIM_SCAN_LIMIT queued/expired jobs, and one poll runs at most
# CLAIM_SCAN_ROUNDS scans (a second only after losing a conditional-claim race).
CLAIM_SCAN_LIMIT = 100
CLAIM_SCAN_ROUNDS = 2
EXHAUSTED_LEASE_RECONCILIATION_LIMIT = 16
# A job changed shortly before a sweep started still counts as changed during it: a
# requeue samples its timestamp before waiting for the SQLite write lock (busy
# timeout 5 s) and commits after the sweep's read. 30 s covers that wait plus the
# settlement work; a writer slower than that is found when the sweep wraps.
CLAIM_SCAN_CHANGE_GRACE_SECONDS = 30
CLAIM_SCAN_CURSOR_VERSION = 1
# A completion manifest names at most a handful of artifacts; the cap bounds the
# per-artifact validation and store stat() calls before any of them run.
REMOTE_ARTIFACT_MANIFEST_LIMIT = 32
# Cumulative wall time for the per-artifact store checks of one completion. Checked
# before every object request; a single request is bounded by the store client's own
# timeouts (filesystem: none needed; S3: the client's connect/read timeouts).
REMOTE_ARTIFACT_VERIFY_BUDGET_SECONDS = 30.0
# JobArtifact column limits; PositiveBigIntegerField is a signed 64-bit column.
ARTIFACT_FIELD_MAX_LENGTHS = {"name": 255, "storage_key": 512, "content_type": 255}
ARTIFACT_SIZE_BYTES_MAX = 2**63 - 1
WORKER_HEARTBEAT_JSON_MAX_DEPTH = 100


@dataclass(frozen=True)
class RemoteClaim:
    job: Job
    lease_token: str
    # The claiming worker's advertised capabilities; the STT target is chosen
    # per worker from them.
    capabilities: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ResolvedSttTarget:
    backend: str
    model: str


def require_worker_token(request: HttpRequest, payload: dict[str, Any] | None = None) -> str:
    header = request.headers.get("Authorization", "")
    if not header.startswith("Bearer "):
        raise ApiError(
            "Missing worker bearer token.",
            status=401,
            error_type="authentication_error",
        )

    presented = header.removeprefix("Bearer ").strip()
    matched_worker_id = ""
    for worker_id, token in settings.VOXHELM_WORKER_TOKENS.items():
        # Compare bytes: compare_digest raises TypeError on non-ASCII str.
        if hmac.compare_digest(presented.encode("utf-8"), token.encode("utf-8")):
            matched_worker_id = worker_id
            break
    if not matched_worker_id:
        raise ApiError(
            "Invalid worker bearer token.",
            status=401,
            error_type="authentication_error",
        )

    if payload is not None:
        validate_worker_payload_identity(worker_id=matched_worker_id, payload=payload)
    return matched_worker_id


def validate_worker_payload_identity(*, worker_id: str, payload: dict[str, Any]) -> None:
    if "worker_id" not in payload:
        return
    requested_worker_id = payload.get("worker_id")
    if requested_worker_id != worker_id:
        raise ApiError(
            "Worker token is not authorized for the requested worker_id.",
            status=403,
            error_type="permission_error",
        )


def record_worker_heartbeat(*, worker_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    capabilities = optional_object(payload.get("capabilities"), "capabilities")
    hostname = optional_string(payload.get("hostname")) or ""
    running_job_ids = normalize_string_list(payload.get("running_job_ids"), "running_job_ids")
    concurrency = optional_positive_int(payload.get("concurrency"), "concurrency") or 1
    validate_heartbeat_storage_text(hostname, "hostname")
    try:
        Worker._meta.get_field("hostname").run_validators(hostname)
    except ValidationError as exc:
        raise ApiError("hostname exceeds the supported length.") from exc
    # PositiveIntegerField's portable range, including stricter database backends.
    if concurrency > 2**31 - 1:
        raise ApiError("concurrency must be between 1 and 2147483647.")
    validate_heartbeat_storage_json(capabilities, "capabilities")
    validate_heartbeat_storage_json(running_job_ids, "running_job_ids")
    now = timezone.now()

    worker, created = Worker.objects.get_or_create(
        worker_id=worker_id,
        defaults={
            "hostname": hostname,
            "capabilities": capabilities,
            "concurrency": concurrency,
            "running_job_ids": running_job_ids,
            "last_seen_at": now,
        },
    )
    if not created:
        ensure_worker_enabled(worker_id)
    if not created:
        worker.hostname = hostname
        worker.capabilities = capabilities
        worker.concurrency = concurrency
        worker.running_job_ids = running_job_ids
        worker.last_seen_at = now
        worker.save(
            update_fields=[
                "hostname",
                "capabilities",
                "concurrency",
                "running_job_ids",
                "last_seen_at",
                "updated_at",
            ]
        )

    return {
        "worker_id": worker.worker_id,
        "enabled": worker.enabled,
        "server_time": isoformat_or_none(now),
        "poll_after_seconds": settings.VOXHELM_REMOTE_WORKER_POLL_SECONDS,
    }


def validate_heartbeat_storage_text(value: str, field_name: str) -> None:
    if "\x00" in value:
        raise ApiError(f"{field_name} must not contain NUL characters.")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ApiError(f"{field_name} must contain valid Unicode text.") from exc


def validate_heartbeat_storage_json(value: object, field_name: str) -> None:
    try:
        json.dumps(value, allow_nan=False, ensure_ascii=False).encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError, RecursionError) as exc:
        raise ApiError(f"{field_name} must contain finite, valid JSON.") from exc
    # JSON escapes NUL, but stricter databases still reject it in strings/keys.
    pending = [(value, 1)]
    while pending:
        item, depth = pending.pop()
        if isinstance(item, str):
            validate_heartbeat_storage_text(item, field_name)
        elif isinstance(item, (dict, list, tuple)):
            if depth > WORKER_HEARTBEAT_JSON_MAX_DEPTH:
                raise ApiError(
                    f"{field_name} exceeds {WORKER_HEARTBEAT_JSON_MAX_DEPTH} JSON nesting levels."
                )
            children = [*item.keys(), *item.values()] if isinstance(item, dict) else item
            pending.extend((child, depth + 1) for child in children)


def claim_remote_work(*, worker_id: str, payload: dict[str, Any]) -> RemoteClaim | None:
    ensure_worker_enabled(worker_id)
    max_jobs = optional_positive_int(payload.get("max_jobs"), "max_jobs") or 1
    if max_jobs < 1:
        raise ApiError("max_jobs must be at least 1.")
    capabilities = optional_object(payload.get("capabilities"), "capabilities")
    expire_exhausted_remote_leases(timezone.now())
    for _ in range(CLAIM_SCAN_ROUNDS):
        now = timezone.now()
        candidates = remote_claim_candidates(
            worker_id=worker_id, now=now, capabilities=capabilities
        )
        if not candidates:
            return None

        with transaction.atomic():
            lock_worker_for_claim(worker_id=worker_id, now=now)
            now = timezone.now()
            if not worker_has_claim_capacity(
                worker_id=worker_id,
                requested_max_jobs=max_jobs,
                now=now,
            ):
                return None
            # Fair-share: yield this round to a fresh, idle, less-loaded peer so
            # both workers converge on ~50/50 instead of the fastest poller
            # winning every race. No eligible peer => never defers.
            if worker_should_defer_for_fairness(
                worker_id=worker_id, now=now, candidates=candidates
            ):
                return None

            for candidate in candidates:
                next_attempt = candidate.attempt_count + 1
                artifact_prefix = build_attempt_artifact_prefix(job=candidate, attempt=next_attempt)
                artifact_store_identity = current_artifact_store_identity()
                lease_token = secrets.token_urlsafe(32)
                lease_token_hash = hash_lease_token(lease_token)
                lease_expires_at = now + timedelta(
                    seconds=settings.VOXHELM_REMOTE_WORKER_LEASE_SECONDS
                )
                updated = (
                    Job.objects.filter(
                        id=candidate.id,
                        execution_mode=Job.ExecutionMode.REMOTE_PULL,
                        job_type=Job.JobType.TRANSCRIBE,
                        attempt_count=candidate.attempt_count,
                    )
                    .filter(claimable_job_filter(now))
                    .update(
                        state=Job.State.RUNNING,
                        assigned_worker_id=worker_id,
                        lease_token_hash=lease_token_hash,
                        lease_expires_at=lease_expires_at,
                        attempt_count=F("attempt_count") + 1,
                        leased_artifact_prefix=artifact_prefix,
                        leased_artifact_store=artifact_store_identity,
                        started_at=Coalesce("started_at", Value(now)),
                        last_worker_heartbeat_at=now,
                        worker_progress={},
                        error_detail="",
                    )
                )
                if updated == 1:
                    if candidate.profile:
                        # Durable with the lease and before any upload: objects this
                        # attempt stores stay findable even if no completion lists them.
                        RemoteAttemptPrefix.objects.create(
                            job_id=candidate.id,
                            attempt=next_attempt,
                            prefix=artifact_prefix,
                            storage_identity=artifact_store_identity,
                        )
                    job = Job.objects.get(id=candidate.id)
                    return RemoteClaim(job=job, lease_token=lease_token, capabilities=capabilities)
    return None


@dataclass(frozen=True)
class ClaimScanCursor:
    """Position of the last job a worker's current sweep rejected, in claim order."""

    priority_rank: int
    created_at: datetime
    job_id: UUID
    sweep_started_at: datetime
    capabilities: str

    def as_json(self) -> dict[str, Any]:
        return {
            "v": CLAIM_SCAN_CURSOR_VERSION,
            "priority_rank": self.priority_rank,
            "created_at": self.created_at.isoformat(),
            "id": str(self.job_id),
            "sweep_started_at": self.sweep_started_at.isoformat(),
            "capabilities": self.capabilities,
        }


def claim_capabilities_fingerprint(capabilities: dict[str, Any]) -> str:
    encoded = json.dumps(capabilities, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8", errors="surrogatepass")).hexdigest()


def stored_claim_scan_cursor(worker_id: str) -> object:
    return (
        Worker.objects.filter(worker_id=worker_id)
        .values_list("claim_scan_cursor", flat=True)
        .first()
    )


def parse_claim_scan_cursor(
    raw: object, *, now: datetime, fingerprint: str
) -> ClaimScanCursor | None:
    """The worker's stored sweep position, or None to scan from the top.

    A missing, malformed, foreign-version or other-capabilities cursor, or one whose
    sweep claims to start in the future (a clock step), is dropped: the scan then
    restarts from the head of the queue, which is always safe. There is no age limit:
    a sweep through a large backlog must be able to reach its end, and a finished
    sweep restarts from the top anyway.
    """
    if not isinstance(raw, dict) or raw.get("v") != CLAIM_SCAN_CURSOR_VERSION:
        return None
    try:
        cursor = ClaimScanCursor(
            priority_rank=int(raw["priority_rank"]),
            created_at=datetime.fromisoformat(str(raw["created_at"])),
            job_id=UUID(str(raw["id"])),
            sweep_started_at=datetime.fromisoformat(str(raw["sweep_started_at"])),
            capabilities=str(raw["capabilities"]),
        )
    except KeyError, TypeError, ValueError, OverflowError:
        return None
    if timezone.is_naive(cursor.created_at) or timezone.is_naive(cursor.sweep_started_at):
        return None
    if cursor.capabilities != fingerprint or cursor.sweep_started_at > now:
        return None
    return cursor


def claim_scan_after(cursor: ClaimScanCursor) -> Q:
    """Jobs strictly after the cursor in (priority rank, created_at, id) order."""
    return (
        Q(priority_rank__gt=cursor.priority_rank)
        | Q(priority_rank=cursor.priority_rank, created_at__gt=cursor.created_at)
        | Q(
            priority_rank=cursor.priority_rank,
            created_at=cursor.created_at,
            pk__gt=cursor.job_id,
        )
    )


def claim_scan_changed_since(started_at: datetime, *, now: datetime) -> Q:
    """Jobs that may have become claimable or changed in ``[started_at, now]``.

    Every state transition back to the queue and every job creation stamps
    ``updated_at``; an expired lease turns claimable without a write, at its
    ``lease_expires_at``. Rows stamped after ``now`` (only possible after a backward
    clock step) do not count, so they cannot pin every scan to the top; the sweep's
    end still reaches them.
    """
    return Q(updated_at__gte=started_at, updated_at__lte=now) | Q(
        state=Job.State.RUNNING, lease_expires_at__gte=started_at
    )


def remote_claim_candidates(
    *, worker_id: str, now: datetime, capabilities: dict[str, Any]
) -> list[Job]:
    """Up to ten claimable jobs this worker can run, in priority/FIFO order.

    Each call hydrates at most ``CLAIM_SCAN_LIMIT`` jobs. A worker-owned cursor lets a
    sweep continue across polls (and API processes) past a large incompatible backlog.
    The cursor only moves across jobs this sweep rejected before its first eligible
    one, so an eligible job that was not leased (capacity, fairness, a lost race) is
    found again next poll. Priority stays correct: before resuming, one query checks
    whether any claimable job at or before the cursor was created, requeued, updated
    or had its lease expire since the sweep started; if so (or the worker's
    capabilities changed) the scan restarts from the top, so a new high-priority job
    is never hidden behind the cursor. An exhausted continuation wraps to the top in
    the same poll, and a scan that reaches the end without an eligible job starts the
    next sweep at the top, so changes no timestamp records (server configuration) are
    seen after at most one full sweep.

    Only the Python-side hydration and validation is bounded: the database still
    evaluates and orders the claimable set for the existence check and the page.
    """
    candidates = (
        Job.objects.filter(
            execution_mode=Job.ExecutionMode.REMOTE_PULL,
            job_type=Job.JobType.TRANSCRIBE,
        )
        .filter(claimable_job_filter(now))
        .annotate(
            priority_rank=Case(
                When(priority=Job.Priority.HIGH, then=Value(0)),
                When(priority=Job.Priority.NORMAL, then=Value(1)),
                When(priority=Job.Priority.LOW, then=Value(2)),
                default=Value(3),
                output_field=IntegerField(),
            )
        )
        .order_by("priority_rank", "created_at", "pk")
    )

    fingerprint = claim_capabilities_fingerprint(capabilities)
    stored = stored_claim_scan_cursor(worker_id)
    cursor = parse_claim_scan_cursor(stored, now=now, fingerprint=fingerprint)
    if (
        cursor is not None
        and candidates.exclude(claim_scan_after(cursor))
        .filter(claim_scan_changed_since(cursor.sweep_started_at, now=now))
        .exists()
    ):
        # Something new sorts at or before the cursor: restart from the top.
        cursor = None
    rows: list[Job] = []
    if cursor is not None:
        rows = list(candidates.filter(claim_scan_after(cursor))[:CLAIM_SCAN_LIMIT])
        if not rows:
            cursor = None  # The sweep reached the end: wrap within this poll.
    if cursor is None:
        sweep_started_at = now - timedelta(seconds=CLAIM_SCAN_CHANGE_GRACE_SECONDS)
        rows = list(candidates[:CLAIM_SCAN_LIMIT])
    else:
        sweep_started_at = cursor.sweep_started_at

    eligible: list[Job] = []
    last_rejected: Job | None = None
    for candidate in rows:
        if remote_payload_is_claimable(candidate) and worker_can_run_job(candidate, capabilities):
            eligible.append(candidate)
            if len(eligible) >= CLAIM_UPDATE_CANDIDATE_LIMIT:
                break
        elif not eligible:
            last_rejected = candidate

    next_cursor: ClaimScanCursor | None = cursor
    if last_rejected is not None:
        next_cursor = ClaimScanCursor(
            priority_rank=int(cast(Any, last_rejected).priority_rank),
            created_at=last_rejected.created_at,
            job_id=last_rejected.pk,
            sweep_started_at=sweep_started_at,
            capabilities=fingerprint,
        )
    if not eligible and len(rows) < CLAIM_SCAN_LIMIT:
        next_cursor = None  # Everything after the cursor was rejected: start over.
    # Stored outside the claim transaction: no URL checks under its write lock, and
    # any API process can continue this worker's next bounded scan. An unchanged
    # cursor (an idle poll) is not rewritten, so idle polls take no SQLite write lock.
    serialized = next_cursor.as_json() if next_cursor is not None else {}
    if serialized != stored:
        Worker.objects.filter(worker_id=worker_id).update(claim_scan_cursor=serialized)
    return eligible


def heartbeat_remote_work(
    *,
    worker_id: str,
    job_id: UUID,
    payload: dict[str, Any],
) -> dict[str, Any]:
    lease_token = require_lease_token(payload)
    progress = normalize_progress(payload.get("progress"))
    now = timezone.now()
    lease_expires_at = now + timedelta(seconds=settings.VOXHELM_REMOTE_WORKER_LEASE_SECONDS)
    owned = Job.objects.filter(
        id=job_id,
        execution_mode=Job.ExecutionMode.REMOTE_PULL,
        state=Job.State.RUNNING,
        assigned_worker_id=worker_id,
        lease_token_hash=hash_lease_token(lease_token),
    )
    owned.filter(lease_expires_at__gt=now).filter(
        Q(last_worker_heartbeat_at__lt=now) | Q(last_worker_heartbeat_at__isnull=True)
    ).update(
        lease_expires_at=Greatest("lease_expires_at", Value(lease_expires_at)),
        last_worker_heartbeat_at=now,
        worker_progress=progress,
    )
    # A delayed same-lease request is successful without publishing old progress.
    # Re-read all response fields together, checking ownership at response time.
    current = (
        owned.filter(lease_expires_at__gt=timezone.now())
        .values("lease_expires_at", "last_worker_heartbeat_at")
        .first()
    )
    if current is None:
        raise lease_conflict()
    return {
        "job_id": str(job_id),
        "lease_expires_at": isoformat_or_none(current["lease_expires_at"]),
        "server_time": isoformat_or_none(current["last_worker_heartbeat_at"]),
    }


def complete_remote_work(
    *,
    worker_id: str,
    job_id: UUID,
    payload: dict[str, Any],
) -> dict[str, Any]:
    lease_token = require_lease_token(payload)
    raw_artifacts = payload.get("artifacts")
    result_metadata_payload = optional_object(payload.get("result_metadata"), "result_metadata")
    result_text = require_result_text(payload.get("result_text"))
    current_job = Job.objects.get(id=job_id)
    if not is_same_successful_completion(
        job=current_job,
        worker_id=worker_id,
        lease_token=lease_token,
    ):
        validate_active_lease(job=current_job, worker_id=worker_id, lease_token=lease_token)
        validate_remote_artifacts(job=current_job, artifacts=raw_artifacts)

    staged_upload_id: str | None = None
    pending_deletions: list[PendingArtifactDeletion] = []
    response: dict[str, Any]
    with transaction.atomic():
        lock_job_for_settlement(job_id=job_id, now=timezone.now())
        job = Job.objects.get(id=job_id)
        if is_same_successful_completion(job=job, worker_id=worker_id, lease_token=lease_token):
            artifacts = validate_remote_artifacts(
                job=job,
                artifacts=raw_artifacts,
                verify_objects=False,
            )
            metadata = normalize_remote_result_metadata(
                job=job,
                worker_id=worker_id,
                result_metadata=result_metadata_payload,
                use_stored_source_metadata=True,
            )
            if (
                job.result_text == result_text
                and job.result_metadata == metadata
                and stored_manifest_matches_completion(
                    stored=stored_artifact_manifest(job), submitted=artifacts
                )
            ):
                staged_upload_id = remote_staged_upload_id(job)
                response = serialize_job(job)
            else:
                raise ApiError(
                    "Completion retry conflicts with the already committed result.",
                    status=409,
                    error_type="conflict_error",
                )
        else:
            validate_active_lease(job=job, worker_id=worker_id, lease_token=lease_token)
            artifacts = validate_remote_artifacts(
                job=job,
                artifacts=raw_artifacts,
                verify_objects=False,
            )
            metadata = normalize_remote_result_metadata(
                job=job,
                worker_id=worker_id,
                result_metadata=result_metadata_payload,
            )
            replaced_artifacts = list(JobArtifact.objects.filter(job=job))
            JobArtifact.objects.filter(job=job).delete()
            # D-09: replaced intermediates are queued in this transaction so a
            # failed deletion below is retried by prune_job_artifacts.
            pending_deletions = queue_replaced_intermediate_objects(
                replaced=replaced_artifacts,
                kept=artifacts,
            )
            JobArtifact.objects.bulk_create(
                [
                    JobArtifact(
                        job=job,
                        name=artifact["name"],
                        kind=artifact["kind"],
                        format=artifact["format"],
                        storage_backend=artifact["storage_backend"],
                        storage_key=artifact["storage_key"],
                        storage_identity=artifact["storage_identity"],
                        content_type=artifact["content_type"],
                        size_bytes=artifact["size_bytes"],
                        exposed=artifact["exposed"],
                    )
                    for artifact in artifacts
                ]
            )
            finished_at = timezone.now()
            updated = active_remote_lease_queryset(
                job_id=job.id,
                worker_id=worker_id,
                lease_token=lease_token,
                now=finished_at,
            ).update(
                state=Job.State.SUCCEEDED,
                result_text=result_text,
                result_metadata=metadata,
                finished_at=finished_at,
                worker_progress={},
                updated_at=finished_at,
            )
            if updated != 1:
                raise lease_conflict()
            staged_upload_id = remote_staged_upload_id(job)
            job.refresh_from_db()
            response = serialize_job(job)
    delete_completed_remote_staged_upload(job_id=job_id, upload_id=staged_upload_id)
    drain_pending_artifact_deletions(pending_deletions)
    return response


def fail_remote_work(*, worker_id: str, job_id: UUID, payload: dict[str, Any]) -> dict[str, Any]:
    lease_token = require_lease_token(payload)
    retryable = payload.get("retryable")
    if not isinstance(retryable, bool):
        raise ApiError("retryable must be a boolean.")
    require_string(payload.get("error_detail"), "error_detail")
    now = timezone.now()
    with transaction.atomic():
        lock_job_for_settlement(job_id=job_id, now=now)
        job = Job.objects.get(id=job_id)
        validate_active_lease(job=job, worker_id=worker_id, lease_token=lease_token)
        will_retry = retryable and job.attempt_count < job.max_attempts
        error_detail = sanitize_remote_failure_detail(retryable=will_retry)
        if will_retry:
            updated = active_remote_lease_queryset(
                job_id=job.id,
                worker_id=worker_id,
                lease_token=lease_token,
                now=now,
            ).update(
                state=Job.State.QUEUED,
                assigned_worker_id="",
                lease_token_hash="",
                lease_expires_at=None,
                leased_artifact_prefix="",
                leased_artifact_store={},
                last_worker_heartbeat_at=None,
                worker_progress={},
                error_detail=error_detail,
                updated_at=now,
            )
        else:
            updated = active_remote_lease_queryset(
                job_id=job.id,
                worker_id=worker_id,
                lease_token=lease_token,
                now=now,
            ).update(
                state=Job.State.FAILED,
                error_detail=error_detail,
                finished_at=now,
                worker_progress={},
                updated_at=now,
            )
        if updated != 1:
            raise lease_conflict()
        if not will_retry:
            release_staged_media_claims_for_job(job=job)
        job.refresh_from_db()
        return serialize_job(job)


def sanitize_remote_failure_detail(*, retryable: bool) -> str:
    if retryable:
        return "Remote worker reported a retryable failure."
    return "Remote worker reported a terminal failure."


def serialize_claim(claim: RemoteClaim) -> dict[str, Any]:
    job = claim.job
    targets = remote_stt_targets_for_worker(job, claim.capabilities)
    if not targets:
        # Only reachable when the claim and its serialization disagree on the
        # capabilities; keep the per-job target the claim filter used before.
        targets = [resolve_remote_stt_target(job)]
    target, fallbacks = targets[0], targets[1:]
    payload: dict[str, Any] = {
        "job": {
            "id": str(job.id),
            "job_type": job.job_type,
            "attempt": job.attempt_count,
            "lease_token": claim.lease_token,
            "lease_expires_at": isoformat_or_none(job.lease_expires_at),
            "backend": target.backend,
            "model": target.model,
            "requested_backend": job.backend or "auto",
            "requested_model": job.model or "auto",
            "language": job.language or None,
            "input": serialize_claim_input(job),
            "output": {
                "formats": list(
                    job.output_data.get("formats", list(DEFAULT_TRANSCRIPTION_OUTPUT_FORMATS))
                ),
                "diarization": serialize_claim_diarization(job),
            },
            "artifact_prefix": leased_artifact_prefix(job),
            "artifact_store": job.leased_artifact_store,
        }
    }
    if job.profile:
        # The worker runs the profile's fixed settings; a profile never has fallbacks.
        payload["job"]["profile"] = job.profile
        marks = (job.output_data or {}).get("chapter_marks_ms")
        if marks:
            payload["job"]["chapter_marks_ms"] = list(marks)
    elif fallbacks:
        # Tried in order by the worker when the claimed backend turns out to be
        # unavailable there; older workers ignore the field.
        payload["job"]["fallbacks"] = [
            {"backend": fallback.backend, "model": fallback.model} for fallback in fallbacks
        ]
    return payload


def serialize_claim_input(job: Job) -> dict[str, Any]:
    input_kind = str(job.input_data.get("kind") or "")
    if input_kind == "url":
        source_url = str(job.input_data.get("url") or "")
        validate_allowed_media_url(source_url)
        return {"kind": "url", "url": source_url}
    if input_kind == "upload":
        payload: dict[str, Any] = {
            "kind": "upload",
            "filename": job.input_data.get("filename"),
            "content_type": job.input_data.get("content_type"),
            "size_bytes": job.input_data.get("size_bytes"),
        }
        staged_backend = job.input_data.get("staged_storage_backend")
        staged_key = job.input_data.get("staged_storage_key")
        staged_identity = job.input_data.get("staged_storage_identity")
        if isinstance(staged_backend, str) and isinstance(staged_key, str) and staged_key:
            payload["staged_artifact"] = {
                "storage_backend": staged_backend,
                "storage_key": staged_key,
            }
            if isinstance(staged_identity, dict):
                payload["staged_artifact"]["storage_identity"] = staged_identity
            return payload
        staged = StagedMedia.objects.filter(
            id=job.input_data.get("upload_id"),
            claimed_by_job=job,
        ).first()
        if staged is not None:
            payload["staged_artifact"] = {
                "storage_backend": staged.storage_backend,
                "storage_key": staged.storage_key,
                "storage_identity": staged.storage_identity,
            }
        return payload
    raise ApiError(f"Unsupported remote worker input kind '{input_kind}'.")


def serialize_claim_diarization(job: Job) -> dict[str, Any]:
    raw_diarization = job.output_data.get("diarization")
    if not isinstance(raw_diarization, dict):
        return {"enabled": False}
    payload = dict(raw_diarization)
    if payload.get("enabled") is True and "strategy" not in payload:
        payload["strategy"] = ANONYMOUS_STRATEGY
    return payload


def remote_staged_upload_id(job: Job) -> str | None:
    if str(job.input_data.get("kind") or "") != "upload":
        return None
    upload_id = job.input_data.get("upload_id")
    if not isinstance(upload_id, str) or not upload_id:
        return None
    return upload_id


def lock_worker_for_claim(*, worker_id: str, now: object) -> None:
    # The write serializes concurrent claim transactions for this worker before
    # the capacity count and job lease update run.
    updated = Worker.objects.filter(worker_id=worker_id, enabled=True).update(updated_at=now)
    if updated != 1:
        ensure_worker_enabled(worker_id)


def lock_job_for_settlement(*, job_id: UUID, now: object) -> None:
    # Serialize duplicate completion/failure requests before artifact mutation.
    Job.objects.filter(id=job_id).update(updated_at=now)


def worker_should_defer_for_fairness(
    *, worker_id: str, now: datetime, candidates: list[Job]
) -> bool:
    """Return True if this worker should yield the next claim to a less-loaded peer.

    Defers only when another worker is enabled, freshly heartbeating (really
    online), can execute a current candidate, has spare capacity, and has
    handled strictly fewer recent claims.
    With no such peer it never defers, so a lone worker keeps claiming everything
    and the fleet self-heals when a peer goes away.

    It does not defer either once a candidate has an attempt behind it: the peer may be
    the one that failed it, and a requeued job counts in nobody's load.
    """

    if not settings.VOXHELM_REMOTE_WORKER_BALANCE_ENABLED:
        return False
    if any(job.attempt_count > 0 for job in candidates):
        return False

    window_start = now - timedelta(seconds=settings.VOXHELM_REMOTE_WORKER_BALANCE_WINDOW_SECONDS)
    fresh_cutoff = now - timedelta(
        seconds=settings.VOXHELM_REMOTE_WORKER_BALANCE_PEER_FRESH_SECONDS
    )
    peers = Worker.objects.filter(enabled=True, last_seen_at__gte=fresh_cutoff).exclude(
        worker_id=worker_id
    )
    eligible_peers = []
    for peer in peers:
        if not isinstance(peer.capabilities, dict):
            continue
        try:
            compatible = any(worker_can_run_job(job, peer.capabilities) for job in candidates)
        except ApiError:
            # A peer heartbeat is untrusted; malformed nested capabilities must
            # not break another worker's otherwise valid claim.
            continue
        if not compatible:
            continue
        eligible_peers.append(peer)
    if not eligible_peers:
        return False
    active = Q(state=Job.State.RUNNING, lease_expires_at__gt=now)
    recent = Q(started_at__gte=window_start)
    loads = {
        row["assigned_worker_id"]: row
        for row in Job.objects.filter(
            execution_mode=Job.ExecutionMode.REMOTE_PULL,
            assigned_worker_id__in=[worker_id, *(peer.worker_id for peer in eligible_peers)],
        )
        .filter(active | recent)
        .order_by()
        .values("assigned_worker_id")
        .annotate(active=Count("pk", filter=active), recent=Count("pk", filter=recent))
    }
    my_load = loads.get(worker_id, {}).get("recent", 0)
    for peer in eligible_peers:
        peer_load = loads.get(peer.worker_id, {})
        if peer_load.get("active", 0) < peer.concurrency and peer_load.get("recent", 0) < my_load:
            return True
    return False


def worker_has_claim_capacity(
    *,
    worker_id: str,
    requested_max_jobs: int,
    now: object,
) -> bool:
    worker = Worker.objects.get(worker_id=worker_id)
    capacity = min(requested_max_jobs, worker.concurrency)
    active_count = Job.objects.filter(
        execution_mode=Job.ExecutionMode.REMOTE_PULL,
        state=Job.State.RUNNING,
        assigned_worker_id=worker_id,
        lease_expires_at__gt=now,
    ).count()
    return active_count < capacity


def delete_completed_remote_staged_upload(*, job_id: UUID, upload_id: str | None) -> None:
    if upload_id is None:
        return
    staged = StagedMedia.objects.filter(id=upload_id, claimed_by_job_id=job_id).first()
    if staged is not None:
        delete_staged_media(staged=staged, missing_ok=True)


def claimable_job_filter(now: object) -> Q:
    attempts_remain = Q(attempt_count__lt=F("max_attempts"))
    return attempts_remain & (
        Q(state=Job.State.QUEUED) | Q(state=Job.State.RUNNING, lease_expires_at__lte=now)
    )


def remote_payload_is_claimable(job: Job) -> bool:
    try:
        validate_remote_claim_urls(job)
    except ApiError as exc:
        mark_remote_job_failed_before_claim(job=job, message=exc.message)
        return False
    return True


def validate_remote_claim_urls(job: Job) -> None:
    input_kind = str(job.input_data.get("kind") or "")
    if input_kind == "url":
        validate_allowed_media_url(str(job.input_data.get("url") or ""))
    validate_known_speaker_reference_urls(job.output_data.get("diarization"))
    validate_remote_known_speaker_reference_audio(job.output_data.get("diarization"))


def validate_remote_known_speaker_reference_audio(diarization: object) -> None:
    if not isinstance(diarization, dict):
        return
    if diarization.get("strategy") != KNOWN_SPEAKER_STRATEGY:
        return
    known_speakers = diarization.get("known_speakers")
    if not isinstance(known_speakers, list):
        return
    for speaker in known_speakers:
        if not isinstance(speaker, dict):
            continue
        references = speaker.get("references")
        if not isinstance(references, list):
            continue
        for reference in references:
            if not isinstance(reference, dict):
                continue
            audio = reference.get("audio")
            if isinstance(audio, dict) and audio.get("kind") == "upload":
                raise ApiError(
                    "Uploaded known-speaker reference audio is not supported for remote workers. "
                    "Use URL reference audio."
                )


def mark_remote_job_failed_before_claim(*, job: Job, message: str) -> None:
    now = timezone.now()
    updated = (
        Job.objects.filter(id=job.id, execution_mode=Job.ExecutionMode.REMOTE_PULL)
        .filter(
            Q(state=Job.State.QUEUED, assigned_worker_id="")
            | Q(state=Job.State.RUNNING, lease_expires_at__lte=now)
        )
        .update(
            state=Job.State.FAILED,
            error_detail=message,
            finished_at=now,
            worker_progress={},
            updated_at=now,
        )
    )
    if updated:
        release_staged_media_claims_for_job(job=job)


def worker_can_run_job(job: Job, capabilities: dict[str, Any]) -> bool:
    if Job.JobType.TRANSCRIBE not in string_set(capabilities.get("job_types")):
        return False
    # A profile job only goes to a worker that advertises the profile (it re-checks the
    # runtime on every poll); otherwise it waits, it never runs another engine.
    if job.profile and job.profile not in string_set(capabilities.get("profiles")):
        return False
    if not worker_supports_requested_stt(job, capabilities):
        return False
    if not worker_supports_requested_output_formats(job, capabilities):
        return False

    if not transcription_diarization_enabled(job):
        return True

    diarization_capabilities = optional_object(capabilities.get("diarization"), "diarization")
    if transcription_diarization_strategy(job) != KNOWN_SPEAKER_STRATEGY:
        return diarization_capabilities.get("anonymous") is True

    if diarization_capabilities.get("known_speaker") is not True:
        return False
    embedding_models = string_set(diarization_capabilities.get("embedding_models"))
    if known_speaker_embedding_model(job) not in embedding_models:
        return False
    output_formats = string_set(capabilities.get("output_formats"))
    return "speakers" in output_formats or "transcript_speakers" in output_formats


def worker_supports_requested_stt(job: Job, capabilities: dict[str, Any]) -> bool:
    return bool(remote_stt_targets_for_worker(job, capabilities))


def remote_stt_targets_for_worker(
    job: Job, capabilities: dict[str, Any]
) -> list[ResolvedSttTarget]:
    """The job's STT targets this worker advertises, in order of preference."""
    advertised_backends = string_set(capabilities.get("backends"))
    advertised_models = string_set(capabilities.get("models"))
    if not advertised_backends or not advertised_models:
        return []
    try:
        targets = remote_stt_targets(job)
    except RuntimeError:
        return []
    return [
        target
        for target in targets
        if target.backend in advertised_backends and target.model in advertised_models
    ]


def remote_stt_targets(job: Job) -> list[ResolvedSttTarget]:
    """Ordered STT targets for a job: the profile's engine, the known-speaker chain,
    Cohere then the automatic target, or the one target."""
    if job.profile:
        profile = get_transcription_profile(job.profile)
        return [
            ResolvedSttTarget(
                backend=profile.backend,
                model=resolve_model_name_for_backend(
                    request_model="auto", backend_name=profile.backend
                ),
            )
        ]
    requested_model = job.model or "auto"
    if (job.backend or "auto") == "auto" and is_cohere_model_request(requested_model):
        # A worker without Cohere runs the automatic target instead, as the sync
        # endpoint falls back to Whisper; a language Cohere does not know skips it.
        automatic = resolve_backend_name_for_model("auto")
        targets = [
            ResolvedSttTarget(
                backend=automatic,
                model=resolve_model_name_for_backend(request_model="auto", backend_name=automatic),
            )
        ]
        if cohere_supports_language(job.language or None):
            targets.insert(
                0,
                ResolvedSttTarget(
                    backend=COHERE_BACKEND_NAME,
                    model=resolve_model_name_for_backend(
                        request_model=requested_model, backend_name=COHERE_BACKEND_NAME
                    ),
                ),
            )
        return targets
    chain = (
        known_speaker_backend_chain(requested_model, language=job.language or None)
        if (job.backend or "auto") == "auto" and job_wants_word_timestamps(job)
        else None
    )
    if chain is None:
        return [resolve_remote_stt_target(job)]
    return [
        ResolvedSttTarget(
            backend=backend_name,
            model=resolve_model_name_for_backend(
                request_model=requested_model, backend_name=backend_name
            ),
        )
        for backend_name in chain
    ]


def resolve_remote_stt_target(job: Job) -> ResolvedSttTarget:
    requested_model = job.model or "auto"
    requested_backend = job.backend or "auto"
    backend_name = (
        resolve_backend_name_for_model(requested_model)
        if requested_backend == "auto"
        else requested_backend
    )
    model_name = resolve_model_name_for_backend(
        request_model=requested_model,
        backend_name=backend_name,
    )
    return ResolvedSttTarget(backend=backend_name, model=model_name)


def worker_supports_requested_output_formats(job: Job, capabilities: dict[str, Any]) -> bool:
    advertised_formats = string_set(capabilities.get("output_formats"))
    if not advertised_formats:
        return False
    raw_formats = job.output_data.get("formats", list(DEFAULT_TRANSCRIPTION_OUTPUT_FORMATS))
    requested_formats = {str(format_name) for format_name in raw_formats}
    return requested_formats.issubset(advertised_formats)


def known_speaker_embedding_model(job: Job) -> str:
    raw_diarization = job.output_data.get("diarization")
    if isinstance(raw_diarization, dict):
        raw_config = raw_diarization.get("known_speaker")
        if isinstance(raw_config, dict):
            embedding_model = raw_config.get("embedding_model")
            if isinstance(embedding_model, str) and embedding_model.strip():
                return embedding_model.strip()
    return KnownSpeakerConfig().embedding_model


def validate_remote_artifacts(
    *,
    job: Job,
    artifacts: object,
    verify_objects: bool = True,
) -> list[dict[str, Any]]:
    if not isinstance(artifacts, list) or not artifacts:
        raise ApiError("artifacts must be a non-empty list.")
    if len(artifacts) > REMOTE_ARTIFACT_MANIFEST_LIMIT:
        raise ApiError(f"artifacts must list at most {REMOTE_ARTIFACT_MANIFEST_LIMIT} entries.")
    normalized = [normalize_remote_artifact(job=job, value=value) for value in artifacts]
    names = [artifact["name"] for artifact in normalized]
    if len(names) != len(set(names)):
        raise ApiError("Artifact names must be unique per job.")
    # Filesystem stores resolve "a//b" and "a/./b" to the same object as "a/b";
    # two rows sharing one object would let cleanup of one delete the other.
    storage_paths = [str(PurePosixPath(artifact["storage_key"])) for artifact in normalized]
    if len(storage_paths) != len(set(storage_paths)):
        raise ApiError("Artifact storage_key values must be unique per job.")
    if not any(artifact["kind"] == JobArtifact.Kind.SOURCE for artifact in normalized):
        raise ApiError("Remote completions must include a source artifact.")

    requested_formats = set(
        job.output_data.get("formats", list(DEFAULT_TRANSCRIPTION_OUTPUT_FORMATS))
    )
    transcript_formats = {
        TRANSCRIPT_FORMATS_BY_KIND[artifact["kind"]]
        for artifact in normalized
        if artifact["kind"] in TRANSCRIPT_FORMATS_BY_KIND
    }
    missing_formats = sorted(requested_formats - transcript_formats)
    extra_formats = sorted(transcript_formats - requested_formats)
    if missing_formats:
        raise ApiError(f"Missing transcript artifact format(s): {', '.join(missing_formats)}.")
    if extra_formats:
        raise ApiError(f"Unexpected transcript artifact format(s): {', '.join(extra_formats)}.")

    has_words = any(artifact["kind"] == JobArtifact.Kind.WORDS for artifact in normalized)
    if job.profile and not has_words:
        raise ApiError(f"Profile jobs must include {WORDS_ARTIFACT_NAME}.")
    if has_words and not job.profile:
        raise ApiError("Words artifacts are only allowed for profile jobs.")
    has_chapter_windows = any(
        artifact["kind"] == JobArtifact.Kind.CHAPTER_WINDOWS for artifact in normalized
    )
    wants_chapter_windows = bool(job.profile and (job.output_data or {}).get("chapter_marks_ms"))
    if wants_chapter_windows and not has_chapter_windows:
        raise ApiError(f"Jobs with chapter marks must include {CHAPTER_WINDOWS_ARTIFACT_NAME}.")
    if has_chapter_windows and not wants_chapter_windows:
        raise ApiError("Chapter window artifacts are only allowed for jobs with chapter marks.")
    has_speaker_sidecar = any(
        artifact["kind"] == JobArtifact.Kind.TRANSCRIPT_SPEAKERS for artifact in normalized
    )
    if transcription_diarization_strategy(job) == KNOWN_SPEAKER_STRATEGY:
        if not has_speaker_sidecar:
            raise ApiError("Known-speaker jobs must include transcript.speakers.json.")
    elif has_speaker_sidecar:
        raise ApiError("Speaker sidecar artifacts are only allowed for known-speaker jobs.")
    if verify_objects:
        verify_remote_artifact_objects(normalized, store_identity=job.leased_artifact_store)
    return sorted(normalized, key=lambda artifact: artifact["name"])


def normalize_remote_artifact(*, job: Job, value: object) -> dict[str, Any]:
    artifact = optional_object(value, "artifacts[]")
    name = require_artifact_field(artifact.get("name"), "name")
    if "/" in name or name in {".", ".."}:
        raise ApiError("Artifact names must be simple file names.")
    kind = require_string(artifact.get("kind"), "artifacts[].kind")
    if kind not in JobArtifact.Kind.values:
        raise ApiError(f"Unsupported artifact kind '{kind}'.")
    format_name = require_string(artifact.get("format"), "artifacts[].format")
    expected = TRANSCRIPT_ARTIFACTS_BY_FORMAT.get(format_name)
    if kind in TRANSCRIPT_FORMATS_BY_KIND:
        expected_format = TRANSCRIPT_FORMATS_BY_KIND[kind]
        expected_name, _expected_kind = TRANSCRIPT_ARTIFACTS_BY_FORMAT[expected_format]
        if format_name != expected_format or name != expected_name:
            raise ApiError(f"Artifact {name} does not match its transcript format.")
    elif kind == JobArtifact.Kind.TRANSCRIPT_SPEAKERS:
        if name != "transcript.speakers.json" or format_name != "speakers":
            raise ApiError("Speaker sidecar artifact must be transcript.speakers.json.")
    elif kind == JobArtifact.Kind.WORDS:
        if name != WORDS_ARTIFACT_NAME or format_name != WORDS_ARTIFACT_FORMAT:
            raise ApiError(f"Words artifact must be {WORDS_ARTIFACT_NAME}.")
    elif kind == JobArtifact.Kind.CHAPTER_WINDOWS:
        if name != CHAPTER_WINDOWS_ARTIFACT_NAME or format_name != CHAPTER_WINDOWS_ARTIFACT_FORMAT:
            raise ApiError(f"Chapter window artifact must be {CHAPTER_WINDOWS_ARTIFACT_NAME}.")
    elif expected is not None:
        raise ApiError(f"Artifact format '{format_name}' does not match kind '{kind}'.")
    elif kind not in REMOTE_SIDE_ARTIFACT_KINDS:
        raise ApiError(f"Unsupported remote artifact kind '{kind}'.")

    storage_backend = require_string(artifact.get("storage_backend"), "artifacts[].storage_backend")
    if storage_backend != leased_artifact_store_backend(job):
        raise ApiError("Artifact storage_backend does not match Voxhelm configuration.")
    storage_key = require_artifact_field(artifact.get("storage_key"), "storage_key")
    prefix = leased_artifact_prefix(job)
    if not storage_key_is_under_attempt_prefix(storage_key, prefix=prefix):
        raise ApiError("Artifact storage_key must be under the claimed attempt prefix.")
    content_type = require_artifact_field(artifact.get("content_type"), "content_type")
    validate_remote_artifact_content_type(
        name=name,
        kind=kind,
        format_name=format_name,
        content_type=content_type,
    )
    size_bytes = artifact.get("size_bytes")
    if (
        not isinstance(size_bytes, int)
        or isinstance(size_bytes, bool)
        or not 0 <= size_bytes <= ARTIFACT_SIZE_BYTES_MAX
    ):
        raise ApiError("artifacts[].size_bytes must be a non-negative 64-bit integer.")
    exposed = artifact.get("exposed")
    if not isinstance(exposed, bool):
        raise ApiError("artifacts[].exposed must be a boolean.")
    if kind in {JobArtifact.Kind.SOURCE, JobArtifact.Kind.EXTRACTED_AUDIO} and exposed:
        raise ApiError("Source and extracted-audio artifacts must not be exposed.")
    if kind in TRANSCRIPT_FORMATS_BY_KIND and not exposed:
        raise ApiError("Requested transcript artifacts must be exposed.")
    if kind == JobArtifact.Kind.TRANSCRIPT_SPEAKERS and not exposed:
        raise ApiError("Speaker sidecar artifact must be exposed to the producer.")
    if kind == JobArtifact.Kind.WORDS and not exposed:
        raise ApiError("Words artifact must be exposed to the producer.")
    if kind == JobArtifact.Kind.CHAPTER_WINDOWS and not exposed:
        raise ApiError("Chapter window artifact must be exposed to the producer.")
    return {
        "name": name,
        "kind": kind,
        "format": format_name,
        "storage_backend": storage_backend,
        "storage_key": storage_key,
        "storage_identity": job.leased_artifact_store,
        "content_type": content_type,
        "size_bytes": size_bytes,
        "exposed": exposed,
    }


def require_artifact_field(value: object, field: str) -> str:
    """A non-empty artifact string that fits its JobArtifact column."""
    text = require_string(value, f"artifacts[].{field}")
    if len(text) > ARTIFACT_FIELD_MAX_LENGTHS[field]:
        raise ApiError(
            f"artifacts[].{field} must be at most {ARTIFACT_FIELD_MAX_LENGTHS[field]} characters."
        )
    validate_heartbeat_storage_text(text, f"artifacts[].{field}")
    return text


def validate_remote_artifact_content_type(
    *,
    name: str,
    kind: str,
    format_name: str,
    content_type: str,
) -> None:
    expected_content_type = None
    if kind in TRANSCRIPT_FORMATS_BY_KIND:
        expected_content_type = TRANSCRIPT_CONTENT_TYPES_BY_FORMAT[format_name]
    elif kind == JobArtifact.Kind.TRANSCRIPT_SPEAKERS:
        expected_content_type = SPEAKER_SIDECAR_CONTENT_TYPE
    elif kind == JobArtifact.Kind.WORDS:
        expected_content_type = WORDS_CONTENT_TYPE
    elif kind == JobArtifact.Kind.CHAPTER_WINDOWS:
        expected_content_type = CHAPTER_WINDOWS_CONTENT_TYPE

    if expected_content_type is not None and content_type != expected_content_type:
        raise ApiError(f"Artifact {name} content_type must be {expected_content_type}.")


def verify_remote_artifact_objects(
    artifacts: list[dict[str, Any]],
    *,
    store_identity: dict[str, Any],
) -> None:
    try:
        store = get_artifact_store_for_identity(store_identity)
    except RuntimeError as exc:
        raise ApiError(f"Artifact store is not configured: {exc}") from exc
    deadline = time.monotonic() + REMOTE_ARTIFACT_VERIFY_BUDGET_SECONDS

    def check_deadline() -> None:
        if time.monotonic() >= deadline:
            raise ApiError(
                "Artifact verification exceeded its "
                f"{REMOTE_ARTIFACT_VERIFY_BUDGET_SECONDS:g} second budget.",
                status=503,
                error_type="server_error",
            )

    for artifact in artifacts:
        check_deadline()
        try:
            stored = store.stat(key=artifact["storage_key"])
        except Exception as exc:
            if is_transient_store_error(exc):
                # The worker retries a 503 with its finished result; a 400 discards it.
                raise ApiError(
                    "The artifact store is temporarily unavailable.",
                    status=503,
                    error_type="server_error",
                ) from exc
            raise ApiError(
                f"Artifact object '{artifact['name']}' is not available in the artifact store."
            ) from exc
        check_deadline()
        if stored.size_bytes != artifact["size_bytes"]:
            raise ApiError(
                f"Artifact object '{artifact['name']}' size_bytes does not match the manifest."
            )


def normalize_remote_result_metadata(
    *,
    job: Job,
    worker_id: str,
    result_metadata: dict[str, Any],
    use_stored_source_metadata: bool = False,
) -> dict[str, Any]:
    metadata = sanitize_remote_result_metadata(result_metadata)
    metadata["requested_model"] = job.model or "auto"
    clear_source_metadata(metadata)
    if use_stored_source_metadata:
        metadata.update(stored_remote_source_metadata(job))
    else:
        metadata.update(remote_source_metadata(job))
    if transcription_diarization_enabled(job):
        sanitized_diarization = transcription_diarization_payload(job)
        raw_diarization = result_metadata.get("diarization")
        if transcription_diarization_strategy(job) == KNOWN_SPEAKER_STRATEGY:
            if not isinstance(raw_diarization, dict) or not isinstance(
                raw_diarization.get("known_speaker_summary"),
                dict,
            ):
                raise ApiError(
                    "Known-speaker jobs must include result_metadata.diarization."
                    "known_speaker_summary."
                )
            sanitized_diarization["known_speaker_summary"] = sanitize_known_speaker_summary(
                raw_diarization["known_speaker_summary"],
                job=job,
            )
        metadata["diarization"] = sanitized_diarization
    if job.profile:
        metadata["profile"] = sanitize_profile_identity(result_metadata.get("profile"), job=job)
        marks = (job.output_data or {}).get("chapter_marks_ms")
        if marks:
            metadata["chapter_windows"] = sanitize_chapter_windows_metadata(
                result_metadata.get("chapter_windows"), marks=marks
            )
    metadata["worker_id"] = worker_id
    metadata["attempt"] = job.attempt_count
    metadata["execution_mode"] = Job.ExecutionMode.REMOTE_PULL
    return metadata


def sanitize_profile_identity(value: object, *, job: Job) -> dict[str, Any]:
    """The worker's recorded engine identity for a profile job, reduced to known fields."""
    if not isinstance(value, dict) or value.get("profile") != job.profile:
        raise ApiError("Profile jobs must include result_metadata.profile for their profile.")
    identity: dict[str, Any] = {}
    for key in sorted(PROFILE_IDENTITY_STRING_KEYS):
        raw = value.get(key)
        sanitized = safe_worker_metadata_string(raw) if raw else ""
        identity[key] = sanitized or ""
    raw_settings = value.get("settings")
    if not isinstance(raw_settings, dict):
        raise ApiError("result_metadata.profile.settings must be an object.")
    settings_record: dict[str, Any] = {}
    for key in sorted(PROFILE_SETTINGS_KEYS):
        raw = raw_settings.get(key)
        if isinstance(raw, bool) or raw is None:
            settings_record[key] = raw
        elif isinstance(raw, (int, float)):
            settings_record[key] = safe_worker_metadata_number(raw)
        else:
            settings_record[key] = safe_worker_metadata_string(raw)
    identity["settings"] = settings_record
    identity["drift"] = sanitize_drift_identity(
        value.get("drift"), profile=get_transcription_profile(job.profile)
    )
    identity["language_hint"] = job.language or None
    return identity


def sanitize_drift_identity(value: object, *, profile: TranscriptionProfile) -> dict[str, Any]:
    """The worker's drift check identity, which must be this control plane's own.

    The rule (thresholds, function-word lists, acceptance) and the retry engine (model,
    its SHA-256 and the decoding settings) must equal the profile's; only the worker's
    ``whisper-cli`` version is taken from it. Anything else means the worker ran another
    drift check, and the completion is refused.
    """
    expected_rule = profile.drift.record()
    if (
        not isinstance(value, dict)
        or {key: value.get(key) for key in expected_rule} != expected_rule
    ):
        raise ApiError("result_metadata.profile.drift does not match the profile's drift check.")
    retry = value.get("retry")
    expected_retry = {
        "engine": windows.WINDOW_ENGINE,
        "cli": windows.WINDOW_CLI,
        "model": windows.WINDOW_MODEL_NAME,
        "model_sha256": windows.WINDOW_MODEL_SHA256,
        "settings": windows.WINDOW_SETTINGS.record(),
    }
    if (
        not isinstance(retry, dict)
        or {key: retry.get(key) for key in expected_retry} != expected_retry
    ):
        raise ApiError(
            "result_metadata.profile.drift.retry does not match the pinned window model."
        )
    raw_version = retry.get("cli_version")
    cli_version = (safe_worker_metadata_string(raw_version) if raw_version else "") or ""
    return {
        **expected_rule,
        "retry": {
            "engine": windows.WINDOW_ENGINE,
            "cli": windows.WINDOW_CLI,
            "cli_version": cli_version,
            "model": windows.WINDOW_MODEL_NAME,
            "model_sha256": windows.WINDOW_MODEL_SHA256,
            "settings": windows.WINDOW_SETTINGS.record(),
        },
    }


def sanitize_chapter_windows_metadata(value: object, *, marks: list[int]) -> dict[str, Any]:
    """The worker's chapter window record (D-29), which must name this control plane's rule.

    The rule, engine, model, its SHA-256 and every clip and decoding setting must equal
    the pinned ones; only the worker's ``whisper-cli`` version is taken from it. One
    window per mark, at most that many transcribed, and a non-negative time.
    """
    if not isinstance(value, dict):
        raise ApiError("Jobs with chapter marks must include result_metadata.chapter_windows.")
    identity = value.get("identity")
    expected = expected_chapter_windows_identity()
    if not isinstance(identity, dict) or {key: identity.get(key) for key in expected} != expected:
        raise ApiError(
            "result_metadata.chapter_windows.identity does not match the pinned chapter windows."
        )
    count, ok = value.get("windows"), value.get("ok")
    seconds = safe_worker_metadata_number(value.get("seconds"))
    if (
        isinstance(count, bool)
        or not isinstance(count, int)
        or count != len(marks)
        or isinstance(ok, bool)
        or not isinstance(ok, int)
        or not 0 <= ok <= count
        or seconds is None
    ):
        raise ApiError("result_metadata.chapter_windows must count one window per chapter mark.")
    raw_version = identity.get("cli_version")
    cli_version = (safe_worker_metadata_string(raw_version) if raw_version else "") or ""
    return {
        "identity": {
            "rule": expected["rule"],
            "engine": expected["engine"],
            "cli": expected["cli"],
            "cli_version": cli_version,
            "model": expected["model"],
            "model_sha256": expected["model_sha256"],
            "settings": expected["settings"],
        },
        "windows": count,
        "ok": ok,
        "seconds": seconds,
    }


def clear_source_metadata(metadata: dict[str, Any]) -> None:
    for key in ("source_kind", "source_url", "source_name", "source_content_type"):
        metadata.pop(key, None)


def sanitize_remote_result_metadata(result_metadata: dict[str, Any]) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    for key in REMOTE_RESULT_METADATA_STRING_KEYS:
        sanitized = safe_worker_metadata_string(result_metadata.get(key))
        if sanitized is not None:
            metadata[key] = sanitized
    for key in REMOTE_RESULT_METADATA_NUMBER_KEYS:
        sanitized_number = safe_worker_metadata_number(result_metadata.get(key))
        if sanitized_number is not None:
            metadata[key] = sanitized_number
    return metadata


def safe_worker_metadata_string(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    if (
        not normalized
        or is_url_like_metadata_string(normalized)
        or len(normalized) > REMOTE_METADATA_STRING_MAX_LENGTH
    ):
        return None
    return normalized


def safe_worker_metadata_number(value: object) -> int | float | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if 0 <= value <= REMOTE_METADATA_INTEGER_MAX else None
    if value < 0 or not math.isfinite(value):
        return None
    return value


RAW_DIARIZATION_LABEL_RE = re.compile(r"Speaker [1-9][0-9]{0,2}")


def sanitize_known_speaker_summary(value: dict[str, Any], *, job: Job) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key in KNOWN_SPEAKER_SUMMARY_STRING_KEYS:
        sanitized = safe_summary_string(value.get(key))
        if sanitized is not None:
            summary[key] = sanitized
    for key in KNOWN_SPEAKER_SUMMARY_INTEGER_KEYS:
        raw = value.get(key)
        if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
            summary[key] = raw
    for key in KNOWN_SPEAKER_SUMMARY_NUMBER_KEYS:
        raw = value.get(key)
        sanitized_number = safe_worker_metadata_number(raw)
        if sanitized_number is not None:
            summary[key] = sanitized_number

    if "episode_voiceprint_skipped" in value:
        skipped = value["episode_voiceprint_skipped"]
        if skipped in (None, "disabled", "no_raw_turns", "unresolved_label", "too_few_centroids"):
            summary["episode_voiceprint_skipped"] = skipped
        else:
            summary.pop("episode_voiceprint_skipped", None)

    raw_known_speakers = value.get("known_speakers")
    allowed_speaker_names = configured_known_speaker_names(job)
    if isinstance(raw_known_speakers, list):
        known_speakers = [
            speaker.strip()
            for speaker in raw_known_speakers
            if (
                isinstance(speaker, str)
                and speaker.strip()
                and speaker.strip() in allowed_speaker_names
            )
        ]
        if known_speakers:
            summary["known_speakers"] = known_speakers

    raw_distribution = value.get("confident_speaker_distribution")
    if isinstance(raw_distribution, dict):
        distribution = {
            speaker.strip(): count
            for speaker, count in raw_distribution.items()
            if (
                isinstance(speaker, str)
                and speaker.strip()
                and speaker.strip() in allowed_speaker_names
                and isinstance(count, int)
                and not isinstance(count, bool)
                and count >= 0
            )
        }
        if distribution:
            summary["confident_speaker_distribution"] = distribution

    raw_turns_available = value.get("raw_diarization_available")
    if isinstance(raw_turns_available, bool):
        summary["raw_diarization_available"] = raw_turns_available

    raw_labels = sanitize_raw_diarization_labels(
        value.get("raw_diarization_labels"), allowed_speaker_names=allowed_speaker_names
    )
    if raw_labels is not None:
        summary["raw_diarization_labels"] = raw_labels
    return summary


def sanitize_raw_diarization_labels(
    value: object, *, allowed_speaker_names: set[str]
) -> dict[str, dict[str, Any]] | None:
    """Keep ``"Speaker N"`` labels with finite seconds and a configured speaker or null.

    A label tied to a name that is not a configured known speaker is dropped
    as a whole, so a consumer never mistakes it for a label nobody is tied to.
    """
    if not isinstance(value, dict):
        return None
    labels: dict[str, dict[str, Any]] = {}
    for label, entry in value.items():
        if not (
            isinstance(label, str)
            and RAW_DIARIZATION_LABEL_RE.fullmatch(label)
            and isinstance(entry, dict)
        ):
            continue
        seconds = safe_worker_metadata_number(entry.get("seconds"))
        speaker = entry.get("speaker")
        if seconds is None:
            continue
        if speaker is not None:
            if not isinstance(speaker, str) or speaker.strip() not in allowed_speaker_names:
                continue
            speaker = speaker.strip()
        labels[label] = {"speaker": speaker, "seconds": seconds}
    return labels


def configured_known_speaker_names(job: Job) -> set[str]:
    raw_diarization = job.output_data.get("diarization")
    if not isinstance(raw_diarization, dict):
        return set()
    raw_speakers = raw_diarization.get("known_speakers")
    if not isinstance(raw_speakers, list):
        return set()
    return {
        speaker["name"].strip()
        for speaker in raw_speakers
        if (
            isinstance(speaker, dict)
            and isinstance(speaker.get("name"), str)
            and speaker["name"].strip()
        )
    }


def safe_summary_string(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    if (
        not normalized
        or is_url_like_metadata_string(normalized)
        or len(normalized) > SUMMARY_STRING_MAX_LENGTH
    ):
        return None
    return normalized


def is_url_like_metadata_string(value: str) -> bool:
    if "://" in value or value.startswith("//"):
        return True
    head = value
    has_url_separator = False
    for separator in ("/", "?", "#"):
        if separator in head:
            has_url_separator = True
            head = head.split(separator, 1)[0]
    return has_url_separator and ("." in head or ":" in head)


def remote_source_metadata(job: Job) -> dict[str, Any]:
    input_kind = str(job.input_data.get("kind") or "")
    if input_kind == "url":
        return {
            "source_kind": "url",
            "source_url": remote_source_url(job),
        }
    if input_kind == "upload":
        metadata: dict[str, Any] = {"source_kind": "upload"}
        filename = job.input_data.get("filename")
        if isinstance(filename, str) and filename:
            metadata["source_name"] = filename
        content_type = job.input_data.get("content_type")
        if isinstance(content_type, str) and content_type:
            metadata["source_content_type"] = content_type
        return metadata
    return {}


def stored_remote_source_metadata(job: Job) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    for key in ("source_kind", "source_url", "source_name", "source_content_type"):
        value = job.result_metadata.get(key)
        if isinstance(value, str):
            metadata[key] = value
    return metadata


def remote_source_url(job: Job) -> str:
    return str(job.input_data.get("url") or "")


def stored_manifest_matches_completion(
    *,
    stored: list[dict[str, Any]],
    submitted: list[dict[str, Any]],
) -> bool:
    """Compare a completion retry with the committed manifest.

    `prune_job_artifacts` may already have removed intermediate artifacts
    (D-09) of the committed completion, so submitted SOURCE/EXTRACTED_AUDIO
    entries that are no longer stored are ignored. Everything still stored must
    match exactly.
    """
    stored_names = {artifact["name"] for artifact in stored}
    expected = [
        artifact
        for artifact in submitted
        if artifact["name"] in stored_names or artifact["kind"] not in PRUNABLE_ARTIFACT_KINDS
    ]
    return stored == expected


def stored_artifact_manifest(job: Job) -> list[dict[str, Any]]:
    return sorted(
        [
            {
                "name": artifact.name,
                "kind": artifact.kind,
                "format": artifact.format,
                "storage_backend": artifact.storage_backend,
                "storage_key": artifact.storage_key,
                "storage_identity": artifact.storage_identity,
                "content_type": artifact.content_type,
                "size_bytes": artifact.size_bytes,
                "exposed": artifact.exposed,
            }
            for artifact in job.artifacts.all()
        ],
        key=lambda artifact: artifact["name"],
    )


def build_attempt_artifact_prefix(*, job: Job, attempt: int) -> str:
    configured_prefix = settings.VOXHELM_ARTIFACT_PREFIX.strip("/")
    job_prefix = f"jobs/{job.id}/attempt-{attempt}/"
    if configured_prefix:
        return f"{configured_prefix}/{job_prefix}"
    return job_prefix


def leased_artifact_prefix(job: Job) -> str:
    if job.leased_artifact_prefix:
        return job.leased_artifact_prefix
    return build_attempt_artifact_prefix(job=job, attempt=job.attempt_count)


def leased_artifact_store_backend(job: Job) -> str:
    backend = job.leased_artifact_store.get("backend")
    if isinstance(backend, str) and backend:
        return backend
    return settings.VOXHELM_ARTIFACT_BACKEND


def storage_key_is_under_attempt_prefix(storage_key: str, *, prefix: str) -> bool:
    if not storage_key.startswith(prefix):
        return False
    path = PurePosixPath(storage_key)
    if path.is_absolute() or ".." in path.parts:
        return False
    return len(storage_key) > len(prefix)


def expire_exhausted_remote_leases(now: datetime) -> None:
    exhausted_jobs = Job.objects.filter(
        execution_mode=Job.ExecutionMode.REMOTE_PULL,
        state=Job.State.RUNNING,
        lease_expires_at__lte=now,
        attempt_count__gte=F("max_attempts"),
    ).order_by("lease_expires_at", "pk")[:EXHAUSTED_LEASE_RECONCILIATION_LIMIT]
    for job in exhausted_jobs:
        reconcile_remote_job_state(job)


def validate_active_lease(*, job: Job, worker_id: str, lease_token: str) -> None:
    now = timezone.now()
    if (
        job.execution_mode != Job.ExecutionMode.REMOTE_PULL
        or job.state != Job.State.RUNNING
        or job.assigned_worker_id != worker_id
        or job.lease_token_hash != hash_lease_token(lease_token)
        or job.lease_expires_at is None
        or job.lease_expires_at <= now
    ):
        raise lease_conflict()


def active_remote_lease_queryset(
    *,
    job_id: UUID,
    worker_id: str,
    lease_token: str,
    now: object,
):
    return Job.objects.filter(
        id=job_id,
        execution_mode=Job.ExecutionMode.REMOTE_PULL,
        state=Job.State.RUNNING,
        assigned_worker_id=worker_id,
        lease_token_hash=hash_lease_token(lease_token),
        lease_expires_at__gt=now,
    )


def is_same_successful_completion(*, job: Job, worker_id: str, lease_token: str) -> bool:
    return (
        job.execution_mode == Job.ExecutionMode.REMOTE_PULL
        and job.state == Job.State.SUCCEEDED
        and job.assigned_worker_id == worker_id
        and job.lease_token_hash == hash_lease_token(lease_token)
    )


def ensure_worker_enabled(worker_id: str) -> None:
    worker, _created = Worker.objects.get_or_create(worker_id=worker_id)
    if not worker.enabled:
        raise ApiError(
            "Worker is disabled.",
            status=403,
            error_type="permission_error",
        )


def hash_lease_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def lease_conflict() -> ApiError:
    return ApiError(
        "The job is not leased to this worker with the current lease token.",
        status=409,
        error_type="conflict_error",
    )


def optional_object(value: object, field_name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ApiError(f"{field_name} must be an object.")
    return value


def require_string(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ApiError(f"{field_name} must be a non-empty string.")
    return value.strip()


def optional_string(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ApiError("Optional worker fields must be strings when provided.")
    return value.strip() or None


def optional_positive_int(value: object, field_name: str) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ApiError(f"{field_name} must be a positive integer.")
    return value


def normalize_string_list(value: object, field_name: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ApiError(f"{field_name} must be a list.")
    normalized: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ApiError(f"{field_name} entries must be strings.")
        text = item.strip()
        if text:
            normalized.append(text)
    return normalized


def string_set(value: object) -> set[str]:
    if not isinstance(value, list):
        return set()
    return {item.strip() for item in value if isinstance(item, str) and item.strip()}


def require_lease_token(payload: dict[str, Any]) -> str:
    return require_string(payload.get("lease_token"), "lease_token")


def require_result_text(value: object) -> str:
    if not isinstance(value, str):
        raise ApiError("result_text must be a string.")
    return value


def normalize_progress(value: object) -> dict[str, str]:
    if value is None:
        return {}
    progress = optional_object(value, "progress")
    normalized: dict[str, str] = {}
    for key in ("phase", "message"):
        raw = progress.get(key)
        if isinstance(raw, str) and raw.strip():
            normalized[key] = raw.strip()[:500]
    return normalized
