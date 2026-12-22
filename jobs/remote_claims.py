"""Which job a polling worker gets next, and the claim it receives."""

from __future__ import annotations

import hashlib
import json
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, cast
from uuid import UUID

from django.conf import settings
from django.db import transaction
from django.db.models import Case, Count, F, IntegerField, Q, Value, When
from django.db.models.functions import Coalesce
from django.utils import timezone

from jobs.artifacts import current_artifact_store_identity
from jobs.diarization_run import (
    diarization_enabled,
    diarization_strategy,
    known_speaker_reference_audio,
    wants_word_timestamps,
)
from jobs.job_state import isoformat_or_none
from jobs.media import validate_allowed_media_url
from jobs.models import Job, RemoteAttemptPrefix, StagedMedia, Worker
from jobs.payloads import optional_object, optional_positive_int
from jobs.remote_leases import (
    build_attempt_artifact_prefix,
    expire_exhausted_remote_leases,
    hash_lease_token,
    leased_artifact_prefix,
)
from jobs.remote_workers import ensure_worker_enabled
from jobs.requests import validate_known_speaker_reference_urls
from jobs.staging import release_staged_media_claims_for_job
from jobs.transcript_outputs import DEFAULT_TRANSCRIPT_FORMATS
from transcriptions.backends.cohere import COHERE_BACKEND_NAME
from transcriptions.errors import ApiError
from transcriptions.known_speakers.config import (
    ANONYMOUS_STRATEGY,
    KNOWN_SPEAKER_STRATEGY,
    KnownSpeakerConfig,
)
from transcriptions.languages import cohere_supports_language
from transcriptions.profiles import get_transcription_profile
from transcriptions.routing import (
    is_cohere_model_request,
    known_speaker_backend_chain,
    resolve_backend_name_for_model,
    resolve_model_name_for_backend,
)

CLAIM_UPDATE_CANDIDATE_LIMIT = 10
# Bounded claim scans (see remote_claim_candidates): each scan hydrates and validates
# at most CLAIM_SCAN_LIMIT queued/expired jobs, and one poll runs at most
# CLAIM_SCAN_ROUNDS scans (a second only after losing a conditional-claim race).
CLAIM_SCAN_LIMIT = 100
CLAIM_SCAN_ROUNDS = 2
# A job changed shortly before a sweep started still counts as changed during it: a
# requeue samples its timestamp before waiting for the SQLite write lock (busy
# timeout 5 s) and commits after the sweep's read. 30 s covers that wait plus the
# settlement work; a writer slower than that is found when the sweep wraps.
CLAIM_SCAN_CHANGE_GRACE_SECONDS = 30
CLAIM_SCAN_CURSOR_VERSION = 1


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
                "formats": list(job.output_data.get("formats", list(DEFAULT_TRANSCRIPT_FORMATS))),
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
    payload = dict(job.diarization_option)
    if payload.get("enabled") is True and "strategy" not in payload:
        payload["strategy"] = ANONYMOUS_STRATEGY
    return payload


def lock_worker_for_claim(*, worker_id: str, now: object) -> None:
    # The write serializes concurrent claim transactions for this worker before
    # the capacity count and job lease update run.
    updated = Worker.objects.filter(worker_id=worker_id, enabled=True).update(updated_at=now)
    if updated != 1:
        ensure_worker_enabled(worker_id)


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
    validate_known_speaker_reference_urls(job.diarization_option)
    if any(
        audio.get("kind") == "upload"
        for audio in known_speaker_reference_audio(job.diarization_option)
    ):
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

    if not diarization_enabled(job.diarization_option):
        return True

    diarization_capabilities = optional_object(capabilities.get("diarization"), "diarization")
    if diarization_strategy(job.diarization_option) != KNOWN_SPEAKER_STRATEGY:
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
        if (job.backend or "auto") == "auto" and wants_word_timestamps(job.diarization_option)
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
    raw_formats = job.output_data.get("formats", list(DEFAULT_TRANSCRIPT_FORMATS))
    requested_formats = {str(format_name) for format_name in raw_formats}
    return requested_formats.issubset(advertised_formats)


def known_speaker_embedding_model(job: Job) -> str:
    raw_config = job.diarization_option.get("known_speaker")
    if isinstance(raw_config, dict):
        embedding_model = raw_config.get("embedding_model")
        if isinstance(embedding_model, str) and embedding_model.strip():
            return embedding_model.strip()
    return KnownSpeakerConfig().embedding_model


def string_set(value: object) -> set[str]:
    if not isinstance(value, list):
        return set()
    return {item.strip() for item in value if isinstance(item, str) and item.strip()}
