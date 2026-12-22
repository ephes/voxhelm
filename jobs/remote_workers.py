"""Remote workers themselves: their token, their registration and what they report."""

from __future__ import annotations

import hmac
import json
from typing import Any

from django.conf import settings
from django.core.exceptions import ValidationError
from django.http import HttpRequest
from django.utils import timezone

from jobs.job_state import isoformat_or_none
from jobs.models import Worker
from jobs.payloads import (
    optional_object,
    optional_positive_int,
    optional_string,
    require_storable_text,
)
from transcriptions.errors import ApiError

WORKER_HEARTBEAT_JSON_MAX_DEPTH = 100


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
    hostname = optional_string(payload.get("hostname"), sender="worker") or ""
    running_job_ids = normalize_string_list(payload.get("running_job_ids"), "running_job_ids")
    concurrency = optional_positive_int(payload.get("concurrency"), "concurrency") or 1
    require_storable_text(hostname, "hostname")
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
            require_storable_text(item, field_name)
        elif isinstance(item, (dict, list, tuple)):
            if depth > WORKER_HEARTBEAT_JSON_MAX_DEPTH:
                raise ApiError(
                    f"{field_name} exceeds {WORKER_HEARTBEAT_JSON_MAX_DEPTH} JSON nesting levels."
                )
            children = [*item.keys(), *item.values()] if isinstance(item, dict) else item
            pending.extend((child, depth + 1) for child in children)


def ensure_worker_enabled(worker_id: str) -> None:
    worker, _created = Worker.objects.get_or_create(worker_id=worker_id)
    if not worker.enabled:
        raise ApiError(
            "Worker is disabled.",
            status=403,
            error_type="permission_error",
        )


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
