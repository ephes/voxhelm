"""Field checks for JSON request bodies; a wrong field is an ``ApiError`` (HTTP 400)."""

from __future__ import annotations

import math
import uuid
from typing import Any

from transcriptions.errors import ApiError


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


def optional_string(value: object, *, sender: str = "request") -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ApiError(f"Optional {sender} fields must be strings when provided.")
    return value.strip() or None


def optional_positive_int(value: object, field_name: str) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ApiError(f"{field_name} must be a positive integer.")
    return value


def require_non_negative_number(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ApiError(f"{field_name} must be a number.")
    try:
        number = float(value)
    except OverflowError, ValueError:
        raise ApiError(f"{field_name} must be a finite number.") from None
    if not math.isfinite(number):
        raise ApiError(f"{field_name} must be a finite number.")
    if number < 0:
        raise ApiError(f"{field_name} must not be negative.")
    return number


def ensure_choice(value: object, allowed: list[str], field_name: str) -> str:
    if not isinstance(value, str):
        raise ApiError(f"{field_name} must be a string.")
    normalized = value.strip()
    if normalized not in allowed:
        accepted = ", ".join(sorted(allowed))
        raise ApiError(f"Unsupported {field_name} '{normalized}'. Accepted values: {accepted}.")
    return normalized


def ensure_uuid_string(value: str, field_name: str) -> str:
    try:
        return str(uuid.UUID(value))
    except ValueError as exc:
        raise ApiError(f"{field_name} must be a UUID string.") from exc


def require_storable_text(value: str, field_name: str) -> None:
    """Text every database backend can store."""
    if "\x00" in value:
        raise ApiError(f"{field_name} must not contain NUL characters.")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ApiError(f"{field_name} must contain valid Unicode text.") from exc
