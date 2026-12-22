"""Transcribes one audio file: admission, backend fallback, sanitizing."""

from __future__ import annotations

import logging
from pathlib import Path

from django.conf import settings

from lane_scheduler import admit_local_inference
from transcriptions.cancellation import raise_if_cancelled
from transcriptions.routing import get_backend_services_for_params
from transcriptions.sanitizer import sanitize_result
from transcriptions.types import BackendUnavailableError, TranscribeParams, TranscriptionResult

_LOGGER = logging.getLogger(__name__)


def transcribe_audio(audio_path: Path, params: TranscribeParams) -> TranscriptionResult:
    # Concurrency model: subprocess backends (whisper.cpp) and sidecar backends
    # (WhisperKit) are bounded by the cross-process lane scheduler alone, so two
    # of them may overlap on the GPU. Backends that keep model state in this
    # process take their own per-backend lock (see ``MLX_LOCK``); that lock is
    # process-local, so the Wyoming sidecar serializes independently.
    with admit_local_inference(params.scheduler_lane, cancel_event=params.cancel_event):
        raise_if_cancelled(params.cancel_event)
        unavailable_errors: list[str] = []
        invocations = get_backend_services_for_params(params)
        if not params.allow_backend_fallback:
            invocations = invocations[:1]
        for index, invocation in enumerate(invocations):
            raise_if_cancelled(params.cancel_event)
            try:
                result = invocation.service.transcribe(audio_path, params)
            except BackendUnavailableError as exc:
                unavailable_errors.append(f"{invocation.name}: {exc}")
                if index + 1 < len(invocations):
                    _LOGGER.warning(
                        "stt backend unavailable backend=%s request_model=%s, "
                        "falling back to %s: %s",
                        invocation.name,
                        _log_safe(params.request_model),
                        invocations[index + 1].name,
                        _log_safe(str(exc)),
                    )
                continue
            return sanitize_result(
                result,
                enabled=settings.VOXHELM_SANITIZE_TRANSCRIPT,
                repeat_threshold=settings.VOXHELM_SANITIZE_REPEAT_THRESHOLD,
            )

        # A cancellation that arrived while the last backend ran must surface as
        # InferenceCancelled, never as a backend-availability failure.
        raise_if_cancelled(params.cancel_event)
        joined = "; ".join(unavailable_errors)
        raise BackendUnavailableError(f"No configured STT backend is available. {joined}")


def _log_safe(text: str, *, limit: int = 300) -> str:
    """One bounded log line: control characters (a request's language can
    carry line breaks) are escaped, so a caller cannot forge log lines."""
    escaped = "".join(
        char if char.isprintable() else char.encode("unicode_escape").decode("ascii")
        for char in text
    )
    return escaped if len(escaped) <= limit else escaped[:limit] + "..."
