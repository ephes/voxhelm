"""WhisperKit through its local HTTP server."""

from __future__ import annotations

import asyncio
import logging
import mimetypes
import threading
from collections.abc import AsyncGenerator
from contextlib import aclosing
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlparse
from uuid import uuid4

import httpx

from lane_scheduler import InferenceCancelled
from transcriptions.backends.whisper_json import normalize_transcription_payload
from transcriptions.cancellation import raise_if_cancelled, run_cancellable_request
from transcriptions.json_input import decode_json_object
from transcriptions.languages import normalize_language_code
from transcriptions.types import BackendUnavailableError, TranscribeParams, TranscriptionResult

_LOGGER = logging.getLogger(__name__)

WHISPERKIT_RESPONSE_MAX_BYTES = 64 * 1024 * 1024
WHISPERKIT_ERROR_MAX_BYTES = 64 * 1024


class WhisperKitBackend:
    def __init__(
        self,
        *,
        enabled: bool,
        base_url: str,
        model_name: str,
        timeout_seconds: int,
    ) -> None:
        self.enabled = enabled
        self.base_url = base_url
        self.model_name = model_name
        self.timeout_seconds = timeout_seconds

    def transcribe(self, audio_path: Path, params: TranscribeParams) -> TranscriptionResult:
        if not self.enabled:
            raise BackendUnavailableError(
                "WhisperKit is disabled. Set VOXHELM_WHISPERKIT_ENABLED=true to use it."
            )

        raise_if_cancelled(params.cancel_event)
        try:
            payload = call_whisperkit_server(
                base_url=self.base_url,
                audio_path=audio_path,
                model_name=self.model_name,
                language=normalize_language_code(params.language) or None,
                prompt=params.prompt,
                timeout_seconds=self.timeout_seconds,
                cancel_event=params.cancel_event,
            )
        except OSError:
            raise_if_cancelled(params.cancel_event)
            _LOGGER.warning("WhisperKit sidecar failure: unreachable.")
            # Only transport-level failures are treated as backend unavailability.
            # HTTP/server-side failures stay visible instead of silently switching backends.
            raise BackendUnavailableError(
                "WhisperKit server is not reachable. Check the sidecar process and URL config."
            ) from None

        raise_if_cancelled(params.cancel_event)
        try:
            result = normalize_transcription_payload(
                payload,
                backend_name="whisperkit",
                model_name=self.model_name,
            )
        except TypeError, ValueError, OverflowError:
            raise_if_cancelled(params.cancel_event)
            _LOGGER.warning("WhisperKit sidecar failure: invalid transcript.")
            raise RuntimeError("WhisperKit server returned an invalid transcript.") from None
        raise_if_cancelled(params.cancel_event)
        return result


def call_whisperkit_server(
    *,
    base_url: str,
    audio_path: Path,
    model_name: str,
    language: str | None,
    prompt: str | None,
    timeout_seconds: float,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    def check_cancelled() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise InferenceCancelled("WhisperKit inference was cancelled by the caller.")

    check_cancelled()
    try:
        parsed = urlparse(base_url)
    except ValueError:
        raise BackendUnavailableError("WhisperKit sidecar URL configuration is invalid.") from None
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise BackendUnavailableError(
            "VOXHELM_WHISPERKIT_BASE_URL must be an absolute http(s) URL."
        )

    boundary = f"voxhelm-{uuid4().hex}"
    endpoint_path = (parsed.path.rstrip("/") or "") + "/audio/transcriptions"
    query = f"?{parsed.query}" if parsed.query else ""
    request_path = endpoint_path + query
    file_content_type = mimetypes.guess_type(audio_path.name)[0] or "application/octet-stream"

    fields: list[tuple[str, str]] = [
        ("model", model_name),
        ("response_format", "verbose_json"),
        ("timestamp_granularities[]", "segment"),
    ]
    if language:
        fields.append(("language", language))
    if prompt:
        fields.append(("prompt", prompt))

    payload_prefix = bytearray()
    for name, value in fields:
        payload_prefix.extend(
            render_multipart_field(boundary=boundary, name=name, value=value).encode("utf-8")
        )
    payload_prefix.extend(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{audio_path.name}"\r\n'
            f"Content-Type: {file_content_type}\r\n\r\n"
        ).encode("utf-8")
    )
    payload_suffix = f"\r\n--{boundary}--\r\n".encode("utf-8")
    try:
        content_length = len(payload_prefix) + audio_path.stat().st_size + len(payload_suffix)
    except OSError:
        raise RuntimeError("WhisperKit request media could not be read.") from None

    async def content():
        yield bytes(payload_prefix)
        with audio_path.open("rb") as handle:
            while chunk := handle.read(64 * 1024):
                yield chunk
        yield payload_suffix

    async def exchange() -> dict[str, Any]:
        try:
            async with asyncio.timeout(timeout_seconds):
                # Use the public transport directly: AsyncClient's request log
                # includes full URLs, which can carry private query parameters.
                async with httpx.AsyncHTTPTransport() as transport:
                    request = httpx.Request(
                        "POST",
                        f"{parsed.scheme}://{parsed.netloc}{request_path}",
                        content=content(),
                        headers={
                            "Content-Type": f"multipart/form-data; boundary={boundary}",
                            "Content-Length": str(content_length),
                            "Accept-Encoding": "identity",
                        },
                    )
                    response = await transport.handle_async_request(request)
                    try:
                        limit = (
                            WHISPERKIT_ERROR_MAX_BYTES
                            if response.status_code >= 400
                            else WHISPERKIT_RESPONSE_MAX_BYTES
                        )
                        body = bytearray()
                        async with aclosing(
                            cast(AsyncGenerator[bytes, None], response.aiter_raw())
                        ) as chunks:
                            async for chunk in chunks:
                                if len(chunk) > limit - len(body):
                                    raise RuntimeError(
                                        "WhisperKit server exceeded the response byte limit."
                                    )
                                body.extend(chunk)
                        if response.status_code >= 400:
                            status = response.status_code
                            _LOGGER.warning("WhisperKit sidecar failure: HTTP %s.", status)
                            raise RuntimeError(
                                f"WhisperKit transcription failed with HTTP {status}."
                            )
                        try:
                            return decode_json_object(bytes(body))
                        except (ValueError, RecursionError) as exc:
                            raise RuntimeError("WhisperKit server returned invalid JSON.") from exc
                    finally:
                        await response.aclose()
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise RuntimeError(
                "WhisperKit exchange exceeded the configured elapsed deadline."
            ) from exc
        except httpx.ConnectError as exc:
            raise OSError("WhisperKit server is not reachable.") from exc
        except httpx.HTTPError:
            _LOGGER.warning("WhisperKit sidecar failure: response transport.")
            raise RuntimeError("WhisperKit response transport failed.") from None
        except OSError:
            raise RuntimeError("WhisperKit request media could not be read.") from None
        except ValueError, httpx.InvalidURL:
            raise RuntimeError("WhisperKit sidecar configuration is invalid.") from None

    try:
        payload = run_cancellable_request(exchange(), cancel_event=cancel_event)
    except asyncio.CancelledError:
        check_cancelled()
        raise
    check_cancelled()
    return payload


def render_multipart_field(*, boundary: str, name: str, value: str) -> str:
    return f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
