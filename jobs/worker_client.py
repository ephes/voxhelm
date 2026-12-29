"""The worker's side of the worker API: configuration, requests, errors, lease heartbeat."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import ssl
import threading
from dataclasses import dataclass
from http import HTTPStatus
from time import sleep
from typing import Any

import httpx

from transcriptions.cancellation import run_cancellable_request
from transcriptions.json_input import JSON_REQUEST_MAX_BYTES

LOGGER = logging.getLogger("voxhelm.remote_worker")
DEFAULT_POLL_SECONDS = 5
DEFAULT_HTTP_TIMEOUT_SECONDS = 60
MAX_CONTROL_RESPONSE_BYTES = 1024 * 1024
DEFAULT_HEARTBEAT_INTERVAL_SECONDS = 60
# Pauses before the completion is sent again after HTTP 503 or a lost connection
# (each at most the HTTP timeout) and before a failure report or, uncapped, a result
# upload is repeated. They cover a restart of the server or the store.
COMPLETION_RETRY_DELAYS_SECONDS = (1, 5, 15, 30, 60)
MAX_WORKER_TIMING_SECONDS = 3600


class WorkerError(RuntimeError):
    """Raised for worker-side job execution failures."""


def validate_worker_timing(value: object, field: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WorkerError(f"{field} must be a positive number at most 3600 seconds.")
    if not 0 < value <= MAX_WORKER_TIMING_SECONDS or not math.isfinite(value):
        raise WorkerError(f"{field} must be a positive number at most 3600 seconds.")
    return value


class WorkerHeartbeatShutdownError(WorkerError):
    """Heartbeat teardown failed; do not change an already published outcome."""


class WorkerTransportError(WorkerError):
    """The control request timed out or its connection was interrupted."""


class WorkerRequestTooLarge(WorkerError):
    """The request exceeds what the control plane reads; it was not sent."""


class WorkerResponseError(WorkerError):
    """A successful HTTP response could not be consumed."""


class WorkerCompletionUnconfirmed(WorkerError):
    """Completion may have committed; leave settlement to the control plane."""


class WorkerLeaseLost(WorkerError):
    """The server definitively revoked this attempt."""


class WorkerHttpError(RuntimeError):
    def __init__(self, *, status: int, detail: str) -> None:
        self.status = status
        self.detail = detail
        super().__init__(f"Voxhelm worker API returned HTTP {status}: {detail}")


class WorkerRejected(WorkerHttpError):
    """The control plane refused the worker heartbeat or claim (HTTP 403).

    Raised only from the poll phase of ``run_worker_once`` (before any job is
    claimed), typically because the worker is disabled.
    """


@dataclass(frozen=True)
class WorkerConfig:
    base_url: str
    worker_id: str
    token: str
    hostname: str
    poll_seconds: int = DEFAULT_POLL_SECONDS
    http_timeout_seconds: int = DEFAULT_HTTP_TIMEOUT_SECONDS
    heartbeat_interval_seconds: int = DEFAULT_HEARTBEAT_INTERVAL_SECONDS

    def __post_init__(self) -> None:
        for field in ("poll_seconds", "http_timeout_seconds", "heartbeat_interval_seconds"):
            validate_worker_timing(getattr(self, field), field)


class WorkerClient:
    def __init__(self, *, config: WorkerConfig) -> None:
        self.config = config

    def heartbeat_worker(
        self,
        *,
        capabilities: dict[str, Any],
        running_job_ids: list[str],
    ) -> dict[str, Any]:
        payload = {
            "worker_id": self.config.worker_id,
            "hostname": self.config.hostname,
            "concurrency": 1,
            "running_job_ids": running_job_ids,
            "capabilities": capabilities,
        }
        return self._request_json("POST", "/v1/internal/workers/heartbeat", payload)

    def claim(self, *, capabilities: dict[str, Any]) -> dict[str, Any] | None:
        payload = {
            "worker_id": self.config.worker_id,
            "max_jobs": 1,
            "capabilities": capabilities,
        }
        status, body = self._request("POST", "/v1/internal/work/claim", payload)
        if status == 204:
            return None
        if not isinstance(body, dict) or not isinstance(body.get("job"), dict):
            raise WorkerHttpError(status=status, detail="claim response did not include a job")
        return body["job"]

    def heartbeat_job(
        self,
        *,
        job_id: str,
        lease_token: str,
        progress: dict[str, Any],
        stop_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        payload = {
            "worker_id": self.config.worker_id,
            "lease_token": lease_token,
            "progress": progress,
        }
        status, body = self._request(
            "POST", f"/v1/internal/work/{job_id}/heartbeat", payload, stop_event=stop_event
        )
        if not isinstance(body, dict):
            raise WorkerHttpError(status=status, detail="response was not a JSON object")
        return body

    def complete_job(
        self,
        *,
        job_id: str,
        lease_token: str,
        result_text: str,
        result_metadata: dict[str, Any],
        artifacts: list[dict[str, Any]],
    ) -> dict[str, Any]:
        payload = {
            "worker_id": self.config.worker_id,
            "lease_token": lease_token,
            "result_text": result_text,
            "result_metadata": result_metadata,
            "artifacts": artifacts,
        }
        path = f"/v1/internal/work/{job_id}/complete"
        for attempt in range(len(COMPLETION_RETRY_DELAYS_SECONDS) + 1):
            replay = attempt > 0
            last = attempt == len(COMPLETION_RETRY_DELAYS_SECONDS)
            try:
                return self._request_json("POST", path, payload)
            except WorkerHttpError as exc:
                if exc.status in {401, 403, 404, 409}:
                    raise WorkerLeaseLost("Remote completion or lease was refused.") from exc
                if not replay and 400 <= exc.status < 500:
                    raise
                if exc.status != 503 or last:
                    raise WorkerCompletionUnconfirmed("Remote completion unconfirmed.") from exc
            except WorkerTransportError as exc:
                if last:
                    raise WorkerCompletionUnconfirmed("Remote completion unconfirmed.") from exc
            except WorkerError as exc:
                if not replay and not isinstance(exc, WorkerResponseError):
                    raise
                raise WorkerCompletionUnconfirmed("Remote completion unconfirmed.") from exc
            LOGGER.warning("Retrying unconfirmed remote completion job_id=%s", job_id)
            sleep(min(COMPLETION_RETRY_DELAYS_SECONDS[attempt], self.config.http_timeout_seconds))
        raise AssertionError("unreachable: the last completion attempt returns or raises")

    def fail_job(
        self,
        *,
        job_id: str,
        lease_token: str,
        error_detail: str,
        retryable: bool,
    ) -> dict[str, Any]:
        payload = {
            "worker_id": self.config.worker_id,
            "lease_token": lease_token,
            "retryable": retryable,
            "error_detail": error_detail[:2000],
        }
        path = f"/v1/internal/work/{job_id}/fail"
        # A lost report leaves the job leased to this worker until the lease expires.
        # Repeating it is safe: the server accepts one report per lease.
        for attempt, delay in enumerate((*COMPLETION_RETRY_DELAYS_SECONDS, None)):
            try:
                return self._request_json("POST", path, payload)
            except WorkerHttpError as exc:
                if attempt and exc.status == 409:
                    return {}  # An earlier report arrived, or the lease has ended.
                if delay is None or (exc.status != 429 and exc.status < 500):
                    raise
            except WorkerTransportError:
                if delay is None:
                    raise
            LOGGER.warning("Retrying unconfirmed remote failure report job_id=%s", job_id)
            sleep(min(delay, self.config.http_timeout_seconds))
        raise AssertionError("unreachable: the last report returns or raises")

    def _request_json(self, method: str, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        status, body = self._request(method, path, payload)
        if not isinstance(body, dict):
            raise WorkerHttpError(status=status, detail="response was not a JSON object")
        return body

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any],
        *,
        stop_event: threading.Event | None = None,
    ) -> tuple[int, Any]:
        return run_cancellable_request(
            self._request_async(method, path, payload), cancel_event=stop_event
        )

    async def _request_async(
        self, method: str, path: str, payload: dict[str, Any]
    ) -> tuple[int, Any]:
        try:
            # The server's strict JSON envelope rejects NaN/Infinity; fail here clearly.
            # Escaped as \uXXXX, a non-Latin transcript would take up to three times the bytes.
            body = json.dumps(
                payload, separators=(",", ":"), allow_nan=False, ensure_ascii=False
            ).encode("utf-8")
        except UnicodeEncodeError as exc:
            raise WorkerError(f"Worker request to {path} contains invalid Unicode.") from exc
        except ValueError as exc:
            raise WorkerError(f"Worker request to {path} contains a non-finite number.") from exc
        if len(body) > JSON_REQUEST_MAX_BYTES:
            raise WorkerRequestTooLarge(
                f"Worker request to {path} has {len(body)} bytes and exceeds the "
                f"{JSON_REQUEST_MAX_BYTES}-byte limit of the control plane."
            )
        try:
            async with asyncio.timeout(self.config.http_timeout_seconds):
                async with httpx.AsyncClient(
                    follow_redirects=False,
                    timeout=self.config.http_timeout_seconds,
                    verify=ssl.create_default_context(),
                ) as client:
                    async with client.stream(
                        method,
                        f"{self.config.base_url.rstrip('/')}{path}",
                        content=body,
                        headers={
                            "Authorization": f"Bearer {self.config.token}",
                            "Content-Type": "application/json",
                            "Accept": "application/json",
                            "Accept-Encoding": "identity",
                            "User-Agent": "voxhelm-remote-worker/0.1",
                        },
                    ) as response:
                        status = response.status_code
                        if 300 <= status < 400:
                            raise WorkerError(
                                f"Voxhelm worker API redirects are refused (HTTP {status}); "
                                "configure the canonical worker API URL."
                            )
                        if status >= 400:
                            # Do not read untrusted error bodies. Preserve status for
                            # retry decisions, even for oversized/dripping errors.
                            try:
                                detail = HTTPStatus(status).phrase
                            except ValueError:
                                detail = "control request failed"
                            raise WorkerHttpError(status=status, detail=detail)
                        limit = MAX_CONTROL_RESPONSE_BYTES
                        body = bytearray()
                        # Raw bytes avoid unbounded decompression of a server body
                        # that ignores our identity encoding request.
                        async for chunk in response.aiter_raw(chunk_size=min(65536, limit + 1)):
                            if len(body) + len(chunk) > limit:
                                raise WorkerResponseError(
                                    f"Voxhelm worker API response exceeded the {limit}-byte limit."
                                )
                            body.extend(chunk)
                        return status, parse_json_response(bytes(body))
        except TimeoutError, httpx.TimeoutException:
            raise WorkerTransportError(
                "Voxhelm worker API request exceeded the configured elapsed budget."
            ) from None
        except (httpx.NetworkError, httpx.RemoteProtocolError, httpx.ProxyError, OSError) as exc:
            raise WorkerTransportError(
                f"Could not reach Voxhelm worker API: {type(exc).__name__}."
            ) from None
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            raise WorkerError(
                f"Could not reach Voxhelm worker API: {type(exc).__name__}."
            ) from None


class LeaseHeartbeater:
    def __init__(
        self,
        *,
        client: WorkerClient,
        job_id: str,
        lease_token: str,
        interval_seconds: float,
    ) -> None:
        self.client = client
        self.job_id = job_id
        self.lease_token = lease_token
        self.interval_seconds = max(interval_seconds, 1)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._request_lock = threading.Lock()
        self._lost = threading.Event()
        self.cancel_event = self._lost
        self._progress: dict[str, Any] = {}
        self._thread = threading.Thread(target=self._run, name=f"voxhelm-lease-{job_id}")

    def __enter__(self) -> LeaseHeartbeater:
        self._thread.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        if exc is not None:
            self.check_ownership()
        if self._thread.is_alive():
            LOGGER.error("Lease heartbeat did not stop within five seconds.")
            if exc is None:
                raise WorkerHeartbeatShutdownError(
                    "Lease heartbeat did not stop within five seconds."
                )

    def update(self, *, phase: str, message: str = "") -> None:
        self.check_ownership()
        progress = {"phase": phase}
        if message:
            progress["message"] = message
        with self._lock:
            self._progress = progress
        self._beat_once()
        self.check_ownership()

    def check_ownership(self) -> None:
        if self._lost.is_set():
            raise WorkerLeaseLost("Remote job lease or authorization was revoked.")

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self._beat_once()

    def _beat_once(self) -> None:
        with self._request_lock:
            if self._stop.is_set() or self._lost.is_set():
                return
            with self._lock:
                progress = dict(self._progress)
            try:
                self.client.heartbeat_job(
                    job_id=self.job_id,
                    lease_token=self.lease_token,
                    progress=progress,
                    stop_event=self._stop,
                )
            except asyncio.CancelledError:
                if not self._stop.is_set():
                    raise
            except Exception as exc:
                if isinstance(exc, WorkerHttpError) and exc.status in {401, 403, 404, 409}:
                    self._lost.set()
                LOGGER.warning("job heartbeat failed job_id=%s detail=%s", self.job_id, exc)


def parse_json_response(body: bytes) -> Any:
    if not body:
        return None
    try:
        return json.loads(body.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise WorkerResponseError("Voxhelm worker API returned invalid JSON.") from exc
