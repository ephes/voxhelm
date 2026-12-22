from __future__ import annotations

import argparse
import asyncio
import importlib.metadata
import importlib.util
import json
import logging
import math
import os
import platform
import shlex
import ssl
import subprocess
import sys
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from enum import IntEnum
from http import HTTPStatus
from pathlib import Path
from time import monotonic, sleep
from typing import Any

import httpx
from django.conf import settings

from jobs.artifacts import get_artifact_store_for_identity
from jobs.media import (
    DownloadedMedia,
    detect_media_suffix,
    download_allowed_media,
    extract_audio_from_video,
    is_video_path,
    reserve_temp_media_path,
    validate_allowed_media_url,
)
from lane_scheduler import LANE_NON_INTERACTIVE, InferenceCancelled, admit_local_inference
from transcriptions import formats as transcript_formats
from transcriptions.chapter_windows import (
    CHAPTER_WINDOWS_ARTIFACT_FORMAT,
    CHAPTER_WINDOWS_ARTIFACT_NAME,
    CHAPTER_WINDOWS_CONTENT_TYPE,
    ChapterMarkError,
    parse_chapter_marks,
)
from transcriptions.coverage import coverage_metadata
from transcriptions.diarization import (
    DiarizationParams,
    apply_speaker_labels,
    diarize_audio,
)
from transcriptions.known_speaker import (
    ANONYMOUS_STRATEGY,
    KNOWN_SPEAKER_STRATEGY,
    REFERENCE_MAX_FRAMES,
    SAMPLE_RATE,
    KnownSpeakerConfig,
    ReferenceAudio,
    build_speakers_artifact,
    decode_mono_16k,
    extract_reference_windows,
    get_known_speaker_backend,
    known_speaker_config_from_mapping,
    resegmentation_enabled,
    run_known_speaker_postprocess,
    speaker_models_released,
)
from transcriptions.profiles import (
    WORDS_ARTIFACT_FORMAT,
    WORDS_ARTIFACT_NAME,
    WORDS_CONTENT_TYPE,
    ProfileTranscription,
    available_profile_names,
    get_transcription_profile,
    run_profile_transcription,
)
from transcriptions.sanitizer import sanitize_result
from transcriptions.service import (
    COHERE_BACKEND_NAME,
    PARAKEET_BACKEND_NAME,
    BackendUnavailableError,
    TranscribeParams,
    TranscriptionResult,
    build_backend_service,
    check_cohere_model_dir,
    clear_exception_frames,
    release_cohere_models,
    resolve_model_name_for_backend,
    resolve_parakeet_runtime,
    resolve_whispercpp_binary,
    resolve_whispercpp_model_path,
)

LOGGER = logging.getLogger("voxhelm.remote_worker")

TRANSCRIPT_ARTIFACTS_BY_FORMAT: dict[str, tuple[str, str, str]] = {
    "text": ("transcript.txt", "transcript_text", "text/plain; charset=utf-8"),
    "json": ("transcript.json", "transcript_json", "application/json"),
    "vtt": ("transcript.vtt", "transcript_vtt", "text/vtt; charset=utf-8"),
    "dote": ("transcript.dote.json", "transcript_dote", "application/json"),
    "podlove": ("transcript.podlove.json", "transcript_podlove", "application/json"),
}
SPEAKER_SIDECAR_NAME = "transcript.speakers.json"
SPEAKER_SIDECAR_CONTENT_TYPE = "application/json"
DEFAULT_POLL_SECONDS = 5
DEFAULT_HTTP_TIMEOUT_SECONDS = 60
MAX_CONTROL_RESPONSE_BYTES = 1024 * 1024
DEFAULT_HEARTBEAT_INTERVAL_SECONDS = 60
# Failed polls back off exponentially from the poll interval up to this cap (or
# the poll interval itself when that is longer).
MAX_POLL_BACKOFF_SECONDS = 60
# Pauses before the completion is sent again after HTTP 503 or a lost connection
# (each at most the HTTP timeout). They cover a restart of the server or the store.
COMPLETION_RETRY_DELAYS_SECONDS = (1, 5, 15, 30, 60)


MAX_WORKER_TIMING_SECONDS = 3600


class WorkerOutcome(IntEnum):
    NO_WORK = 0
    SUCCEEDED = 1
    FAILED = 2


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
        return self._request_json("POST", f"/v1/internal/work/{job_id}/fail", payload)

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
        loop = asyncio.new_event_loop()
        task = loop.create_task(self._request_async(method, path, payload))

        async def cancel_on_stop() -> None:
            assert stop_event is not None
            while not stop_event.is_set():
                await asyncio.sleep(0.05)
            task.cancel()

        watcher = loop.create_task(cancel_on_stop()) if stop_event is not None else None
        try:
            return loop.run_until_complete(task)
        finally:
            if watcher is not None:
                watcher.cancel()
                loop.run_until_complete(asyncio.gather(watcher, return_exceptions=True))
            if not task.done():
                task.cancel()
                loop.run_until_complete(asyncio.gather(task, return_exceptions=True))
            # asyncio.run waits for executor DNS lookups during shutdown, which
            # can outlive the request deadline. All HTTP streams close above;
            # closing the loop lets a cancelled OS lookup finish independently.
            loop.run_until_complete(loop.shutdown_asyncgens())
            loop.close()

    async def _request_async(
        self, method: str, path: str, payload: dict[str, Any]
    ) -> tuple[int, Any]:
        try:
            # The server's strict JSON envelope rejects NaN/Infinity; fail here clearly.
            body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        except ValueError as exc:
            raise WorkerError(f"Worker request to {path} contains a non-finite number.") from exc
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


def process_claim(
    claim: dict[str, Any],
    *,
    config: WorkerConfig,
    client: WorkerClient,
) -> None:
    job_id = require_string(claim.get("id"), "claim.id")
    lease_token = require_string(claim.get("lease_token"), "claim.lease_token")
    started = monotonic()
    cleanup_paths: list[Path] = []

    with LeaseHeartbeater(
        client=client,
        job_id=job_id,
        lease_token=lease_token,
        interval_seconds=config.heartbeat_interval_seconds,
    ) as heartbeater:
        try:
            heartbeater.update(phase="materialize_input")
            formats = claim_output_formats(claim)
            media = materialize_input(claim)
            cleanup_paths.append(media.path)

            heartbeater.check_ownership()
            store = get_artifact_store_for_identity(claim_artifact_store_identity(claim))
            artifact_prefix = require_string(claim.get("artifact_prefix"), "claim.artifact_prefix")
            artifacts = [
                upload_file_artifact(
                    store=store,
                    artifact_prefix=artifact_prefix,
                    source_path=media.path,
                    name=source_artifact_name(media),
                    kind="source",
                    format_name="source",
                    content_type=media.content_type,
                    exposed=False,
                )
            ]

            audio_path = media.path
            if is_video_path(media.path, content_type=media.content_type):
                heartbeater.update(phase="extract_audio")
                audio_path = extract_audio_from_video(source_path=media.path)
                cleanup_paths.append(audio_path)
                heartbeater.check_ownership()
                artifacts.append(
                    upload_file_artifact(
                        store=store,
                        artifact_prefix=artifact_prefix,
                        source_path=audio_path,
                        name="extracted-audio.wav",
                        kind="extracted_audio",
                        format_name="wav",
                        content_type="audio/wav",
                        exposed=False,
                    )
                )

            heartbeater.update(phase="transcribe")
            profile_run: ProfileTranscription | None = None
            if claim.get("profile") is not None:
                profile_run = transcribe_claim_profile(claim=claim, audio_path=audio_path)
                result = profile_run.result
            else:
                result = transcribe_claim_audio(claim=claim, audio_path=audio_path)

            speakers_artifact_payload: dict[str, Any] | None = None
            diarization = claim_diarization(claim)
            if diarization.get("enabled") is True:
                # Not resident between jobs: torch's MPS cache grew with every
                # diarized job (see release_speaker_models).
                with speaker_models_released():
                    strategy = str(diarization.get("strategy") or ANONYMOUS_STRATEGY)
                    if strategy == KNOWN_SPEAKER_STRATEGY:
                        heartbeater.update(phase="known_speaker_diarization")
                        result, speakers_artifact_payload = run_known_speaker_for_claim(
                            cancel_event=heartbeater.cancel_event,
                            diarization=diarization,
                            audio_path=audio_path,
                            result=result,
                            source_media=replace(
                                media,
                                source_url=str(
                                    claim.get("input", {}).get("url") or media.source_url
                                ),
                            ),
                        )
                    elif strategy == ANONYMOUS_STRATEGY:
                        heartbeater.update(phase="diarization")
                        result = run_anonymous_diarization_for_claim(
                            diarization=diarization,
                            audio_path=audio_path,
                            result=result,
                        )
                    else:
                        raise WorkerError(f"Unsupported diarization strategy '{strategy}'.")

            heartbeater.update(phase="render_artifacts")
            artifacts.extend(
                upload_transcript_artifacts(
                    store=store,
                    artifact_prefix=artifact_prefix,
                    formats=formats,
                    result=result,
                    check_ownership=heartbeater.check_ownership,
                )
            )
            if profile_run is not None:
                heartbeater.check_ownership()
                artifacts.append(
                    upload_bytes_artifact(
                        store=store,
                        artifact_prefix=artifact_prefix,
                        data=json.dumps(
                            profile_run.words_document(),
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ).encode("utf-8"),
                        name=WORDS_ARTIFACT_NAME,
                        kind="words",
                        format_name=WORDS_ARTIFACT_FORMAT,
                        content_type=WORDS_CONTENT_TYPE,
                        exposed=True,
                    )
                )
                chapter_document = profile_run.chapter_windows_document()
                if chapter_document is not None:
                    heartbeater.check_ownership()
                    artifacts.append(
                        upload_bytes_artifact(
                            store=store,
                            artifact_prefix=artifact_prefix,
                            data=json.dumps(
                                chapter_document, ensure_ascii=False, separators=(",", ":")
                            ).encode("utf-8"),
                            name=CHAPTER_WINDOWS_ARTIFACT_NAME,
                            kind="chapter_windows",
                            format_name=CHAPTER_WINDOWS_ARTIFACT_FORMAT,
                            content_type=CHAPTER_WINDOWS_CONTENT_TYPE,
                            exposed=True,
                        )
                    )
            if speakers_artifact_payload is not None:
                heartbeater.check_ownership()
                artifacts.append(
                    upload_bytes_artifact(
                        store=store,
                        artifact_prefix=artifact_prefix,
                        data=json_bytes(speakers_artifact_payload),
                        name=SPEAKER_SIDECAR_NAME,
                        kind="transcript_speakers",
                        format_name="speakers",
                        content_type=SPEAKER_SIDECAR_CONTENT_TYPE,
                        exposed=True,
                    )
                )

            heartbeater.update(phase="complete")
            client.complete_job(
                job_id=job_id,
                lease_token=lease_token,
                result_text=result.text,
                result_metadata=build_result_metadata(
                    claim=claim,
                    media=media,
                    result=result,
                    processing_seconds=round(monotonic() - started, 3),
                    speakers_artifact=speakers_artifact_payload,
                    profile_identity=profile_run.identity if profile_run is not None else None,
                    chapter_windows=(
                        profile_run.chapter_windows.metadata_record()
                        if profile_run is not None and profile_run.chapter_windows is not None
                        else None
                    ),
                ),
                artifacts=artifacts,
            )
            LOGGER.info("completed remote job job_id=%s worker_id=%s", job_id, config.worker_id)
        finally:
            cleanup_temp_paths(cleanup_paths)


def run_worker_once(
    *,
    config: WorkerConfig,
    client: WorkerClient,
    capabilities: dict[str, Any],
) -> WorkerOutcome:
    try:
        heartbeat = client.heartbeat_worker(capabilities=capabilities, running_job_ids=[])
    except WorkerHttpError as exc:
        if exc.status == HTTPStatus.FORBIDDEN:
            raise WorkerRejected(status=exc.status, detail=exc.detail) from exc
        raise
    poll_after = heartbeat.get("poll_after_seconds")
    if poll_after is not None:
        if isinstance(poll_after, bool) or not isinstance(poll_after, int):
            raise WorkerError("poll_after_seconds must be an integer from 1 to 3600.")
        validate_worker_timing(poll_after, "poll_after_seconds")
        object.__setattr__(config, "poll_seconds", poll_after)
    try:
        claim = client.claim(capabilities=capabilities)
    except WorkerHttpError as exc:
        if exc.status == HTTPStatus.FORBIDDEN:
            raise WorkerRejected(status=exc.status, detail=exc.detail) from exc
        raise
    if claim is None:
        return WorkerOutcome.NO_WORK

    job_id = require_string(claim.get("id"), "claim.id")
    LOGGER.info("claimed remote job job_id=%s worker_id=%s", job_id, config.worker_id)
    try:
        process_claim(claim, config=config, client=client)
    except WorkerLeaseLost, WorkerHeartbeatShutdownError, WorkerCompletionUnconfirmed:
        raise
    except Exception as exc:
        LOGGER.exception("remote job failed job_id=%s worker_id=%s", job_id, config.worker_id)
        try:
            client.fail_job(
                job_id=job_id,
                lease_token=require_string(claim.get("lease_token"), "claim.lease_token"),
                error_detail=str(exc),
                retryable=retryable_worker_error(exc),
            )
        except Exception as report_exc:
            LOGGER.error(
                "failed to report remote job failure job_id=%s detail=%s",
                job_id,
                report_exc,
            )
            raise
        return WorkerOutcome.FAILED
    return WorkerOutcome.SUCCEEDED


def retryable_worker_error(exc: Exception) -> bool:
    if isinstance(exc, WorkerHttpError) and exc.status in {401, 403, 404, 409}:
        return False
    if isinstance(exc, ChapterMarkError):
        # Marks after the media's end (or malformed ones) fail on every worker.
        return False
    return True


def materialize_input(claim: dict[str, Any]) -> DownloadedMedia:
    raw_input = claim.get("input")
    if not isinstance(raw_input, dict):
        raise WorkerError("Claim did not include an input object.")
    input_kind = raw_input.get("kind")
    if input_kind == "url":
        source_url = require_string(raw_input.get("url"), "claim.input.url")
        return download_allowed_media(source_url=source_url)
    if input_kind == "upload":
        return materialize_staged_upload(raw_input)
    raise WorkerError(f"Unsupported remote input kind '{input_kind}'.")


def materialize_staged_upload(raw_input: dict[str, Any]) -> DownloadedMedia:
    staged = raw_input.get("staged_artifact")
    if not isinstance(staged, dict):
        raise WorkerError("Upload claims must include staged_artifact.")
    storage_key = require_string(
        staged.get("storage_key"),
        "claim.input.staged_artifact.storage_key",
    )
    filename = safe_source_name(str(raw_input.get("filename") or "input"))
    content_type = str(raw_input.get("content_type") or "application/octet-stream")
    suffix = detect_media_suffix(filename, content_type)
    if not suffix:
        raise WorkerError("Staged upload has an unsupported media type.")
    expected_size = raw_input.get("size_bytes")
    if expected_size is not None and (
        isinstance(expected_size, bool) or not isinstance(expected_size, int) or expected_size < 0
    ):
        raise WorkerError("claim.input.size_bytes must be a non-negative integer.")
    destination = reserve_temp_media_path(suffix=suffix)
    try:
        store = get_artifact_store_for_identity(optional_dict(staged.get("storage_identity")))
        store.download_file(key=storage_key, destination_path=destination)
        if expected_size is not None:
            actual_size = destination.stat().st_size
            if actual_size != expected_size:
                raise WorkerError(
                    f"Staged upload size mismatch: expected {expected_size} bytes, "
                    f"got {actual_size}."
                )
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    return DownloadedMedia(
        path=destination,
        content_type=content_type,
        source_name=filename,
        source_kind="upload",
    )


def transcribe_claim_audio(*, claim: dict[str, Any], audio_path: Path) -> TranscriptionResult:
    targets = [
        (
            require_string(claim.get("backend"), "claim.backend"),
            require_string(claim.get("model"), "claim.model"),
        ),
        *claim_fallback_targets(claim),
    ]
    language = optional_string(claim.get("language"))
    word_timestamps = claim_wants_word_timestamps(claim)
    unavailable_errors: list[str] = []
    result: TranscriptionResult | None = None
    # The STT child shares the GPU with other inference on this host, so it is
    # admitted like the local path and the embedding step.
    cohere_claimed = any(backend_name == COHERE_BACKEND_NAME for backend_name, _ in targets)
    with admit_local_inference(LANE_NON_INTERACTIVE):
        try:
            for backend_name, model_name in targets:
                service = build_backend_service(backend_name=backend_name, model_name=model_name)
                try:
                    result = service.transcribe(
                        audio_path,
                        TranscribeParams(
                            request_model=model_name,
                            prompt=None,
                            language=language,
                            word_timestamps=word_timestamps,
                            segment_timings=True,
                        ),
                    )
                except BackendUnavailableError as exc:
                    LOGGER.warning(
                        "stt backend unavailable backend=%s detail=%s", backend_name, exc
                    )
                    unavailable_errors.append(f"{backend_name}: {exc}")
                    continue
                break
        except BaseException as exc:
            if cohere_claimed:
                # The traceback's frames (Cohere's transcribe and generate) still
                # hold the model; drop their locals so the release frees it.
                clear_exception_frames(exc)
                release_cohere_after_job()
            raise
        if cohere_claimed:
            release_cohere_after_job()
    if result is None:
        joined = "; ".join(unavailable_errors)
        raise WorkerError(f"No claimed STT backend is available on this worker. {joined}")
    # Mirror the local transcribe_audio path: sanitize before diarization and
    # artifact rendering so remote_pull workers emit the same clean transcripts.
    return sanitize_result(
        result,
        enabled=settings.VOXHELM_SANITIZE_TRANSCRIPT,
        repeat_threshold=settings.VOXHELM_SANITIZE_REPEAT_THRESHOLD,
    )


def release_cohere_after_job() -> None:
    """Not resident between jobs: on studio the control service keeps its own
    copy of Cohere for dictation."""
    if release_cohere_models():
        LOGGER.info("cohere model released")


def transcribe_claim_profile(*, claim: dict[str, Any], audio_path: Path) -> ProfileTranscription:
    """Run the claim's profile with its fixed settings; never another engine.

    The claim's ``fallbacks`` are ignored for a profile. A missing Parakeet CLI or model,
    or a missing ``whisper-cli``, turbo model or ffprobe for the drift check and the chapter
    windows, raises ``BackendUnavailableError``, which fails the attempt as retryable: the
    job goes back to the queue and only a worker that advertises the profile claims it
    again. Chapter marks the worker cannot use (``ChapterMarkError``) fail it for good.
    """
    profile = get_transcription_profile(require_string(claim.get("profile"), "claim.profile"))
    chapter_marks_ms = parse_chapter_marks(claim.get("chapter_marks_ms"))
    with admit_local_inference(LANE_NON_INTERACTIVE):
        return run_profile_transcription(
            profile,
            audio_path,
            language_hint=optional_string(claim.get("language")),
            chapter_marks_ms=chapter_marks_ms,
        )


def claim_fallback_targets(claim: dict[str, Any]) -> list[tuple[str, str]]:
    """The claim's ``fallbacks``: backends to try, in order, if the claimed one is unavailable."""
    raw_fallbacks = claim.get("fallbacks")
    if raw_fallbacks is None:
        return []
    if not isinstance(raw_fallbacks, list):
        raise WorkerError("claim.fallbacks must be a list.")
    targets: list[tuple[str, str]] = []
    for entry in raw_fallbacks:
        if not isinstance(entry, dict):
            raise WorkerError("claim.fallbacks entries must be objects.")
        targets.append(
            (
                require_string(entry.get("backend"), "claim.fallbacks.backend"),
                require_string(entry.get("model"), "claim.fallbacks.model"),
            )
        )
    return targets


def claim_wants_word_timestamps(claim: dict[str, Any]) -> bool:
    """Known-speaker jobs re-cut segments at speaker changes, which needs words."""
    diarization = claim_diarization(claim)
    return (
        diarization.get("enabled") is True
        and diarization.get("strategy") == KNOWN_SPEAKER_STRATEGY
        and resegmentation_enabled(known_speaker_config_from_claim(diarization))
    )


def run_anonymous_diarization_for_claim(
    *,
    diarization: dict[str, Any],
    audio_path: Path,
    result: TranscriptionResult,
) -> TranscriptionResult:
    turns = diarize_audio(audio_path, diarization_params(diarization))
    return apply_speaker_labels(result, turns)


def run_known_speaker_for_claim(
    *,
    diarization: dict[str, Any],
    audio_path: Path,
    result: TranscriptionResult,
    source_media: DownloadedMedia | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[TranscriptionResult, dict[str, Any]]:
    config = known_speaker_config_from_claim(diarization)
    references = known_speaker_references_from_claim(diarization, source_media=source_media)
    backend = get_known_speaker_backend(config.embedding_model)
    job_audio_samples = decode_mono_16k(audio_path)
    raw_turns = collect_anonymous_diarization_turns(diarization=diarization, audio_path=audio_path)
    outcome = run_known_speaker_postprocess(
        result,
        references=references,
        job_audio_samples=job_audio_samples,
        raw_turns=raw_turns,
        config=config,
        backend=backend,
        cancel_event=cancel_event,
    )
    return outcome.result, build_speakers_artifact(outcome)


def collect_anonymous_diarization_turns(
    *,
    diarization: dict[str, Any],
    audio_path: Path,
) -> list[Any]:
    try:
        return diarize_audio(audio_path, diarization_params(diarization))
    except InferenceCancelled:
        raise
    except Exception as exc:  # noqa: BLE001 - pyannote and torch raise plain RuntimeErrors
        # Only a fallback/debug signal: the known-speaker result does not need it.
        LOGGER.warning(
            "Anonymous diarization failed (%s); continuing the known-speaker job without it.",
            type(exc).__name__,
        )
        return []


def known_speaker_references_from_claim(
    diarization: dict[str, Any], *, source_media: DownloadedMedia | None = None
) -> list[ReferenceAudio]:
    known_speakers = diarization.get("known_speakers")
    if not isinstance(known_speakers, list):
        return []
    references: list[ReferenceAudio] = []
    sources: dict[str, Path] = {}
    if source_media is not None and source_media.source_kind == "url":
        sources[source_media.source_url] = source_media.path
    borrowed = set(sources.values())
    try:
        for speaker in known_speakers:
            if not isinstance(speaker, dict):
                continue
            speaker_id = require_string(speaker.get("id"), "diarization.known_speakers[].id")
            name = require_string(speaker.get("name"), "diarization.known_speakers[].name")
            raw_references = speaker.get("references")
            if not isinstance(raw_references, list):
                continue
            for raw_reference in raw_references:
                if not isinstance(raw_reference, dict):
                    continue
                windows = load_reference_windows(raw_reference, sources=sources)
                if windows:
                    references.append(
                        ReferenceAudio(speaker_id=speaker_id, name=name, windows=windows)
                    )

        return references
    finally:
        for path in set(sources.values()) - borrowed:
            path.unlink(missing_ok=True)


def load_reference_windows(
    reference: dict[str, Any], *, sources: dict[str, Path] | None = None
) -> list[Any]:
    audio = reference.get("audio")
    if not isinstance(audio, dict) or audio.get("kind") != "url":
        raise WorkerError("Remote known-speaker references must use URL audio.")
    source_url = require_string(audio.get("url"), "reference.audio.url")
    # Apply the public URL policy even when reusing the already fetched input.
    validate_allowed_media_url(source_url)
    shared = sources is not None
    sources = sources if sources is not None else {}
    if source_url not in sources:
        sources[source_url] = download_allowed_media(source_url=source_url).path
    try:
        if reference.get("kind") == "source_range":
            samples = decode_mono_16k(
                sources[source_url],
                start=float(reference["start"]),
                end=float(reference["end"]),
                max_frames=REFERENCE_MAX_FRAMES,
            )
        else:
            samples = decode_mono_16k(sources[source_url], max_frames=REFERENCE_MAX_FRAMES)
        return extract_reference_windows(samples, SAMPLE_RATE)
    finally:
        if not shared:
            sources[source_url].unlink(missing_ok=True)


def known_speaker_config_from_claim(diarization: dict[str, Any]) -> KnownSpeakerConfig:
    raw_config = diarization.get("known_speaker")
    config_data = raw_config if isinstance(raw_config, dict) else {}
    return known_speaker_config_from_mapping(config_data)


def diarization_params(diarization: dict[str, Any]) -> DiarizationParams:
    return DiarizationParams(
        num_speakers=positive_int_or_none(diarization.get("num_speakers")),
        min_speakers=positive_int_or_none(diarization.get("min_speakers")),
        max_speakers=positive_int_or_none(diarization.get("max_speakers")),
    )


def upload_transcript_artifacts(
    *,
    store: Any,
    artifact_prefix: str,
    formats: list[str],
    result: TranscriptionResult,
    check_ownership: Callable[[], None] = lambda: None,
) -> list[dict[str, Any]]:
    transcript_formats.validate_timestamps(result)
    artifacts: list[dict[str, Any]] = []
    for output_format in formats:
        check_ownership()
        try:
            name, kind, content_type = TRANSCRIPT_ARTIFACTS_BY_FORMAT[output_format]
        except KeyError as exc:
            raise WorkerError(f"Unsupported transcript output format '{output_format}'.") from exc
        data = render_transcript_artifact(output_format, result)
        check_ownership()
        artifacts.append(
            upload_bytes_artifact(
                store=store,
                artifact_prefix=artifact_prefix,
                data=data,
                name=name,
                kind=kind,
                format_name=output_format,
                content_type=content_type,
                exposed=True,
            )
        )
    return artifacts


def render_transcript_artifact(output_format: str, result: TranscriptionResult) -> bytes:
    if output_format == "text":
        return transcript_formats.render_text(result).encode("utf-8")
    if output_format == "json":
        return json_bytes(transcript_formats.render_verbose_json(result))
    if output_format == "vtt":
        return transcript_formats.render_vtt(result).encode("utf-8")
    if output_format == "dote":
        return json_bytes(transcript_formats.render_dote(result))
    if output_format == "podlove":
        return json_bytes(transcript_formats.render_podlove(result))
    raise WorkerError(f"Unsupported transcript output format '{output_format}'.")


def upload_file_artifact(
    *,
    store: Any,
    artifact_prefix: str,
    source_path: Path,
    name: str,
    kind: str,
    format_name: str,
    content_type: str,
    exposed: bool,
) -> dict[str, Any]:
    key = artifact_key(artifact_prefix, name)
    stored = store.put_file(key=key, source_path=source_path, content_type=content_type)
    return manifest_entry(
        stored=stored,
        name=name,
        kind=kind,
        format_name=format_name,
        content_type=content_type,
        exposed=exposed,
    )


def upload_bytes_artifact(
    *,
    store: Any,
    artifact_prefix: str,
    data: bytes,
    name: str,
    kind: str,
    format_name: str,
    content_type: str,
    exposed: bool,
) -> dict[str, Any]:
    key = artifact_key(artifact_prefix, name)
    stored = store.put_bytes(key=key, data=data, content_type=content_type)
    return manifest_entry(
        stored=stored,
        name=name,
        kind=kind,
        format_name=format_name,
        content_type=content_type,
        exposed=exposed,
    )


def manifest_entry(
    *,
    stored: Any,
    name: str,
    kind: str,
    format_name: str,
    content_type: str,
    exposed: bool,
) -> dict[str, Any]:
    return {
        "name": name,
        "kind": kind,
        "format": format_name,
        "storage_backend": stored.backend,
        "storage_key": stored.key,
        "content_type": content_type,
        "size_bytes": stored.size_bytes,
        "exposed": exposed,
    }


def build_result_metadata(
    *,
    claim: dict[str, Any],
    media: DownloadedMedia,
    result: TranscriptionResult,
    processing_seconds: float,
    speakers_artifact: dict[str, Any] | None,
    profile_identity: dict[str, Any] | None = None,
    chapter_windows: dict[str, Any] | None = None,
) -> dict[str, Any]:
    duration_seconds = max((segment.end for segment in result.segments), default=0.0)
    metadata: dict[str, Any] = {
        "backend": result.backend_name or claim.get("backend") or "",
        "requested_model": claim.get("requested_model") or "auto",
        "model": result.model_name or claim.get("model") or "",
        "language": result.language or claim.get("language") or "",
        "duration_seconds": duration_seconds,
        "processing_seconds": processing_seconds,
        "source_name": media.source_name,
        "source_content_type": media.content_type,
        **coverage_metadata(result.coverage),
    }
    if speakers_artifact is not None:
        metadata["diarization"] = {
            "known_speaker_summary": speakers_artifact.get("summary", {}),
        }
    if profile_identity is not None:
        metadata["profile"] = profile_identity
    if chapter_windows is not None:
        metadata["chapter_windows"] = chapter_windows
    return metadata


def build_capabilities() -> dict[str, Any]:
    backends = {settings.VOXHELM_STT_BACKEND}
    fallback_backend = settings.VOXHELM_STT_FALLBACK_BACKEND.strip()
    if fallback_backend:
        backends.add(fallback_backend)
    if settings.VOXHELM_WHISPERKIT_ENABLED:
        backends.add("whisperkit")
    if whispercpp_runtime_available():
        # Known-speaker jobs routed to Parakeet fall back to whisper.cpp, the
        # other backend with word timings, even where it is not in the chain.
        backends.add("whispercpp")

    models = set()
    for backend in sorted(backends):
        try:
            models.add(resolve_model_name_for_backend(request_model="auto", backend_name=backend))
        except RuntimeError:
            continue
    models.update(whisper_model_names())

    diarization_available = diarization_runtime_available()
    output_formats = ["text", "json", "vtt", "dote", "podlove"]
    embedding_models: list[str] = []
    if diarization_available:
        output_formats.append("speakers")
        embedding_models.append(KnownSpeakerConfig().embedding_model)

    return with_current_stt_runtimes(
        {
            "job_types": ["transcribe"],
            "backends": sorted(backends),
            "models": sorted(models),
            "output_formats": output_formats,
            "diarization": {
                "anonymous": diarization_available,
                "known_speaker": diarization_available,
                "embedding_models": embedding_models,
            },
        }
    )


def with_current_stt_runtimes(capabilities: dict[str, Any]) -> dict[str, Any]:
    """Re-check runtimes that can disappear while the worker runs.

    Called on every heartbeat: a worker advertises Parakeet only while its CLI
    resolves and its model directory is complete, so a worker whose model went
    away gets whisper.cpp claims from the next poll on. Cohere is advertised the
    same way, while mlx-audio is installed and its model directory is complete;
    a worker without it runs a Cohere job's automatic target. Transcription profiles
    (``ad-analysis-v1``) are advertised under ``profiles`` by the same check, and
    only while the window runtime of the drift check and the chapter windows
    (``whisper-cli`` and the pinned turbo model) and ffprobe resolve too; a worker
    without them never claims a profile job.
    """
    backends = {str(name) for name in capabilities.get("backends", [])}
    models = {str(name) for name in capabilities.get("models", [])}
    backends.discard(PARAKEET_BACKEND_NAME)
    models.discard(settings.VOXHELM_PARAKEET_MODEL_NAME)
    backends.discard(COHERE_BACKEND_NAME)
    if settings.VOXHELM_COHERE_MODEL_NAME not in whisper_model_names():
        # A Cohere name that equals a Whisper model stays advertised for Whisper.
        models.discard(settings.VOXHELM_COHERE_MODEL_NAME)
    profiles: list[str] = []
    if parakeet_runtime_available():
        backends.add(PARAKEET_BACKEND_NAME)
        models.add(settings.VOXHELM_PARAKEET_MODEL_NAME)
        profiles = available_profile_names()
    if cohere_runtime_available():
        backends.add(COHERE_BACKEND_NAME)
        models.add(settings.VOXHELM_COHERE_MODEL_NAME)
    return {
        **capabilities,
        "backends": sorted(backends),
        "models": sorted(models),
        "profiles": profiles,
    }


def whispercpp_runtime_available() -> bool:
    try:
        resolve_whispercpp_binary(settings.VOXHELM_WHISPERCPP_BIN)
        resolve_whispercpp_model_path(settings.VOXHELM_WHISPERCPP_MODEL)
    except BackendUnavailableError:
        return False
    return True


_parakeet_last_available: bool | None = None


def parakeet_runtime_available() -> bool:
    global _parakeet_last_available
    try:
        resolve_parakeet_runtime(
            binary_path=settings.VOXHELM_PARAKEET_BIN,
            model_dir=settings.VOXHELM_PARAKEET_MODEL_DIR,
        )
    except BackendUnavailableError as exc:
        available, detail = False, str(exc)
    else:
        available, detail = True, ""
    if available != _parakeet_last_available and (
        settings.VOXHELM_PARAKEET_MODEL_DIR or _parakeet_last_available
    ):
        LOGGER.info("parakeet capability available=%s %s", available, detail)
    _parakeet_last_available = available
    return available


def whisper_model_names() -> set[str]:
    return {
        settings.VOXHELM_WHISPERCPP_MODEL,
        settings.VOXHELM_MLX_MODEL,
        settings.VOXHELM_WHISPERKIT_MODEL if settings.VOXHELM_WHISPERKIT_ENABLED else "",
    } - {""}


_cohere_last_available: bool | None = None


def cohere_runtime_available() -> bool:
    global _cohere_last_available
    available, detail = False, ""
    if not module_available("mlx_audio"):
        detail = "mlx-audio is not installed"
    else:
        try:
            check_cohere_model_dir(settings.VOXHELM_COHERE_MODEL_DIR)
        except BackendUnavailableError as exc:
            detail = str(exc)
        else:
            available = True
    if available != _cohere_last_available and (
        settings.VOXHELM_COHERE_MODEL_DIR or _cohere_last_available
    ):
        LOGGER.info("cohere capability available=%s %s", available, detail)
    _cohere_last_available = available
    return available


def log_parakeet_version() -> None:
    try:
        executable, _model_dir = resolve_parakeet_runtime(
            binary_path=settings.VOXHELM_PARAKEET_BIN,
            model_dir=settings.VOXHELM_PARAKEET_MODEL_DIR,
        )
        completed = subprocess.run(
            [executable, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=60,
        )
    except BackendUnavailableError, OSError, subprocess.TimeoutExpired:
        return
    LOGGER.info("parakeet cli version=%s", completed.stdout.strip() or "unknown")


def diarization_runtime_available() -> bool:
    backend = settings.VOXHELM_DIARIZATION_BACKEND.strip().lower()
    if backend in {"", "none"}:
        return False
    if backend != "pyannote":
        LOGGER.warning("unsupported diarization backend for remote worker backend=%s", backend)
        return False
    if not settings.VOXHELM_HUGGINGFACE_TOKEN:
        LOGGER.warning("diarization disabled for worker capabilities: missing HF token")
        return False
    missing = [
        module_name
        for module_name in ("pyannote.audio", "torch", "numpy")
        if not module_available(module_name)
    ]
    if missing:
        LOGGER.warning(
            "diarization disabled for worker capabilities: missing modules=%s",
            ",".join(missing),
        )
        return False
    return True


def module_available(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except ModuleNotFoundError:
        return False


def claim_artifact_store_identity(claim: dict[str, Any]) -> dict[str, Any] | None:
    value = claim.get("artifact_store") or claim.get("artifact_store_identity")
    return optional_dict(value)


def claim_output_formats(claim: dict[str, Any]) -> list[str]:
    output = claim.get("output")
    if not isinstance(output, dict):
        return ["text", "json"]
    formats = output.get("formats")
    if not isinstance(formats, list):
        return ["text", "json"]
    output_formats = [str(output_format) for output_format in formats]
    for output_format in output_formats:
        if output_format not in TRANSCRIPT_ARTIFACTS_BY_FORMAT:
            raise WorkerError(f"Unsupported transcript output format '{output_format}'.")
    return output_formats


def claim_diarization(claim: dict[str, Any]) -> dict[str, Any]:
    output = claim.get("output")
    if not isinstance(output, dict):
        return {"enabled": False}
    diarization = output.get("diarization")
    return diarization if isinstance(diarization, dict) else {"enabled": False}


def source_artifact_name(media: DownloadedMedia) -> str:
    suffix = media.path.suffix.lower() or detect_media_suffix(media.source_name, media.content_type)
    if not suffix:
        suffix = ".bin"
    return f"source{suffix}"


def safe_source_name(value: str) -> str:
    return Path(value).name or "input"


def artifact_key(artifact_prefix: str, name: str) -> str:
    return f"{artifact_prefix.rstrip('/')}/{name}"


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")


def cleanup_temp_paths(paths: Sequence[Path]) -> None:
    for path in paths:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            LOGGER.warning("could not remove temporary file path=%s", path)


def positive_int_or_none(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def require_string(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise WorkerError(f"{field_name} must be a non-empty string.")
    return value.strip()


def optional_string(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()


def optional_dict(value: object) -> dict[str, Any] | None:
    return value if isinstance(value, dict) else None


def load_env_file(path: Path) -> None:
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            tokens = shlex.split(line, comments=True, posix=True)
        except ValueError as exc:
            raise SystemExit(f"{path}:{line_number}: could not parse env line: {exc}") from exc
        if not tokens:
            continue
        if tokens[0] == "export":
            tokens = tokens[1:]
        if len(tokens) != 1 or "=" not in tokens[0]:
            raise SystemExit(f"{path}:{line_number}: expected KEY=VALUE")
        key, value = tokens[0].split("=", 1)
        if not key:
            raise SystemExit(f"{path}:{line_number}: expected non-empty env key")
        os.environ[key] = value


def setup_django_for_worker() -> None:
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
    # The worker loads Django settings to reuse the local STT backends; it serves no
    # HTTP sessions and signs nothing, so a fixed local key satisfies the settings
    # check when the worker env file does not set one.
    os.environ.setdefault("DJANGO_SECRET_KEY", "voxhelm-remote-worker-local-settings")
    # This process is a worker client, not the Voxhelm control plane. Force the
    # server-only remote-pull startup checks out of the worker runtime.
    os.environ["VOXHELM_TRANSCRIPTION_EXECUTION_MODE"] = "django_tasks"
    import django

    django.setup()


def parse_worker_config(args: argparse.Namespace) -> WorkerConfig:
    if args.token is not None:
        print(
            "Warning: --token is deprecated because command-line arguments can expose credentials. "
            "Use VOXHELM_WORKER_TOKEN in the environment or an --env-file instead.",
            file=sys.stderr,
        )
    worker_id = args.worker_id or os.getenv("VOXHELM_WORKER_ID", "")
    token = args.token or os.getenv("VOXHELM_WORKER_TOKEN", "")
    if not token and worker_id:
        token = worker_token_from_map(worker_id)
    base_url = (
        args.base_url
        or os.getenv("VOXHELM_WORKER_BASE_URL", "")
        or os.getenv("VOXHELM_BASE_URL", "")
    )

    missing = [
        name
        for name, value in (
            ("base URL", base_url),
            ("worker id", worker_id),
            ("worker token", token),
        )
        if not value
    ]
    if missing:
        joined = ", ".join(missing)
        raise SystemExit(f"Missing required worker configuration: {joined}.")

    return WorkerConfig(
        base_url=base_url,
        worker_id=worker_id,
        token=token,
        hostname=args.hostname or platform.node() or "unknown",
        poll_seconds=args.poll_seconds,
        http_timeout_seconds=args.http_timeout_seconds,
        heartbeat_interval_seconds=args.heartbeat_interval_seconds,
    )


def worker_token_from_map(worker_id: str) -> str:
    token = settings.VOXHELM_WORKER_TOKENS.get(worker_id, "")
    return token.strip()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="voxhelm-remote-worker")
    parser.add_argument("--env-file", type=Path, help="Load worker environment from KEY=VALUE file")
    parser.add_argument("--base-url", help="Voxhelm base URL, e.g. http://studio.local:8000")
    parser.add_argument("--worker-id", help="Worker id configured in VOXHELM_WORKER_TOKENS")
    parser.add_argument(
        "--token", help="Deprecated: use VOXHELM_WORKER_TOKEN in the environment or --env-file"
    )
    parser.add_argument("--hostname", help="Hostname reported in worker heartbeats")
    parser.add_argument("--once", action="store_true", help="Claim at most one job and exit")
    parser.add_argument("--poll-seconds", type=int, default=DEFAULT_POLL_SECONDS)
    parser.add_argument("--http-timeout-seconds", type=int, default=DEFAULT_HTTP_TIMEOUT_SECONDS)
    parser.add_argument(
        "--heartbeat-interval-seconds",
        type=int,
        default=DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
    )
    return parser


def worker_version() -> str:
    try:
        return importlib.metadata.version("voxhelm")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def log_startup(config: WorkerConfig) -> None:
    LOGGER.info(
        "voxhelm-remote-worker starting version=%s worker_id=%s hostname=%s base_url=%s",
        worker_version(),
        config.worker_id,
        config.hostname,
        config.base_url,
    )


class PollBackoff:
    """Capped exponential backoff between failed control-plane polls or failed jobs.

    The first failure waits the normal poll interval (the previous behaviour);
    each further consecutive failure doubles the wait up to
    ``MAX_POLL_BACKOFF_SECONDS`` (or the poll interval, when that is longer). A
    successful poll resets the backoff.
    """

    def __init__(self, *, cap_seconds: float = MAX_POLL_BACKOFF_SECONDS) -> None:
        self.cap_seconds = cap_seconds
        self.failures = 0
        self.rejected = False

    def next_delay(self, base_seconds: float, *, rejected: bool = False) -> float:
        self.failures += 1
        # Sticky for the streak: a rejection followed by e.g. a 503 still logs
        # "accepted again" once a poll succeeds.
        self.rejected = self.rejected or rejected
        cap = max(self.cap_seconds, base_seconds)
        # Bound the exponent so long outages cannot overflow float arithmetic.
        return min(base_seconds * 2 ** min(self.failures - 1, 16), cap)

    def record_success(self, *, worker_id: str) -> None:
        if not self.failures:
            return
        if self.rejected:
            LOGGER.info(
                "control plane accepted worker again after %d failed poll(s) worker_id=%s",
                self.failures,
                worker_id,
            )
        self.failures = 0
        self.rejected = False


def is_worker_rejection(exc: BaseException) -> bool:
    return isinstance(exc, WorkerRejected)


def log_poll_failure(exc: Exception, *, worker_id: str, delay: float | None) -> None:
    """One line for a rejected poll (HTTP 403); a traceback for anything else."""
    retry = "" if delay is None else f"; retrying in {delay:g}s"
    if is_worker_rejection(exc):
        LOGGER.warning(
            "control plane rejected worker (HTTP 403, worker disabled?)%s worker_id=%s",
            retry,
            worker_id,
        )
        return
    LOGGER.exception("worker poll failed%s worker_id=%s", retry, worker_id)


def run_worker_loop(
    *,
    config: WorkerConfig,
    client: WorkerClient,
    capabilities: dict[str, Any],
    once: bool = False,
    sleep_fn: Callable[[float], object] | None = None,
) -> int:
    def pause(seconds: float) -> bool:
        try:
            (sleep if sleep_fn is None else sleep_fn)(seconds)
        except KeyboardInterrupt:
            return False
        return True

    backoff = PollBackoff()
    # Failed jobs back off on their own streak, which only a completed job ends: a
    # broken worker must not use up every attempt in the queue within seconds.
    job_backoff = PollBackoff()
    while True:
        try:
            capabilities = with_current_stt_runtimes(capabilities)
            claimed = run_worker_once(config=config, client=client, capabilities=capabilities)
        except KeyboardInterrupt:
            return 130
        except Exception as exc:
            if once:
                log_poll_failure(exc, worker_id=config.worker_id, delay=None)
                return 1
            delay = backoff.next_delay(config.poll_seconds, rejected=is_worker_rejection(exc))
            log_poll_failure(exc, worker_id=config.worker_id, delay=delay)
            if not pause(delay):
                return 130
            continue
        backoff.record_success(worker_id=config.worker_id)
        if once:
            return 1 if claimed == WorkerOutcome.FAILED else 0
        if claimed == WorkerOutcome.SUCCEEDED:
            job_backoff.record_success(worker_id=config.worker_id)
            continue
        delay = config.poll_seconds
        if claimed == WorkerOutcome.FAILED:
            delay = job_backoff.next_delay(config.poll_seconds)
            LOGGER.warning(
                "remote job failed; next claim in %gs worker_id=%s", delay, config.worker_id
            )
        if not pause(delay):
            return 130


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.env_file is not None:
        load_env_file(args.env_file)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    setup_django_for_worker()
    try:
        config = parse_worker_config(args)
    except WorkerError as exc:
        parser.error(str(exc))
    log_startup(config)
    log_parakeet_version()
    capabilities = build_capabilities()
    client = WorkerClient(config=config)
    return run_worker_loop(config=config, client=client, capabilities=capabilities, once=args.once)


if __name__ == "__main__":
    raise SystemExit(main())
