"""The ``voxhelm-remote-worker`` command: configuration, poll loop, one claimed job at a time."""

from __future__ import annotations

import argparse
import importlib.metadata
import logging
import os
import platform
import shlex
import sys
from collections.abc import Callable, Sequence
from enum import IntEnum
from http import HTTPStatus
from pathlib import Path
from time import sleep
from typing import Any

from django.conf import settings

from jobs.worker_capabilities import (
    build_capabilities,
    log_parakeet_version,
    with_current_stt_runtimes,
)
from jobs.worker_claim import process_claim, require_string
from jobs.worker_client import (
    DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    DEFAULT_HTTP_TIMEOUT_SECONDS,
    DEFAULT_POLL_SECONDS,
    WorkerClient,
    WorkerCompletionUnconfirmed,
    WorkerConfig,
    WorkerError,
    WorkerHeartbeatShutdownError,
    WorkerHttpError,
    WorkerLeaseLost,
    WorkerRejected,
    WorkerRequestTooLarge,
    validate_worker_timing,
)
from transcriptions.chapter_windows import ChapterMarkError
from transcriptions.diarization import DiarizationAudioTooLongError, NoSpeakerLabelsError
from transcriptions.known_speakers.config import NoUsableReferenceAudioError

LOGGER = logging.getLogger("voxhelm.remote_worker")


# Failed polls back off exponentially from the poll interval up to this cap (or
# the poll interval itself when that is longer).
MAX_POLL_BACKOFF_SECONDS = 60


class WorkerOutcome(IntEnum):
    NO_WORK = 0
    SUCCEEDED = 1
    FAILED = 2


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
                # The control plane refuses an empty detail.
                error_detail=str(exc).strip() or type(exc).__name__,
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
    if isinstance(exc, WorkerHttpError) and exc.status in {401, 403, 404, 409, 413}:
        return False
    if isinstance(exc, WorkerRequestTooLarge):
        # Another transcription of the recording is as long.
        return False
    if isinstance(exc, ChapterMarkError):
        # Marks after the media's end (or malformed ones) fail on every worker.
        return False
    if isinstance(exc, NoSpeakerLabelsError):
        # Another transcription of a recording without speech finds no speakers either.
        return False
    if isinstance(exc, DiarizationAudioTooLongError):
        return False
    if isinstance(exc, NoUsableReferenceAudioError):
        return False
    return True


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
    if args.log_level == "INFO":
        # httpx logs every request, which is several lines a minute without any job.
        logging.getLogger("httpx").setLevel(logging.WARNING)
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
