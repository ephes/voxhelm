"""Stops inference when its caller goes away (a disconnected client, a lost lease)."""

from __future__ import annotations

import asyncio
import subprocess
from collections.abc import Coroutine, Mapping
from threading import Event
from typing import Any

from lane_scheduler import InferenceCancelled
from transcriptions.owned_process import run_native_process


def raise_if_cancelled(cancel_event: Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise InferenceCancelled("Local inference was cancelled by the caller.")


class ChildProcessTimeout(RuntimeError):
    """Raised when a child process outlives its ``timeout_seconds``."""


def run_cancellable_process(
    args: list[str],
    *,
    cancel_event: Event | None,
    poll_seconds: float = 0.25,
    terminate_grace_seconds: float = 5.0,
    timeout_seconds: float | None = None,
    env: Mapping[str, str] | None = None,
    pass_fds: tuple[int, ...] = (),
) -> subprocess.CompletedProcess[str]:
    """Run native inference with bounded diagnostics and owned-group cleanup."""
    try:
        return run_native_process(
            args,
            check_cancelled=lambda: raise_if_cancelled(cancel_event),
            timeout=timeout_seconds,
            poll_seconds=poll_seconds,
            terminate_grace_seconds=terminate_grace_seconds,
            env=env,
            pass_fds=pass_fds,
        )
    except subprocess.TimeoutExpired as exc:
        raise ChildProcessTimeout(
            f"Child process exceeded its {timeout_seconds:g} s time limit."
        ) from exc


def run_cancellable_request[T](request: Coroutine[Any, Any, T], *, cancel_event: Event | None) -> T:
    """Run an HTTP exchange from synchronous code; the event interrupts it at any point.

    Raises ``asyncio.CancelledError`` when the event was set. The exchange gets a loop of
    its own: all its streams are closed before this returns, while a cancelled OS DNS
    lookup may finish later on its own. ``asyncio.run`` would wait for that lookup, which
    can outlive the request's deadline.
    """
    loop = asyncio.new_event_loop()
    task = loop.create_task(request)

    async def cancel_on_event() -> None:
        assert cancel_event is not None
        while not cancel_event.is_set():
            await asyncio.sleep(0.05)
        task.cancel()

    watcher = loop.create_task(cancel_on_event()) if cancel_event is not None else None
    try:
        return loop.run_until_complete(task)
    finally:
        if watcher is not None:
            watcher.cancel()
            loop.run_until_complete(asyncio.gather(watcher, return_exceptions=True))
        if not task.done():
            task.cancel()
            loop.run_until_complete(asyncio.gather(task, return_exceptions=True))
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.close()
