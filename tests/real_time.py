"""Helpers that keep tests with real processes, sockets and threads off the wall clock.

A test must not depend on how fast the machine starts a Python process. So a fake program
or server that has to be interrupted stays busy for ``STUCK_SECONDS``, far longer than any
interruption takes, and the test waits for a signal instead of a guessed pause.
``assert_interrupted`` then only tells "was interrupted" from "was waited for".
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import HTTPServer
from pathlib import Path

import pytest

from transcriptions import owned_process
from transcriptions.known_speakers import samples

STUCK_SECONDS = 60
_WAIT_SECONDS = 30.0
_CLOCK_JUMP_SECONDS = 1_000_000.0


def wait_until(predicate: Callable[[], bool]) -> bool:
    """Poll until ``predicate`` holds; the limit only ends a test that already failed."""
    deadline = time.monotonic() + _WAIT_SECONDS
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


@contextmanager
def assert_interrupted() -> Iterator[None]:
    """The block must end well before something that is stuck for ``STUCK_SECONDS``."""
    started = time.monotonic()
    yield
    assert time.monotonic() - started < STUCK_SECONDS / 2


def process_gone(pid: int) -> bool:
    def gone() -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        return False

    return wait_until(gone)


@contextmanager
def set_when_exists(path: Path, event: threading.Event) -> Iterator[None]:
    """Set ``event`` as soon as a child process has created ``path``."""

    def watch() -> None:
        wait_until(path.exists)
        event.set()

    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    yield
    thread.join(timeout=_WAIT_SECONDS)


def expire_deadline_once_exists(monkeypatch: pytest.MonkeyPatch, path: Path) -> None:
    """Let a decoder's deadline pass once the child has created ``path``.

    The runner sleeps until its child writes or the real deadline passes, so the child
    has to write a byte to stderr after it created ``path``.
    """

    def monotonic() -> float:
        return time.monotonic() + (_CLOCK_JUMP_SECONDS if path.exists() else 0.0)

    monkeypatch.setattr(owned_process, "monotonic", monotonic)
    monkeypatch.setattr(samples, "monotonic", monotonic)


# For the source of a fake program: its last step before it gets stuck.
def announce_and_get_stuck(path: Path) -> str:
    return (
        "import os, pathlib, time\n"
        f"pathlib.Path({str(path)!r}).touch()\n"
        "os.write(2, b'.')\n"
        f"time.sleep({STUCK_SECONDS})\n"
    )


def start_orphan(ready: Path, pid_file: Path) -> str:
    """Source of a fake program that leaves a stuck descendant holding its stderr.

    The descendant announces itself through ``ready`` and stderr only after the program
    has exited, so whatever ``ready`` triggers always meets an exited leader.
    """
    orphan = (
        "import os, pathlib, sys, time\n"
        "while os.getppid() == int(sys.argv[1]): time.sleep(0.005)\n"
        + announce_and_get_stuck(ready)
    )
    return (
        "import os, pathlib, subprocess, sys\n"
        f"argv = [sys.executable, '-c', {orphan!r}, str(os.getpid())]\n"
        "child = subprocess.Popen(argv)\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(child.pid))\n"
    )


@contextmanager
def serving(server: HTTPServer) -> Iterator[None]:
    """Serve in a thread. ``shutdown()`` takes one poll interval, by default 0.5 s."""
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    try:
        yield
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=_WAIT_SECONDS)
