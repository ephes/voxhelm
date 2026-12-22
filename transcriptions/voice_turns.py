"""Optional recordings of voice turns for comparing STT backends."""

from __future__ import annotations

import asyncio
import fcntl
import json
import logging
import os
import re
import stat
import time
import wave
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from uuid import uuid4

from django.conf import settings

from transcriptions.observability import best_effort_warning
from transcriptions.wyoming_config import PCM_CHANNELS, PCM_RATE, PCM_WIDTH

_LOGGER = logging.getLogger(__name__)


_RECORDING_QUEUE_SIZE = 4
_RECORDING_DRAIN_SECONDS = 2


class RecordingWriter:
    """Own a single off-loop write and a bounded queue for the listener."""

    def __init__(self) -> None:
        self.queue: asyncio.Queue[Callable[[], None]] = asyncio.Queue(_RECORDING_QUEUE_SIZE)

    def submit(self, write: Callable[[], None]) -> None:
        with suppress(asyncio.QueueFull):
            self.queue.put_nowait(write)

    async def run(self) -> None:
        while True:
            write = await self.queue.get()
            try:
                await asyncio.to_thread(write)
            finally:
                self.queue.task_done()

    async def close(self, worker: asyncio.Task[None]) -> None:
        try:
            async with asyncio.timeout(_RECORDING_DRAIN_SECONDS):
                await self.queue.join()
        except TimeoutError:
            best_effort_warning(
                _LOGGER, "Wyoming recording shutdown timed out; queued captures dropped"
            )
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)


_TURN_NAME = re.compile(r"[0-9]{20}-[0-9a-f]{32}")
_TURN_FILES = {"audio.wav", "metadata.json"}


def _is_owned_turn(path: Path, *, complete: bool) -> bool:
    if not stat.S_ISDIR(path.lstat().st_mode):
        return False
    entries = {entry.name: entry for entry in path.iterdir()}
    valid_names = entries.keys() == _TURN_FILES if complete else entries.keys() <= _TURN_FILES
    return valid_names and all(stat.S_ISREG(entry.lstat().st_mode) for entry in entries.values())


def _remove_turn(path: Path) -> None:
    for name in _TURN_FILES:
        (path / name).unlink(missing_ok=True)
    path.rmdir()


def record_voice_turn(
    audio_bytes: bytes,
    *,
    text: str,
    backend: str,
    language: str | None,
    raw_text: str | None = None,
    result_language: str | None = None,
) -> None:
    """Keep the turn's audio and transcript for an STT comparison, if enabled.

    Off unless VOXHELM_WYOMING_STT_RECORD_DIR is set. The recorder namespace and files are
    owner-only, and only the newest
    VOXHELM_WYOMING_STT_RECORD_MAX turns are kept. Failures are logged and
    never affect the voice turn.
    """
    directory = settings.VOXHELM_WYOMING_STT_RECORD_DIR
    if not directory or not audio_bytes:
        return
    try:
        root = Path(directory) / "voxhelm-turns"
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not stat.S_ISDIR(root.lstat().st_mode):
            raise OSError("Invalid recording namespace")
        os.chmod(root, 0o700)
        lock_fd = os.open(root / ".writer.lock", os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            _commit_recording(
                root,
                audio_bytes,
                {
                    "metadata_version": 2,
                    "text": text,
                    "backend": backend,
                    "language": language,
                    "raw_text": text if raw_text is None else raw_text,
                    "result_language": result_language,
                },
            )
        finally:
            os.close(lock_fd)
    except Exception:
        best_effort_warning(_LOGGER, "Wyoming STT recording failed")


_PENDING_PREFIX = ".pending-"
# The wave writer emits the standard 44-byte header for this PCM format.
_PCM_WAV_HEADER_BYTES = 44


def _sync_recording_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _commit_recording(
    root: Path, audio_bytes: bytes, metadata: dict[str, str | int | None]
) -> None:
    for path in root.iterdir():
        if (
            path.name.startswith(_PENDING_PREFIX)
            and _TURN_NAME.fullmatch(path.name.removeprefix(_PENDING_PREFIX))
            and _is_owned_turn(path, complete=False)
        ):
            _remove_turn(path)
    metadata_bytes = json.dumps(metadata, ensure_ascii=False).encode("utf-8")
    budget = settings.VOXHELM_WYOMING_STT_RECORD_MAX_BYTES
    if _PCM_WAV_HEADER_BYTES + len(audio_bytes) + len(metadata_bytes) > budget:
        best_effort_warning(_LOGGER, "Wyoming STT recording exceeds byte budget")
        _prune_recordings(root, budget)
        return

    generation = max(0, time.time_ns())
    latest = max(_complete_recordings(root), default=None)
    if latest is not None:
        generation = max(generation, int(latest.name.split("-", 1)[0]) + 1)
    name = f"{generation:020d}-{uuid4().hex}"
    if not _TURN_NAME.fullmatch(name):
        raise OSError("Recording generation is out of range")
    stage = root / (_PENDING_PREFIX + name)
    stage.mkdir(mode=0o700)
    try:
        with open(
            os.open(stage / "audio.wav", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
        ) as raw:
            with wave.open(raw, "wb") as wav_file:
                wav_file.setframerate(PCM_RATE)
                wav_file.setsampwidth(PCM_WIDTH)
                wav_file.setnchannels(PCM_CHANNELS)
                wav_file.writeframes(audio_bytes)
            raw.flush()
            os.fsync(raw.fileno())
        with open(
            os.open(stage / "metadata.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
        ) as handle:
            handle.write(metadata_bytes)
            handle.flush()
            os.fsync(handle.fileno())
        _sync_recording_directory(stage)
        stage.rename(root / name)
    finally:
        if stage.exists():
            _remove_turn(stage)

    _prune_recordings(root, budget)


def _complete_recordings(root: Path) -> list[Path]:
    return [
        path
        for path in root.iterdir()
        if _TURN_NAME.fullmatch(path.name) and _is_owned_turn(path, complete=True)
    ]


def _prune_recordings(root: Path, budget: int) -> None:
    # An earlier publication may still need this barrier even if this turn was oversized.
    _sync_recording_directory(root)
    keep = max(1, settings.VOXHELM_WYOMING_STT_RECORD_MAX)
    for turn in sorted(_complete_recordings(root), reverse=True):
        size = sum((turn / name).stat().st_size for name in _TURN_FILES)
        if keep and size <= budget:
            keep -= 1
            budget -= size
            continue
        pending = turn.rename(root / (_PENDING_PREFIX + turn.name))
        _remove_turn(pending)
