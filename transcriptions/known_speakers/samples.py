"""Decoded audio: ffmpeg to mono 16 kHz samples, and the slices that get embedded."""

from __future__ import annotations

import importlib
import math
import os
import selectors
import subprocess
import tempfile
import wave
from pathlib import Path
from time import monotonic
from typing import Any

from django.conf import settings

from transcriptions.known_speakers.config import DEFAULT_MIN_SEGMENT_DURATION, KnownSpeakerError

# Reference centroids are built from a handful of clean, spaced windows rather
# than the whole clip, matching the research spike's 16 high-energy 5s windows.
REFERENCE_WINDOW_SECONDS = 5.0
REFERENCE_MAX_WINDOWS = 16
SAMPLE_RATE = 16_000
# Ten minutes of mono PCM16 (19.2 MB), before float32 conversion (38.4 MB).
REFERENCE_MAX_FRAMES = 600 * SAMPLE_RATE
DECODE_DIAGNOSTIC_MAX_BYTES = 64 * 1024


def select_reference_window_bounds(
    num_samples: int,
    sample_rate: int,
    *,
    window_seconds: float = REFERENCE_WINDOW_SECONDS,
    max_windows: int = REFERENCE_MAX_WINDOWS,
) -> list[tuple[int, int]]:
    """Pick up to ``max_windows`` evenly spaced sample windows over the clip.

    Returns half-open ``(start_sample, end_sample)`` bounds. A clip shorter than
    one window yields a single window covering the whole clip.
    """
    if num_samples <= 0:
        return []
    window_samples = max(int(window_seconds * sample_rate), 1)
    if num_samples <= window_samples:
        return [(0, num_samples)]
    count = min(max_windows, num_samples // window_samples)
    if count <= 1:
        return [(0, window_samples)]
    last_start = num_samples - window_samples
    step = last_start / (count - 1)
    bounds: list[tuple[int, int]] = []
    seen: set[int] = set()
    for index in range(count):
        start = int(round(index * step))
        start = max(0, min(start, last_start))
        if start in seen:
            continue
        seen.add(start)
        bounds.append((start, start + window_samples))
    return bounds


def _run_audio_decode(
    argv: list[str], *, timeout: float, diagnostic_limit: int | None = None
) -> None:
    """Drain both decoder pipes without retaining diagnostics, with byte/deadline caps."""
    deadline = monotonic() + timeout
    with subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        assert process.stdout is not None and process.stderr is not None
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                selector.register(process.stderr, selectors.EVENT_READ)
                received = 0
                while selector.get_map():
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(argv, timeout)
                    for key, _ in selector.select(remaining):
                        chunk = os.read(
                            key.fd,
                            min(8192, diagnostic_limit - received + 1)
                            if diagnostic_limit is not None
                            else 8192,
                        )
                        if not chunk:
                            selector.unregister(key.fileobj)
                            continue
                        if diagnostic_limit is None:
                            continue
                        received += len(chunk)
                        if received > diagnostic_limit:
                            raise KnownSpeakerError(
                                "Reference or segment audio decode exceeded "
                                "the diagnostic byte limit."
                            )
                result = process.wait(timeout=max(0, deadline - monotonic()))
                if result:
                    raise subprocess.CalledProcessError(result, argv)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()


def decode_mono_16k(
    audio_path: Path,
    *,
    start: float | None = None,
    end: float | None = None,
    max_frames: int | None = None,
) -> Any:
    """Decode mono float32 PCM; reference callers supply a decoded-frame allowance."""
    numpy = importlib.import_module("numpy")
    duration_args: list[str] = []
    frame_count = None
    if max_frames is not None and max_frames < 1:
        raise ValueError("Decoded frame allowance must be positive.")
    if start is not None and end is not None:
        first = max(int(round(start * SAMPLE_RATE)), 0)
        last = max(int(round(end * SAMPLE_RATE)), 0)
        if last <= first:
            return numpy.zeros(0, dtype="float32")
        duration_args = ["-ss", str(first / SAMPLE_RATE)]
        frame_count = last - first
    if max_frames is not None:
        # One extra sample distinguishes an oversized clip from an exact fit,
        # while also bounding the temporary PCM file, even for compressed inputs.
        frame_count = min(frame_count, max_frames + 1) if frame_count else max_frames + 1
    if frame_count is not None:
        duration_args += ["-t", str(frame_count / SAMPLE_RATE)]
    with tempfile.TemporaryDirectory(prefix="voxhelm-known-speaker-") as temp_dir:
        wav_path = Path(temp_dir) / "audio.wav"
        try:
            _run_audio_decode(
                [
                    settings.VOXHELM_FFMPEG_BIN,
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-nostats",
                    "-y",
                    "-i",
                    str(audio_path),
                    *duration_args,
                    "-ac",
                    "1",
                    "-ar",
                    str(SAMPLE_RATE),
                    "-f",
                    "wav",
                    str(wav_path),
                ],
                timeout=settings.VOXHELM_AUDIO_DECODE_TIMEOUT_SECONDS,
                diagnostic_limit=DECODE_DIAGNOSTIC_MAX_BYTES if max_frames is not None else None,
            )
        except subprocess.TimeoutExpired as exc:
            raise KnownSpeakerError(
                "Reference or segment audio decode exceeded the configured decode deadline."
            ) from exc
        except (OSError, subprocess.CalledProcessError) as exc:
            raise KnownSpeakerError("Could not decode reference or segment audio.") from exc
        with wave.open(str(wav_path), "rb") as wav_file:
            if (wav_file.getnchannels(), wav_file.getsampwidth(), wav_file.getframerate()) != (
                1,
                2,
                SAMPLE_RATE,
            ):
                raise KnownSpeakerError("Decoded known-speaker audio was not 16-bit mono PCM WAV.")
            frames_count = wav_file.getnframes()
            if max_frames is not None and frames_count > max_frames:
                raise KnownSpeakerError("Known-speaker reference exceeded the decoded frame limit.")
            frames = wav_file.readframes(frames_count)
    return numpy.frombuffer(frames, dtype=numpy.dtype("<i2")).astype("float32") / 32768.0


def slice_samples(samples: Any, sample_rate: int, start: float, end: float) -> Any:
    start_index = max(int(round(start * sample_rate)), 0)
    end_index = min(int(round(end * sample_rate)), len(samples))
    if end_index <= start_index:
        return samples[0:0]
    return samples[start_index:end_index]


def pad_to_min_duration(samples: Any, sample_rate: int, min_duration: float) -> Any:
    numpy = importlib.import_module("numpy")
    min_samples = max(int(round(min_duration * sample_rate)), 1)
    if len(samples) >= min_samples:
        return samples
    if len(samples) == 0:
        return numpy.zeros(min_samples, dtype="float32")
    pad = min_samples - len(samples)
    return numpy.concatenate([samples, numpy.zeros(pad, dtype="float32")])


def extract_reference_windows(samples: Any, sample_rate: int) -> list[Any]:
    """Slice decoded reference audio into spaced, non-empty embedding windows."""
    bounds = select_reference_window_bounds(len(samples), sample_rate)
    windows: list[Any] = []
    for start_index, end_index in bounds:
        window = samples[start_index:end_index]
        if len(window) > 0:
            windows.append(window)
    return windows


def tile_to_min_duration(samples: Any, sample_rate: int = SAMPLE_RATE) -> Any:
    """Repeat the cue's own audio to 1.5 s; never add silence or neighbour audio."""
    minimum = int(DEFAULT_MIN_SEGMENT_DURATION * sample_rate)
    if len(samples) == 0 or len(samples) >= minimum:
        return samples
    numpy = importlib.import_module("numpy")
    return numpy.tile(samples, math.ceil(minimum / len(samples)))[:minimum]
