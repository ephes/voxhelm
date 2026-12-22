"""Owned decoder execution with bounded diagnostics and finite retirement."""

import subprocess
from pathlib import Path

from django.conf import settings

from transcriptions.owned_process import (
    PROCESS_OWNERSHIP_UNCERTAIN,
    OwnedProcessMessages,
    process_ownership_uncertain,
    run_owned_process,
)


class AudioDecodeError(RuntimeError):
    """A decoder failed or exceeded its diagnostic allowance."""


def run_audio_decode(argv: list[str], *, timeout: float) -> None:
    """Retire the decoder group before returning, preserving safe failure categories."""
    try:
        run_owned_process(
            argv,
            timeout=timeout,
            messages=OwnedProcessMessages(
                start="Audio decode could not be started.",
                deadline="Audio decode exceeded the configured decode deadline.",
                diagnostics="Audio decode exceeded the diagnostic byte limit.",
                failure="Audio decode failed.",
            ),
        )
    except RuntimeError as exc:
        if isinstance(exc.__cause__, subprocess.TimeoutExpired):
            error = subprocess.TimeoutExpired(argv, timeout)
            if process_ownership_uncertain(exc):
                error.add_note(PROCESS_OWNERSHIP_UNCERTAIN)
            raise error from exc
        raise AudioDecodeError(str(exc)) from exc


NORMALIZATION_MESSAGES = OwnedProcessMessages(
    start="ffmpeg audio normalization could not start ffmpeg.",
    deadline="ffmpeg audio normalization exceeded the configured decode deadline.",
    diagnostics="ffmpeg audio normalization exceeded the diagnostic output limit.",
    failure="ffmpeg audio normalization failed.",
)


def normalize_audio_to_wav_16k_mono(*, input_path: Path, output_path: Path) -> None:
    """Decode to 16 kHz mono PCM WAV with an owned process tree and bounded diagnostics.

    ffmpeg runs in its own process group under ``VOXHELM_AUDIO_DECODE_TIMEOUT_SECONDS``
    at error log level; a 2 KiB stderr prefix is logged on failure and the rest is
    drained and discarded. Tool output never goes into the raised error.
    """
    run_owned_process(
        [
            settings.VOXHELM_FFMPEG_BIN,
            "-nostdin",
            "-hide_banner",
            "-nostats",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(input_path),
            "-vn",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(output_path),
        ],
        timeout=settings.VOXHELM_AUDIO_DECODE_TIMEOUT_SECONDS,
        messages=NORMALIZATION_MESSAGES,
        # Damaged but decodable user media can log many errors; keep memory bounded
        # without failing a decode that succeeds.
        fail_on_diagnostic_overflow=False,
    )
    if not output_path.exists():
        raise RuntimeError(NORMALIZATION_MESSAGES.failure)
