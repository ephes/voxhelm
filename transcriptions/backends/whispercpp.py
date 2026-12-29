"""whisper.cpp through its command line tool."""

from __future__ import annotations

import logging
import math
import os
import re
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

from django.conf import settings

from transcriptions.audio_decode import normalize_audio_to_wav_16k_mono
from transcriptions.cancellation import raise_if_cancelled, run_cancellable_process
from transcriptions.coverage import (
    IncompleteTranscriptError,
    check_transcript_coverage,
    validate_max_gap_seconds,
    wav_duration_seconds,
)
from transcriptions.errors import TranscriptionError
from transcriptions.json_input import decode_json_object
from transcriptions.languages import normalize_language_code
from transcriptions.native_output import read_native_json
from transcriptions.owned_process import process_output_directory
from transcriptions.types import (
    BackendUnavailableError,
    TranscribeParams,
    TranscriptionResult,
    TranscriptionSegment,
    TranscriptionWord,
)

_LOGGER = logging.getLogger(__name__)

NATIVE_TRANSCRIPT_MAX_BYTES = 64 * 1024 * 1024
# whisper.cpp stderr lines worth keeping: its library logs errors such as
# "failed to encode" or "failed to decode" through the log callback, which
# ``-np`` would silence. Bounded so a noisy run cannot flood logs or errors.
_WHISPERCPP_ERROR_LINE = re.compile(r"fail|error|abort|out of memory", re.IGNORECASE)
WHISPERCPP_DIAGNOSTIC_MAX_LINES = 20
# Shortest part of the audio worth its own whisper.cpp processor (``-p``).
WHISPERCPP_MIN_PART_SECONDS = 60
WHISPERCPP_DIAGNOSTIC_MAX_LINE_CHARS = 300
# A run may take this many times the audio's duration before it counts as hung. Over
# 576 jobs on two Macs the slowest long one, download and speakers included, took 0.74.
WHISPERCPP_TIMEOUT_PER_AUDIO_SECOND = 2


class WhisperCppBackend:
    def __init__(
        self,
        *,
        binary_path: str,
        model_name: str,
        processors: int,
        max_context: int = 0,
        suppress_nst: bool = True,
        max_gap_seconds: float = 600.0,
        min_timeout_seconds: int = 1800,
    ) -> None:
        validate_max_gap_seconds(max_gap_seconds)
        self.binary_path = binary_path
        self.model_name = model_name
        self.processors = processors
        self.max_context = max_context
        self.suppress_nst = suppress_nst
        self.max_gap_seconds = max_gap_seconds
        self.min_timeout_seconds = min_timeout_seconds

    def transcribe(self, audio_path: Path, params: TranscribeParams) -> TranscriptionResult:
        executable = resolve_whispercpp_binary(self.binary_path)
        model_path = resolve_whispercpp_model_path(self.model_name)

        with process_output_directory(prefix="voxhelm-whispercpp-") as temp_dir:
            temp_root = Path(temp_dir)
            normalized_audio_path = temp_root / "input.wav"
            normalize_audio_to_wav_16k_mono(
                input_path=audio_path,
                output_path=normalized_audio_path,
            )

            output_base = temp_root / "transcript"
            # Token offsets of the later chunks are chunk-relative when
            # whisper.cpp splits the audio across processors, so word timings
            # need a single processor.
            processors = (
                1
                if params.word_timestamps
                else whispercpp_processors_for(normalized_audio_path, self.processors)
            )
            args = [
                executable,
                "-m",
                str(model_path),
                "-f",
                str(normalized_audio_path),
                "-ojf" if params.word_timestamps else "-oj",
                "-of",
                str(output_base),
                "-p",
                str(processors),
                "-l",
                normalize_language_code(params.language) or "auto",
                # No ``-np``: it silences whisper.cpp's library log, including the
                # errors of a part that fails under ``-p N``.
                # Anti-hallucination: bound decoder context (0 = do not condition on
                # previously generated text, the main long-form repetition-loop trigger).
                "--max-context",
                str(self.max_context),
            ]
            if self.suppress_nst:
                # Drop non-speech tokens so music/silence stretches stop producing
                # hallucinated filler (e.g. outro-music loops).
                args.append("--suppress-nst")
            if params.prompt:
                args.extend(["--prompt", params.prompt])

            raise_if_cancelled(params.cancel_event)
            completed = run_cancellable_process(
                args,
                cancel_event=params.cancel_event,
                timeout_seconds=whispercpp_timeout_for(
                    normalized_audio_path, self.min_timeout_seconds
                ),
            )
            diagnostics = whispercpp_error_lines(completed.stderr)
            if completed.returncode != 0:
                detail = "; ".join(diagnostics or whispercpp_tail_lines(completed.stderr))
                if detail:
                    raise RuntimeError(f"whisper.cpp transcription failed: {detail}")
                raise RuntimeError("whisper.cpp transcription failed.")
            if diagnostics:
                # Exit 0 with error lines is how a lost ``-p N`` part shows up.
                _LOGGER.warning(
                    "whisper.cpp exited 0 but logged errors processors=%s: %s",
                    processors,
                    " | ".join(diagnostics),
                )

            json_path = output_base.with_suffix(".json")
            try:
                payload = decode_json_object(
                    read_native_json(json_path, limit=NATIVE_TRANSCRIPT_MAX_BYTES)
                )
            except (OSError, RuntimeError, ValueError, RecursionError) as exc:
                raise RuntimeError(
                    "whisper.cpp transcription produced invalid JSON output."
                ) from exc
            raise_if_cancelled(params.cancel_event)
            result = normalize_whispercpp_payload(payload, model_name=self.model_name)
            # Measured on the normalized WAV while it still exists: the raw
            # segments against the real duration, before any sanitizing.
            try:
                coverage = check_transcript_coverage(
                    result.segments,
                    media_duration_seconds=wav_duration_seconds(normalized_audio_path),
                    max_gap_seconds=self.max_gap_seconds,
                    backend_name="whisper.cpp",
                )
            except IncompleteTranscriptError as exc:
                _LOGGER.error(
                    "%s processors=%s stderr_errors=%s",
                    exc,
                    processors,
                    " | ".join(diagnostics) or "none",
                )
                raise
        return replace(result, coverage=coverage)


def whispercpp_processors_for(wav_path: Path, configured: int) -> int:
    """Processors for a run: each part of the audio gets at least
    ``WHISPERCPP_MIN_PART_SECONDS`` (the configured count when the duration
    cannot be read; the coverage check after the run reports that).

    ``-p N`` cuts the audio into N equal parts and decodes them without
    context across the cuts. On a 10 s dictation ``-p 4`` decodes four 2.5 s
    pieces and splits words at every cut (measured on 60 dictations: 61 %
    instead of 86 % of the technical terms right); a single part is barely
    slower there.
    """
    try:
        duration_seconds = wav_duration_seconds(wav_path)
    except RuntimeError:
        return configured
    return max(1, min(configured, int(duration_seconds // WHISPERCPP_MIN_PART_SECONDS)))


def whispercpp_timeout_for(wav_path: Path, minimum: int) -> float:
    """The time limit of a run: a multiple of the audio's duration, at least ``minimum``
    (also when the duration cannot be read; the coverage check after the run reports that).
    """
    try:
        duration_seconds = wav_duration_seconds(wav_path)
    except RuntimeError:
        return minimum
    return max(minimum, duration_seconds * WHISPERCPP_TIMEOUT_PER_AUDIO_SECOND)


def whispercpp_error_lines(stderr: object) -> list[str]:
    """The last error-looking stderr lines of a whisper.cpp run, bounded."""
    if not isinstance(stderr, str):
        return []
    lines = [
        line.strip()[:WHISPERCPP_DIAGNOSTIC_MAX_LINE_CHARS]
        for line in stderr.splitlines()
        if _WHISPERCPP_ERROR_LINE.search(line)
    ]
    return lines[-WHISPERCPP_DIAGNOSTIC_MAX_LINES:]


def whispercpp_tail_lines(stderr: object, *, count: int = 5) -> list[str]:
    """The last nonblank stderr lines, bounded, for a failure without error lines."""
    if not isinstance(stderr, str):
        return []
    lines = [
        line.strip()[:WHISPERCPP_DIAGNOSTIC_MAX_LINE_CHARS]
        for line in stderr.splitlines()
        if line.strip()
    ]
    return lines[-count:]


def normalize_whispercpp_payload(
    payload: dict[str, Any],
    *,
    model_name: str,
) -> TranscriptionResult:
    raw_segments = payload.get("transcription")
    segments: list[TranscriptionSegment] = []

    if isinstance(raw_segments, list):
        for index, raw_segment in enumerate(raw_segments):
            if not isinstance(raw_segment, dict):
                raise TranscriptionError("whisper.cpp transcription produced invalid segment data.")
            raw_text = raw_segment.get("text")
            if not isinstance(raw_text, str):
                raise TranscriptionError("whisper.cpp transcription produced invalid segment text.")
            segment_text = raw_text.strip()
            if not segment_text:
                continue
            start, end = _whispercpp_segment_times(raw_segment.get("timestamps"))
            segments.append(
                TranscriptionSegment(
                    id=index,
                    start=start,
                    end=end,
                    text=segment_text,
                    words=whispercpp_segment_words(
                        raw_segment.get("tokens"), segment_start=start, segment_end=end
                    ),
                )
            )

    text = " ".join(segment.text for segment in segments).strip()
    return TranscriptionResult(
        text=text,
        language=str(payload.get("result", {}).get("language", "")).strip() or None,
        segments=segments,
        backend_name="whisper.cpp",
        model_name=model_name,
    )


def _whispercpp_segment_times(timestamps: object) -> tuple[float, float]:
    error = "whisper.cpp transcription produced invalid segment timestamps."
    if not isinstance(timestamps, dict):
        raise TranscriptionError(error)
    start, end = timestamps.get("from"), timestamps.get("to")
    if not isinstance(start, str) or not isinstance(end, str):
        raise TranscriptionError(error)
    try:
        start_seconds = timestamp_to_seconds(start)
        end_seconds = timestamp_to_seconds(end)
    except ValueError:
        raise TranscriptionError(error) from None
    if not (math.isfinite(start_seconds * 1000) and math.isfinite(end_seconds * 1000)):
        raise TranscriptionError(error)
    return start_seconds, end_seconds


def whispercpp_segment_words(
    raw_tokens: object,
    *,
    segment_start: float,
    segment_end: float,
) -> tuple[TranscriptionWord, ...]:
    """Build per-word timings from the tokens of a ``-ojf`` whisper.cpp segment.

    Sub-word tokens (no leading space) extend the previous word; special
    tokens such as ``[_BEG_]`` are skipped. Timings are clamped into the
    segment and kept non-decreasing. Any malformed token drops the words of
    the whole segment, because a partial word list would misplace the rest.
    """
    if not isinstance(raw_tokens, list) or segment_end <= segment_start:
        return ()
    words: list[tuple[float, float, str]] = []
    # A whitespace-only token separates words although it carries no text.
    boundary_pending = True
    for raw_token in raw_tokens:
        if not isinstance(raw_token, dict):
            return ()
        token_text = raw_token.get("text")
        if not isinstance(token_text, str):
            return ()
        if token_text.startswith("[_"):
            continue
        if not token_text.strip():
            boundary_pending = True
            continue
        offsets = raw_token.get("offsets")
        if not isinstance(offsets, dict):
            return ()
        raw_from, raw_to = offsets.get("from"), offsets.get("to")
        if (
            isinstance(raw_from, bool)
            or isinstance(raw_to, bool)
            or not isinstance(raw_from, int | float)
            or not isinstance(raw_to, int | float)
        ):
            return ()
        try:
            from_seconds, to_seconds = float(raw_from) / 1000.0, float(raw_to) / 1000.0
        except OverflowError:
            return ()
        if not math.isfinite(from_seconds) or not math.isfinite(to_seconds):
            return ()
        floor = words[-1][0] if words else segment_start
        token_start = min(max(from_seconds, floor), segment_end)
        token_end = min(max(to_seconds, token_start), segment_end)
        if words and not boundary_pending and not token_text.startswith(" "):
            previous_start, previous_end, previous_text = words[-1]
            words[-1] = (previous_start, max(previous_end, token_end), previous_text + token_text)
        else:
            words.append((token_start, token_end, token_text.strip()))
        boundary_pending = False
    return tuple(TranscriptionWord(start=start, end=end, text=text) for start, end, text in words)


def timestamp_to_seconds(timestamp: str) -> float:
    normalized = timestamp.replace(".", ",")
    try:
        hours, minutes, seconds = normalized.split(":")
        whole_seconds, milliseconds = seconds.split(",")
        return (
            float(hours) * 3600
            + float(minutes) * 60
            + float(whole_seconds)
            + float(milliseconds) / 1000
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid whisper.cpp timestamp '{timestamp}'.") from exc


def resolve_whispercpp_binary(binary_path: str) -> str:
    # Also for a path: a file that must not be executed counts as missing.
    resolved = shutil.which(binary_path)
    if resolved is None:
        if "/" in binary_path:
            raise BackendUnavailableError(
                f"whisper.cpp binary '{binary_path}' was not found or is not executable."
            )
        raise BackendUnavailableError(f"whisper.cpp binary '{binary_path}' was not found in PATH.")
    return resolved


def resolve_whispercpp_model_path(model_name: str) -> Path:
    configured = Path(model_name).expanduser()
    if configured.is_absolute() or configured.parent != Path("."):
        candidate = configured
    else:
        candidate = settings.VOXHELM_MODEL_CACHE_DIR / model_name
    if not candidate.exists():
        raise BackendUnavailableError(
            "whisper.cpp model "
            f"'{candidate}' is missing. Deploy the model before selecting this backend."
        )
    if not candidate.is_file() or not os.access(candidate, os.R_OK):
        raise BackendUnavailableError(f"whisper.cpp model '{candidate}' is not a readable file.")
    return candidate
