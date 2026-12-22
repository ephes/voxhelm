"""What every transcription backend takes and returns."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from lane_scheduler import LANE_NON_INTERACTIVE
from transcriptions.coverage import TranscriptCoverage


@dataclass(frozen=True)
class TranscribeParams:
    request_model: str
    prompt: str | None
    language: str | None
    scheduler_lane: str = LANE_NON_INTERACTIVE
    # Ask the backend for per-word timings on each segment. Backends that cannot
    # provide them return segments without words. Only known-speaker jobs with
    # the re-cut set it, so it also selects their backend chain (see
    # ``known_speaker_backend_chain``).
    word_timestamps: bool = False
    # Ask for sentence-level segment times where they cost extra: Cohere times
    # its words (about 30 ms on a 10 s clip) only then and cuts its 35 s decode
    # windows into sentences. Batch jobs, operator transcriptions and sync
    # responses that show segment times set it; dictation text does not.
    segment_timings: bool = False
    # Cooperative cancellation: set by the caller (the sync HTTP view on client
    # disconnect). Excluded from equality/repr so parameter comparisons and log
    # lines stay unchanged.
    cancel_event: threading.Event | None = field(default=None, compare=False, repr=False)
    # Run exactly this backend (then the mlx fallback if it is unavailable)
    # instead of resolving one from the model name. The Wyoming sidecar sets
    # it for ``parakeet-mlx``; the sync endpoint sets ``parakeet`` or
    # ``cohere`` for their model names, which fall back to the automatic
    # Whisper chain.
    backend: str | None = None
    allow_backend_fallback: bool = True


@dataclass(frozen=True)
class TranscriptionWord:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class TranscriptionSegment:
    id: int
    start: float
    end: float
    text: str
    speaker: str | None = None
    # Per-word timings, only when requested and the backend provides them. They
    # are working data for postprocessing and are not rendered into artifacts.
    words: tuple[TranscriptionWord, ...] = ()

    def as_verbose_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "seek": int(self.start * 100),
            "start": self.start,
            "end": self.end,
            "text": self.text,
        }
        if self.speaker:
            payload["speaker"] = self.speaker
        return payload


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    language: str | None
    segments: list[TranscriptionSegment]
    backend_name: str = ""
    model_name: str = ""
    # Set by backends that measure their output against the media duration
    # (whisper.cpp); ``None`` otherwise.
    coverage: TranscriptCoverage | None = None


class BackendUnavailableError(RuntimeError):
    """Raised when a backend is not available on the current host."""


class BackendProtocol(Protocol):
    def transcribe(self, audio_path: Path, params: TranscribeParams) -> TranscriptionResult: ...


def finite_seconds(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    seconds = float(value)
    return seconds if math.isfinite(seconds) else None
