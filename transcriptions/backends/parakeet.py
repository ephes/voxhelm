"""Parakeet TDT: the command line tool per call, or the model resident in this process."""

from __future__ import annotations

import json
import logging
import os
import shutil
import threading
from dataclasses import replace
from pathlib import Path
from time import monotonic
from typing import Any

from transcriptions.audio_decode import normalize_audio_to_wav_16k_mono
from transcriptions.cancellation import raise_if_cancelled, run_cancellable_process
from transcriptions.languages import parakeet_supports_language
from transcriptions.owned_process import process_output_directory
from transcriptions.resident_models import ResidentModels
from transcriptions.types import (
    BackendUnavailableError,
    TranscribeParams,
    TranscriptionResult,
    TranscriptionSegment,
    TranscriptionWord,
    finite_seconds,
)

_LOGGER = logging.getLogger(__name__)

PARAKEET_BACKEND_NAME = "parakeet"
# Parakeet loaded once into this process (Wyoming sidecar); needs the
# ``parakeet`` extra. The ``parakeet`` backend above runs the CLI per call.
PARAKEET_INPROCESS_BACKEND_NAME = "parakeet-mlx"
PARAKEET_MODEL_FILES = ("config.json", "model.safetensors")


class ParakeetBackend:
    """NVIDIA Parakeet TDT through the ``parakeet-mlx`` command line.

    The CLI lives in its own Python 3.13 tool environment, so Voxhelm runs it
    as a child process instead of importing it. The model is a local
    directory deployed at a pinned commit, and the child runs with
    ``HF_HUB_OFFLINE=1`` so it can never fetch other weights.
    """

    def __init__(
        self,
        *,
        binary_path: str,
        model_dir: str,
        model_name: str,
        chunk_seconds: int,
        overlap_seconds: int,
        max_sentence_seconds: float | None,
        timeout_seconds: int,
        local_attention: bool = True,
    ) -> None:
        self.binary_path = binary_path
        self.model_dir = model_dir
        self.model_name = model_name
        self.chunk_seconds = chunk_seconds
        self.overlap_seconds = overlap_seconds
        self.max_sentence_seconds = max_sentence_seconds
        self.timeout_seconds = timeout_seconds
        self.local_attention = local_attention

    def transcribe(self, audio_path: Path, params: TranscribeParams) -> TranscriptionResult:
        payload = self.run(audio_path, params)
        return normalize_parakeet_payload(payload, model_name=self.model_name)

    def run(self, audio_path: Path, params: TranscribeParams) -> dict[str, Any]:
        """Run the CLI once and return its JSON payload (sentences with tokens)."""
        if not parakeet_supports_language(params.language):
            raise BackendUnavailableError(
                f"Parakeet does not support language '{params.language}'."
            )
        executable, model_dir = resolve_parakeet_runtime(
            binary_path=self.binary_path, model_dir=self.model_dir
        )

        with process_output_directory(prefix="voxhelm-parakeet-") as temp_dir:
            temp_root = Path(temp_dir)
            normalized_audio_path = temp_root / "input.wav"
            normalize_audio_to_wav_16k_mono(
                input_path=audio_path,
                output_path=normalized_audio_path,
            )
            output_dir = temp_root / "out"
            args = [
                executable,
                "--model",
                str(model_dir),
                "--output-format",
                "json",
                "--output-dir",
                str(output_dir),
                "--output-template",
                "transcript",
                "--chunk-duration",
                str(self.chunk_seconds),
                "--overlap-duration",
                str(self.overlap_seconds),
                "--local-attention" if self.local_attention else "--full-attention",
            ]
            if self.max_sentence_seconds:
                args.extend(["--max-duration", f"{self.max_sentence_seconds:g}"])
            args.append(str(normalized_audio_path))

            raise_if_cancelled(params.cancel_event)
            started = monotonic()
            completed = run_cancellable_process(
                args,
                cancel_event=params.cancel_event,
                timeout_seconds=self.timeout_seconds,
                env=parakeet_child_env(),
            )
            if completed.returncode != 0:
                detail = "\n".join(
                    part.strip()
                    for part in (completed.stderr, completed.stdout)
                    if isinstance(part, str) and part.strip()
                )
                if detail:
                    raise RuntimeError(f"Parakeet transcription failed: {detail}")
                raise RuntimeError("Parakeet transcription failed.")

            json_path = output_dir / "transcript.json"
            if not json_path.exists():
                raise RuntimeError(
                    "Parakeet transcription failed: transcript.json was not produced."
                )
            try:
                payload = json.loads(json_path.read_text(encoding="utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise RuntimeError("Parakeet transcription produced invalid JSON.") from exc
        _LOGGER.info(
            "parakeet transcription finished model=%s seconds=%.1f",
            self.model_name,
            monotonic() - started,
        )
        if not isinstance(payload, dict):
            raise RuntimeError("Parakeet transcription produced an unexpected payload.")
        return payload


def parakeet_child_env() -> dict[str, str]:
    """The child's environment: offline, and no ``PARAKEET_*`` overrides.

    The CLI reads most options from ``PARAKEET_*`` variables as well; dropping
    them keeps the invocation fully determined by the arguments.
    """
    env = {key: value for key, value in os.environ.items() if not key.startswith("PARAKEET_")}
    env["HF_HUB_OFFLINE"] = "1"
    return env


def resolve_parakeet_runtime(*, binary_path: str, model_dir: str) -> tuple[str, Path]:
    """Return the CLI path and model directory, or raise ``BackendUnavailableError``."""
    if not model_dir:
        raise BackendUnavailableError(
            "Parakeet is not configured. Set VOXHELM_PARAKEET_MODEL_DIR to the deployed model."
        )
    # Always absolute: parakeet-mlx tries the Hugging Face Hub first, so a
    # relative path shaped like a repo id could load cached unpinned weights.
    directory = Path(model_dir).expanduser().resolve()
    missing = [name for name in PARAKEET_MODEL_FILES if not (directory / name).is_file()]
    if missing:
        raise BackendUnavailableError(
            f"Parakeet model directory '{directory}' is missing {', '.join(missing)}."
        )
    if "/" in binary_path:
        if not Path(binary_path).is_file():
            raise BackendUnavailableError(f"parakeet-mlx was not found at '{binary_path}'.")
        return binary_path, directory
    resolved = shutil.which(binary_path)
    if resolved is None:
        raise BackendUnavailableError(f"parakeet-mlx '{binary_path}' was not found in PATH.")
    return resolved, directory


def normalize_parakeet_payload(payload: object, *, model_name: str) -> TranscriptionResult:
    """Turn ``parakeet-mlx --output-format json`` output into a result with words.

    One segment per sentence. Words are built from the sentence's tokens: a
    token starting with a space starts a word, any other token (sub-word
    piece, punctuation) is appended to the current word. Words keep their
    punctuation, because the speaker-change re-cut rebuilds text from words.
    A malformed token list drops the words of that sentence only.
    """
    if not isinstance(payload, dict):
        raise RuntimeError("Parakeet transcription produced an unexpected payload.")
    raw_sentences = payload.get("sentences")
    segments: list[TranscriptionSegment] = []
    if isinstance(raw_sentences, list):
        for raw_sentence in raw_sentences:
            if not isinstance(raw_sentence, dict):
                continue
            segment_text = raw_sentence.get("text")
            start = finite_seconds(raw_sentence.get("start"))
            end = finite_seconds(raw_sentence.get("end"))
            if not isinstance(segment_text, str) or not segment_text.strip():
                continue
            if start is None or end is None:
                continue
            end = max(end, start)
            segments.append(
                TranscriptionSegment(
                    id=len(segments),
                    start=start,
                    end=end,
                    text=segment_text.strip(),
                    words=parakeet_sentence_words(
                        raw_sentence.get("tokens"), segment_start=start, segment_end=end
                    ),
                )
            )
    raw_text = payload.get("text")
    text = raw_text.strip() if isinstance(raw_text, str) else ""
    if not text:
        text = " ".join(segment.text for segment in segments)
    return TranscriptionResult(
        text=text,
        language=None,
        segments=segments,
        backend_name="parakeet",
        model_name=model_name,
    )


def parakeet_sentence_words(
    raw_tokens: object,
    *,
    segment_start: float,
    segment_end: float,
) -> tuple[TranscriptionWord, ...]:
    if not isinstance(raw_tokens, list):
        return ()
    words: list[tuple[float, float, str]] = []
    for raw_token in raw_tokens:
        if not isinstance(raw_token, dict):
            return ()
        token_text = raw_token.get("text")
        token_start = finite_seconds(raw_token.get("start"))
        token_end = finite_seconds(raw_token.get("end"))
        if not isinstance(token_text, str) or token_start is None or token_end is None:
            return ()
        if not token_text:
            continue
        # Clamped into the sentence and kept non-decreasing, as for whisper.cpp.
        floor = words[-1][0] if words else segment_start
        token_start = min(max(token_start, floor), segment_end)
        token_end = min(max(token_end, token_start), segment_end)
        if words and not token_text.startswith(" "):
            previous_start, previous_end, previous_text = words[-1]
            words[-1] = (previous_start, max(previous_end, token_end), previous_text + token_text)
        else:
            words.append((token_start, token_end, token_text.strip()))
    return tuple(
        TranscriptionWord(start=start, end=end, text=text) for start, end, text in words if text
    )


_PARAKEET_INPROCESS_LOCK = threading.Lock()
PARAKEET_MODELS = ResidentModels("Parakeet", PARAKEET_MODEL_FILES)


class ParakeetInProcessBackend:
    """Parakeet TDT through ``parakeet_mlx`` in this process, model kept loaded.

    For short interactive audio (Home Assistant voice commands), where the CLI
    backend's per-call model load would cost more than the inference.
    """

    def __init__(self, *, model_dir: str, model_name: str) -> None:
        self.model_dir = model_dir
        self.model_name = model_name

    def transcribe(self, audio_path: Path, params: TranscribeParams) -> TranscriptionResult:
        if not parakeet_supports_language(params.language):
            raise BackendUnavailableError(
                f"Parakeet does not support language '{params.language}'."
            )
        try:
            from parakeet_mlx import from_pretrained  # type: ignore[import-not-found]
        except ModuleNotFoundError as exc:
            raise BackendUnavailableError(
                "parakeet-mlx is not installed. Install the 'parakeet' extra."
            ) from exc
        if not self.model_dir:
            raise BackendUnavailableError("VOXHELM_PARAKEET_MODEL_DIR is not set.")
        configured = Path(self.model_dir).expanduser().absolute()
        with _PARAKEET_INPROCESS_LOCK:
            raise_if_cancelled(params.cancel_event)
            model = PARAKEET_MODELS.get(configured, lambda path: from_pretrained(str(path)))
            raise_if_cancelled(params.cancel_event)
            result = model.transcribe(str(audio_path))
        payload = {
            "text": result.text,
            "sentences": [
                {
                    "text": sentence.text,
                    "start": sentence.start,
                    "end": sentence.end,
                    "tokens": [
                        {"text": token.text, "start": token.start, "end": token.end}
                        for token in sentence.tokens
                    ],
                }
                for sentence in result.sentences
            ],
        }
        normalized = normalize_parakeet_payload(payload, model_name=self.model_name)
        return replace(normalized, backend_name=PARAKEET_INPROCESS_BACKEND_NAME)
