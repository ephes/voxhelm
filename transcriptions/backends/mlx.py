"""mlx-whisper in this process."""

from __future__ import annotations

from pathlib import Path
from threading import Lock

from transcriptions.backends.whisper_json import normalize_transcription_payload
from transcriptions.cancellation import raise_if_cancelled
from transcriptions.languages import normalize_language_code
from transcriptions.mlx_memory import limit_mlx_cache
from transcriptions.types import BackendUnavailableError, TranscribeParams, TranscriptionResult


class MlxWhisperBackend:
    def __init__(self, *, model_name: str, condition_on_previous_text: bool = False) -> None:
        self.model_name = model_name
        self.condition_on_previous_text = condition_on_previous_text

    def transcribe(self, audio_path: Path, params: TranscribeParams) -> TranscriptionResult:
        try:
            import mlx_whisper
        except ModuleNotFoundError as exc:  # pragma: no cover
            raise BackendUnavailableError(
                "mlx-whisper is not installed. Install the project dependencies first."
            ) from exc

        # mlx-whisper keeps model state in this process, so overlapping calls are
        # not safe here. Other processes (Wyoming sidecar) have their own lock.
        with MLX_LOCK:
            raise_if_cancelled(params.cancel_event)
            limit_mlx_cache()
            payload = mlx_whisper.transcribe(
                str(audio_path),
                path_or_hf_repo=self.model_name,
                word_timestamps=False,
                initial_prompt=params.prompt,
                language=normalize_language_code(params.language) or None,
                # Off by default: conditioning on prior text is Whisper's main long-form
                # repetition-loop trigger (see settings). compression_ratio_threshold and
                # temperature fallback stay at mlx-whisper defaults.
                condition_on_previous_text=self.condition_on_previous_text,
            )
        return normalize_transcription_payload(
            payload,
            backend_name="mlx-whisper",
            model_name=self.model_name,
        )


MLX_LOCK = Lock()
