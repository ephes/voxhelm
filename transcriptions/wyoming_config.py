"""Settings and limits of the Wyoming listener, and the PCM format it buffers."""

from __future__ import annotations

from dataclasses import dataclass

from django.conf import settings
from django.core.exceptions import ImproperlyConfigured

from transcriptions.routing import resolve_model_name_for_backend

# Audio is buffered after conversion to 16 kHz, 16-bit, mono PCM.
PCM_RATE = 16000
PCM_WIDTH = 2
PCM_CHANNELS = 1
PCM_BYTES_PER_SECOND = PCM_RATE * PCM_WIDTH * PCM_CHANNELS
DEFAULT_MAX_AUDIO_SECONDS = 120
DEFAULT_MAX_EVENT_DATA_BYTES = 256 * 1024
DEFAULT_MAX_CONNECTIONS = 16
DEFAULT_MAX_INFERENCE_THREADS = 4


@dataclass(frozen=True)
class WyomingSttConfig:
    host: str
    port: int
    backend: str
    model: str
    language: str | None
    languages: tuple[str, ...]
    prompt: str | None
    max_audio_seconds: int = DEFAULT_MAX_AUDIO_SECONDS
    max_event_data_bytes: int = DEFAULT_MAX_EVENT_DATA_BYTES
    # None derives the per-event payload limit from the STT audio cap.
    max_event_payload_bytes_override: int | None = None
    max_connections: int = DEFAULT_MAX_CONNECTIONS
    max_inference_threads: int = DEFAULT_MAX_INFERENCE_THREADS
    # Run one silent inference at startup so the model is loaded before the first
    # voice turn (VOXHELM_WYOMING_STT_WARMUP). Off for directly built configs.
    warm_up: bool = False

    @property
    def max_audio_bytes(self) -> int:
        return self.max_audio_seconds * PCM_BYTES_PER_SECOND

    @property
    def max_event_payload_bytes(self) -> int:
        if self.max_event_payload_bytes_override is not None:
            return self.max_event_payload_bytes_override
        return self.max_audio_bytes

    @property
    def uri(self) -> str:
        return f"tcp://{self.host}:{self.port}"


def get_wyoming_stt_config() -> WyomingSttConfig:
    backend = settings.VOXHELM_WYOMING_STT_BACKEND or settings.VOXHELM_STT_BACKEND
    model = settings.VOXHELM_WYOMING_STT_MODEL or resolve_model_name_for_backend(
        request_model="auto",
        backend_name=backend,
    )
    language = settings.VOXHELM_WYOMING_STT_LANGUAGE or None
    languages = tuple(dict.fromkeys(settings.VOXHELM_WYOMING_STT_LANGUAGES))
    if not languages:
        languages = (language,) if language else ("en",)
    max_audio_seconds = settings.VOXHELM_WYOMING_STT_MAX_AUDIO_SECONDS
    if max_audio_seconds <= 0:
        raise ImproperlyConfigured(
            "VOXHELM_WYOMING_STT_MAX_AUDIO_SECONDS must be a positive integer."
        )
    max_event_data_bytes = settings.VOXHELM_WYOMING_MAX_EVENT_DATA_BYTES
    if max_event_data_bytes <= 0:
        raise ImproperlyConfigured(
            "VOXHELM_WYOMING_MAX_EVENT_DATA_BYTES must be a positive integer."
        )
    max_event_payload_bytes = settings.VOXHELM_WYOMING_MAX_EVENT_PAYLOAD_BYTES
    if max_event_payload_bytes is not None and max_event_payload_bytes <= 0:
        raise ImproperlyConfigured(
            "VOXHELM_WYOMING_MAX_EVENT_PAYLOAD_BYTES must be a positive integer."
        )
    max_connections = settings.VOXHELM_WYOMING_MAX_CONNECTIONS
    if max_connections <= 0:
        raise ImproperlyConfigured("VOXHELM_WYOMING_MAX_CONNECTIONS must be a positive integer.")
    max_inference_threads = settings.VOXHELM_WYOMING_MAX_INFERENCE_THREADS
    if max_inference_threads <= 0:
        raise ImproperlyConfigured(
            "VOXHELM_WYOMING_MAX_INFERENCE_THREADS must be a positive integer."
        )
    return WyomingSttConfig(
        host=settings.VOXHELM_WYOMING_STT_HOST,
        port=settings.VOXHELM_WYOMING_STT_PORT,
        backend=backend,
        model=model,
        language=language,
        languages=languages,
        prompt=settings.VOXHELM_WYOMING_STT_PROMPT or None,
        max_audio_seconds=max_audio_seconds,
        max_event_data_bytes=max_event_data_bytes,
        max_event_payload_bytes_override=max_event_payload_bytes,
        max_connections=max_connections,
        max_inference_threads=max_inference_threads,
        warm_up=settings.VOXHELM_WYOMING_STT_WARMUP,
    )
