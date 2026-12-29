"""What this worker can run right now, as it tells the control plane with every poll."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import logging
import subprocess
from typing import Any

from django.conf import settings

from transcriptions.backends.cohere import COHERE_BACKEND_NAME, check_cohere_model_dir
from transcriptions.backends.parakeet import PARAKEET_BACKEND_NAME, resolve_parakeet_runtime
from transcriptions.backends.whispercpp import (
    resolve_whispercpp_binary,
    resolve_whispercpp_model_path,
)
from transcriptions.known_speakers.config import KnownSpeakerConfig
from transcriptions.profiles import available_profile_names
from transcriptions.routing import resolve_model_name_for_backend
from transcriptions.types import BackendUnavailableError

LOGGER = logging.getLogger("voxhelm.remote_worker")


def build_capabilities() -> dict[str, Any]:
    backends = {settings.VOXHELM_STT_BACKEND}
    fallback_backend = settings.VOXHELM_STT_FALLBACK_BACKEND.strip()
    if fallback_backend:
        backends.add(fallback_backend)
    if settings.VOXHELM_WHISPERKIT_ENABLED:
        backends.add("whisperkit")

    models = set()
    for backend in sorted(backends):
        try:
            models.add(resolve_model_name_for_backend(request_model="auto", backend_name=backend))
        except RuntimeError:
            continue
    models.update(whisper_model_names())

    diarization_available = diarization_runtime_available()
    output_formats = ["text", "json", "vtt", "dote", "podlove"]
    embedding_models: list[str] = []
    if diarization_available:
        output_formats.append("speakers")
        embedding_models.append(KnownSpeakerConfig().embedding_model)

    return with_current_stt_runtimes(
        {
            "job_types": ["transcribe"],
            "backends": sorted(backends),
            "models": sorted(models),
            "output_formats": output_formats,
            "diarization": {
                "anonymous": diarization_available,
                "known_speaker": diarization_available,
                "embedding_models": embedding_models,
            },
        }
    )


def with_current_stt_runtimes(capabilities: dict[str, Any]) -> dict[str, Any]:
    """Re-check runtimes that can disappear while the worker runs.

    Called on every heartbeat: a worker advertises whisper.cpp, also as the configured
    backend, only while its CLI and model file exist. It does so outside the configured
    chain too, because known-speaker jobs routed to Parakeet fall back to whisper.cpp,
    the other backend with word timings. A worker advertises Parakeet only while its CLI
    resolves and its model directory is complete, so a worker whose model went
    away gets whisper.cpp claims from the next poll on. Cohere is advertised the
    same way, while mlx-audio is installed and its model directory is complete;
    a worker without it runs a Cohere job's automatic target. Transcription profiles
    (``ad-analysis-v1``) are advertised under ``profiles`` by the same check, and
    only while the window runtime of the drift check and the chapter windows
    (``whisper-cli`` and the pinned turbo model) and ffprobe resolve too; a worker
    without them never claims a profile job.
    """
    backends = {str(name) for name in capabilities.get("backends", [])}
    models = {str(name) for name in capabilities.get("models", [])}
    backends.discard("whispercpp")
    models.discard(settings.VOXHELM_WHISPERCPP_MODEL)
    if whispercpp_runtime_available():
        backends.add("whispercpp")
        models.add(settings.VOXHELM_WHISPERCPP_MODEL)
    backends.discard(PARAKEET_BACKEND_NAME)
    models.discard(settings.VOXHELM_PARAKEET_MODEL_NAME)
    backends.discard(COHERE_BACKEND_NAME)
    if settings.VOXHELM_COHERE_MODEL_NAME not in whisper_model_names():
        # A Cohere name that equals a Whisper model stays advertised for Whisper.
        models.discard(settings.VOXHELM_COHERE_MODEL_NAME)
    profiles: list[str] = []
    if parakeet_runtime_available():
        backends.add(PARAKEET_BACKEND_NAME)
        models.add(settings.VOXHELM_PARAKEET_MODEL_NAME)
        profiles = available_profile_names()
    if cohere_runtime_available():
        backends.add(COHERE_BACKEND_NAME)
        models.add(settings.VOXHELM_COHERE_MODEL_NAME)
    return {
        **capabilities,
        "backends": sorted(backends),
        "models": sorted(models),
        "profiles": profiles,
    }


_whispercpp_last_available: bool | None = None


def whispercpp_runtime_available() -> bool:
    global _whispercpp_last_available
    try:
        resolve_whispercpp_binary(settings.VOXHELM_WHISPERCPP_BIN)
        resolve_whispercpp_model_path(settings.VOXHELM_WHISPERCPP_MODEL)
    except BackendUnavailableError as exc:
        available, detail = False, str(exc)
    else:
        available, detail = True, ""
    if available != _whispercpp_last_available:
        LOGGER.info("whisper.cpp capability available=%s %s", available, detail)
    _whispercpp_last_available = available
    return available


_parakeet_last_available: bool | None = None


def parakeet_runtime_available() -> bool:
    global _parakeet_last_available
    try:
        resolve_parakeet_runtime(
            binary_path=settings.VOXHELM_PARAKEET_BIN,
            model_dir=settings.VOXHELM_PARAKEET_MODEL_DIR,
        )
    except BackendUnavailableError as exc:
        available, detail = False, str(exc)
    else:
        available, detail = True, ""
    if available != _parakeet_last_available and (
        settings.VOXHELM_PARAKEET_MODEL_DIR or _parakeet_last_available
    ):
        LOGGER.info("parakeet capability available=%s %s", available, detail)
    _parakeet_last_available = available
    return available


def whisper_model_names() -> set[str]:
    return {
        settings.VOXHELM_WHISPERCPP_MODEL,
        settings.VOXHELM_MLX_MODEL,
        settings.VOXHELM_WHISPERKIT_MODEL if settings.VOXHELM_WHISPERKIT_ENABLED else "",
    } - {""}


_cohere_last_available: bool | None = None


def cohere_runtime_available() -> bool:
    global _cohere_last_available
    available, detail = False, ""
    if not module_available("mlx_audio"):
        detail = "mlx-audio is not installed"
    else:
        try:
            check_cohere_model_dir(settings.VOXHELM_COHERE_MODEL_DIR)
        except BackendUnavailableError as exc:
            detail = str(exc)
        else:
            available = True
    if available != _cohere_last_available and (
        settings.VOXHELM_COHERE_MODEL_DIR or _cohere_last_available
    ):
        LOGGER.info("cohere capability available=%s %s", available, detail)
    _cohere_last_available = available
    return available


def log_parakeet_version() -> None:
    try:
        executable, _model_dir = resolve_parakeet_runtime(
            binary_path=settings.VOXHELM_PARAKEET_BIN,
            model_dir=settings.VOXHELM_PARAKEET_MODEL_DIR,
        )
        completed = subprocess.run(
            [executable, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=60,
        )
    except BackendUnavailableError, OSError, subprocess.TimeoutExpired:
        return
    LOGGER.info("parakeet cli version=%s", completed.stdout.strip() or "unknown")


def diarization_runtime_available() -> bool:
    backend = settings.VOXHELM_DIARIZATION_BACKEND.strip().lower()
    if backend in {"", "none"}:
        return False
    if backend != "pyannote":
        LOGGER.warning("unsupported diarization backend for remote worker backend=%s", backend)
        return False
    if not settings.VOXHELM_HUGGINGFACE_TOKEN:
        LOGGER.warning("diarization disabled for worker capabilities: missing HF token")
        return False
    missing = [
        module_name
        for module_name in ("pyannote.audio", "torch", "numpy")
        if not module_available(module_name)
    ]
    if missing:
        LOGGER.warning(
            "diarization disabled for worker capabilities: missing modules=%s",
            ",".join(missing),
        )
        return False
    return True


def module_available(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except ModuleNotFoundError:
        return False
