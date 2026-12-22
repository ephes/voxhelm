"""Local readiness for the primary backend of a sync request without a language hint."""

import os
import shutil
from pathlib import Path

from django.conf import settings

from .backends.cohere import COHERE_BACKEND_NAME, COHERE_MODEL_FILES, check_cohere_model_dir
from .backends.parakeet import PARAKEET_BACKEND_NAME, PARAKEET_MODEL_FILES, resolve_parakeet_runtime
from .backends.whispercpp import resolve_whispercpp_binary, resolve_whispercpp_model_path


def _readable(path: Path) -> bool:
    return path.is_file() and os.access(path, os.R_OK)


def _mlx_whisper_ready(model: str) -> bool:
    # Mirror mlx_whisper.load_models without fetching a snapshot or reading weights.
    import mlx_whisper
    from huggingface_hub import try_to_load_from_cache

    directory = Path(model)
    if not directory.exists():
        config = try_to_load_from_cache(model, "config.json")
        if not isinstance(config, str):
            return False
        directory = Path(config).parent
    return (
        callable(mlx_whisper.transcribe)
        and _readable(directory / "config.json")
        and any(_readable(directory / name) for name in ("weights.safetensors", "weights.npz"))
    )


def sync_backend_available(backend: str) -> bool:
    """Probe once per backend per listing. Never start a CLI, load weights or dial a sidecar."""
    try:
        if backend == "mlx":
            return shutil.which("ffmpeg") is not None and _mlx_whisper_ready(
                settings.VOXHELM_MLX_MODEL
            )
        if not shutil.which(settings.VOXHELM_FFMPEG_BIN):
            return False
        if backend == COHERE_BACKEND_NAME:
            check_cohere_model_dir(settings.VOXHELM_COHERE_MODEL_DIR)
            from mlx_audio.stt import load

            directory = Path(settings.VOXHELM_COHERE_MODEL_DIR).expanduser()
            return callable(load) and all(
                _readable(directory / name) for name in COHERE_MODEL_FILES
            )
        if backend == PARAKEET_BACKEND_NAME:
            cli, directory = resolve_parakeet_runtime(
                binary_path=settings.VOXHELM_PARAKEET_BIN,
                model_dir=settings.VOXHELM_PARAKEET_MODEL_DIR,
            )
            return os.access(cli, os.X_OK) and all(
                _readable(directory / name) for name in PARAKEET_MODEL_FILES
            )
        if backend == "whispercpp":
            cli = resolve_whispercpp_binary(settings.VOXHELM_WHISPERCPP_BIN)
            model = resolve_whispercpp_model_path(settings.VOXHELM_WHISPERCPP_MODEL)
            return Path(cli).is_file() and os.access(cli, os.X_OK) and _readable(model)
    except ImportError, OSError, RuntimeError, ValueError, AttributeError:
        # A broken optional runtime (including BackendUnavailableError) only
        # removes its own names. Never expose local paths or import errors.
        return False
    # WhisperKit's enabled flag cannot establish readiness of its external sidecar.
    return False
