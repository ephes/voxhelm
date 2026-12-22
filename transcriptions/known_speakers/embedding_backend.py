"""The pyannote embedding model: loaded on first use, released after each job."""

from __future__ import annotations

import gc
import importlib
import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from threading import Lock
from typing import Any

from django.conf import settings

from transcriptions.diarization import release_pyannote_pipelines, resolve_pyannote_device
from transcriptions.known_speakers.config import (
    KnownSpeakerBackendUnavailableError,
    KnownSpeakerConfigurationError,
)
from transcriptions.known_speakers.voiceprints import KnownSpeakerEmbeddingBackendProtocol
from transcriptions.resident_models import clear_exception_frames

LOGGER = logging.getLogger(__name__)


class UnavailableKnownSpeakerEmbeddingBackend:
    embedding_version = "unavailable"

    def embed(self, samples: Any, sample_rate: int) -> list[float]:
        del samples, sample_rate
        raise KnownSpeakerBackendUnavailableError(
            "Known-speaker diarization was requested, but no embedding backend is "
            "configured. Set VOXHELM_DIARIZATION_BACKEND=pyannote and configure the "
            "Hugging Face token first."
        )


class PyannoteEmbeddingBackend:
    def __init__(self, *, model_name: str, auth_token: str, device_name: str = "auto") -> None:
        self.model_name = model_name
        self.auth_token = auth_token
        self.device_name = device_name
        self._inference: Any | None = None

    @property
    def embedding_version(self) -> str:
        return self.model_name

    def embed(self, samples: Any, sample_rate: int) -> list[float]:
        torch = importlib.import_module("torch")
        numpy = importlib.import_module("numpy")
        inference = self._load_inference()
        waveform = torch.from_numpy(numpy.ascontiguousarray(samples)).unsqueeze(0)
        vector = inference({"waveform": waveform, "sample_rate": sample_rate})
        return [float(value) for value in numpy.asarray(vector).reshape(-1)]

    def _load_inference(self) -> Any:
        if self._inference is not None:
            return self._inference
        if not self.auth_token:
            raise KnownSpeakerConfigurationError(
                "VOXHELM_HUGGINGFACE_TOKEN must be set to extract known-speaker embeddings."
            )
        try:
            pyannote_audio = importlib.import_module("pyannote.audio")
        except ModuleNotFoundError as exc:
            missing = exc.name or "pyannote.audio"
            raise KnownSpeakerBackendUnavailableError(
                f"{missing} is not installed. Install the pyannote.audio stack before "
                "requesting known-speaker diarization."
            ) from exc
        model_cls = getattr(pyannote_audio, "Model", None)
        inference_cls = getattr(pyannote_audio, "Inference", None)
        if model_cls is None or inference_cls is None:
            raise KnownSpeakerBackendUnavailableError(
                "pyannote.audio does not expose Model/Inference; check the installed version."
            )
        try:
            model = model_cls.from_pretrained(self.model_name, token=self.auth_token)
        except TypeError:
            model = model_cls.from_pretrained(self.model_name, use_auth_token=self.auth_token)
        if model is None:
            raise KnownSpeakerBackendUnavailableError(
                f"pyannote.audio could not load embedding model '{self.model_name}'."
            )
        inference = inference_cls(model, window="whole")
        inference.to(resolve_pyannote_device(self.device_name))
        self._inference = inference
        return inference


_EMBEDDING_LOCK = Lock()


@lru_cache(maxsize=4)
def get_pyannote_embedding_backend(
    *,
    model_name: str,
    auth_token: str,
    device_name: str,
) -> PyannoteEmbeddingBackend:
    return PyannoteEmbeddingBackend(
        model_name=model_name,
        auth_token=auth_token,
        device_name=device_name,
    )


def release_speaker_models() -> bool:
    """Drop the cached pyannote pipelines and embedding models, free device memory.

    For long-lived workers (remote worker, local job worker): kept between
    jobs, torch's cached MPS buffers grew with every job (7.6, 8.6, 10.2 GB
    held after three long episodes on the Studio; 0.5-2.8 GB after a release).
    The next job loads the models again from the local model cache (no
    measurable cost against minutes of diarization). Returns whether anything
    was cached; the device cache is emptied either way.
    """
    released = release_pyannote_pipelines()
    with _EMBEDDING_LOCK:
        released = get_pyannote_embedding_backend.cache_info().currsize > 0 or released
        get_pyannote_embedding_backend.cache_clear()
    gc.collect()
    # Without an imported torch this process holds no torch device buffers.
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            mps_backend = getattr(torch.backends, "mps", None)
            if mps_backend is not None and mps_backend.is_available():
                torch.mps.empty_cache()
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
        except Exception:
            # Freeing the cache must not decide the job's outcome; a device
            # error surfacing here would replace a result or the real failure.
            LOGGER.warning("could not empty the torch device cache", exc_info=True)
    return released


@contextmanager
def speaker_models_released() -> Iterator[None]:
    """Release the speaker models when the block ends, also after a failure."""
    try:
        yield
    except BaseException as exc:
        # The traceback's frames (pipeline call, embedding loop) still hold the
        # models and their tensors; drop their locals so the release frees them.
        clear_exception_frames(exc)
        release_speaker_models()
        raise
    release_speaker_models()


def build_known_speaker_backend(
    *,
    backend_name: str,
    embedding_model: str,
) -> KnownSpeakerEmbeddingBackendProtocol:
    normalized = backend_name.strip().lower()
    if normalized in {"", "none"}:
        return UnavailableKnownSpeakerEmbeddingBackend()
    if normalized == "pyannote":
        return get_pyannote_embedding_backend(
            model_name=embedding_model,
            auth_token=settings.VOXHELM_HUGGINGFACE_TOKEN,
            device_name=settings.VOXHELM_PYANNOTE_DEVICE,
        )
    raise KnownSpeakerConfigurationError(
        f"Unsupported diarization backend '{backend_name}'. Supported values: none, pyannote."
    )


def get_known_speaker_backend(embedding_model: str) -> KnownSpeakerEmbeddingBackendProtocol:
    return build_known_speaker_backend(
        backend_name=settings.VOXHELM_DIARIZATION_BACKEND,
        embedding_model=embedding_model,
    )
