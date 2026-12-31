"""Which backends a request runs on, in order, and with which model."""

from __future__ import annotations

from dataclasses import dataclass

from django.conf import settings

from transcriptions.backends.cohere import COHERE_BACKEND_NAME, CohereBackend
from transcriptions.backends.mlx import MlxWhisperBackend
from transcriptions.backends.parakeet import (
    PARAKEET_BACKEND_NAME,
    PARAKEET_INPROCESS_BACKEND_NAME,
    ParakeetBackend,
    ParakeetInProcessBackend,
)
from transcriptions.backends.whispercpp import WhisperCppBackend
from transcriptions.backends.whisperkit import WhisperKitBackend
from transcriptions.languages import parakeet_supports_language
from transcriptions.types import BackendProtocol, TranscribeParams

AUTO_BACKEND_MODEL_NAMES = {"auto", "gpt-4o-mini-transcribe", "whisper-1"}
WHISPERKIT_BACKEND_MODEL_NAMES = {"whisperkit"}


@dataclass(frozen=True)
class BackendInvocation:
    name: str
    service: BackendProtocol


def get_backend_service() -> BackendProtocol:
    return build_backend_service(
        backend_name=settings.VOXHELM_STT_BACKEND,
        model_name=resolve_model_name_for_backend(
            request_model="auto",
            backend_name=settings.VOXHELM_STT_BACKEND,
        ),
    )


def get_backend_services_for_model(request_model: str) -> list[BackendInvocation]:
    primary_backend = resolve_backend_name_for_model(request_model)
    services = [
        BackendInvocation(
            primary_backend,
            service_for_backend_name(primary_backend, request_model=request_model),
        )
    ]
    fallback_backend = settings.VOXHELM_STT_FALLBACK_BACKEND.strip()
    if (
        is_auto_backend_model_request(request_model)
        and fallback_backend
        and fallback_backend != primary_backend
    ):
        services.append(
            BackendInvocation(
                fallback_backend,
                service_for_backend_name(fallback_backend, request_model=request_model),
            )
        )
    return services


def known_speaker_backend_chain(
    request_model: str, *, language: str | None = None
) -> list[str] | None:
    """Ordered backends for a known-speaker job with the re-cut, or ``None``.

    Only automatic model requests are routed, and only when
    ``VOXHELM_KNOWN_SPEAKER_STT_BACKEND`` names Parakeet. whisper.cpp comes
    next because it is the only other backend that returns word timings;
    after it the configured chain follows, without words and so without the
    re-cut, exactly as such a job behaves without routing. A language Parakeet
    does not support leaves it out of the chain.
    """
    if settings.VOXHELM_KNOWN_SPEAKER_STT_BACKEND != PARAKEET_BACKEND_NAME:
        return None
    if not is_auto_backend_model_request(request_model):
        return None
    chain: list[str] = []
    for name in (
        PARAKEET_BACKEND_NAME if parakeet_supports_language(language) else "",
        "whispercpp",
        settings.VOXHELM_STT_BACKEND,
        settings.VOXHELM_STT_FALLBACK_BACKEND.strip(),
    ):
        if name and name not in chain:
            chain.append(name)
    return chain


def get_backend_services_for_params(params: TranscribeParams) -> list[BackendInvocation]:
    if params.backend:
        return explicit_backend_chain(params)
    # Word timings are asked for exactly by known-speaker jobs with the re-cut.
    chain = (
        known_speaker_backend_chain(params.request_model, language=params.language)
        if params.word_timestamps
        else None
    )
    if chain is None:
        return get_backend_services_for_model(params.request_model)
    return [
        BackendInvocation(name, service_for_backend_name(name, request_model=params.request_model))
        for name in chain
    ]


def explicit_backend_chain(params: TranscribeParams) -> list[BackendInvocation]:
    """The requested backend and what stands in for it where it is unavailable.

    Behind ``parakeet`` (sync requests) and ``cohere`` (sync requests and local batch
    jobs) comes the whole automatic Whisper chain, also for a language they do not
    support; behind any other backend mlx-whisper.
    """
    assert params.backend
    if params.backend in (PARAKEET_BACKEND_NAME, COHERE_BACKEND_NAME):
        # The request's model name is only an alias of the backend's one model.
        request_model = "auto"
        fallbacks = get_backend_services_for_model("auto")
    else:
        request_model = params.request_model
        fallbacks = [
            BackendInvocation(
                "mlx",
                build_backend_service(backend_name="mlx", model_name=settings.VOXHELM_MLX_MODEL),
            )
        ]
    requested = BackendInvocation(
        params.backend,
        build_backend_service(
            backend_name=params.backend,
            model_name=resolve_model_name_for_backend(
                request_model=request_model, backend_name=params.backend
            ),
        ),
    )
    return [requested, *(other for other in fallbacks if other.name != params.backend)]


def service_for_backend_name(backend_name: str, *, request_model: str) -> BackendProtocol:
    if backend_name == settings.VOXHELM_STT_BACKEND and is_auto_backend_model_request(
        request_model
    ):
        return get_backend_service()
    return build_backend_service(
        backend_name=backend_name,
        model_name=resolve_model_name_for_backend(
            request_model=request_model,
            backend_name=backend_name,
        ),
    )


def build_backend_service(*, backend_name: str, model_name: str) -> BackendProtocol:
    if backend_name == "mlx":
        return MlxWhisperBackend(
            model_name=model_name,
            condition_on_previous_text=settings.VOXHELM_MLX_CONDITION_ON_PREVIOUS_TEXT,
        )
    if backend_name == "whispercpp":
        return WhisperCppBackend(
            binary_path=settings.VOXHELM_WHISPERCPP_BIN,
            model_name=model_name,
            processors=settings.VOXHELM_WHISPERCPP_PROCESSORS,
            max_context=settings.VOXHELM_WHISPERCPP_MAX_CONTEXT,
            suppress_nst=settings.VOXHELM_WHISPERCPP_SUPPRESS_NST,
            max_gap_seconds=settings.VOXHELM_WHISPERCPP_MAX_GAP_SECONDS,
            min_timeout_seconds=settings.VOXHELM_WHISPERCPP_MIN_TIMEOUT_SECONDS,
        )
    if backend_name == "whisperkit":
        return WhisperKitBackend(
            enabled=settings.VOXHELM_WHISPERKIT_ENABLED,
            base_url=settings.VOXHELM_WHISPERKIT_BASE_URL,
            model_name=model_name,
            timeout_seconds=settings.VOXHELM_WHISPERKIT_TIMEOUT_SECONDS,
        )
    if backend_name == PARAKEET_BACKEND_NAME:
        return ParakeetBackend(
            binary_path=settings.VOXHELM_PARAKEET_BIN,
            model_dir=settings.VOXHELM_PARAKEET_MODEL_DIR,
            model_name=model_name,
            chunk_seconds=settings.VOXHELM_PARAKEET_CHUNK_SECONDS,
            overlap_seconds=settings.VOXHELM_PARAKEET_OVERLAP_SECONDS,
            max_sentence_seconds=settings.VOXHELM_PARAKEET_MAX_SENTENCE_SECONDS,
            timeout_seconds=settings.VOXHELM_PARAKEET_TIMEOUT_SECONDS,
        )
    if backend_name == PARAKEET_INPROCESS_BACKEND_NAME:
        return ParakeetInProcessBackend(
            model_dir=settings.VOXHELM_PARAKEET_MODEL_DIR,
            model_name=model_name,
        )
    if backend_name == COHERE_BACKEND_NAME:
        return cohere_backend(model_name)
    raise RuntimeError(f"Unsupported STT backend '{backend_name}'.")


def cohere_backend(model_name: str) -> CohereBackend:
    return CohereBackend(
        model_dir=settings.VOXHELM_COHERE_MODEL_DIR,
        model_name=model_name,
        transcript_mode=settings.VOXHELM_COHERE_TRANSCRIPT_MODE,
    )


def resolve_backend_name_for_model(request_model: str) -> str:
    if is_auto_backend_model_request(request_model):
        return settings.VOXHELM_STT_BACKEND
    if request_model in WHISPERKIT_BACKEND_MODEL_NAMES:
        return "whisperkit"
    if request_model == settings.VOXHELM_WHISPERCPP_MODEL:
        return "whispercpp"
    if request_model == settings.VOXHELM_MLX_MODEL:
        return "mlx"
    if request_model == settings.VOXHELM_WHISPERKIT_MODEL:
        return "whisperkit"
    return settings.VOXHELM_STT_BACKEND


def resolve_model_name_for_backend(*, request_model: str, backend_name: str) -> str:
    if request_model in WHISPERKIT_BACKEND_MODEL_NAMES:
        if backend_name == "whisperkit":
            return settings.VOXHELM_WHISPERKIT_MODEL
        raise RuntimeError(
            "Cannot resolve WhisperKit request model "
            f"'{request_model}' for backend '{backend_name}'."
        )
    if is_cohere_model_request(request_model):
        if backend_name == COHERE_BACKEND_NAME:
            return settings.VOXHELM_COHERE_MODEL_NAME
        # Another backend standing in for Cohere runs its automatic model.
        request_model = "auto"
    if not is_auto_backend_model_request(request_model):
        return request_model
    if backend_name == "whispercpp":
        return settings.VOXHELM_WHISPERCPP_MODEL
    if backend_name == "mlx":
        return settings.VOXHELM_MLX_MODEL
    if backend_name == "whisperkit":
        return settings.VOXHELM_WHISPERKIT_MODEL
    if backend_name in (PARAKEET_BACKEND_NAME, PARAKEET_INPROCESS_BACKEND_NAME):
        return settings.VOXHELM_PARAKEET_MODEL_NAME
    if backend_name == COHERE_BACKEND_NAME:
        return settings.VOXHELM_COHERE_MODEL_NAME
    raise RuntimeError(f"Unsupported STT backend '{backend_name}'.")


def is_cohere_model_request(request_model: str) -> bool:
    """``cohere`` or ``VOXHELM_COHERE_MODEL_NAME`` (see ``get_cohere_model_names``).

    Only the sync endpoint and batch jobs route these names to Cohere, through
    an explicit ``backend``; the shared model lookup never does, because
    Wyoming clients send model names too.
    """
    from config.settings import get_cohere_model_names

    return request_model in get_cohere_model_names()


def job_backend_for_model(request_model: str) -> str | None:
    """The backend a batch job's model name selects explicitly, or ``None``."""
    return COHERE_BACKEND_NAME if is_cohere_model_request(request_model) else None


def is_auto_backend_model_request(request_model: str) -> bool:
    return request_model in AUTO_BACKEND_MODEL_NAMES
