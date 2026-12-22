from __future__ import annotations

import asyncio
import hmac
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from django.conf import settings
from django.http import HttpRequest, HttpResponse, JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_POST

from config.settings import (
    get_cohere_model_names,
    get_sync_accepted_stt_models,
    get_sync_parakeet_model_names,
)
from lane_scheduler import InferenceCancelled

from .backends.cohere import COHERE_BACKEND_NAME
from .backends.parakeet import PARAKEET_BACKEND_NAME
from .errors import ApiError
from .formats import render_verbose_json, render_vtt
from .input_media import (
    detect_suffix,
    download_allowed_url_to_tempfile,
    upload_limit_message,
    write_upload_to_tempfile,
)
from .json_input import decode_json_object
from .model_discovery import sync_backend_available
from .observability import emit_transcription_debug_log, summarize_audio_file
from .replacements import Replacements, apply_to_result, load_replacements
from .routing import resolve_backend_name_for_model
from .service import transcribe_audio
from .types import TranscribeParams, TranscriptionResult

RESPONSE_FORMATS: Final[set[str]] = {"json", "text", "verbose_json", "vtt"}


@dataclass(frozen=True)
class ParsedRequest:
    input_path: Path
    request_model: str
    prompt: str | None
    language: str | None
    response_format: str


@dataclass(frozen=True)
class SyncTranscription:
    result: TranscriptionResult
    # Dictation replacements made; ``None`` when they did not run for this request.
    replacements: int | None


@require_GET
def health(request: HttpRequest) -> JsonResponse:
    del request
    return JsonResponse({"status": "ok"})


@require_GET
def list_models(request: HttpRequest) -> JsonResponse:
    try:
        require_bearer_token(request)
    except ApiError as exc:
        return openai_error_response(exc.message, status=exc.status, error_type=exc.error_type)

    # Keep POST's name precedence. A configured alias may already own a
    # short ID, in which case advertising the intended model would misroute it.
    choices = (
        ("cohere", COHERE_BACKEND_NAME),
        ("parakeet", PARAKEET_BACKEND_NAME),
        ("whisper-1", None),
    )
    models = []
    for name, explicit in choices:
        if sync_backend_for_model(name) != explicit:
            continue
        backend = explicit or resolve_backend_name_for_model(name)
        if explicit is None and backend not in {"whispercpp", "mlx"}:
            continue
        if sync_backend_available(backend):
            models.append({"id": name, "object": "model", "created": 0, "owned_by": "voxhelm"})
    return JsonResponse({"object": "list", "data": models}, headers={"Cache-Control": "no-store"})


@csrf_exempt
@require_POST
async def audio_transcriptions(request: HttpRequest) -> HttpResponse:
    """Transcribe one upload, cancelling local inference when the client disconnects.

    Django's ASGI handler cancels this coroutine on ``http.disconnect``. The two
    phases below both run in worker threads behind ``asyncio.shield`` so a
    disconnect never leaves the request body being read after the handler closed
    it, and never abandons a running child process or a temp file.
    """
    parse_task = asyncio.ensure_future(asyncio.to_thread(_parse_request, request))
    try:
        parsed_request = await asyncio.shield(parse_task)
    except asyncio.CancelledError:
        # Nothing was admitted yet; let the shielded parse finish reading the body
        # before the ASGI handler closes it, then drop whatever it produced.
        await asyncio.wait([parse_task])
        if not parse_task.cancelled() and parse_task.exception() is None:
            parse_task.result().input_path.unlink(missing_ok=True)
        raise
    except ApiError as exc:
        return openai_error_response(exc.message, status=exc.status, error_type=exc.error_type)
    except RuntimeError as exc:
        return openai_error_response(str(exc), status=500, error_type="server_error")

    cancel_event = threading.Event()
    inference_task = asyncio.ensure_future(
        asyncio.to_thread(_run_transcription, parsed_request, cancel_event)
    )
    try:
        result = await asyncio.shield(inference_task)
    except asyncio.CancelledError:
        # The shielded task keeps running: it terminates the child process (or
        # stops at its first checkpoint if the worker thread has not started
        # yet), releases the scheduler slot, deletes the temp file and then
        # finishes normally, so asyncio has nothing to report for it. Any other
        # failure of the detached task is logged by asyncio's shield handler.
        cancel_event.set()
        raise
    except ApiError as exc:
        return openai_error_response(exc.message, status=exc.status, error_type=exc.error_type)
    except RuntimeError as exc:
        return openai_error_response(str(exc), status=500, error_type="server_error")
    if result is None:
        # Only reachable if the cancel event fired without a client disconnect.
        return openai_error_response(
            "Transcription was cancelled.", status=500, error_type="server_error"
        )
    return render_response(
        result=result.result,
        response_format=parsed_request.response_format,
        replacements=result.replacements,
    )


def _parse_request(request: HttpRequest) -> ParsedRequest:
    require_bearer_token(request)
    return parse_transcription_request(request)


def sync_backend_for_model(request_model: str) -> str | None:
    """The backend a sync model name selects explicitly, or ``None`` for the
    automatic chain. Chosen here, at the sync endpoint, never from a model
    name elsewhere (Wyoming clients send names too)."""
    if request_model in get_sync_parakeet_model_names():
        return PARAKEET_BACKEND_NAME
    if request_model in get_cohere_model_names():
        return COHERE_BACKEND_NAME
    return None


_REPLACEMENTS_LOCK = threading.Lock()
_REPLACEMENTS_CACHE: dict[str, tuple[tuple[int, int, int, int], Replacements]] = {}


def dictation_replacements(request_model: str) -> Replacements | None:
    """The replacement rules for this sync request, or ``None`` when they do not apply.

    The rules file is read again when its size, mtime or inode changes, so an
    edited file takes effect without a restart. A broken file fails the request
    (HTTP 500 naming the file and line) instead of silently skipping the rules.
    """
    scope = settings.VOXHELM_DICTATION_REPLACEMENTS_SCOPE
    path = settings.VOXHELM_DICTATION_REPLACEMENTS_FILE
    if scope == "off" or not path:
        return None
    if scope == "dictation" and sync_backend_for_model(request_model) is None:
        return None
    try:
        info = Path(path).stat()
    except OSError as exc:
        raise RuntimeError(f"Dictation replacements file {path} cannot be read.") from exc
    stamp = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
    with _REPLACEMENTS_LOCK:
        cached = _REPLACEMENTS_CACHE.get(path)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        try:
            replacements = load_replacements(path)
        except ValueError as exc:
            raise RuntimeError(f"Dictation replacements are invalid: {exc}") from exc
        _REPLACEMENTS_CACHE.clear()
        _REPLACEMENTS_CACHE[path] = (stamp, replacements)
        return replacements


def _run_transcription(
    parsed_request: ParsedRequest,
    cancel_event: threading.Event,
) -> SyncTranscription | None:
    """Run the transcription; return None when it was cancelled by the caller."""
    try:
        # Before the inference: a broken rules file fails fast.
        replacements = dictation_replacements(parsed_request.request_model)
        started_at = time.monotonic()
        result = transcribe_audio(
            parsed_request.input_path,
            TranscribeParams(
                request_model=parsed_request.request_model,
                prompt=parsed_request.prompt,
                language=parsed_request.language,
                cancel_event=cancel_event,
                backend=sync_backend_for_model(parsed_request.request_model),
                segment_timings=parsed_request.response_format in {"verbose_json", "vtt"},
            ),
        )
        replaced: int | None = None
        if replacements is not None:
            result, replaced = apply_to_result(result, replacements)
        if settings.VOXHELM_STT_DEBUG_LOGGING:
            emit_transcription_debug_log(
                source="http.audio_transcriptions",
                audio_shape=summarize_audio_file(parsed_request.input_path),
                request_model=parsed_request.request_model,
                request_language=parsed_request.language,
                prompt=parsed_request.prompt,
                result=result,
                duration_ms=int((time.monotonic() - started_at) * 1000),
            )
        return SyncTranscription(result=result, replacements=replaced)
    except InferenceCancelled:
        if not cancel_event.is_set():
            raise
        return None
    finally:
        parsed_request.input_path.unlink(missing_ok=True)


def require_bearer_token(request: HttpRequest) -> str:
    header = request.headers.get("Authorization", "")
    if not header.startswith("Bearer "):
        raise ApiError(
            "Missing bearer token.",
            status=401,
            error_type="authentication_error",
        )

    label = producer_for_authorization(header)
    if label is not None:
        return label

    raise ApiError(
        "Invalid bearer token.",
        status=401,
        error_type="authentication_error",
    )


def producer_for_authorization(header: str) -> str | None:
    """Return the producer label for a single valid bearer credential."""
    if not header.startswith("Bearer ") or "," in header:
        return None
    presented = header.removeprefix("Bearer ").strip()
    for label, token in settings.VOXHELM_BEARER_TOKENS.items():
        # Compare bytes: compare_digest raises TypeError on non-ASCII str.
        if hmac.compare_digest(presented.encode("utf-8"), token.encode("utf-8")):
            return label
    return None


def parse_transcription_request(request: HttpRequest) -> ParsedRequest:
    content_type = (request.content_type or "").lower()
    if content_type.startswith("multipart/form-data"):
        return parse_multipart_request(request)
    if content_type.startswith("application/json"):
        return parse_json_request(request)
    raise ApiError(
        "Unsupported content type. Use multipart/form-data or application/json.",
    )


def parse_multipart_request(request: HttpRequest) -> ParsedRequest:
    upload = request.FILES.get("file")
    if upload is None:
        raise ApiError("Multipart requests must include a file field named 'file'.")
    upload_size = upload.size or 0
    if upload_size > settings.VOXHELM_MAX_UPLOAD_BYTES:
        raise ApiError(upload_limit_message())

    request_model = validate_model(request.POST.get("model"))
    response_format = validate_response_format(request.POST.get("response_format"))
    suffix = detect_suffix(upload.name or "", upload.content_type or "")
    if not suffix:
        raise ApiError("Unsupported uploaded media type for transcription.")
    temp_path = write_upload_to_tempfile(upload.chunks(), suffix=suffix)
    return ParsedRequest(
        input_path=temp_path,
        request_model=request_model,
        prompt=optional_string(request.POST.get("prompt")),
        language=optional_string(request.POST.get("language")),
        response_format=response_format,
    )


def parse_json_request(request: HttpRequest) -> ParsedRequest:
    raw = request.read(2 * 1024 * 1024 + 1)
    if len(raw) > 2 * 1024 * 1024:
        raise ApiError("JSON request exceeds the 2 MiB limit.", status=413)
    try:
        payload = decode_json_object(raw)
    except (ValueError, RecursionError) as exc:
        raise ApiError("Request body was not valid JSON.") from exc
    source_url = payload.get("url")
    if not isinstance(source_url, str) or not source_url.strip():
        raise ApiError("JSON requests must include a non-empty 'url' field.")

    # Validate every field before downloading: a rejection after the download
    # would leak the temp file, which no caller owns until parsing succeeds.
    request_model = validate_model(payload.get("model"))
    prompt = optional_string(payload.get("prompt"))
    language = optional_string(payload.get("language"))
    response_format = validate_response_format(payload.get("response_format"))

    temp_path = download_allowed_url_to_tempfile(source_url=source_url.strip())
    return ParsedRequest(
        input_path=temp_path,
        request_model=request_model,
        prompt=prompt,
        language=language,
        response_format=response_format,
    )


def validate_model(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ApiError("The 'model' field is required.")
    normalized = value.strip()
    accepted_models = get_sync_accepted_stt_models()
    if normalized not in accepted_models:
        accepted = ", ".join(sorted(accepted_models))
        raise ApiError(f"Unsupported model '{normalized}'. Accepted values: {accepted}.")
    return normalized


def validate_response_format(value: object) -> str:
    if value is None:
        return "json"
    if not isinstance(value, str):
        raise ApiError("The 'response_format' field must be a string.")
    normalized = value.strip()
    if normalized not in RESPONSE_FORMATS:
        raise ApiError("Unsupported response_format. Use json, text, verbose_json, or vtt.")
    return normalized


def optional_string(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ApiError("Optional request fields must be strings when provided.")
    normalized = value.strip()
    return normalized or None


def render_response(
    *, result: TranscriptionResult, response_format: str, replacements: int | None = None
) -> HttpResponse:
    response = render_response_body(result=result, response_format=response_format)
    if replacements is not None:
        # How many dictation replacements changed the text (0 when none matched).
        response["X-Voxhelm-Replacements"] = str(replacements)
    # Which backend and model produced the transcript, e.g. whisper.cpp after a
    # Parakeet request fell back. Headers keep the OpenAI body shape unchanged.
    if result.backend_name:
        response["X-Voxhelm-Backend"] = result.backend_name
    if result.model_name:
        # A whisper.cpp model may be configured as an absolute path; name the file only.
        model_path = Path(result.model_name)
        response["X-Voxhelm-Model"] = (
            model_path.name if model_path.is_absolute() else result.model_name
        )
    return response


def render_response_body(*, result: TranscriptionResult, response_format: str) -> HttpResponse:
    if response_format == "json":
        return JsonResponse({"text": result.text})
    if response_format == "text":
        return HttpResponse(result.text, content_type="text/plain; charset=utf-8")
    if response_format == "verbose_json":
        return JsonResponse(render_verbose_json(result))
    if response_format == "vtt":
        return HttpResponse(render_vtt(result), content_type="text/vtt; charset=utf-8")
    raise AssertionError(f"Unhandled response format: {response_format}")


def openai_error_response(message: str, *, status: int, error_type: str) -> JsonResponse:
    response = JsonResponse(
        {
            "error": {
                "message": message,
                "type": error_type,
            }
        },
        status=status,
    )
    if status == 401:
        response["WWW-Authenticate"] = "Bearer"
    return response
