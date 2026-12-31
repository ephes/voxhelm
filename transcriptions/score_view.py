"""``POST /v1/audio/text-scores``: which of several texts fits a short clip best."""

from __future__ import annotations

import asyncio
import json
import threading

from django.conf import settings
from django.http import HttpRequest, HttpResponse, JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_POST

from lane_scheduler import LANE_NON_INTERACTIVE, InferenceCancelled, admit_local_inference

from .backends.cohere_scores import ClipLengthError
from .errors import ApiError
from .input_media import detect_suffix, write_upload_to_tempfile
from .languages import COHERE_LANGUAGES, normalize_language_code
from .routing import cohere_backend
from .types import BackendUnavailableError
from .views import openai_error_response, optional_string, require_bearer_token

MAX_TEXTS = 32
MAX_TEXT_CHARACTERS = 2000


@csrf_exempt
@require_POST
async def audio_text_scores(request: HttpRequest) -> HttpResponse:
    """Score every text of the request against one uploaded clip."""
    cancel_event = threading.Event()
    task = asyncio.ensure_future(asyncio.to_thread(_score, request, cancel_event))
    try:
        return JsonResponse({"scores": await asyncio.shield(task)})
    except asyncio.CancelledError:
        # The client left: let the thread finish with the request body and its
        # temp file before the ASGI handler closes the request.
        cancel_event.set()
        await asyncio.wait([task])
        if not task.cancelled():
            task.exception()
        raise
    except ApiError as exc:
        return openai_error_response(exc.message, status=exc.status, error_type=exc.error_type)
    except BackendUnavailableError as exc:
        return openai_error_response(str(exc), status=503, error_type="server_error")
    except RuntimeError as exc:
        return openai_error_response(str(exc), status=500, error_type="server_error")


def _score(request: HttpRequest, cancel_event: threading.Event) -> list[float]:
    require_bearer_token(request)
    if not (request.content_type or "").lower().startswith("multipart/form-data"):
        raise ApiError("Unsupported content type. Use multipart/form-data.")
    upload = request.FILES.get("file")
    if upload is None:
        raise ApiError("Multipart requests must include a file field named 'file'.")
    texts = parse_texts(request.POST.get("texts"))
    language = normalize_language_code(optional_string(request.POST.get("language")))
    if language not in COHERE_LANGUAGES:
        raise ApiError(
            f"The 'language' field must be one of {', '.join(sorted(COHERE_LANGUAGES))}."
        )
    suffix = detect_suffix(upload.name or "", upload.content_type or "")
    if not suffix:
        raise ApiError("Unsupported uploaded media type.")
    clip = write_upload_to_tempfile(upload.chunks(), suffix=suffix)
    try:
        with admit_local_inference(LANE_NON_INTERACTIVE, cancel_event=cancel_event):
            return cohere_backend(settings.VOXHELM_COHERE_MODEL_NAME).score_texts(
                clip, language, texts, cancel_event
            )
    except InferenceCancelled as exc:
        raise ApiError("The request was cancelled.", status=500) from exc
    except ClipLengthError as exc:
        raise ApiError(str(exc)) from exc
    finally:
        clip.unlink(missing_ok=True)


def parse_texts(value: object) -> list[str]:
    """The ``texts`` field: a JSON list of non-empty strings."""
    try:
        texts = json.loads(value) if isinstance(value, str) else None
    except ValueError, RecursionError:
        texts = None
    if (
        not isinstance(texts, list)
        or not 0 < len(texts) <= MAX_TEXTS
        or not all(
            isinstance(text, str) and text.strip() and len(text) <= MAX_TEXT_CHARACTERS
            for text in texts
        )
    ):
        raise ApiError(
            f"The 'texts' field must be a JSON list of 1 to {MAX_TEXTS} non-empty strings "
            f"of at most {MAX_TEXT_CHARACTERS} characters."
        )
    return texts
