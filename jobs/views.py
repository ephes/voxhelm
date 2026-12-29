from __future__ import annotations

import json
import logging
from uuid import UUID

from django.db import OperationalError
from django.http import HttpRequest, HttpResponse, JsonResponse
from django.http.response import HttpResponseBase
from django.shortcuts import get_object_or_404
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_http_methods, require_POST

from jobs.downloads import artifact_response
from jobs.job_state import serialize_job
from jobs.models import Job, JobArtifact
from jobs.queue_health import queue_health
from jobs.remote_claims import claim_remote_work, serialize_claim
from jobs.remote_settlement import complete_remote_work, fail_remote_work, heartbeat_remote_work
from jobs.remote_workers import (
    record_worker_heartbeat,
    require_worker_token,
    validate_worker_payload_identity,
)
from jobs.retention import JobNotDeletable, RefusedDeletion, delete_job_for_producer
from jobs.staging import serialize_staged_media, stage_uploaded_audio
from jobs.submission import create_job_from_payload
from transcriptions.errors import ApiError
from transcriptions.json_input import (
    check_json_depth,
    check_json_unicode,
    finite_json_float,
    reject_json_constant,
    unique_json_object,
)
from transcriptions.views import openai_error_response, require_bearer_token

LOGGER = logging.getLogger(__name__)
JSON_REQUEST_MAX_BYTES = 2 * 1024 * 1024


@require_GET
def health(request: HttpRequest) -> JsonResponse:
    del request
    return JsonResponse({"status": "ok", "queue": queue_health()})


@csrf_exempt
@require_POST
def uploads_collection(request: HttpRequest) -> JsonResponse:
    try:
        producer = require_bearer_token(request)
        content_type = (request.content_type or "").lower()
        if not content_type.startswith("multipart/form-data"):
            raise ApiError("Batch upload staging requires multipart/form-data.")
        upload = request.FILES.get("file")
        if upload is None:
            raise ApiError("Multipart requests must include a file field named 'file'.")
        staged_media = stage_uploaded_audio(producer=producer, upload=upload)
        return JsonResponse(serialize_staged_media(staged_media), status=201)
    except ApiError as exc:
        return openai_error_response(exc.message, status=exc.status, error_type=exc.error_type)
    except RuntimeError:
        LOGGER.error("batch_backend_failure operation=upload")
        return openai_error_response(
            "Batch processing failed.", status=500, error_type="server_error"
        )


@csrf_exempt
@require_POST
def jobs_collection(request: HttpRequest) -> JsonResponse:
    try:
        producer = require_bearer_token(request)
        payload = parse_json_object_request(request, "Batch job submission")
        job, created = create_job_from_payload(producer=producer, payload=payload)
        status = 201 if created else 200
        return job_response(job, status=status)
    except ApiError as exc:
        return openai_error_response(exc.message, status=exc.status, error_type=exc.error_type)
    except RuntimeError:
        LOGGER.error("batch_backend_failure operation=submission")
        return openai_error_response(
            "Batch processing failed.", status=500, error_type="server_error"
        )


@csrf_exempt
@require_POST
def worker_heartbeat(request: HttpRequest) -> JsonResponse:
    try:
        worker_id = require_worker_token(request)
        payload = parse_json_object_request(request, "Worker heartbeat")
        validate_worker_payload_identity(worker_id=worker_id, payload=payload)
        return JsonResponse(record_worker_heartbeat(worker_id=worker_id, payload=payload))
    except ApiError as exc:
        return openai_error_response(exc.message, status=exc.status, error_type=exc.error_type)


@csrf_exempt
@require_POST
def work_claim(request: HttpRequest) -> JsonResponse | HttpResponse:
    try:
        worker_id = require_worker_token(request)
        payload = parse_json_object_request(request, "Worker claim")
        validate_worker_payload_identity(worker_id=worker_id, payload=payload)
        claim = claim_remote_work(worker_id=worker_id, payload=payload)
        if claim is None:
            return HttpResponse(status=204)
        return JsonResponse(serialize_claim(claim))
    except ApiError as exc:
        return openai_error_response(exc.message, status=exc.status, error_type=exc.error_type)


@csrf_exempt
@require_POST
def work_heartbeat(request: HttpRequest, job_id: UUID) -> JsonResponse:
    try:
        worker_id = require_worker_token(request)
        payload = parse_json_object_request(request, "Worker job heartbeat")
        validate_worker_payload_identity(worker_id=worker_id, payload=payload)
        return JsonResponse(
            heartbeat_remote_work(worker_id=worker_id, job_id=job_id, payload=payload)
        )
    except ApiError as exc:
        return openai_error_response(exc.message, status=exc.status, error_type=exc.error_type)


@csrf_exempt
@require_POST
def work_complete(request: HttpRequest, job_id: UUID) -> JsonResponse:
    try:
        worker_id = require_worker_token(request)
        payload = parse_json_object_request(request, "Worker job completion")
        validate_worker_payload_identity(worker_id=worker_id, payload=payload)
        return JsonResponse(
            complete_remote_work(worker_id=worker_id, job_id=job_id, payload=payload)
        )
    except Job.DoesNotExist:
        return openai_error_response(
            "Job not found.",
            status=404,
            error_type="invalid_request_error",
        )
    except ApiError as exc:
        return openai_error_response(exc.message, status=exc.status, error_type=exc.error_type)
    except OperationalError as exc:
        if "is locked" not in str(exc):
            raise
        # The worker retries a 503 with its finished result, but not a 500.
        LOGGER.warning("Database locked during completion of job %s.", job_id)
        return openai_error_response(
            "The database is busy; retry the completion.", status=503, error_type="server_error"
        )


@csrf_exempt
@require_POST
def work_fail(request: HttpRequest, job_id: UUID) -> JsonResponse:
    try:
        worker_id = require_worker_token(request)
        payload = parse_json_object_request(request, "Worker job failure")
        validate_worker_payload_identity(worker_id=worker_id, payload=payload)
        return JsonResponse(fail_remote_work(worker_id=worker_id, job_id=job_id, payload=payload))
    except Job.DoesNotExist:
        return openai_error_response(
            "Job not found.",
            status=404,
            error_type="invalid_request_error",
        )
    except ApiError as exc:
        return openai_error_response(exc.message, status=exc.status, error_type=exc.error_type)
    except OperationalError as exc:
        if "is locked" not in str(exc):
            raise
        LOGGER.warning("Database locked during failure report of job %s.", job_id)
        return openai_error_response(
            "The database is busy; retry the report.", status=503, error_type="server_error"
        )


def parse_json_object_request(request: HttpRequest, context: str) -> dict[str, object]:
    if not (request.content_type or "").lower().startswith("application/json"):
        raise ApiError(f"{context} requires application/json.")
    raw = request.read(JSON_REQUEST_MAX_BYTES + 1)
    if len(raw) > JSON_REQUEST_MAX_BYTES:
        raise ApiError("JSON request exceeds the 2 MiB limit.", status=413)
    try:
        check_json_depth(raw)
        payload = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=unique_json_object,
            parse_constant=reject_json_constant,
            parse_float=finite_json_float,
        )
        if isinstance(payload, dict):
            check_json_unicode(payload)
    except (ValueError, RecursionError) as exc:
        raise ApiError("Request body was not valid JSON.") from exc
    if not isinstance(payload, dict):
        raise ApiError("Request body must be a JSON object.")
    return payload


def job_response(job: Job, *, status: int = 200) -> JsonResponse:
    # Django would write every non-ASCII letter of the transcript as \uXXXX, 6 bytes instead
    # of 2 or 3, and django-cast reads at most 1 MiB.
    return JsonResponse(
        serialize_job(job), status=status, json_dumps_params={"ensure_ascii": False}
    )


@csrf_exempt
@require_http_methods(["GET", "DELETE"])
def job_detail(request: HttpRequest, job_id: UUID) -> JsonResponse | HttpResponse:
    try:
        producer = require_bearer_token(request)
        if request.method == "DELETE":
            return delete_job(producer=producer, job_id=job_id)
        job = Job.objects.get(id=job_id, producer=producer)
        return job_response(job)
    except Job.DoesNotExist:
        return openai_error_response(
            "Job not found.", status=404, error_type="invalid_request_error"
        )
    except ApiError as exc:
        return openai_error_response(exc.message, status=exc.status, error_type=exc.error_type)


def delete_job(*, producer: str, job_id: UUID) -> JsonResponse | HttpResponse:
    """``DELETE /v1/jobs/{id}``: the producer removes a finished profile job.

    204 once its artifacts, their objects and the row are gone; 404 for a job that does
    not exist or belongs to another producer (also on a repeated delete); 409 for a job
    that is not a profile job, has not finished, or holds an artifact outside the
    deletion allowlist (nothing deleted); 503 when an object could not be deleted (what
    was deleted stays deleted, the rest is kept for a retry).
    """
    try:
        delete_job_for_producer(job_id=job_id, producer=producer)
    except Job.DoesNotExist:
        return openai_error_response(
            "Job not found.", status=404, error_type="invalid_request_error"
        )
    except JobNotDeletable as exc:
        return openai_error_response(str(exc), status=409, error_type="conflict_error")
    except RefusedDeletion:
        return openai_error_response(
            "The job holds an artifact that is not a voxhelm-generated job object; "
            "nothing was deleted.",
            status=409,
            error_type="conflict_error",
        )
    except Exception:
        LOGGER.exception("Could not delete job %s of producer %s.", job_id, producer)
        return openai_error_response(
            "The job could not be deleted completely; retry the request.",
            status=503,
            error_type="server_error",
        )
    return HttpResponse(status=204)


@require_GET
def job_artifact(request: HttpRequest, job_id: UUID, name: str) -> HttpResponseBase:
    try:
        producer = require_bearer_token(request)
        job = get_object_or_404(Job, id=job_id, producer=producer)
        artifact = get_object_or_404(JobArtifact, job=job, name=name, exposed=True)
        return artifact_response(request, artifact)
    except ApiError as exc:
        return openai_error_response(exc.message, status=exc.status, error_type=exc.error_type)
