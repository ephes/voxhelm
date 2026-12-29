from __future__ import annotations

import logging
from contextlib import suppress
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlparse
from uuid import UUID

from django.conf import settings
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.core.paginator import Paginator
from django.db import transaction
from django.db.models import Q
from django.http import (
    Http404,
    HttpRequest,
    HttpResponse,
    HttpResponseForbidden,
    HttpResponseRedirect,
    QueryDict,
)
from django.http.response import HttpResponseBase
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.views.decorators.http import require_GET, require_http_methods, require_POST

from jobs.downloads import artifact_response
from jobs.local_execution import create_operator_sync_transcription
from jobs.models import Job, JobArtifact
from jobs.submission import create_job_from_payload_for_actor
from jobs.transcript_outputs import TRANSCRIPT_FORMATS
from jobs.worker_admin import worker_totals
from transcriptions.errors import ApiError
from transcriptions.input_media import (
    detect_suffix,
    download_allowed_url_to_tempfile,
    upload_limit_message,
    write_upload_to_tempfile,
)

from . import login_throttle
from .forms import LoginForm, TranscriptSubmissionForm

logger = logging.getLogger(__name__)

# The operator page reloads itself this often while the selected job is still pending.
OPERATOR_AUTO_REFRESH_SECONDS = 15
# Failed jobs show at most this many characters of their recorded error.
OPERATOR_ERROR_DETAIL_LIMIT = 500
PENDING_JOB_STATES = frozenset({Job.State.QUEUED, Job.State.RUNNING})


@require_http_methods(["GET", "POST"])
def root(request: HttpRequest) -> HttpResponse:
    if not request.user.is_authenticated:
        return login_page(request)
    if not request.user.is_staff:
        return operator_access_forbidden()
    return operator_home(request)


def login_page(request: HttpRequest) -> HttpResponse:
    form = LoginForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        username = form.cleaned_data["username"]
        reservation = login_throttle.reserve_attempt(request, username)
        if reservation is None:
            form.add_error(None, "Too many failed sign-in attempts. Try again later.")
            return render(request, "operators/root.html", {"login_form": form}, status=429)
        success = False
        try:
            user = authenticate(
                request,
                username=username,
                password=form.cleaned_data["password"],
            )
            if user is None:
                form.add_error(None, "Invalid username or password.")
            elif not user.is_active:
                form.add_error(None, "This operator account is inactive.")
            elif not user.is_staff:
                form.add_error(None, "This account is not allowed to access the operator UI.")
            else:
                success = True
                login(request, user)
                return redirect("root")
        finally:
            login_throttle.settle_attempt(reservation, success=success)
    return render(request, "operators/root.html", {"login_form": form})


@login_required(login_url="/")
@require_http_methods(["GET", "POST"])
def operator_home(request: HttpRequest) -> HttpResponse:
    if not request.user.is_staff:
        return operator_access_forbidden()
    operator = cast(Any, request.user)
    form = TranscriptSubmissionForm()

    if request.method == "POST":
        form = TranscriptSubmissionForm(request.POST, request.FILES)
        if form.is_valid():
            try:
                submitted_job = handle_submission(request=request, form=form)
            except (ApiError, RuntimeError) as exc:
                form.add_error(None, str(exc))
            else:
                url = f"{reverse('root')}?job={submitted_job.id}#selected-result"
                return HttpResponseRedirect(url)

    jobs = Job.objects.filter(operator=operator, job_type=Job.JobType.TRANSCRIBE)
    state = request.GET.get("state", "")
    # Strip after truncating too, so the query carried in links filters the same way.
    search = request.GET.get("q", "").strip()[:128].strip()
    history = jobs
    params = QueryDict(mutable=True)
    if state in Job.State.values:
        history = history.filter(state=state)
        params["state"] = state
    if search:
        history = history.filter(
            Q(input_data__filename__icontains=search) | Q(input_data__url__icontains=search)
        )
        params["q"] = search
    # Keep the job and artifact reads in one SQLite snapshot. Render after releasing it.
    with transaction.atomic():
        page = Paginator(history.order_by("-created_at", "-pk"), 10).get_page(
            request.GET.get("page")
        )
        recent_jobs = list(page.object_list)
        if page.number > 1:
            params["page"] = str(page.number)
        selected_job = None
        if job_id := get_requested_job_id(request):
            selected_job = next((job for job in recent_jobs if job.pk == job_id), None)
            if selected_job is None:
                selected_job = jobs.filter(pk=job_id).first()
        if selected_job is None and recent_jobs:
            selected_job = recent_jobs[0]
        selected_job_artifacts = build_download_links(selected_job)

    context = {
        "form": form,
        "max_upload_bytes": settings.VOXHELM_MAX_UPLOAD_BYTES,
        "upload_limit_message": upload_limit_message(),
        "selected_job": selected_job,
        "selected_job_artifacts": selected_job_artifacts,
        "selected_job_error": build_error_summary(selected_job),
        "selected_job_progress": build_worker_progress(selected_job),
        "recent_jobs": recent_jobs,
        "history_page": page,
        "history_params": params,
        "history_states": Job.State.choices,
        # Superusers see read-only worker sums; staff operators see none of it.
        "worker_totals": worker_totals() if request.user.is_superuser else None,
        # Only a plain GET reloads itself: a POST that re-renders the form keeps its errors.
        "auto_refresh_seconds": (
            OPERATOR_AUTO_REFRESH_SECONDS
            if request.method == "GET"
            and selected_job is not None
            and selected_job.state in PENDING_JOB_STATES
            else None
        ),
    }
    return render(request, "operators/root.html", context)


def build_error_summary(job: Job | None) -> str:
    if job is None or job.state != Job.State.FAILED:
        return ""
    detail = job.error_detail.strip()
    if len(detail) <= OPERATOR_ERROR_DETAIL_LIMIT:
        return detail
    return detail[: OPERATOR_ERROR_DETAIL_LIMIT - 1].rstrip() + "\u2026"


def build_worker_progress(job: Job | None) -> dict[str, str]:
    if (
        job is None
        or job.execution_mode != Job.ExecutionMode.REMOTE_PULL
        or job.state not in PENDING_JOB_STATES
        or not isinstance(job.worker_progress, dict)
    ):
        return {}
    return {
        key: value
        for key in ("phase", "message")
        if isinstance(value := job.worker_progress.get(key), str) and value.strip()
    }


@login_required(login_url="/")
@require_POST
def logout_view(request: HttpRequest) -> HttpResponse:
    logout(request)
    return redirect("root")


@login_required(login_url="/")
@require_GET
def operator_artifact(
    request: HttpRequest, job_id: UUID, *, name: str | None = None, format_name: str | None = None
) -> HttpResponseBase:
    if not request.user.is_staff:
        return operator_access_forbidden()
    operator = cast(Any, request.user)
    job = get_object_or_404(Job, id=job_id, operator=operator, job_type=Job.JobType.TRANSCRIBE)
    exposed_artifacts = job.artifacts.filter(exposed=True)
    if name is not None:
        artifact = get_object_or_404(exposed_artifacts, name=name)
    else:
        try:
            artifact = get_object_or_404(exposed_artifacts, format=format_name)
        except JobArtifact.MultipleObjectsReturned as exc:
            raise Http404("Artifact format is ambiguous.") from exc
    return artifact_response(request, artifact)


def get_requested_job_id(request: HttpRequest) -> UUID | None:
    raw_job_id = (request.GET.get("job") or "").strip()
    if not raw_job_id:
        return None
    try:
        return UUID(raw_job_id)
    except ValueError:
        return None


def handle_submission(*, request: HttpRequest, form: TranscriptSubmissionForm) -> Job:
    submission_type = form.cleaned_data["submission_type"]
    language = cleaned_optional_string(form.cleaned_data.get("language"))
    if submission_type == "audio_url":
        source_url = str(form.cleaned_data["audio_url"])
        temp_path = download_allowed_url_to_tempfile(source_url=source_url)
        try:
            return create_operator_sync_transcription(
                operator=request.user,
                source_path=temp_path,
                source_name=Path(urlparse(source_url).path or "audio").name or "audio",
                input_data={"kind": "url", "url": source_url},
                language=language,
            )
        finally:
            _remove_sync_audio(temp_path)
    if submission_type == "video_url":
        source_url = str(form.cleaned_data["video_url"])
        job, _created = create_job_from_payload_for_actor(
            producer=settings.VOXHELM_OPERATOR_PRODUCER_LABEL,
            operator=request.user,
            payload={
                "job_type": "transcribe",
                "priority": "normal",
                "lane": "batch",
                "backend": "auto",
                "model": "auto",
                "language": language,
                "input": {"kind": "url", "url": source_url},
                "output": {"formats": list(TRANSCRIPT_FORMATS)},
                "context": {"submission_type": "video_url"},
                "task_ref": "",
            },
        )
        return job
    audio_file = form.cleaned_data["audio_file"]
    suffix = detect_suffix(audio_file.name or "", getattr(audio_file, "content_type", "") or "")
    try:
        temp_path = write_upload_to_tempfile(audio_file.chunks(), suffix=suffix)
    except OSError as exc:
        raise ApiError(
            "The server could not save the uploaded audio. Select the audio file again and retry."
        ) from exc
    try:
        return create_operator_sync_transcription(
            operator=request.user,
            source_path=temp_path,
            source_name=audio_file.name or "upload",
            input_data={
                "kind": "upload",
                "filename": audio_file.name or "upload",
                "content_type": getattr(audio_file, "content_type", "") or "",
            },
            language=language,
        )
    finally:
        _remove_sync_audio(temp_path)


def _remove_sync_audio(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        with suppress(Exception):
            logger.warning("Could not remove temporary operator transcription audio.")


def build_download_links(job: Job | None) -> list[dict[str, str]]:
    if job is None or job.state != Job.State.SUCCEEDED:
        return []
    artifacts_by_format: dict[str, list[JobArtifact]] = {
        format_name: [] for format_name in TRANSCRIPT_FORMATS
    }
    for artifact in job.artifacts.filter(exposed=True, format__in=artifacts_by_format).order_by(
        "name"
    ):
        artifacts_by_format[artifact.format].append(artifact)

    downloads: list[dict[str, str]] = []
    for format_name, matching_artifacts in artifacts_by_format.items():
        label = "Podlove" if format_name == "podlove" else format_name.upper()
        for artifact in matching_artifacts:
            downloads.append(
                {
                    "format": format_name,
                    "label": f"{label} ({artifact.name})" if len(matching_artifacts) > 1 else label,
                    "url": reverse(
                        "operator-artifact-by-name",
                        kwargs={"job_id": job.id, "name": artifact.name},
                    ),
                }
            )
    return downloads


def cleaned_optional_string(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    return normalized or None


def operator_access_forbidden() -> HttpResponseForbidden:
    return HttpResponseForbidden("Operator access requires a staff account.")
