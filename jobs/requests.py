"""Parses and checks a batch job submission, before anything is stored."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from django.conf import settings

from config.settings import get_batch_job_stt_models
from jobs.diarization_run import (
    known_speaker_reference_audio,
)
from jobs.fingerprints import job_request_fingerprint_from_fields
from jobs.media import (
    validate_allowed_media_url,
)
from jobs.models import Job
from jobs.payloads import (
    ensure_choice,
    ensure_uuid_string,
    optional_object,
    optional_positive_int,
    optional_string,
    require_non_negative_number,
)
from jobs.transcript_outputs import (
    DEFAULT_TRANSCRIPT_FORMATS,
    TRANSCRIPT_FORMATS,
)
from synthesis.service import (
    AUDIO_OUTPUT_FORMATS,
    MAX_TTS_SPEED,
    MIN_TTS_SPEED,
)
from transcriptions.chapter_windows import ChapterMarkError, parse_chapter_marks
from transcriptions.errors import ApiError
from transcriptions.known_speaker import (
    ANONYMOUS_STRATEGY,
    DIARIZATION_STRATEGIES,
    KNOWN_SPEAKER_NUMBER_OPTIONS,
    KNOWN_SPEAKER_STRATEGY,
    MIN_MIXED_WINDOW_DURATION,
    MIN_MIXED_WINDOW_HOP,
    KnownSpeakerConfigurationError,
    known_speaker_config_from_mapping,
    normalized_speaker_name,
)
from transcriptions.profiles import (
    ProfileError,
    get_transcription_profile,
    normalize_language_hint,
)

DEFAULT_SPEECH_OUTPUT_FORMATS = ("wav",)


@dataclass(frozen=True)
class JobRequest:
    job_type: str
    priority: str
    lane: str
    backend: str
    model: str
    language: str | None
    input_data: dict[str, Any]
    output_formats: list[str]
    diarization: dict[str, Any]
    context: dict[str, Any]
    task_ref: str
    # Named transcription profile; empty for ordinary jobs.
    profile: str = ""
    # Chapter marks of a profile job whose chapter windows are wanted (D-29).
    chapter_marks_ms: list[int] | None = None


def validate_job_request_media_urls(request: JobRequest) -> None:
    if request.job_type != Job.JobType.TRANSCRIBE:
        return
    if request.input_data.get("kind") == "url":
        validate_allowed_media_url(str(request.input_data.get("url") or ""))
    validate_known_speaker_reference_urls(request.diarization)


def parse_job_request(payload: dict[str, Any]) -> JobRequest:
    job_type = ensure_choice(payload.get("job_type"), Job.JobType.values, "job_type")
    # Chapter marks belong to a transcription profile (D-29); any other job type refuses them
    # instead of dropping them.
    if job_type != Job.JobType.TRANSCRIBE and "chapter_marks_ms" in payload:
        raise ApiError("chapter_marks_ms requires a profile.")
    if job_type == Job.JobType.TRANSCRIBE:
        return parse_transcription_job_request(payload)
    if job_type == Job.JobType.SYNTHESIZE:
        return parse_synthesis_job_request(payload)
    raise ApiError(f"Unsupported job_type '{job_type}'.")


def parse_transcription_job_request(payload: dict[str, Any]) -> JobRequest:
    priority, lane, backend = parse_common_job_fields(payload)
    profile = parse_transcription_profile(payload)
    if profile:
        # The profile fixes the engine and model; only "auto" (or no model) is accepted.
        if optional_string(payload.get("model")) not in {None, "auto"}:
            raise ApiError("Profile jobs choose their own model; omit model or use 'auto'.")
        model = "auto"
        if payload.get("language") is not None:
            raise ApiError("Profile jobs take language_hint instead of language.")
        try:
            language = normalize_language_hint(optional_string(payload.get("language_hint")))
        except ProfileError as exc:
            raise ApiError(str(exc)) from exc
        try:
            chapter_marks_ms = parse_chapter_marks(payload.get("chapter_marks_ms"))
        except ChapterMarkError as exc:
            raise ApiError(str(exc)) from exc
    else:
        if payload.get("language_hint") is not None:
            raise ApiError("language_hint requires a profile.")
        if payload.get("chapter_marks_ms") is not None:
            raise ApiError("chapter_marks_ms requires a profile.")
        model = ensure_transcription_model(payload.get("model", "auto"))
        language = optional_string(payload.get("language"))
        chapter_marks_ms = None

    input_data = optional_object(payload.get("input"), "input")
    input_kind = optional_string(input_data.get("kind"))
    if input_kind == "url":
        source_url = optional_string(input_data.get("url"))
        if not source_url:
            raise ApiError("Batch transcription requires input.url.")
        parsed = urlparse(source_url)
        if not parsed.scheme or not parsed.netloc:
            raise ApiError("input.url must be an absolute URL.")
        normalized_input_data = {"kind": "url", "url": source_url}
    elif input_kind == "upload":
        upload_id = optional_string(input_data.get("upload_id"))
        if not upload_id:
            raise ApiError("Batch upload transcription requires input.upload_id.")
        normalized_input_data = {
            "kind": "upload",
            "upload_id": ensure_uuid_string(upload_id, "input.upload_id"),
        }
    else:
        raise ApiError("Transcribe jobs support input.kind=url or input.kind=upload.")

    output_formats = validate_transcription_output_formats(
        optional_object(payload.get("output", {}), "output")
    )
    diarization = parse_diarization_option(payload)
    if profile and diarization.get("enabled"):
        raise ApiError("Profile jobs do not support diarization.")
    context = optional_object(payload.get("context", {}), "context")
    task_ref = optional_string(payload.get("task_ref")) or ""

    return JobRequest(
        job_type=Job.JobType.TRANSCRIBE,
        priority=priority,
        lane=lane,
        backend=backend,
        model=model,
        language=language,
        input_data=normalized_input_data,
        output_formats=output_formats,
        diarization=diarization,
        context=context,
        task_ref=task_ref,
        profile=profile,
        chapter_marks_ms=chapter_marks_ms,
    )


def parse_transcription_profile(payload: dict[str, Any]) -> str:
    profile = optional_string(payload.get("profile"))
    if profile is None:
        return ""
    try:
        return get_transcription_profile(profile).name
    except ProfileError as exc:
        raise ApiError(str(exc)) from exc


def existing_job_matches_request(
    existing: Job,
    request: JobRequest,
) -> bool:
    if existing.job_type != request.job_type:
        return False
    if request.job_type != Job.JobType.TRANSCRIBE:
        return True
    return (
        existing.backend == request.backend
        and existing.model == request.model
        and existing.profile == request.profile
        and (existing.language or None) == request.language
        and existing_transcription_input_matches_request(existing.input_data, request.input_data)
        and sorted(existing.output_data.get("formats", [])) == sorted(request.output_formats)
        and existing.output_data.get("diarization", {"enabled": False}) == request.diarization
        and existing.output_data.get("chapter_marks_ms") == request.chapter_marks_ms
    )


def existing_transcription_input_matches_request(
    existing_input: dict[str, Any],
    request_input: dict[str, Any],
) -> bool:
    existing_kind = existing_input.get("kind")
    request_kind = request_input.get("kind")
    if existing_kind != request_kind:
        return False
    if request_kind == "upload":
        return str(existing_input.get("upload_id") or "") == str(
            request_input.get("upload_id") or ""
        )
    return existing_input == request_input


def job_request_fingerprint(request: JobRequest) -> str:
    return job_request_fingerprint_from_fields(
        job_type=request.job_type,
        backend=request.backend,
        model=request.model,
        language=request.language,
        input_data=request.input_data,
        output_formats=request.output_formats,
        diarization=request.diarization,
        profile=request.profile,
        chapter_marks_ms=request.chapter_marks_ms,
    )


def parse_synthesis_job_request(payload: dict[str, Any]) -> JobRequest:
    priority, lane, backend = parse_common_job_fields(payload)
    model = ensure_synthesis_model(payload.get("model", "auto"))
    language = optional_string(payload.get("language"))
    voice = optional_string(payload.get("voice"))
    speed = validate_speed(payload.get("speed"))

    input_data = optional_object(payload.get("input"), "input")
    input_kind = optional_string(input_data.get("kind"))
    if input_kind != "text":
        raise ApiError("Batch synthesis currently supports only input.kind=text.")
    text = optional_string(input_data.get("text"))
    if not text:
        raise ApiError("Batch synthesis requires input.text.")
    if len(text) > settings.VOXHELM_TTS_MAX_INPUT_CHARS:
        raise ApiError(
            "input.text exceeded the configured "
            f"{settings.VOXHELM_TTS_MAX_INPUT_CHARS} character limit."
        )

    output = optional_object(payload.get("output", {}), "output")
    output_formats = validate_speech_output_formats(output)
    context = optional_object(payload.get("context", {}), "context")
    task_ref = optional_string(payload.get("task_ref")) or ""

    synthesis_input = {
        "kind": "text",
        "text": text,
        "speed": speed,
    }
    if voice:
        synthesis_input["voice"] = voice

    return JobRequest(
        job_type=Job.JobType.SYNTHESIZE,
        priority=priority,
        lane=lane,
        backend=backend,
        model=model,
        language=language,
        input_data=synthesis_input,
        output_formats=output_formats,
        diarization={"enabled": False},
        context=context,
        task_ref=task_ref,
    )


def parse_common_job_fields(payload: dict[str, Any]) -> tuple[str, str, str]:
    priority = ensure_choice(
        payload.get("priority", Job.Priority.NORMAL),
        Job.Priority.values,
        "priority",
    )
    lane = ensure_choice(payload.get("lane", Job.Lane.BATCH), Job.Lane.values, "lane")
    if lane != Job.Lane.BATCH:
        raise ApiError("Only the batch lane is supported in this slice.")

    backend = optional_string(payload.get("backend")) or "auto"
    if backend != "auto":
        raise ApiError("Only backend=auto is supported in this slice.")

    return priority, lane, backend


def validate_transcription_output_formats(output: dict[str, Any]) -> list[str]:
    raw_formats = output.get("formats", list(DEFAULT_TRANSCRIPT_FORMATS))
    if not isinstance(raw_formats, list) or not raw_formats:
        raise ApiError("output.formats must be a non-empty list.")
    output_formats: list[str] = []
    for raw in raw_formats:
        if not isinstance(raw, str):
            raise ApiError("output.formats entries must be strings.")
        normalized = raw.strip().lower()
        if normalized == "webvtt":
            normalized = "vtt"
        if normalized not in TRANSCRIPT_FORMATS:
            raise ApiError("Unsupported output format. Use text, json, vtt, dote, or podlove.")
        if normalized not in output_formats:
            output_formats.append(normalized)
    return output_formats


def parse_diarization_option(payload: dict[str, Any]) -> dict[str, Any]:
    raw_diarization = payload.get("diarization")
    if raw_diarization is None:
        return {"enabled": False}
    diarization = optional_object(raw_diarization, "diarization")
    allowed_keys = {
        "enabled",
        "num_speakers",
        "min_speakers",
        "max_speakers",
        "strategy",
        "known_speakers",
        "known_speaker",
    }
    unknown_keys = sorted(set(diarization) - allowed_keys)
    if unknown_keys:
        raise ApiError(f"Unsupported diarization option: {', '.join(unknown_keys)}.")
    if "enabled" not in diarization:
        raise ApiError("diarization.enabled must be provided when diarization is set.")
    raw_enabled = diarization["enabled"]
    if not isinstance(raw_enabled, bool):
        raise ApiError("diarization.enabled must be a boolean.")

    option_keys = allowed_keys - {"enabled"}
    if not raw_enabled and any(key in diarization for key in option_keys):
        raise ApiError("diarization options require diarization.enabled=true.")

    normalized: dict[str, Any] = {"enabled": raw_enabled}
    if not raw_enabled:
        return normalized

    num_speakers = optional_positive_int(
        diarization.get("num_speakers"),
        "diarization.num_speakers",
    )
    min_speakers = optional_positive_int(
        diarization.get("min_speakers"),
        "diarization.min_speakers",
    )
    max_speakers = optional_positive_int(
        diarization.get("max_speakers"),
        "diarization.max_speakers",
    )
    if num_speakers is not None and (min_speakers is not None or max_speakers is not None):
        raise ApiError(
            "diarization.num_speakers cannot be combined with min_speakers or max_speakers."
        )
    if min_speakers is not None and max_speakers is not None and min_speakers > max_speakers:
        raise ApiError(
            "diarization.min_speakers must be less than or equal to diarization.max_speakers."
        )
    for key, value in (
        ("num_speakers", num_speakers),
        ("min_speakers", min_speakers),
        ("max_speakers", max_speakers),
    ):
        if value is not None:
            normalized[key] = value

    strategy = parse_diarization_strategy(diarization.get("strategy"))
    if strategy == KNOWN_SPEAKER_STRATEGY:
        normalized["strategy"] = KNOWN_SPEAKER_STRATEGY
        normalized["known_speakers"] = parse_known_speakers(diarization.get("known_speakers"))
        known_speaker_config = parse_known_speaker_config(diarization.get("known_speaker"))
        if known_speaker_config:
            normalized["known_speaker"] = known_speaker_config
    elif "known_speakers" in diarization or "known_speaker" in diarization:
        raise ApiError(
            "diarization.known_speakers and diarization.known_speaker require "
            f"strategy={KNOWN_SPEAKER_STRATEGY}."
        )
    return normalized


def parse_diarization_strategy(value: object) -> str:
    if value is None:
        return ANONYMOUS_STRATEGY
    if not isinstance(value, str):
        raise ApiError("diarization.strategy must be a string.")
    normalized = value.strip()
    if normalized not in DIARIZATION_STRATEGIES:
        accepted = ", ".join(sorted(DIARIZATION_STRATEGIES))
        raise ApiError(f"Unsupported diarization.strategy. Accepted values: {accepted}.")
    return normalized


def parse_known_speakers(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise ApiError(
            "diarization.known_speakers must be a non-empty list when "
            f"strategy={KNOWN_SPEAKER_STRATEGY}."
        )
    known_speakers: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_names: set[str] = set()
    for raw_speaker in value:
        speaker = optional_object(raw_speaker, "diarization.known_speakers[]")
        speaker_id = optional_string(speaker.get("id"))
        if not speaker_id:
            raise ApiError("Each diarization.known_speakers entry requires a non-empty id.")
        if speaker_id in seen_ids:
            raise ApiError(f"Duplicate diarization.known_speakers id '{speaker_id}'.")
        seen_ids.add(speaker_id)
        name = optional_string(speaker.get("name"))
        if not name:
            raise ApiError("Each diarization.known_speakers entry requires a non-empty name.")
        normalized_name = normalized_speaker_name(name)
        if normalized_name in seen_names:
            raise ApiError("Duplicate normalized diarization.known_speakers name.")
        seen_names.add(normalized_name)
        references = parse_known_speaker_references(speaker.get("references"))
        known_speakers.append({"id": speaker_id, "name": name, "references": references})
    return known_speakers


def parse_known_speaker_references(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise ApiError(
            "Each diarization.known_speakers entry requires a non-empty references list."
        )
    references: list[dict[str, Any]] = []
    for raw_reference in value:
        reference = optional_object(raw_reference, "diarization.known_speakers[].references[]")
        kind = optional_string(reference.get("kind"))
        if kind not in {"clip_artifact", "source_range"}:
            raise ApiError("diarization reference kind must be 'clip_artifact' or 'source_range'.")
        audio = parse_reference_audio(reference.get("audio"))
        normalized: dict[str, Any] = {"kind": kind, "audio": audio}
        if kind == "source_range":
            start = require_non_negative_number(reference.get("start"), "reference.start")
            end = require_non_negative_number(reference.get("end"), "reference.end")
            if start >= end:
                raise ApiError("A source_range reference needs start before end.")
            normalized["start"] = start
            normalized["end"] = end
        references.append(normalized)
    return references


def parse_reference_audio(value: object) -> dict[str, Any]:
    audio = optional_object(value, "diarization.known_speakers[].references[].audio")
    kind = optional_string(audio.get("kind"))
    if kind == "url":
        url = optional_string(audio.get("url"))
        if not url:
            raise ApiError("A url reference audio requires audio.url.")
        parsed = urlparse(url)
        if not parsed.scheme or not parsed.netloc:
            raise ApiError("reference audio.url must be an absolute URL.")
        return {"kind": "url", "url": url}
    if kind == "upload":
        # Uploaded reference clips would need signed private delivery that neither the
        # local executor nor remote workers implement. Reject them at submission so a
        # job never spends its STT run before failing on the reference.
        raise ApiError(
            "Uploaded known-speaker reference audio is not supported; use url reference "
            "audio, e.g. source ranges into allowlisted audio."
        )
    raise ApiError("reference audio.kind must be 'url'.")


def validate_known_speaker_reference_urls(diarization: Mapping[str, Any]) -> None:
    for audio in known_speaker_reference_audio(diarization):
        if audio.get("kind") == "url":
            validate_allowed_media_url(str(audio.get("url") or ""))


def parse_known_speaker_config(value: object) -> dict[str, Any]:
    if value is None:
        return {}
    config = optional_object(value, "diarization.known_speaker")
    allowed_keys = {"embedding_model", *KNOWN_SPEAKER_NUMBER_OPTIONS}
    unknown_keys = sorted(set(config) - allowed_keys)
    if unknown_keys:
        raise ApiError(f"Unsupported diarization.known_speaker option: {', '.join(unknown_keys)}.")
    normalized: dict[str, Any] = {}
    embedding_model = optional_string(config.get("embedding_model"))
    if embedding_model:
        normalized["embedding_model"] = embedding_model
    for key in KNOWN_SPEAKER_NUMBER_OPTIONS:
        if key in config:
            normalized[key] = require_non_negative_number(
                config.get(key), f"diarization.known_speaker.{key}"
            )
    duration = normalized.get("mixed_window_duration")
    if duration is not None and 0 < duration < MIN_MIXED_WINDOW_DURATION:
        raise ApiError(
            "diarization.known_speaker.mixed_window_duration must be 0 (off) or at least "
            f"{MIN_MIXED_WINDOW_DURATION}."
        )
    resegment_hop = normalized.get("resegment_hop")
    if resegment_hop is not None and 0 < resegment_hop < MIN_MIXED_WINDOW_HOP:
        raise ApiError(
            "diarization.known_speaker.resegment_hop must be 0 (off) or at least "
            f"{MIN_MIXED_WINDOW_HOP}."
        )
    hop = normalized.get("mixed_window_hop")
    if hop is not None and hop < MIN_MIXED_WINDOW_HOP:
        raise ApiError(
            f"diarization.known_speaker.mixed_window_hop must be at least {MIN_MIXED_WINDOW_HOP}."
        )
    try:
        known_speaker_config_from_mapping(normalized)
    except KnownSpeakerConfigurationError as exc:
        raise ApiError(f"diarization.known_speaker.{exc}") from exc
    return normalized


def validate_speech_output_formats(output: dict[str, Any]) -> list[str]:
    raw_formats = output.get("formats", list(DEFAULT_SPEECH_OUTPUT_FORMATS))
    if not isinstance(raw_formats, list) or not raw_formats:
        raise ApiError("output.formats must be a non-empty list.")
    output_formats: list[str] = []
    for raw in raw_formats:
        if not isinstance(raw, str):
            raise ApiError("output.formats entries must be strings.")
        normalized = raw.strip().lower()
        if normalized not in AUDIO_OUTPUT_FORMATS:
            accepted = ", ".join(sorted(AUDIO_OUTPUT_FORMATS))
            raise ApiError(f"Unsupported output format. Use one of: {accepted}.")
        if normalized not in output_formats:
            output_formats.append(normalized)
    return output_formats


def ensure_transcription_model(value: object) -> str:
    if not isinstance(value, str):
        raise ApiError("model must be a string.")
    normalized = value.strip()
    accepted_models = get_batch_job_stt_models()
    if normalized not in accepted_models:
        accepted = ", ".join(sorted(accepted_models))
        raise ApiError(f"Unsupported model '{normalized}'. Accepted values: {accepted}.")
    return normalized


def ensure_synthesis_model(value: object) -> str:
    if not isinstance(value, str):
        raise ApiError("model must be a string.")
    normalized = value.strip()
    if normalized not in settings.VOXHELM_ACCEPTED_SPEECH_MODELS:
        accepted = ", ".join(sorted(settings.VOXHELM_ACCEPTED_SPEECH_MODELS))
        raise ApiError(f"Unsupported model '{normalized}'. Accepted values: {accepted}.")
    return normalized


def validate_speed(value: object) -> float:
    if value is None:
        return 1.0
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ApiError("speed must be a number.")
    try:
        normalized = float(value)
    except OverflowError, ValueError:
        raise ApiError("speed must be a finite number.") from None
    if not MIN_TTS_SPEED <= normalized <= MAX_TTS_SPEED:
        raise ApiError(f"speed must be between {MIN_TTS_SPEED} and {MAX_TTS_SPEED}.")
    return normalized
