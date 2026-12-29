"""Checks a worker's completion before anything of it is stored.

The manifest has to match the job and the attempt's own objects; the metadata is reduced
to known fields, because a worker is not trusted with what producers see.
"""

from __future__ import annotations

import math
import time
from pathlib import PurePosixPath
from sys import float_info
from typing import Any

from jobs.artifacts import get_artifact_store_for_identity, is_transient_store_error
from jobs.diarization_run import (
    diarization_enabled,
    diarization_strategy,
    public_diarization_payload,
)
from jobs.models import Job, JobArtifact
from jobs.payloads import optional_object, require_storable_text, require_string
from jobs.remote_leases import leased_artifact_prefix, leased_artifact_store_backend
from jobs.retention import PRUNABLE_ARTIFACT_KINDS
from jobs.transcript_outputs import (
    CHAPTER_WINDOWS_ARTIFACT,
    DEFAULT_TRANSCRIPT_FORMATS,
    PUBLISHED_ARTIFACTS,
    TRANSCRIPT_ARTIFACTS,
    WORDS_ARTIFACT,
)
from transcriptions import windows
from transcriptions.chapter_windows import expected_chapter_windows_identity
from transcriptions.diarization_report import SPEAKER_LABEL_RE, sanitize_diarization_report
from transcriptions.errors import ApiError
from transcriptions.known_speakers.config import KNOWN_SPEAKER_STRATEGY
from transcriptions.profiles import TranscriptionProfile, get_transcription_profile

UNPUBLISHED_ARTIFACT_KINDS: set[str] = {JobArtifact.Kind.SOURCE, JobArtifact.Kind.EXTRACTED_AUDIO}
SIDECAR_LABELS: dict[str, str] = {
    JobArtifact.Kind.TRANSCRIPT_SPEAKERS: "Speaker sidecar",
    JobArtifact.Kind.WORDS: "Words",
    JobArtifact.Kind.CHAPTER_WINDOWS: "Chapter window",
}
REMOTE_RESULT_METADATA_STRING_KEYS: set[str] = {
    "backend",
    "requested_model",
    "model",
    "language",
    "source_name",
    "source_content_type",
}
REMOTE_RESULT_METADATA_NUMBER_KEYS: set[str] = {
    "duration_seconds",
    "processing_seconds",
    # Set by whisper.cpp runs (transcriptions/coverage.py).
    "media_duration_seconds",
    "covered_seconds",
}
REMOTE_METADATA_STRING_MAX_LENGTH = 256
REMOTE_METADATA_INTEGER_MAX = int(float_info.max)
PROFILE_IDENTITY_STRING_KEYS: set[str] = {
    "profile",
    "backend",
    "model",
    "model_repo",
    "model_revision",
    "model_sha256",
    "cli",
    "cli_version",
    "mlx_version",
}
PROFILE_SETTINGS_KEYS: set[str] = {
    "chunk_seconds",
    "overlap_seconds",
    "local_attention",
    "max_sentence_seconds",
    "decoding",
    "precision",
}
KNOWN_SPEAKER_SUMMARY_STRING_KEYS: set[str] = {
    "strategy",
    "embedding_model",
    "embedding_version",
    "episode_voiceprint_skipped",
}
KNOWN_SPEAKER_SUMMARY_INTEGER_KEYS: set[str] = {
    "segment_count",
    "confident_segment_count",
    "uncertain_segment_count",
    "mixed_segment_count",
    "turn_corroborated_segment_count",
    "resegmented_segment_count",
    "speaker_track_segment_count",
    "episode_voiceprint_segment_count",
    "episode_voiceprint_relabelled_count",
}
KNOWN_SPEAKER_SUMMARY_NUMBER_KEYS: set[str] = {
    "min_segment_duration",
    "auto_accept_margin",
    "min_top_similarity",
    "mixed_window_duration",
    "mixed_window_hop",
    "mixed_window_margin",
    "mixed_window_min_similarity",
    "turn_corroborated_min_similarity",
    "resegment_hop",
    "speaker_track_hop",
    "short_segment_margin",
    "margin_median",
}
SUMMARY_STRING_MAX_LENGTH = 256
# A completion manifest names at most a handful of artifacts; the cap bounds the
# per-artifact validation and store stat() calls before any of them run.
REMOTE_ARTIFACT_MANIFEST_LIMIT = 32
# Cumulative wall time for the per-artifact store checks of one completion. Checked
# before every object request; a single request is bounded by the store client's own
# timeouts (filesystem: none needed; S3: the client's connect/read timeouts).
REMOTE_ARTIFACT_VERIFY_BUDGET_SECONDS = 30.0
# JobArtifact column limits; PositiveBigIntegerField is a signed 64-bit column.
ARTIFACT_FIELD_MAX_LENGTHS = {"name": 255, "storage_key": 512, "content_type": 255}
ARTIFACT_SIZE_BYTES_MAX = 2**63 - 1


def validate_remote_artifacts(
    *,
    job: Job,
    artifacts: object,
    verify_objects: bool = True,
) -> list[dict[str, Any]]:
    if not isinstance(artifacts, list) or not artifacts:
        raise ApiError("artifacts must be a non-empty list.")
    if len(artifacts) > REMOTE_ARTIFACT_MANIFEST_LIMIT:
        raise ApiError(f"artifacts must list at most {REMOTE_ARTIFACT_MANIFEST_LIMIT} entries.")
    normalized = [normalize_remote_artifact(job=job, value=value) for value in artifacts]
    names = [artifact["name"] for artifact in normalized]
    if len(names) != len(set(names)):
        raise ApiError("Artifact names must be unique per job.")
    # Filesystem stores resolve "a//b" and "a/./b" to the same object as "a/b";
    # two rows sharing one object would let cleanup of one delete the other.
    storage_paths = [str(PurePosixPath(artifact["storage_key"])) for artifact in normalized]
    if len(storage_paths) != len(set(storage_paths)):
        raise ApiError("Artifact storage_key values must be unique per job.")
    if not any(artifact["kind"] == JobArtifact.Kind.SOURCE for artifact in normalized):
        raise ApiError("Remote completions must include a source artifact.")

    requested_formats = set(job.output_data.get("formats", list(DEFAULT_TRANSCRIPT_FORMATS)))
    kinds = {artifact["kind"] for artifact in normalized}
    transcript_formats = {
        artifact.format for artifact in TRANSCRIPT_ARTIFACTS.values() if artifact.kind in kinds
    }
    missing_formats = sorted(requested_formats - transcript_formats)
    extra_formats = sorted(transcript_formats - requested_formats)
    if missing_formats:
        raise ApiError(f"Missing transcript artifact format(s): {', '.join(missing_formats)}.")
    if extra_formats:
        raise ApiError(f"Unexpected transcript artifact format(s): {', '.join(extra_formats)}.")

    has_words = JobArtifact.Kind.WORDS in kinds
    if job.profile and not has_words:
        raise ApiError(f"Profile jobs must include {WORDS_ARTIFACT.name}.")
    if has_words and not job.profile:
        raise ApiError("Words artifacts are only allowed for profile jobs.")
    has_chapter_windows = JobArtifact.Kind.CHAPTER_WINDOWS in kinds
    wants_chapter_windows = bool(job.profile and (job.output_data or {}).get("chapter_marks_ms"))
    if wants_chapter_windows and not has_chapter_windows:
        raise ApiError(f"Jobs with chapter marks must include {CHAPTER_WINDOWS_ARTIFACT.name}.")
    if has_chapter_windows and not wants_chapter_windows:
        raise ApiError("Chapter window artifacts are only allowed for jobs with chapter marks.")
    has_speaker_sidecar = JobArtifact.Kind.TRANSCRIPT_SPEAKERS in kinds
    if diarization_strategy(job.diarization_option) == KNOWN_SPEAKER_STRATEGY:
        if not has_speaker_sidecar:
            raise ApiError("Known-speaker jobs must include transcript.speakers.json.")
    elif has_speaker_sidecar:
        raise ApiError("Speaker sidecar artifacts are only allowed for known-speaker jobs.")
    if verify_objects:
        verify_remote_artifact_objects(normalized, store_identity=job.leased_artifact_store)
    return sorted(normalized, key=lambda artifact: artifact["name"])


def normalize_remote_artifact(*, job: Job, value: object) -> dict[str, Any]:
    artifact = optional_object(value, "artifacts[]")
    name = require_artifact_field(artifact.get("name"), "name")
    if "/" in name or name in {".", ".."}:
        raise ApiError("Artifact names must be simple file names.")
    kind = require_string(artifact.get("kind"), "artifacts[].kind")
    if kind not in JobArtifact.Kind.values:
        raise ApiError(f"Unsupported artifact kind '{kind}'.")
    format_name = require_string(artifact.get("format"), "artifacts[].format")
    expected = PUBLISHED_ARTIFACTS.get(kind)
    if expected is not None:
        if (name, format_name) != (expected.name, expected.format):
            if kind in SIDECAR_LABELS:
                raise ApiError(f"{SIDECAR_LABELS[kind]} artifact must be {expected.name}.")
            raise ApiError(f"Artifact {name} does not match its transcript format.")
    elif format_name in TRANSCRIPT_ARTIFACTS:
        raise ApiError(f"Artifact format '{format_name}' does not match kind '{kind}'.")
    elif kind not in UNPUBLISHED_ARTIFACT_KINDS:
        raise ApiError(f"Unsupported remote artifact kind '{kind}'.")

    storage_backend = require_string(artifact.get("storage_backend"), "artifacts[].storage_backend")
    if storage_backend != leased_artifact_store_backend(job):
        raise ApiError("Artifact storage_backend does not match Voxhelm configuration.")
    storage_key = require_artifact_field(artifact.get("storage_key"), "storage_key")
    prefix = leased_artifact_prefix(job)
    if not storage_key_is_under_attempt_prefix(storage_key, prefix=prefix):
        raise ApiError("Artifact storage_key must be under the claimed attempt prefix.")
    content_type = require_artifact_field(artifact.get("content_type"), "content_type")
    if expected is not None and content_type != expected.content_type:
        raise ApiError(f"Artifact {name} content_type must be {expected.content_type}.")
    size_bytes = artifact.get("size_bytes")
    if (
        not isinstance(size_bytes, int)
        or isinstance(size_bytes, bool)
        or not 0 <= size_bytes <= ARTIFACT_SIZE_BYTES_MAX
    ):
        raise ApiError("artifacts[].size_bytes must be a non-negative 64-bit integer.")
    exposed = artifact.get("exposed")
    if not isinstance(exposed, bool):
        raise ApiError("artifacts[].exposed must be a boolean.")
    if expected is None and exposed:
        raise ApiError("Source and extracted-audio artifacts must not be exposed.")
    if expected is not None and not exposed:
        if kind in SIDECAR_LABELS:
            raise ApiError(f"{SIDECAR_LABELS[kind]} artifact must be exposed to the producer.")
        raise ApiError("Requested transcript artifacts must be exposed.")
    return {
        "name": name,
        "kind": kind,
        "format": format_name,
        "storage_backend": storage_backend,
        "storage_key": storage_key,
        "storage_identity": job.leased_artifact_store,
        "content_type": content_type,
        "size_bytes": size_bytes,
        "exposed": exposed,
    }


def require_artifact_field(value: object, field: str) -> str:
    """A non-empty artifact string that fits its JobArtifact column."""
    text = require_string(value, f"artifacts[].{field}")
    if len(text) > ARTIFACT_FIELD_MAX_LENGTHS[field]:
        raise ApiError(
            f"artifacts[].{field} must be at most {ARTIFACT_FIELD_MAX_LENGTHS[field]} characters."
        )
    require_storable_text(text, f"artifacts[].{field}")
    return text


def verify_remote_artifact_objects(
    artifacts: list[dict[str, Any]],
    *,
    store_identity: dict[str, Any],
) -> None:
    try:
        store = get_artifact_store_for_identity(store_identity)
    except RuntimeError as exc:
        raise ApiError(f"Artifact store is not configured: {exc}") from exc
    deadline = time.monotonic() + REMOTE_ARTIFACT_VERIFY_BUDGET_SECONDS

    def check_deadline() -> None:
        if time.monotonic() >= deadline:
            raise ApiError(
                "Artifact verification exceeded its "
                f"{REMOTE_ARTIFACT_VERIFY_BUDGET_SECONDS:g} second budget.",
                status=503,
                error_type="server_error",
            )

    for artifact in artifacts:
        check_deadline()
        try:
            stored = store.stat(key=artifact["storage_key"])
        except Exception as exc:
            if is_transient_store_error(exc):
                # The worker retries a 503 with its finished result; a 400 discards it.
                raise ApiError(
                    "The artifact store is temporarily unavailable.",
                    status=503,
                    error_type="server_error",
                ) from exc
            raise ApiError(
                f"Artifact object '{artifact['name']}' is not available in the artifact store."
            ) from exc
        check_deadline()
        if stored.size_bytes != artifact["size_bytes"]:
            raise ApiError(
                f"Artifact object '{artifact['name']}' size_bytes does not match the manifest."
            )


def normalize_remote_result_metadata(
    *,
    job: Job,
    worker_id: str,
    result_metadata: dict[str, Any],
    use_stored_source_metadata: bool = False,
) -> dict[str, Any]:
    metadata = sanitize_remote_result_metadata(result_metadata)
    metadata["requested_model"] = job.model or "auto"
    clear_source_metadata(metadata)
    if use_stored_source_metadata:
        metadata.update(stored_remote_source_metadata(job))
    else:
        metadata.update(remote_source_metadata(job))
    if diarization_enabled(job.diarization_option):
        sanitized_diarization = public_diarization_payload(job.diarization_option)
        raw_diarization = result_metadata.get("diarization")
        sanitized_diarization |= sanitize_diarization_report(raw_diarization)
        if diarization_strategy(job.diarization_option) == KNOWN_SPEAKER_STRATEGY:
            if not isinstance(raw_diarization, dict) or not isinstance(
                raw_diarization.get("known_speaker_summary"),
                dict,
            ):
                raise ApiError(
                    "Known-speaker jobs must include result_metadata.diarization."
                    "known_speaker_summary."
                )
            sanitized_diarization["known_speaker_summary"] = sanitize_known_speaker_summary(
                raw_diarization["known_speaker_summary"],
                job=job,
            )
        metadata["diarization"] = sanitized_diarization
    if job.profile:
        metadata["profile"] = sanitize_profile_identity(result_metadata.get("profile"), job=job)
        marks = (job.output_data or {}).get("chapter_marks_ms")
        if marks:
            metadata["chapter_windows"] = sanitize_chapter_windows_metadata(
                result_metadata.get("chapter_windows"), marks=marks
            )
    metadata["worker_id"] = worker_id
    metadata["attempt"] = job.attempt_count
    metadata["execution_mode"] = Job.ExecutionMode.REMOTE_PULL
    return metadata


def sanitize_profile_identity(value: object, *, job: Job) -> dict[str, Any]:
    """The worker's recorded engine identity for a profile job, reduced to known fields."""
    if not isinstance(value, dict) or value.get("profile") != job.profile:
        raise ApiError("Profile jobs must include result_metadata.profile for their profile.")
    identity: dict[str, Any] = {}
    for key in sorted(PROFILE_IDENTITY_STRING_KEYS):
        raw = value.get(key)
        sanitized = safe_worker_metadata_string(raw) if raw else ""
        identity[key] = sanitized or ""
    raw_settings = value.get("settings")
    if not isinstance(raw_settings, dict):
        raise ApiError("result_metadata.profile.settings must be an object.")
    settings_record: dict[str, Any] = {}
    for key in sorted(PROFILE_SETTINGS_KEYS):
        raw = raw_settings.get(key)
        if isinstance(raw, bool) or raw is None:
            settings_record[key] = raw
        elif isinstance(raw, (int, float)):
            settings_record[key] = safe_worker_metadata_number(raw)
        else:
            settings_record[key] = safe_worker_metadata_string(raw)
    identity["settings"] = settings_record
    identity["drift"] = sanitize_drift_identity(
        value.get("drift"), profile=get_transcription_profile(job.profile)
    )
    identity["language_hint"] = job.language or None
    return identity


def sanitize_drift_identity(value: object, *, profile: TranscriptionProfile) -> dict[str, Any]:
    """The worker's drift check identity, which must be this control plane's own.

    The rule (thresholds, function-word lists, acceptance) and the retry engine (model,
    its SHA-256 and the decoding settings) must equal the profile's; only the worker's
    ``whisper-cli`` version is taken from it. Anything else means the worker ran another
    drift check, and the completion is refused.
    """
    expected_rule = profile.drift.record()
    if (
        not isinstance(value, dict)
        or {key: value.get(key) for key in expected_rule} != expected_rule
    ):
        raise ApiError("result_metadata.profile.drift does not match the profile's drift check.")
    retry = value.get("retry")
    expected_retry = {
        "engine": windows.WINDOW_ENGINE,
        "cli": windows.WINDOW_CLI,
        "model": windows.WINDOW_MODEL_NAME,
        "model_sha256": windows.WINDOW_MODEL_SHA256,
        "settings": windows.WINDOW_SETTINGS.record(),
    }
    if (
        not isinstance(retry, dict)
        or {key: retry.get(key) for key in expected_retry} != expected_retry
    ):
        raise ApiError(
            "result_metadata.profile.drift.retry does not match the pinned window model."
        )
    raw_version = retry.get("cli_version")
    cli_version = (safe_worker_metadata_string(raw_version) if raw_version else "") or ""
    return {
        **expected_rule,
        "retry": {
            "engine": windows.WINDOW_ENGINE,
            "cli": windows.WINDOW_CLI,
            "cli_version": cli_version,
            "model": windows.WINDOW_MODEL_NAME,
            "model_sha256": windows.WINDOW_MODEL_SHA256,
            "settings": windows.WINDOW_SETTINGS.record(),
        },
    }


def sanitize_chapter_windows_metadata(value: object, *, marks: list[int]) -> dict[str, Any]:
    """The worker's chapter window record (D-29), which must name this control plane's rule.

    The rule, engine, model, its SHA-256 and every clip and decoding setting must equal
    the pinned ones; only the worker's ``whisper-cli`` version is taken from it. One
    window per mark, at most that many transcribed, and a non-negative time.
    """
    if not isinstance(value, dict):
        raise ApiError("Jobs with chapter marks must include result_metadata.chapter_windows.")
    identity = value.get("identity")
    expected = expected_chapter_windows_identity()
    if not isinstance(identity, dict) or {key: identity.get(key) for key in expected} != expected:
        raise ApiError(
            "result_metadata.chapter_windows.identity does not match the pinned chapter windows."
        )
    count, ok = value.get("windows"), value.get("ok")
    seconds = safe_worker_metadata_number(value.get("seconds"))
    if (
        isinstance(count, bool)
        or not isinstance(count, int)
        or count != len(marks)
        or isinstance(ok, bool)
        or not isinstance(ok, int)
        or not 0 <= ok <= count
        or seconds is None
    ):
        raise ApiError("result_metadata.chapter_windows must count one window per chapter mark.")
    raw_version = identity.get("cli_version")
    cli_version = (safe_worker_metadata_string(raw_version) if raw_version else "") or ""
    return {
        "identity": {
            "rule": expected["rule"],
            "engine": expected["engine"],
            "cli": expected["cli"],
            "cli_version": cli_version,
            "model": expected["model"],
            "model_sha256": expected["model_sha256"],
            "settings": expected["settings"],
        },
        "windows": count,
        "ok": ok,
        "seconds": seconds,
    }


def clear_source_metadata(metadata: dict[str, Any]) -> None:
    for key in ("source_kind", "source_url", "source_name", "source_content_type"):
        metadata.pop(key, None)


def sanitize_remote_result_metadata(result_metadata: dict[str, Any]) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    for key in REMOTE_RESULT_METADATA_STRING_KEYS:
        sanitized = safe_worker_metadata_string(result_metadata.get(key))
        if sanitized is not None:
            metadata[key] = sanitized
    for key in REMOTE_RESULT_METADATA_NUMBER_KEYS:
        sanitized_number = safe_worker_metadata_number(result_metadata.get(key))
        if sanitized_number is not None:
            metadata[key] = sanitized_number
    return metadata


def safe_worker_metadata_string(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    if (
        not normalized
        or is_url_like_metadata_string(normalized)
        or len(normalized) > REMOTE_METADATA_STRING_MAX_LENGTH
    ):
        return None
    return normalized


def safe_worker_metadata_number(value: object) -> int | float | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if 0 <= value <= REMOTE_METADATA_INTEGER_MAX else None
    if value < 0 or not math.isfinite(value):
        return None
    return value


def sanitize_known_speaker_summary(value: dict[str, Any], *, job: Job) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key in KNOWN_SPEAKER_SUMMARY_STRING_KEYS:
        sanitized = safe_summary_string(value.get(key))
        if sanitized is not None:
            summary[key] = sanitized
    for key in KNOWN_SPEAKER_SUMMARY_INTEGER_KEYS:
        raw = value.get(key)
        if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
            summary[key] = raw
    for key in KNOWN_SPEAKER_SUMMARY_NUMBER_KEYS:
        raw = value.get(key)
        sanitized_number = safe_worker_metadata_number(raw)
        if sanitized_number is not None:
            summary[key] = sanitized_number

    if "episode_voiceprint_skipped" in value:
        skipped = value["episode_voiceprint_skipped"]
        if skipped in (None, "disabled", "no_raw_turns", "unresolved_label", "too_few_centroids"):
            summary["episode_voiceprint_skipped"] = skipped
        else:
            summary.pop("episode_voiceprint_skipped", None)

    raw_known_speakers = value.get("known_speakers")
    allowed_speaker_names = configured_known_speaker_names(job)
    if isinstance(raw_known_speakers, list):
        known_speakers = [
            speaker.strip()
            for speaker in raw_known_speakers
            if (
                isinstance(speaker, str)
                and speaker.strip()
                and speaker.strip() in allowed_speaker_names
            )
        ]
        if known_speakers:
            summary["known_speakers"] = known_speakers

    raw_distribution = value.get("confident_speaker_distribution")
    if isinstance(raw_distribution, dict):
        distribution = {
            speaker.strip(): count
            for speaker, count in raw_distribution.items()
            if (
                isinstance(speaker, str)
                and speaker.strip()
                and speaker.strip() in allowed_speaker_names
                and isinstance(count, int)
                and not isinstance(count, bool)
                and count >= 0
            )
        }
        if distribution:
            summary["confident_speaker_distribution"] = distribution

    raw_turns_available = value.get("raw_diarization_available")
    if isinstance(raw_turns_available, bool):
        summary["raw_diarization_available"] = raw_turns_available

    raw_labels = sanitize_raw_diarization_labels(
        value.get("raw_diarization_labels"), allowed_speaker_names=allowed_speaker_names
    )
    if raw_labels is not None:
        summary["raw_diarization_labels"] = raw_labels
    return summary


def sanitize_raw_diarization_labels(
    value: object, *, allowed_speaker_names: set[str]
) -> dict[str, dict[str, Any]] | None:
    """Keep ``"Speaker N"`` labels with finite seconds and a configured speaker or null.

    A label tied to a name that is not a configured known speaker is dropped
    as a whole, so a consumer never mistakes it for a label nobody is tied to.
    """
    if not isinstance(value, dict):
        return None
    labels: dict[str, dict[str, Any]] = {}
    for label, entry in value.items():
        if not (
            isinstance(label, str) and SPEAKER_LABEL_RE.fullmatch(label) and isinstance(entry, dict)
        ):
            continue
        seconds = safe_worker_metadata_number(entry.get("seconds"))
        speaker = entry.get("speaker")
        if seconds is None:
            continue
        if speaker is not None:
            if not isinstance(speaker, str) or speaker.strip() not in allowed_speaker_names:
                continue
            speaker = speaker.strip()
        labels[label] = {"speaker": speaker, "seconds": seconds}
    return labels


def configured_known_speaker_names(job: Job) -> set[str]:
    raw_speakers = job.diarization_option.get("known_speakers")
    if not isinstance(raw_speakers, list):
        return set()
    return {
        speaker["name"].strip()
        for speaker in raw_speakers
        if (
            isinstance(speaker, dict)
            and isinstance(speaker.get("name"), str)
            and speaker["name"].strip()
        )
    }


def safe_summary_string(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    if (
        not normalized
        or is_url_like_metadata_string(normalized)
        or len(normalized) > SUMMARY_STRING_MAX_LENGTH
    ):
        return None
    return normalized


def is_url_like_metadata_string(value: str) -> bool:
    if "://" in value or value.startswith("//"):
        return True
    head = value
    has_url_separator = False
    for separator in ("/", "?", "#"):
        if separator in head:
            has_url_separator = True
            head = head.split(separator, 1)[0]
    return has_url_separator and ("." in head or ":" in head)


def remote_source_metadata(job: Job) -> dict[str, Any]:
    input_kind = str(job.input_data.get("kind") or "")
    if input_kind == "url":
        return {
            "source_kind": "url",
            "source_url": remote_source_url(job),
        }
    if input_kind == "upload":
        metadata: dict[str, Any] = {"source_kind": "upload"}
        filename = job.input_data.get("filename")
        if isinstance(filename, str) and filename:
            metadata["source_name"] = filename
        content_type = job.input_data.get("content_type")
        if isinstance(content_type, str) and content_type:
            metadata["source_content_type"] = content_type
        return metadata
    return {}


def stored_remote_source_metadata(job: Job) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    for key in ("source_kind", "source_url", "source_name", "source_content_type"):
        value = job.result_metadata.get(key)
        if isinstance(value, str):
            metadata[key] = value
    return metadata


def remote_source_url(job: Job) -> str:
    return str(job.input_data.get("url") or "")


def stored_manifest_matches_completion(
    *,
    stored: list[dict[str, Any]],
    submitted: list[dict[str, Any]],
) -> bool:
    """Compare a completion retry with the committed manifest.

    `prune_job_artifacts` may already have removed intermediate artifacts
    (D-09) of the committed completion, so submitted SOURCE/EXTRACTED_AUDIO
    entries that are no longer stored are ignored. Everything still stored must
    match exactly.
    """
    stored_names = {artifact["name"] for artifact in stored}
    expected = [
        artifact
        for artifact in submitted
        if artifact["name"] in stored_names or artifact["kind"] not in PRUNABLE_ARTIFACT_KINDS
    ]
    return stored == expected


def stored_artifact_manifest(job: Job) -> list[dict[str, Any]]:
    return sorted(
        [
            {
                "name": artifact.name,
                "kind": artifact.kind,
                "format": artifact.format,
                "storage_backend": artifact.storage_backend,
                "storage_key": artifact.storage_key,
                "storage_identity": artifact.storage_identity,
                "content_type": artifact.content_type,
                "size_bytes": artifact.size_bytes,
                "exposed": artifact.exposed,
            }
            for artifact in job.artifacts.all()
        ],
        key=lambda artifact: artifact["name"],
    )


def storage_key_is_under_attempt_prefix(storage_key: str, *, prefix: str) -> bool:
    if not storage_key.startswith(prefix):
        return False
    path = PurePosixPath(storage_key)
    if path.is_absolute() or ".." in path.parts:
        return False
    return len(storage_key) > len(prefix)
