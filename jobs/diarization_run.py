"""The ``diarization`` option of a transcription job, and how it is run.

The local executor holds the option in ``Job.output_data``, a remote worker receives the
same object in its claim, so everything here takes the option and not a job. The worker
imports this module before ``django.setup()``: no Django models.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from typing import Any

from jobs.media import download_allowed_media, validate_allowed_media_url
from lane_scheduler import InferenceCancelled
from transcriptions.diarization import (
    Diarization,
    DiarizationParams,
    apply_speaker_labels,
    diarize_audio,
)
from transcriptions.diarization_report import build_diarization_report
from transcriptions.errors import ApiError
from transcriptions.known_speakers.config import (
    ANONYMOUS_STRATEGY,
    KNOWN_SPEAKER_STRATEGY,
    KnownSpeakerConfig,
    KnownSpeakerConfigurationError,
    NoUsableReferenceAudioError,
    known_speaker_config_from_mapping,
    resegmentation_enabled,
)
from transcriptions.known_speakers.embedding_backend import (
    get_known_speaker_backend,
    speaker_models_released,
)
from transcriptions.known_speakers.postprocess import (
    build_speakers_artifact,
    run_known_speaker_postprocess,
)
from transcriptions.known_speakers.samples import (
    REFERENCE_MAX_FRAMES,
    SAMPLE_RATE,
    decode_mono_16k,
    extract_reference_windows,
)
from transcriptions.known_speakers.voiceprints import ReferenceAudio
from transcriptions.types import TranscriptionResult

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class DiarizationOutcome:
    """The labeled transcript, a known-speaker job's sidecar and the metadata fields."""

    result: TranscriptionResult
    speakers: dict[str, Any] | None = None
    report: dict[str, Any] = field(default_factory=dict)

    @property
    def metadata(self) -> dict[str, Any]:
        """What ``result_metadata.diarization`` gets besides the job's option."""
        if self.speakers is None:
            return dict(self.report)
        return {**self.report, "known_speaker_summary": self.speakers["summary"]}


def diarization_enabled(option: Mapping[str, Any]) -> bool:
    return option.get("enabled") is True


def diarization_strategy(option: Mapping[str, Any]) -> str:
    return str(option.get("strategy") or ANONYMOUS_STRATEGY)


def diarization_params(option: Mapping[str, Any]) -> DiarizationParams:
    return DiarizationParams(
        num_speakers=_positive_int_or_none(option.get("num_speakers")),
        min_speakers=_positive_int_or_none(option.get("min_speakers")),
        max_speakers=_positive_int_or_none(option.get("max_speakers")),
    )


def known_speaker_config(option: Mapping[str, Any]) -> KnownSpeakerConfig:
    raw_config = option.get("known_speaker")
    return known_speaker_config_from_mapping(raw_config if isinstance(raw_config, dict) else {})


def wants_word_timestamps(option: Mapping[str, Any]) -> bool:
    """Known-speaker jobs re-cut segments at speaker changes, which needs words."""
    return (
        diarization_enabled(option)
        and diarization_strategy(option) == KNOWN_SPEAKER_STRATEGY
        and resegmentation_enabled(known_speaker_config(option))
    )


def public_diarization_payload(option: Mapping[str, Any]) -> dict[str, Any]:
    """The option as result metadata shows it.

    Only the non-sensitive shape of the references is surfaced, never the private
    reference URLs and ranges the producer sent.
    """
    payload: dict[str, Any] = {"enabled": diarization_enabled(option)}
    for key in ("num_speakers", "min_speakers", "max_speakers"):
        value = _positive_int_or_none(option.get(key))
        if value is not None:
            payload[key] = value
    if diarization_strategy(option) == KNOWN_SPEAKER_STRATEGY:
        payload["strategy"] = KNOWN_SPEAKER_STRATEGY
        if isinstance(option.get("known_speakers"), list):
            payload["known_speakers"] = [
                {
                    "id": speaker.get("id"),
                    "name": speaker.get("name"),
                    "reference_count": len(speaker.get("references", [])),
                }
                for speaker in _objects(option["known_speakers"])
            ]
        known_speaker = option.get("known_speaker")
        if isinstance(known_speaker, dict):
            payload["known_speaker"] = dict(known_speaker)
    return payload


def run_diarization(
    option: Mapping[str, Any],
    *,
    audio_path: Path,
    result: TranscriptionResult,
    references: list[ReferenceAudio],
    cancel_event: Event | None = None,
) -> DiarizationOutcome:
    """Label ``result`` by the option's strategy; known speakers also give the sidecar.

    ``references`` come from ``load_known_speaker_references``. The speaker models are
    released at the end, also after a failure: torch's MPS cache grew with every diarized
    job.
    """
    strategy = diarization_strategy(option)
    with speaker_models_released():
        if strategy == KNOWN_SPEAKER_STRATEGY:
            return _run_known_speaker(
                option,
                audio_path=audio_path,
                result=result,
                references=references,
                cancel_event=cancel_event,
            )
        if strategy == ANONYMOUS_STRATEGY:
            params = diarization_params(option)
            diarization = diarize_audio(audio_path, params)
            return DiarizationOutcome(
                apply_speaker_labels(result, diarization.turns),
                report=build_diarization_report(diarization, params, text=result.text),
            )
    raise KnownSpeakerConfigurationError(f"Unsupported diarization strategy '{strategy}'.")


def _run_known_speaker(
    option: Mapping[str, Any],
    *,
    audio_path: Path,
    result: TranscriptionResult,
    references: list[ReferenceAudio],
    cancel_event: Event | None,
) -> DiarizationOutcome:
    config = known_speaker_config(option)
    backend = get_known_speaker_backend(config.embedding_model)
    job_audio_samples = decode_mono_16k(audio_path)
    diarization = collect_anonymous_turns(option, audio_path)
    outcome = run_known_speaker_postprocess(
        result,
        references=references,
        job_audio_samples=job_audio_samples,
        raw_turns=diarization.turns,
        config=config,
        backend=backend,
        cancel_event=cancel_event,
    )
    return DiarizationOutcome(
        outcome.result,
        speakers=build_speakers_artifact(outcome),
        report=build_diarization_report(
            diarization, diarization_params(option), text=outcome.result.text
        ),
    )


def collect_anonymous_turns(option: Mapping[str, Any], audio_path: Path) -> Diarization:
    """Run anonymous pyannote as a fallback/debug signal; tolerate its failure.

    Known-speaker classification does not depend on these turns, so a diarization
    backend failure must not fail the known-speaker job. The raw labels are kept
    per segment for audit when available.
    """
    try:
        return diarize_audio(audio_path, diarization_params(option))
    except InferenceCancelled:
        raise
    except Exception as exc:  # noqa: BLE001 - pyannote and torch raise plain RuntimeErrors
        LOGGER.warning(
            "Anonymous diarization failed (%s); continuing the known-speaker job without it.",
            type(exc).__name__,
        )
        return Diarization([])


def load_known_speaker_references(
    option: Mapping[str, Any], *, fetched: Mapping[str, Path]
) -> list[ReferenceAudio]:
    """Decode every reference; each source is downloaded once and removed at the end.

    Called before the transcription, so that a dead reference URL fails the job before the
    expensive part. So do references that are all empty, such as ranges after the end of
    the recording. Empty for a job without known speakers. ``fetched`` maps the URL of the
    job's input to its local file, so that references into the same recording do not
    download it again; its files belong to the caller and stay.
    """
    references: list[ReferenceAudio] = []
    downloaded: dict[str, Path] = {}
    try:
        for speaker in _objects(option.get("known_speakers")):
            speaker_id = _required_text(speaker, "id")
            name = _required_text(speaker, "name")
            usable = len(references)
            for reference in _objects(speaker.get("references")):
                source_url = reference_source_url(reference)
                source = fetched.get(source_url) or downloaded.get(source_url)
                if source is None:
                    source = download_allowed_media(source_url=source_url).path
                    downloaded[source_url] = source
                windows = decode_reference_windows(reference, source=source)
                if windows:
                    references.append(
                        ReferenceAudio(speaker_id=speaker_id, name=name, windows=windows)
                    )
            if len(references) == usable:
                LOGGER.warning(
                    "known speaker has no usable reference audio and will not be recognized "
                    "speaker_id=%s",
                    speaker_id,
                )
        if not references and diarization_strategy(option) == KNOWN_SPEAKER_STRATEGY:
            raise NoUsableReferenceAudioError(
                "No known speaker has usable reference audio; source ranges must lie within "
                "the recording."
            )
        return references
    finally:
        for path in downloaded.values():
            path.unlink(missing_ok=True)


def known_speaker_reference_audio(option: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
    """The ``audio`` object of every known-speaker reference, skipping malformed entries."""
    if option.get("strategy") != KNOWN_SPEAKER_STRATEGY:
        return
    for speaker in _objects(option.get("known_speakers")):
        for reference in _objects(speaker.get("references")):
            audio = reference.get("audio")
            if isinstance(audio, dict):
                yield audio


def _objects(value: object) -> list[dict[str, Any]]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def reference_source_url(reference: Mapping[str, Any]) -> str:
    """The reference's allowed URL, checked also when its file is already here."""
    audio = reference.get("audio")
    if not isinstance(audio, dict) or audio.get("kind") != "url":
        # Submission rejects other reference audio; this guards jobs stored before
        # that check existed.
        raise ApiError(
            "Only url-based known-speaker reference audio is supported for execution; "
            "deliver reference clips as source ranges into allowlisted audio."
        )
    source_url = str(audio.get("url") or "").strip()
    validate_allowed_media_url(source_url)
    return source_url


def decode_reference_windows(reference: Mapping[str, Any], *, source: Path) -> list[Any]:
    interval: dict[str, float] = {}
    if reference.get("kind") == "source_range":
        interval = {"start": float(reference["start"]), "end": float(reference["end"])}
    samples = decode_mono_16k(source, max_frames=REFERENCE_MAX_FRAMES, **interval)
    return extract_reference_windows(samples, SAMPLE_RATE)


def _required_text(speaker: Mapping[str, Any], key: str) -> str:
    value = speaker.get(key)
    if not isinstance(value, str) or not value.strip():
        raise KnownSpeakerConfigurationError(
            f"diarization.known_speakers[].{key} must be a non-empty string."
        )
    return value.strip()


def _positive_int_or_none(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None
