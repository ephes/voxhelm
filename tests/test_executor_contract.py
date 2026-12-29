"""One job, two executors: the local task and a remote worker publish the same transcript.

The remote side is the real worker code talking to the real worker API through Django's
test client. Only the engines (whisper.cpp, pyannote) and the network fetch are faked, at
their own classes, so the test does not depend on which module calls them.
"""

from __future__ import annotations

import json
import wave
from pathlib import Path
from typing import Any

import pytest

from jobs import media as media_module
from jobs import remote_worker_cli, worker_capabilities, worker_client
from jobs.models import Job, JobArtifact
from jobs.transcript_outputs import PUBLISHED_ARTIFACTS
from tests.test_ad_analysis_profile import (  # noqa: F401  (fixture)
    parakeet_cli,
    post_job,
    profile_payload,
)
from tests.test_jobs import configure_task_backend
from tests.test_remote_workers import enable_remote_workers, producer_headers, stage_upload
from transcriptions.backends.whispercpp import WhisperCppBackend
from transcriptions.diarization import (
    Diarization,
    DiarizationAudioTooLongError,
    PyannoteDiarizationBackend,
    SpeakerTurn,
)
from transcriptions.errors import ApiError
from transcriptions.known_speakers.embedding_backend import PyannoteEmbeddingBackend
from transcriptions.types import TranscriptionResult, TranscriptionSegment, TranscriptionWord

EPISODE_URL = "https://media.example.com/episode.wav"
ALL_FORMATS = ["podlove", "text", "json", "vtt", "dote"]
MARKS = [1591000, 1701741]


class BridgeClient(worker_client.WorkerClient):
    """The worker's client with Django's test client as its transport."""

    def __init__(self, client: Any) -> None:
        super().__init__(
            config=worker_client.WorkerConfig(
                base_url="http://voxhelm.local",
                worker_id="atlas",
                token="atlas-token",
                hostname="atlas.local",
                heartbeat_interval_seconds=999,
            )
        )
        self.http = client

    def _request(self, method, path, payload, *, stop_event=None):
        del method, stop_event
        response = self.http.post(
            path,
            data=json.dumps(payload, allow_nan=False),
            content_type="application/json",
            HTTP_AUTHORIZATION=f"Bearer {self.config.token}",
        )
        if response.status_code >= 400:
            raise worker_client.WorkerHttpError(
                status=response.status_code, detail=response.content.decode()
            )
        return response.status_code, response.json() if response.content else None


def fake_transcribe(self, audio_path, params) -> TranscriptionResult:
    del self, audio_path
    words = (TranscriptionWord(0.0, 1.0, "Grüße"), TranscriptionWord(1.0, 2.0, "<hier>"))
    return TranscriptionResult(
        text="Grüße <hier> und dort",
        language="de",
        segments=[
            TranscriptionSegment(0, 0.0, 2.0, "Grüße <hier>", words=words),
            TranscriptionSegment(1, 2.0, 4.0, "und dort"),
        ],
        backend_name="whisper.cpp",
        model_name="ggml-large-v3.bin",
    )


@pytest.fixture
def engines(settings, monkeypatch, tmp_path):
    enable_remote_workers(settings)
    settings.VOXHELM_STT_BACKEND = "whispercpp"
    settings.VOXHELM_STT_FALLBACK_BACKEND = ""
    settings.VOXHELM_WHISPERCPP_MODEL = "ggml-large-v3.bin"
    settings.VOXHELM_KNOWN_SPEAKER_STT_BACKEND = ""
    settings.VOXHELM_DIARIZATION_BACKEND = "pyannote"
    settings.VOXHELM_HUGGINGFACE_TOKEN = "synthetic"
    monkeypatch.setattr(WhisperCppBackend, "transcribe", fake_transcribe)
    monkeypatch.setattr(
        PyannoteDiarizationBackend,
        "diarize",
        lambda self, audio_path, params=None: Diarization(
            [SpeakerTurn(0.0, 2.3, "SPEAKER_00"), SpeakerTurn(2.0, 4.0, "SPEAKER_01")],
            exclusive_turns=[
                SpeakerTurn(0.0, 2.1, "SPEAKER_00"),
                SpeakerTurn(2.1, 4.0, "SPEAKER_01"),
            ],
        ),
    )
    monkeypatch.setattr(PyannoteEmbeddingBackend, "embed", lambda self, samples, rate: [1.0, 0.0])
    # Neither whisper.cpp with its model nor pyannote.audio is a test dependency.
    monkeypatch.setattr(worker_capabilities, "whispercpp_runtime_available", lambda: True)
    monkeypatch.setattr(worker_capabilities, "diarization_runtime_available", lambda: True)
    fetches: list[str] = []

    def fetch(*, source_url: str, **kwargs: Any) -> media_module.FetchedUrl:
        path = tmp_path / f"fetched-{len(fetches)}.wav"
        fetches.append(source_url)
        with wave.open(str(path), "wb") as handle:
            handle.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            handle.writeframes(b"\1\0" * 16000 * 4)
        return media_module.FetchedUrl(path, "audio/wav", source_url)

    monkeypatch.setattr(media_module, "fetch_allowed_url_to_tempfile", fetch)
    return fetches


def run_locally(client, settings, payload: dict[str, Any]) -> dict[str, Any]:
    configure_task_backend(settings, "django_tasks.backends.immediate.ImmediateBackend")
    settings.VOXHELM_TRANSCRIPTION_EXECUTION_MODE = "django_tasks"
    response = post_job(client, {**payload, "task_ref": "local"})
    assert response.status_code == 201, response.content
    return response.json()


def run_remotely(client, settings, payload: dict[str, Any]) -> dict[str, Any]:
    settings.VOXHELM_TRANSCRIPTION_EXECUTION_MODE = "remote_pull"
    settings.VOXHELM_ALLOWED_URL_HOSTS = {"media.example.com"}
    settings.VOXHELM_WORKER_TOKENS = {"atlas": "atlas-token"}
    response = post_job(client, {**payload, "task_ref": "remote"})
    assert response.status_code == 201, response.content
    bridge = BridgeClient(client)
    outcome = remote_worker_cli.run_worker_once(
        config=bridge.config, client=bridge, capabilities=worker_capabilities.build_capabilities()
    )
    job_url = f"/v1/jobs/{response.json()['id']}"
    body = client.get(job_url, **producer_headers()).json()
    assert outcome is remote_worker_cli.WorkerOutcome.SUCCEEDED, body
    return body


def run_failing(client, settings, payload: dict[str, Any], *, remote: bool) -> Job:
    """One attempt that fails; the job as it is stored afterwards."""
    if not remote:
        return Job.objects.get(id=run_locally(client, settings, payload)["id"])
    with pytest.raises(AssertionError, match="FAILED"):
        run_remotely(client, settings, payload)
    return Job.objects.get(task_ref="remote")


def published(client, body: dict[str, Any]) -> dict[str, tuple[str, bytes]]:
    """Every exposed artifact by format: its content type and bytes."""
    assert body["state"] == "succeeded", body
    result = {}
    for format_name, url in body["result"]["artifacts"].items():
        response = client.get(url, **producer_headers())
        assert response.status_code == 200
        result[format_name] = (
            response["Content-Type"],
            b"".join(response.streaming_content),
        )
    return result


def stored_artifacts(body: dict[str, Any]) -> set[tuple[str, str, str, str, bool]]:
    return {
        (artifact.name, artifact.kind, artifact.format, artifact.content_type, artifact.exposed)
        for artifact in Job.objects.get(id=body["id"]).artifacts.exclude(kind="source")
    }


def parsed(content_type: str, data: bytes) -> object:
    return json.loads(data) if content_type == "application/json" else data


def known_speaker_option(**overrides: Any) -> dict[str, Any]:
    reference = {
        "kind": "source_range",
        "audio": {"kind": "url", "url": EPISODE_URL},
        "start": 0,
        "end": 2,
    }
    return {
        "enabled": True,
        "strategy": "pyannote_known_speaker",
        "known_speakers": [{"id": "12", "name": "Jörg", "references": [reference]}],
        **overrides,
    }


@pytest.mark.django_db
@pytest.mark.parametrize(
    "diarization",
    [None, {"enabled": True, "num_speakers": 2}, known_speaker_option()],
    ids=["plain", "anonymous", "known-speaker"],
)
def test_both_executors_publish_the_same_artifacts(client, settings, engines, diarization):
    payload = {
        "job_type": "transcribe",
        "input": {"kind": "url", "url": EPISODE_URL},
        "output": {"formats": ALL_FORMATS},
        **({"diarization": diarization} if diarization else {}),
    }
    local = run_locally(client, settings, payload)
    remote = run_remotely(client, settings, payload)

    # The input is fetched once per run, also when a reference points into it.
    assert engines == [EPISODE_URL, EPISODE_URL]
    local_files, remote_files = published(client, local), published(client, remote)
    expected = {*ALL_FORMATS} | (
        {"speakers"} if diarization and "strategy" in diarization else set()
    )
    assert set(local_files) == set(remote_files) == expected
    assert stored_artifacts(local) == stored_artifacts(remote)
    for name in expected:
        assert parsed(*local_files[name]) == parsed(*remote_files[name]), name
    speakers = [cue["speaker"] for cue in json.loads(local_files["podlove"][1])["transcripts"]]
    anonymous = diarization is not None and "strategy" not in diarization
    assert speakers == (["Speaker 1", "Speaker 2"] if anonymous else ["", ""])

    # The JSON files differ only in layout, which each executor keeps.
    document = json.loads(local_files["json"][1])
    assert local_files["json"][1] == json.dumps(document, indent=2).encode()
    document = json.loads(remote_files["json"][1])
    assert (
        remote_files["json"][1]
        == (json.dumps(document, ensure_ascii=False, sort_keys=True) + "\n").encode()
    )
    if "speakers" in expected:
        sidecar = json.loads(local_files["speakers"][1])
        assert local_files["speakers"][1] == json.dumps(sidecar, indent=2).encode()
        assert (
            remote_files["speakers"][1]
            == (json.dumps(sidecar, ensure_ascii=False, sort_keys=True) + "\n").encode()
        )

    local_meta, remote_meta = local["result"]["metadata"], remote["result"]["metadata"]
    assert remote_meta.pop("worker_id") == "atlas"
    assert remote_meta.pop("attempt") == 1
    assert remote_meta.pop("execution_mode") == "remote_pull"
    for metadata in (local_meta, remote_meta):
        assert metadata.pop("processing_seconds") >= 0
        # A remote URL job reports the requested URL only.
        metadata.pop("source_name", None)
        metadata.pop("source_content_type", None)
        skipped = metadata.get("diarization", {}).get("known_speaker_summary", {})
        # The control plane drops a track step the worker could not measure (None).
        if skipped.get("speaker_track_hop", 0) is None:
            del skipped["speaker_track_hop"]
    assert local_meta == remote_meta
    if diarization:
        assert remote_meta["diarization"]["exclusive_turns"] == [
            {"start": 0.0, "end": 2.1, "speaker": "Speaker 1"},
            {"start": 2.1, "end": 4.0, "speaker": "Speaker 2"},
        ]
        assert remote_meta["diarization"]["quality"]["warnings"] == []


@pytest.mark.django_db
def test_both_executors_publish_the_same_profile_artifacts(
    client,
    settings,
    parakeet_cli,  # noqa: F811
):
    def payload() -> dict[str, Any]:
        upload = stage_upload(client, content=b"episode-bytes", content_type="audio/mpeg").json()
        return profile_payload(
            language_hint="en",
            input={"kind": "upload", "upload_id": upload["id"]},
            chapter_marks_ms=MARKS,
        )

    local = run_locally(client, settings, payload())
    remote = run_remotely(client, settings, payload())

    local_files, remote_files = published(client, local), published(client, remote)
    assert set(local_files) == set(remote_files) == {"json", "words", "chapter_windows"}
    assert stored_artifacts(local) == stored_artifacts(remote)
    assert parsed(*local_files["json"]) == parsed(*remote_files["json"])
    # Compact on both sides.
    assert local_files["words"] == remote_files["words"]
    documents = [json.loads(files["chapter_windows"][1]) for files in (local_files, remote_files)]
    for document, files in zip(documents, (local_files, remote_files), strict=True):
        compact = json.dumps(document, ensure_ascii=False, separators=(",", ":"))
        assert files["chapter_windows"][1] == compact.encode()
        for window in document["windows"]:
            window.pop("seconds", None)
        document["summary"].pop("seconds")
    assert documents[0] == documents[1]
    metadata = [body["result"]["metadata"] for body in (local, remote)]
    assert metadata[0]["profile"] == metadata[1]["profile"]
    assert metadata[0]["chapter_windows"]["windows"] == len(MARKS)
    assert metadata[1]["source_name"] == metadata[0]["source_name"] == "episode.mp3"


def test_fetched_files_are_removed(client, settings, engines, tmp_path, db):
    payload = {
        "job_type": "transcribe",
        "input": {"kind": "url", "url": EPISODE_URL},
        "output": {"formats": ["text"]},
        "diarization": known_speaker_option(),
    }
    run_locally(client, settings, payload)
    run_remotely(client, settings, payload)
    assert [path for path in Path(tmp_path).glob("fetched-*")] == []


@pytest.mark.django_db
@pytest.mark.parametrize("remote", [False, True], ids=["local", "remote"])
def test_a_dead_reference_fails_before_the_transcription(
    client, settings, engines, monkeypatch, tmp_path, remote
):
    transcribed: list[Path] = []

    def transcribe(self, audio_path, params):
        transcribed.append(audio_path)
        return fake_transcribe(self, audio_path, params)

    fetch = media_module.fetch_allowed_url_to_tempfile

    def fetch_input_only(*, source_url: str, **kwargs: Any):
        if source_url != EPISODE_URL:
            raise ApiError("The reference is gone.")
        return fetch(source_url=source_url, **kwargs)

    monkeypatch.setattr(WhisperCppBackend, "transcribe", transcribe)
    monkeypatch.setattr(media_module, "fetch_allowed_url_to_tempfile", fetch_input_only)
    option = known_speaker_option()
    reference = option["known_speakers"][0]["references"][0]
    reference["audio"]["url"] = "https://media.example.com/gone.wav"
    payload = {
        "job_type": "transcribe",
        "input": {"kind": "url", "url": EPISODE_URL},
        "output": {"formats": ["text"]},
        "diarization": option,
    }

    job = run_failing(client, settings, payload, remote=remote)

    assert transcribed == []
    # A download can recover, so a remote job keeps its other attempts.
    assert job.state == (Job.State.QUEUED if remote else Job.State.FAILED)
    assert list(tmp_path.glob("fetched-*")) == []


@pytest.mark.django_db
@pytest.mark.parametrize("remote", [False, True], ids=["local", "remote"])
def test_references_without_audio_fail_the_job_before_the_transcription(
    client, settings, engines, monkeypatch, remote
):
    transcribed: list[Path] = []

    def transcribe(self, audio_path, params):
        transcribed.append(audio_path)
        return fake_transcribe(self, audio_path, params)

    monkeypatch.setattr(WhisperCppBackend, "transcribe", transcribe)
    option = known_speaker_option()
    # The recording takes 4 s.
    option["known_speakers"][0]["references"][0] |= {"start": 100, "end": 110}
    payload = {
        "job_type": "transcribe",
        "input": {"kind": "url", "url": EPISODE_URL},
        "output": {"formats": ["text"]},
        "diarization": option,
    }

    job = run_failing(client, settings, payload, remote=remote)

    assert transcribed == []
    assert job.state == Job.State.FAILED
    if remote:
        assert (job.attempt_count, job.max_attempts) == (1, 3)


@pytest.mark.django_db
def test_a_single_speaker_without_reference_audio_is_logged(client, settings, engines, caplog):
    option = known_speaker_option()
    speaker = option["known_speakers"][0]
    empty = {**speaker["references"][0], "start": 100, "end": 110}
    # One empty reference beside a usable one is no loss.
    speaker["references"].append(empty)
    option["known_speakers"].append({"id": "13", "name": "Grace", "references": [empty]})
    payload = {
        "job_type": "transcribe",
        "input": {"kind": "url", "url": EPISODE_URL},
        "output": {"formats": ["text"]},
        "diarization": option,
    }

    body = run_locally(client, settings, payload)

    assert body["state"] == "succeeded", body
    summary = body["result"]["metadata"]["diarization"]["known_speaker_summary"]
    assert summary["known_speakers"] == ["Jörg"]
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.name == "jobs.diarization_run" and record.levelname == "WARNING"
    ]
    assert len(warnings) == 1
    assert "speaker_id=13" in warnings[0]


@pytest.mark.django_db
@pytest.mark.parametrize(
    "turns",
    [[], [SpeakerTurn(100.0, 101.0, "SPEAKER_00")]],
    ids=["no turns", "turns beside the text"],
)
def test_a_recording_without_speakers_is_transcribed_once(
    client, settings, engines, monkeypatch, turns
):
    monkeypatch.setattr(
        PyannoteDiarizationBackend,
        "diarize",
        lambda self, audio_path, params=None: Diarization(turns),
    )
    payload = {
        "job_type": "transcribe",
        "input": {"kind": "url", "url": EPISODE_URL},
        "output": {"formats": ["text"]},
        "diarization": {"enabled": True},
    }

    job = run_failing(client, settings, payload, remote=True)

    assert (job.state, job.attempt_count, job.max_attempts) == (Job.State.FAILED, 1, 3)


@pytest.mark.django_db
def test_a_recording_too_long_for_diarization_is_transcribed_once(
    client, settings, engines, monkeypatch
):
    def refuse(self, audio_path, params=None):
        raise DiarizationAudioTooLongError("synthetic")

    monkeypatch.setattr(PyannoteDiarizationBackend, "diarize", refuse)
    payload = {
        "job_type": "transcribe",
        "input": {"kind": "url", "url": EPISODE_URL},
        "output": {"formats": ["text"]},
        "diarization": {"enabled": True},
    }

    job = run_failing(client, settings, payload, remote=True)

    assert (job.state, job.attempt_count, job.max_attempts) == (Job.State.FAILED, 1, 3)


def test_artifact_table_uses_the_stored_kinds() -> None:
    # The table cannot use the enum: the worker imports it before django.setup().
    unpublished = {
        JobArtifact.Kind.SOURCE,
        JobArtifact.Kind.EXTRACTED_AUDIO,
    }
    transcription_kinds = {
        kind for kind in JobArtifact.Kind.values if not kind.startswith("speech")
    } - unpublished
    assert set(PUBLISHED_ARTIFACTS) == transcription_kinds


def test_published_artifacts_keep_their_names_and_types() -> None:
    # Written out on purpose: deployed workers and producers rely on these values, and both
    # executors and the manifest check read the same table.
    assert {
        kind: (artifact.name, artifact.format, artifact.content_type)
        for kind, artifact in PUBLISHED_ARTIFACTS.items()
    } == {
        "transcript_text": ("transcript.txt", "text", "text/plain; charset=utf-8"),
        "transcript_json": ("transcript.json", "json", "application/json"),
        "transcript_vtt": ("transcript.vtt", "vtt", "text/vtt; charset=utf-8"),
        "transcript_dote": ("transcript.dote.json", "dote", "application/json"),
        "transcript_podlove": ("transcript.podlove.json", "podlove", "application/json"),
        "transcript_speakers": ("transcript.speakers.json", "speakers", "application/json"),
        "words": ("words.json", "words", "application/json"),
        "chapter_windows": ("chapter_windows.json", "chapter_windows", "application/json"),
    }
