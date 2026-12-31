"""Cohere Transcribe 2 on the sync endpoint, dictation replacements there, and
the whisper.cpp processor count for short audio."""

from __future__ import annotations

import os
import shutil
import sys
import types
import wave
from pathlib import Path
from typing import Any

import pytest
from django.core.files.uploadedfile import SimpleUploadedFile

import transcriptions.views as views
from config.settings import get_cohere_model_names
from transcriptions.backends import cohere, whispercpp
from transcriptions.backends.cohere import CohereBackend, normalize_cohere_output
from transcriptions.backends.whispercpp import whispercpp_processors_for
from transcriptions.routing import get_backend_services_for_params
from transcriptions.service import transcribe_audio
from transcriptions.types import (
    BackendUnavailableError,
    TranscribeParams,
    TranscriptionResult,
    TranscriptionSegment,
)


class FakeCohereModel:
    def __init__(self, text: str = "Frag mal GPT-6 Soul.") -> None:
        self.text = text
        self.calls: list[dict[str, Any]] = []

    def generate(self, audio: str, **kwargs: Any) -> types.SimpleNamespace:
        self.calls.append({"audio": audio, "exists": Path(audio).is_file(), **kwargs})
        return types.SimpleNamespace(
            text=f" {self.text} ",
            segments=[
                {"start": 0.0, "end": 2.5, "text": f" {self.text}"},
                {"start": 2.5, "end": 3.0, "text": "  "},
            ],
        )


def write_silence(path: Path, seconds: float) -> None:
    """16 kHz mono PCM, as ffmpeg hands it to mlx-audio."""
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16000)
        writer.writeframes(bytes(2 * int(seconds * 16000)))


@pytest.fixture
def fake_cohere(monkeypatch, tmp_path: Path) -> dict[str, Any]:
    loads: list[Path] = []
    model = FakeCohereModel()

    def load(path: Any, *, strict: bool = False) -> FakeCohereModel:
        assert isinstance(path, Path), "a str would be resolved on the Hugging Face Hub"
        assert strict, "non-strict loading would keep missing tensors random"
        loads.append(path)
        return model

    package = types.ModuleType("mlx_audio")
    stt = types.ModuleType("mlx_audio.stt")
    stt.load = load  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_audio", package)
    monkeypatch.setitem(sys.modules, "mlx_audio.stt", stt)
    cohere.COHERE_MODELS.clear()

    def fake_normalize(*, input_path: Path, output_path: Path) -> None:
        shutil.copyfile(input_path, output_path)

    monkeypatch.setattr(cohere, "normalize_audio_to_wav_16k_mono", fake_normalize)
    model_dir = tmp_path / "cohere"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}")
    (model_dir / "model.safetensors").write_bytes(b"synthetic weights")
    (model_dir / "tokenizer.json").write_text("{}")
    (model_dir / "processor_config.json").write_text("{}")
    audio = tmp_path / "dictation.m4a"
    write_silence(audio, 3.0)
    return {"loads": loads, "model": model, "dir": model_dir, "audio": audio}


def params(language: str | None = "de", backend: str | None = None) -> TranscribeParams:
    return TranscribeParams(request_model="cohere", prompt=None, language=language, backend=backend)


def backend_for(directory: Path | str, mode: str = "verbatim") -> CohereBackend:
    return CohereBackend(
        model_dir=str(directory), model_name="cohere-transcribe-2.0", transcript_mode=mode
    )


def test_cohere_loads_once_and_returns_the_decoded_windows(fake_cohere) -> None:
    backend = backend_for(fake_cohere["dir"])
    first = backend.transcribe(fake_cohere["audio"], params())
    second = backend_for(fake_cohere["dir"]).transcribe(fake_cohere["audio"], params("en"))

    assert fake_cohere["loads"] == [fake_cohere["dir"].resolve()]
    calls = fake_cohere["model"].calls
    assert [(call["language"], call["transcript_mode"]) for call in calls] == [
        ("de", "verbatim"),
        ("en", "verbatim"),
    ]
    # mlx-audio gets the ffmpeg-normalized WAV, never the upload itself.
    assert all(call["exists"] and call["audio"].endswith("input.wav") for call in calls)
    assert first.text == "Frag mal GPT-6 Soul."
    assert (first.backend_name, first.model_name, first.language) == (
        "cohere",
        "cohere-transcribe-2.0",
        "de",
    )
    assert [(s.start, s.end, s.text) for s in first.segments] == [
        (0.0, 2.5, "Frag mal GPT-6 Soul.")
    ]
    assert second.language == "en"


@pytest.mark.parametrize(("language", "expected"), [(None, "auto"), ("", "auto"), ("de-DE", "de")])
def test_cohere_detects_the_language_when_none_is_given(fake_cohere, language, expected) -> None:
    result = backend_for(fake_cohere["dir"], "clean").transcribe(
        fake_cohere["audio"], params(language)
    )
    call = fake_cohere["model"].calls[-1]
    assert (call["language"], call["transcript_mode"]) == (expected, "clean")
    assert result.language == (None if expected == "auto" else expected)


def test_cohere_is_unavailable_for_a_language_it_does_not_know(fake_cohere) -> None:
    with pytest.raises(BackendUnavailableError, match="language 'ru'"):
        backend_for(fake_cohere["dir"]).transcribe(fake_cohere["audio"], params("ru"))
    assert fake_cohere["loads"] == []


@pytest.mark.parametrize("model_dir", ["", "missing"])
def test_cohere_is_unavailable_without_a_model(fake_cohere, tmp_path, model_dir) -> None:
    directory = str(tmp_path / model_dir) if model_dir else ""
    with pytest.raises(BackendUnavailableError, match="Cohere"):
        backend_for(directory).transcribe(fake_cohere["audio"], params())


def test_cohere_without_its_tokenizer_or_with_a_broken_model_is_unavailable(
    fake_cohere, monkeypatch
) -> None:
    (fake_cohere["dir"] / "tokenizer.json").unlink()
    with pytest.raises(BackendUnavailableError, match="model files are unavailable"):
        backend_for(fake_cohere["dir"]).transcribe(fake_cohere["audio"], params())
    (fake_cohere["dir"] / "tokenizer.json").write_text("{}")

    def broken(path: Path, *, strict: bool) -> None:
        raise KeyError("decoder.weight")

    monkeypatch.setattr(sys.modules["mlx_audio.stt"], "load", broken)
    with pytest.raises(BackendUnavailableError, match="could not be loaded: KeyError"):
        backend_for(fake_cohere["dir"]).transcribe(fake_cohere["audio"], params())
    assert not cohere.COHERE_MODELS


def test_cohere_is_unavailable_without_the_package(monkeypatch, tmp_path) -> None:
    monkeypatch.setitem(sys.modules, "mlx_audio.stt", None)
    with pytest.raises(BackendUnavailableError, match="'cohere' extra"):
        backend_for(tmp_path).transcribe(tmp_path / "a.wav", params())


def test_cohere_reloads_replaced_weights_at_the_same_path(fake_cohere, monkeypatch) -> None:
    weights = fake_cohere["dir"] / "model.safetensors"
    texts: list[str] = []

    def load(path: Path, *, strict: bool) -> FakeCohereModel:
        texts.append((path / weights.name).read_text())
        return FakeCohereModel(texts[-1])

    monkeypatch.setattr(sys.modules["mlx_audio.stt"], "load", load)
    weights.write_text("erste Fassung")
    backend = backend_for(fake_cohere["dir"])
    assert backend.transcribe(fake_cohere["audio"], params()).text == "erste Fassung"
    assert backend.transcribe(fake_cohere["audio"], params()).text == "erste Fassung"
    replacement = fake_cohere["dir"].parent / "replacement"
    replacement.write_text("zweite Fassung")
    os.replace(replacement, weights)
    assert backend.transcribe(fake_cohere["audio"], params()).text == "zweite Fassung"
    assert texts == ["erste Fassung", "zweite Fassung"]


def test_cohere_output_without_segments_keeps_the_text() -> None:
    output = types.SimpleNamespace(text="  Hallo \n Welt ", segments=None)
    result = normalize_cohere_output(output, language=None, model_name="m")
    assert (result.text, result.segments) == ("Hallo Welt", [])
    joined = types.SimpleNamespace(
        text="", segments=[{"start": 0, "end": 1, "text": "A"}, {"start": "x", "text": "B"}]
    )
    assert normalize_cohere_output(joined, language="de", model_name="m").text == "A"


def test_cohere_chain_falls_back_to_the_automatic_whisper_chain(settings) -> None:
    settings.VOXHELM_STT_BACKEND = "whispercpp"
    settings.VOXHELM_STT_FALLBACK_BACKEND = "mlx"
    settings.VOXHELM_COHERE_MODEL_NAME = "cohere-transcribe-2.0"
    settings.VOXHELM_COHERE_TRANSCRIPT_MODE = "clean"
    chain = get_backend_services_for_params(params(backend="cohere"))
    assert [invocation.name for invocation in chain] == ["cohere", "whispercpp", "mlx"]
    assert isinstance(chain[0].service, CohereBackend)
    assert chain[0].service.model_name == "cohere-transcribe-2.0"
    assert chain[0].service.transcript_mode == "clean"


def test_transcribe_audio_answers_with_whisper_when_cohere_is_missing(
    settings, monkeypatch, tmp_path
) -> None:
    settings.VOXHELM_COHERE_MODEL_DIR = ""
    settings.VOXHELM_STT_BACKEND = "whispercpp"
    settings.VOXHELM_STT_FALLBACK_BACKEND = ""
    settings.VOXHELM_LANE_SCHEDULER_ENABLED = False

    def fake_whispercpp(self, audio_path, p) -> TranscriptionResult:
        return TranscriptionResult(text="ok", language="de", segments=[], backend_name="w")

    monkeypatch.setattr(whispercpp.WhisperCppBackend, "transcribe", fake_whispercpp)
    assert transcribe_audio(tmp_path / "a.wav", params(backend="cohere")).backend_name == "w"


# --- model names -----------------------------------------------------------------


def test_cohere_names_never_take_over_an_existing_name(settings) -> None:
    settings.VOXHELM_WHISPERCPP_MODEL = "ggml-large-v3.bin"
    settings.VOXHELM_PARAKEET_MODEL_NAME = "parakeet-tdt-0.6b-v3"
    settings.VOXHELM_COHERE_MODEL_NAME = "cohere-transcribe-2.0"
    assert get_cohere_model_names() == {"cohere", "cohere-transcribe-2.0"}
    for taken in ["whisper-1", "auto", "ggml-large-v3.bin", "parakeet", "parakeet-tdt-0.6b-v3", ""]:
        settings.VOXHELM_COHERE_MODEL_NAME = taken
        assert get_cohere_model_names() == {"cohere"}


# --- sync endpoint ---------------------------------------------------------------


@pytest.fixture
def sync_calls(monkeypatch, settings) -> list[TranscribeParams]:
    settings.VOXHELM_PARAKEET_MODEL_NAME = "parakeet-tdt-0.6b-v3"
    settings.VOXHELM_COHERE_MODEL_NAME = "cohere-transcribe-2.0"
    settings.VOXHELM_DICTATION_REPLACEMENTS_SCOPE = "dictation"
    settings.VOXHELM_DICTATION_REPLACEMENTS_FILE = str(
        Path(settings.BASE_DIR) / "config" / "dictation_replacements.example.txt"
    )
    monkeypatch.setattr(views, "_REPLACEMENTS_CACHE", {})
    captured: list[TranscribeParams] = []

    def fake_transcribe(audio_path, p: TranscribeParams) -> TranscriptionResult:
        del audio_path
        captured.append(p)
        text = "Frag GPT-6 Soul nach dem Merch Request."
        return TranscriptionResult(
            text=text,
            language="de",
            segments=[TranscriptionSegment(id=0, start=0.0, end=3.0, text=text)],
            backend_name=p.backend or "whisper.cpp",
            model_name="m",
        )

    monkeypatch.setattr("transcriptions.views.transcribe_audio", fake_transcribe)
    return captured


def post(client, model: str, response_format: str = "json"):
    upload = SimpleUploadedFile("dictation.m4a", b"m4a-bytes", content_type="audio/mp4")
    return client.post(
        "/v1/audio/transcriptions",
        data={"file": upload, "model": model, "response_format": response_format},
        HTTP_AUTHORIZATION="Bearer test-token",
    )


@pytest.mark.parametrize("model", ["cohere", "cohere-transcribe-2.0"])
def test_cohere_model_reaches_the_backend_with_replacements(client, sync_calls, model) -> None:
    response = post(client, model)
    assert response.status_code == 200
    assert sync_calls[0].backend == "cohere"
    assert sync_calls[0].request_model == model
    assert response.json() == {"text": "Frag GPT-6 Sol nach dem Merge Request."}
    assert response["X-Voxhelm-Backend"] == "cohere"
    assert response["X-Voxhelm-Replacements"] == "2"


def test_replacements_reach_segments_in_every_format(client, sync_calls) -> None:
    verbose = post(client, "parakeet", "verbose_json").json()
    assert verbose["segments"][0]["text"] == "Frag GPT-6 Sol nach dem Merge Request."
    assert "Merge Request" in post(client, "cohere", "vtt").content.decode()
    assert post(client, "cohere", "text").content.decode() == (
        "Frag GPT-6 Sol nach dem Merge Request."
    )


def test_whisper_models_keep_their_text_in_the_dictation_scope(client, sync_calls) -> None:
    response = post(client, "whisper-1")
    assert sync_calls[0].backend is None
    assert response.json() == {"text": "Frag GPT-6 Soul nach dem Merch Request."}
    assert "X-Voxhelm-Replacements" not in response


def test_replacements_are_off_without_a_rules_file(client, sync_calls, settings) -> None:
    settings.VOXHELM_DICTATION_REPLACEMENTS_FILE = ""
    response = post(client, "cohere")
    assert response.json() == {"text": "Frag GPT-6 Soul nach dem Merch Request."}
    assert "X-Voxhelm-Replacements" not in response


def test_scope_all_and_off(client, sync_calls, settings) -> None:
    settings.VOXHELM_DICTATION_REPLACEMENTS_SCOPE = "all"
    response = post(client, "whisper-1")
    assert response.json()["text"] == "Frag GPT-6 Sol nach dem Merge Request."
    assert response["X-Voxhelm-Replacements"] == "2"
    settings.VOXHELM_DICTATION_REPLACEMENTS_SCOPE = "off"
    response = post(client, "cohere")
    assert response.json()["text"] == "Frag GPT-6 Soul nach dem Merch Request."
    assert "X-Voxhelm-Replacements" not in response
    settings.VOXHELM_DICTATION_REPLACEMENTS_SCOPE = "all"
    settings.VOXHELM_DICTATION_REPLACEMENTS_FILE = ""
    assert "X-Voxhelm-Replacements" not in post(client, "cohere")


def test_an_edited_rules_file_takes_effect_and_a_broken_one_fails_before_inference(
    client, sync_calls, settings, tmp_path
) -> None:
    rules = tmp_path / "rules.txt"
    rules.write_text("Soul => Sol\n", encoding="utf-8")
    settings.VOXHELM_DICTATION_REPLACEMENTS_FILE = str(rules)
    assert post(client, "cohere")["X-Voxhelm-Replacements"] == "1"
    rules.write_text("Soul => Sol\nMerch Request => Merge Request\n", encoding="utf-8")
    assert post(client, "cohere")["X-Voxhelm-Replacements"] == "2"

    rules.write_text("Soul => Sol\nkaputt\n", encoding="utf-8")
    calls_before = len(sync_calls)
    response = post(client, "cohere")
    assert response.status_code == 500
    assert "line 2" in response.json()["error"]["message"]
    assert len(sync_calls) == calls_before
    rules.unlink()
    response = post(client, "cohere")
    assert response.status_code == 500
    assert "cannot be read" in response.json()["error"]["message"]
    assert len(sync_calls) == calls_before


def test_the_unknown_model_error_lists_the_cohere_names(client, settings) -> None:
    settings.VOXHELM_COHERE_MODEL_NAME = "cohere-transcribe-2.0"
    message = post(client, "cohere-2")
    assert message.status_code == 400
    assert "cohere, cohere-transcribe-2.0" in message.json()["error"]["message"]


# --- whisper.cpp processors --------------------------------------------------------


@pytest.mark.parametrize(
    ("seconds", "configured", "expected"),
    [(0.0, 4, 1), (10.7, 4, 1), (119.9, 4, 1), (120.0, 4, 2), (600.0, 4, 4), (600.0, 1, 1)],
)
def test_whispercpp_gives_each_processor_at_least_a_minute(
    monkeypatch, tmp_path, seconds, configured, expected
) -> None:
    monkeypatch.setattr(whispercpp, "wav_duration_seconds", lambda path: seconds)
    assert whispercpp_processors_for(tmp_path / "input.wav", configured) == expected


def test_whispercpp_keeps_the_configured_processors_for_an_unreadable_duration(
    tmp_path,
) -> None:
    (tmp_path / "input.wav").write_bytes(b"not a wav")
    assert whispercpp_processors_for(tmp_path / "input.wav", 4) == 4
