"""Cohere Transcribe 2 for batch jobs: sentence segments from its word timings,
the batch model names, remote routing and the worker capability."""

from __future__ import annotations

import gc
import json
import re
import sys
import types
import weakref
from pathlib import Path
from typing import Any

import pytest

from jobs import worker_capabilities, worker_claim
from jobs.models import Job
from tests import test_cohere
from tests.test_cohere import backend_for, params, post
from tests.test_remote_workers import (
    build_job_payload,
    claim_one,
    enable_remote_workers,
    plain_capabilities,
    producer_headers,
    submit_remote_job,
)
from transcriptions.backends import cohere
from transcriptions.backends.cohere import (
    COHERE_MAX_SEGMENT_SECONDS,
    CohereBackend,
    normalize_cohere_output,
)
from transcriptions.routing import (
    get_backend_services_for_params,
    job_backend_for_model,
    resolve_model_name_for_backend,
)
from transcriptions.types import BackendUnavailableError, TranscribeParams

# The fixtures of the sync Cohere tests, under their own names.
fake_cohere = test_cohere.fake_cohere
sync_calls = test_cohere.sync_calls


def word(text: str, start: float, end: float) -> dict[str, Any]:
    return {"word": text, "text": text, "start": start, "end": end}


def window(start: float, end: float, *words: dict[str, Any]) -> dict[str, Any]:
    return {
        "start": start,
        "end": end,
        "text": " ".join(w["text"] for w in words),
        "words": list(words),
    }


def output(*windows: dict[str, Any]) -> types.SimpleNamespace:
    return types.SimpleNamespace(text=" ".join(w["text"] for w in windows), segments=list(windows))


# --- sentence segments ------------------------------------------------------------


def test_words_become_sentence_segments_across_windows() -> None:
    result = normalize_cohere_output(
        output(
            window(
                0.0,
                30.0,
                word("Hello,", 1.0, 1.4),
                word("Will.", 1.5, 1.9),
                word("So", 2.5, 2.7),
                word("the", 29.0, 29.2),
            ),
            # The sentence runs on into the next window.
            window(30.0, 40.0, word("question", 30.5, 31.0), word("is?", 31.1, 31.4)),
            window(40.0, 45.0, word('"Done."', 41.0, 41.5), word("Trailing", 42.0, 42.5)),
        ),
        language="en",
        model_name="cohere-transcribe-2.0",
    )
    assert [(s.id, s.start, s.end, s.text) for s in result.segments] == [
        (0, 1.0, 1.9, "Hello, Will."),
        (1, 2.5, 31.4, "So the question is?"),
        (2, 41.0, 41.5, '"Done."'),
        (3, 42.0, 42.5, "Trailing"),
    ]
    assert all(segment.words == () for segment in result.segments)
    assert result.text == 'Hello, Will. So the question is? "Done." Trailing'


def test_words_stay_on_the_segments_when_asked_for() -> None:
    result = normalize_cohere_output(
        output(window(0.0, 5.0, word("Ja.", 0.2, 0.5), word("Nein", 1.0, 1.3))),
        language="de",
        model_name="m",
        include_words=True,
    )
    assert [[(w.text, w.start, w.end) for w in s.words] for s in result.segments] == [
        [("Ja.", 0.2, 0.5)],
        [("Nein", 1.0, 1.3)],
    ]


def test_a_long_sentence_is_cut_before_the_maximum_length() -> None:
    words = [word(f"w{i}", i * 2.0, i * 2.0 + 1.5) for i in range(40)]
    result = normalize_cohere_output(
        output({"start": 0.0, "end": 80.0, "text": "x", "words": words}),
        language="en",
        model_name="m",
    )
    assert len(result.segments) > 1
    assert all(s.end - s.start <= COHERE_MAX_SEGMENT_SECONDS for s in result.segments)
    assert " ".join(s.text for s in result.segments) == " ".join(w["text"] for w in words)


def test_a_window_without_usable_words_stays_one_segment() -> None:
    result = normalize_cohere_output(
        output(
            window(0.0, 4.0, word("Eins.", 0.5, 1.0)),
            {"start": 4.0, "end": 35.0, "text": "kein Alignment", "words": []},
            {
                "start": 35.0,
                "end": 40.0,
                "text": "kaputt",
                "words": [word("kaputt", float("nan"), 36.0)],
            },
            window(40.0, 42.0, word("Zwei.", 40.5, 41.0)),
        ),
        language="de",
        model_name="m",
    )
    assert [(s.id, s.start, s.end, s.text) for s in result.segments] == [
        (0, 0.5, 1.0, "Eins."),
        (1, 4.0, 35.0, "kein Alignment"),
        (2, 35.0, 40.0, "kaputt"),
        (3, 40.5, 41.0, "Zwei."),
    ]


def test_cjk_sentences_keep_the_decoded_punctuation_and_spacing() -> None:
    # The aligner times only the characters; the punctuation is not a word.
    words = [word("你", 0.1, 0.2), word("好", 0.2, 0.4), word("再", 1.0, 1.2), word("见", 1.2, 1.4)]
    decoded = {"start": 0.0, "end": 2.0, "text": "你好。再见！", "words": words}
    result = normalize_cohere_output(
        types.SimpleNamespace(text="你好。再见！", segments=[decoded]),
        language=None,
        model_name="m",
    )
    assert [(s.start, s.end, s.text) for s in result.segments] == [
        (0.1, 0.4, "你好。"),
        (1.0, 1.4, "再见！"),
    ]
    assert result.text == "你好。再见！"


def test_standalone_punctuation_stays_in_the_sentence() -> None:
    words = [word("Django", 0.0, 0.4), word("ja", 0.6, 0.8), word("genau.", 0.9, 1.2)]
    decoded = {"start": 0.0, "end": 2.0, "text": "Django – ja genau.", "words": words}
    later = window(2.0, 4.0, word("Weiter", 2.5, 2.9))
    result = normalize_cohere_output(output(decoded, later), language="de", model_name="m")
    assert [s.text for s in result.segments] == ["Django – ja genau.", "Weiter"]


def test_a_word_missing_from_the_decoded_text_falls_back_to_the_words() -> None:
    words = [word("Hallo", 0.0, 0.4), word("Welt.", 0.5, 0.9)]
    decoded = {"start": 0.0, "end": 1.0, "text": "Hallo, Welt!", "words": words}
    result = normalize_cohere_output(output(decoded), language="de", model_name="m")
    assert [s.text for s in result.segments] == ["Hallo Welt."]


# --- backend ----------------------------------------------------------------------


def test_cohere_asks_for_word_timings_and_keeps_them_for_the_recut(fake_cohere) -> None:
    model = fake_cohere["model"]

    def generate(audio: str, **kwargs: Any) -> types.SimpleNamespace:
        model.calls.append(kwargs)
        return output(window(0.0, 3.0, word("Hallo.", 0.1, 0.6), word("Welt.", 1.0, 1.4)))

    model.generate = generate
    p = TranscribeParams(request_model="cohere", prompt=None, language="de", word_timestamps=True)
    result = backend_for(fake_cohere["dir"]).transcribe(fake_cohere["audio"], p)

    assert [call["word_timestamps"] for call in model.calls] == [True]
    assert [(s.text, len(s.words)) for s in result.segments] == [("Hallo.", 1), ("Welt.", 1)]


def test_cohere_keeps_the_transcript_when_the_words_cannot_be_aligned(fake_cohere) -> None:
    model = fake_cohere["model"]

    def generate(audio: str, **kwargs: Any) -> types.SimpleNamespace:
        model.calls.append(kwargs)
        if kwargs.get("word_timestamps"):
            raise ValueError("No feasible word boundary alignment for this transcript")
        return types.SimpleNamespace(
            text="Ganzer Text.", segments=[{"start": 0.0, "end": 35.0, "text": "Ganzer Text."}]
        )

    model.generate = generate
    p = TranscribeParams(request_model="cohere", prompt=None, language="de", segment_timings=True)
    result = backend_for(fake_cohere["dir"]).transcribe(fake_cohere["audio"], p)

    assert [call.get("word_timestamps") for call in model.calls] == [True, None]
    assert [(s.start, s.end, s.text) for s in result.segments] == [(0.0, 35.0, "Ganzer Text.")]


def test_dictation_text_skips_the_word_timings(fake_cohere) -> None:
    model = fake_cohere["model"]
    backend_for(fake_cohere["dir"]).transcribe(fake_cohere["audio"], params())
    assert "word_timestamps" not in model.calls[-1]

    p = TranscribeParams(request_model="cohere", prompt=None, language="de", segment_timings=True)
    backend_for(fake_cohere["dir"]).transcribe(fake_cohere["audio"], p)
    assert model.calls[-1]["word_timestamps"] is True


@pytest.mark.parametrize(
    ("response_format", "expected"),
    [("json", False), ("text", False), ("verbose_json", True), ("vtt", True)],
)
def test_sync_requests_ask_for_segment_times_only_when_they_show_them(
    client,
    sync_calls,
    response_format: str,
    expected: bool,
) -> None:
    assert post(client, "cohere", response_format).status_code == 200
    assert sync_calls[0].segment_timings is expected


# --- model names and local chain ----------------------------------------------------


@pytest.fixture
def stt_settings(settings):
    settings.VOXHELM_STT_BACKEND = "whispercpp"
    settings.VOXHELM_STT_FALLBACK_BACKEND = "mlx"
    settings.VOXHELM_WHISPERCPP_MODEL = "ggml-large-v3.bin"
    settings.VOXHELM_MLX_MODEL = "mlx-community/whisper-large-v3-mlx"
    settings.VOXHELM_PARAKEET_MODEL_NAME = "parakeet-tdt-0.6b-v3"
    settings.VOXHELM_COHERE_MODEL_NAME = "cohere-transcribe-2.0"
    settings.VOXHELM_KNOWN_SPEAKER_STT_BACKEND = ""
    return settings


@pytest.mark.parametrize("model", ["cohere", "cohere-transcribe-2.0"])
@pytest.mark.parametrize("word_timestamps", [False, True])
def test_a_local_cohere_job_runs_cohere_then_the_whisper_chain(
    stt_settings, model: str, word_timestamps: bool
) -> None:
    assert job_backend_for_model(model) == "cohere"
    chain = get_backend_services_for_params(
        TranscribeParams(
            request_model=model,
            prompt=None,
            language="en",
            word_timestamps=word_timestamps,
            backend=job_backend_for_model(model),
        )
    )
    assert [invocation.name for invocation in chain] == ["cohere", "whispercpp", "mlx"]
    assert isinstance(chain[0].service, CohereBackend)
    assert chain[0].service.model_name == "cohere-transcribe-2.0"


@pytest.mark.parametrize("model", ["auto", "whisper-1", "ggml-large-v3.bin"])
def test_other_job_models_keep_the_automatic_chain(stt_settings, model: str) -> None:
    assert job_backend_for_model(model) is None


def test_a_cohere_name_without_an_explicit_backend_never_loads_cohere(stt_settings) -> None:
    # Wyoming passes the client's Transcribe name through without a backend.
    chain = get_backend_services_for_params(
        TranscribeParams(request_model="cohere", prompt=None, language="en")
    )
    assert "cohere" not in [invocation.name for invocation in chain]


def test_a_cohere_request_on_another_backend_runs_its_automatic_model(stt_settings) -> None:
    def resolve(backend: str) -> str:
        return resolve_model_name_for_backend(request_model="cohere", backend_name=backend)

    assert resolve("cohere") == "cohere-transcribe-2.0"
    assert resolve("whispercpp") == "ggml-large-v3.bin"
    assert resolve("mlx") == "mlx-community/whisper-large-v3-mlx"


# --- batch API and remote routing ---------------------------------------------------


def cohere_capabilities() -> dict[str, Any]:
    capabilities = plain_capabilities()
    capabilities["backends"] = ["cohere", "whispercpp"]
    capabilities["models"] = ["cohere-transcribe-2.0", "ggml-large-v3.bin"]
    return capabilities


@pytest.mark.django_db
@pytest.mark.parametrize("model", ["cohere", "cohere-transcribe-2.0"])
def test_a_batch_job_takes_a_cohere_model(client, stt_settings, model: str) -> None:
    job = submit_remote_job(client, stt_settings, model=model)
    assert job.model == model


@pytest.mark.django_db
def test_the_batch_model_error_lists_the_cohere_names(client, stt_settings) -> None:
    enable_remote_workers(stt_settings)
    response = client.post(
        "/v1/jobs",
        data=json.dumps(build_job_payload(model="parakeet")),
        content_type="application/json",
        **producer_headers(),
    )
    assert response.status_code == 400
    assert "cohere, cohere-transcribe-2.0" in response.json()["error"]["message"]


@pytest.mark.django_db
def test_a_cohere_worker_gets_cohere_with_the_automatic_fallback(client, stt_settings) -> None:
    submit_remote_job(client, stt_settings, model="cohere")

    payload = claim_one(client, capabilities=cohere_capabilities()).json()["job"]

    assert (payload["backend"], payload["model"]) == ("cohere", "cohere-transcribe-2.0")
    assert payload["requested_model"] == "cohere"
    assert payload["fallbacks"] == [{"backend": "whispercpp", "model": "ggml-large-v3.bin"}]


@pytest.mark.django_db
def test_a_worker_without_cohere_runs_the_automatic_target(client, stt_settings) -> None:
    job = submit_remote_job(client, stt_settings, model="cohere")

    payload = claim_one(client, capabilities=plain_capabilities()).json()["job"]

    assert payload["id"] == str(job.id)
    assert (payload["backend"], payload["model"]) == ("whispercpp", "ggml-large-v3.bin")
    assert "fallbacks" not in payload


@pytest.mark.django_db
def test_a_language_cohere_does_not_know_skips_cohere(client, stt_settings) -> None:
    submit_remote_job(client, stt_settings, model="cohere")
    Job.objects.update(language="ru")
    only_cohere = cohere_capabilities()
    only_cohere["backends"] = ["cohere"]
    only_cohere["models"] = ["cohere-transcribe-2.0"]

    assert claim_one(client, capabilities=only_cohere).status_code == 204
    payload = claim_one(client, capabilities=cohere_capabilities()).json()["job"]
    assert (payload["backend"], payload["model"]) == ("whispercpp", "ggml-large-v3.bin")
    assert "fallbacks" not in payload


@pytest.mark.django_db
def test_automatic_jobs_never_go_to_cohere(client, stt_settings) -> None:
    submit_remote_job(client, stt_settings)
    only_cohere = cohere_capabilities()
    only_cohere["backends"] = ["cohere"]
    only_cohere["models"] = ["cohere-transcribe-2.0"]

    assert claim_one(client, capabilities=only_cohere).status_code == 204
    assert Job.objects.get().state == Job.State.QUEUED


# --- worker capability ----------------------------------------------------------


@pytest.fixture
def cohere_runtime(settings, monkeypatch, tmp_path: Path) -> Path:
    model_dir = tmp_path / "cohere"
    model_dir.mkdir()
    for name in cohere.COHERE_MODEL_FILES:
        (model_dir / name).write_text("{}")
    settings.VOXHELM_STT_BACKEND = "mlx"
    settings.VOXHELM_STT_FALLBACK_BACKEND = ""
    settings.VOXHELM_WHISPERCPP_BIN = "voxhelm-no-such-whisper-cli"
    settings.VOXHELM_DIARIZATION_BACKEND = "none"
    settings.VOXHELM_PARAKEET_MODEL_DIR = ""
    settings.VOXHELM_COHERE_MODEL_DIR = str(model_dir)
    settings.VOXHELM_COHERE_MODEL_NAME = "cohere-transcribe-2.0"
    monkeypatch.setitem(sys.modules, "mlx_audio", types.ModuleType("mlx_audio"))
    monkeypatch.setattr(worker_capabilities, "module_available", lambda name: name in sys.modules)
    return model_dir


def test_capabilities_advertise_cohere_only_with_mlx_audio_and_a_complete_model(
    cohere_runtime: Path, settings, monkeypatch
) -> None:
    capabilities = worker_capabilities.build_capabilities()
    assert capabilities["backends"] == ["cohere", "mlx"]
    assert "cohere-transcribe-2.0" in capabilities["models"]

    (cohere_runtime / "tokenizer.json").unlink()
    refreshed = worker_capabilities.with_current_stt_runtimes(capabilities)
    assert refreshed["backends"] == ["mlx"]
    assert "cohere-transcribe-2.0" not in refreshed["models"]

    (cohere_runtime / "tokenizer.json").write_text("{}")
    monkeypatch.delitem(sys.modules, "mlx_audio")
    assert "cohere" not in worker_capabilities.with_current_stt_runtimes(capabilities)["backends"]
    monkeypatch.setitem(sys.modules, "mlx_audio", types.ModuleType("mlx_audio"))
    settings.VOXHELM_COHERE_MODEL_DIR = ""
    assert "cohere" not in worker_capabilities.with_current_stt_runtimes(capabilities)["backends"]


def test_a_worker_runs_cohere_with_segment_times_and_falls_back(monkeypatch) -> None:
    from tests.test_parakeet_routing import install_worker_backends

    calls = install_worker_backends(monkeypatch, {"cohere": BackendUnavailableError("no model")})
    claim = {
        "id": "job-1",
        "backend": "cohere",
        "model": "cohere-transcribe-2.0",
        "language": "de",
        "output": {"formats": ["vtt"], "diarization": {}},
        "fallbacks": [{"backend": "mlx", "model": "mlx-community/whisper-large-v3-mlx"}],
    }

    result = worker_claim.transcribe_claim_audio(claim=claim, audio_path=Path("/tmp/a.wav"))

    assert result.backend_name == "mlx"
    assert [(name, p.segment_timings, p.word_timestamps) for name, p in calls] == [
        ("cohere", True, False),
        ("mlx", True, False),
    ]


def test_a_cohere_name_shared_with_whisper_stays_advertised(cohere_runtime: Path, settings) -> None:
    settings.VOXHELM_MLX_MODEL = "shared-name"
    settings.VOXHELM_COHERE_MODEL_NAME = "shared-name"
    settings.VOXHELM_COHERE_MODEL_DIR = ""
    capabilities = worker_capabilities.build_capabilities()
    assert capabilities["backends"] == ["mlx"]
    assert "shared-name" in capabilities["models"]


def test_an_opening_quote_starts_the_next_sentence() -> None:
    chars = [word(c, 0.1 * i, 0.1 * i + 0.1) for i, c in enumerate("你好再见")]
    decoded = {"start": 0.0, "end": 1.0, "text": "你好。「再见！」", "words": chars}
    result = normalize_cohere_output(
        types.SimpleNamespace(text="你好。「再见！」", segments=[decoded]),
        language="zh",
        model_name="m",
    )
    assert [s.text for s in result.segments] == ["你好。", "「再见！」"]


def test_mostly_latin_text_keeps_the_spaces_between_windows() -> None:
    result = normalize_cohere_output(
        output(
            window(0.0, 3.2, word("I", 1.0, 1.1), word("learned", 1.2, 1.5), word("中文", 2, 3)),
            window(3.2, 5.0, word("yesterday", 3.5, 4.0), word("before.", 4.1, 4.5)),
        ),
        language=None,
        model_name="m",
    )
    assert [s.text for s in result.segments] == ["I learned 中文 yesterday before."]


def test_recut_words_carry_the_decoded_punctuation() -> None:
    words = [word("Django", 0.0, 0.4), word("ja", 0.6, 0.8), word("genau.", 0.9, 1.2)]
    decoded = {"start": 0.0, "end": 2.0, "text": "Django – ja genau.", "words": words}
    result = normalize_cohere_output(
        output(decoded), language="de", model_name="m", include_words=True
    )
    assert [w.text for w in result.segments[0].words] == ["Django –", "ja", "genau."]


@pytest.mark.django_db
def test_an_explicit_auto_language_keeps_cohere(client, stt_settings) -> None:
    submit_remote_job(client, stt_settings, model="cohere")
    Job.objects.update(language="auto")

    payload = claim_one(client, capabilities=cohere_capabilities()).json()["job"]
    assert payload["backend"] == "cohere"


def test_a_cohere_name_shared_with_parakeet_stays_advertised(
    cohere_runtime: Path, settings, monkeypatch
) -> None:
    settings.VOXHELM_PARAKEET_MODEL_NAME = "shared-name"
    settings.VOXHELM_COHERE_MODEL_NAME = "shared-name"
    settings.VOXHELM_COHERE_MODEL_DIR = ""
    monkeypatch.setattr(worker_capabilities, "parakeet_runtime_available", lambda: True)
    monkeypatch.setattr(worker_capabilities, "available_profile_names", lambda: ["ad-analysis-v1"])

    refreshed = worker_capabilities.with_current_stt_runtimes(
        {"backends": ["mlx"], "models": ["m"]}
    )

    assert refreshed["backends"] == ["mlx", "parakeet"]
    assert "shared-name" in refreshed["models"]


@pytest.mark.parametrize(
    ("text", "language", "expected"),
    [
        # Guillemets close in German and are spaced in French.
        ("»Ja.« Danach ging sie.", "de", ["»Ja.«", "Danach ging sie."]),
        ("»Ja.« »Nein.«", "de", ["»Ja.«", "»Nein.«"]),
        ("« Oui. » « Non. »", "fr", ["« Oui. »", "« Non. »"]),
        ("« Oui. » Ensuite, elle est partie.", "fr", ["« Oui. »", "Ensuite, elle est partie."]),
        ("«\u202fOui.\u202f» Ensuite.", "fr", ["«\u202fOui.\u202f»", "Ensuite."]),
        ("你好。（我们继续吧！）", "zh", ["你好。", "（我们继续吧！）"]),
    ],
)
def test_full_width_brackets_and_guillemets_open_the_next_sentence(
    text: str, language: str, expected: list[str]
) -> None:
    if language == "zh":
        tokens = ["你", "好", "我", "们", "继", "续", "吧"]
    else:
        tokens = re.findall(r"[^\s«»]+", text) if language == "fr" else text.split()
    words = [word(token, 0.3 * i, 0.3 * i + 0.2) for i, token in enumerate(tokens)]
    decoded = {"start": 0.0, "end": 5.0, "text": text, "words": words}
    result = normalize_cohere_output(
        types.SimpleNamespace(text=text, segments=[decoded]), language=language, model_name="m"
    )
    assert [s.text for s in result.segments] == expected


def test_real_repetitions_as_sentences_meet_the_shared_sanitizer_rule() -> None:
    # Four identical sentences within a second of each other are the
    # sanitizer's loop rule for every backend; three stay.
    from transcriptions.sanitizer import sanitize_result

    words = [word("Ja.", 0.5 * i, 0.5 * i + 0.3) for i in range(3)]
    decoded = {"start": 0.0, "end": 2.0, "text": "Ja. Ja. Ja.", "words": words}
    result = normalize_cohere_output(output(decoded), language="de", model_name="m")
    sanitized = sanitize_result(result, enabled=True, repeat_threshold=4)
    assert [s.text for s in sanitized.segments] == ["Ja.", "Ja.", "Ja."]


# --- the worker does not keep Cohere between jobs -----------------------------------


def fake_mlx_core(monkeypatch) -> list[bool]:
    cleared: list[bool] = []
    core = types.ModuleType("mlx.core")
    core.clear_cache = lambda: cleared.append(True)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx", types.ModuleType("mlx"))
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    return cleared


def test_releasing_drops_the_resident_model_and_the_mlx_cache(fake_cohere, monkeypatch) -> None:
    cleared = fake_mlx_core(monkeypatch)
    backend = backend_for(fake_cohere["dir"])
    backend.transcribe(fake_cohere["audio"], params())

    assert cohere.release_cohere_models() is True
    assert not cohere.COHERE_MODELS
    assert cleared == [True]

    backend.transcribe(fake_cohere["audio"], params())
    assert len(fake_cohere["loads"]) == 2


def test_releasing_empties_the_mlx_cache_without_a_resident_model(monkeypatch) -> None:
    # A load rejected after it allocated (model changed while loading) leaves
    # freed buffers in the cache but no registry entry.
    cleared = fake_mlx_core(monkeypatch)
    cohere.COHERE_MODELS.clear()

    assert cohere.release_cohere_models() is False
    assert cleared == [True]


def test_releasing_without_mlx_loaded_never_imports_it(fake_cohere, monkeypatch) -> None:
    monkeypatch.delitem(sys.modules, "mlx.core", raising=False)
    backend_for(fake_cohere["dir"]).transcribe(fake_cohere["audio"], params())

    assert cohere.release_cohere_models() is True
    assert not cohere.COHERE_MODELS
    assert "mlx.core" not in sys.modules


def cohere_claim() -> dict[str, Any]:
    return {
        "id": "job-1",
        "backend": "cohere",
        "model": "cohere-transcribe-2.0",
        "language": "de",
        "output": {"formats": ["vtt"], "diarization": {}},
        "fallbacks": [{"backend": "mlx", "model": "mlx-community/whisper-large-v3-mlx"}],
    }


def record_releases(monkeypatch) -> list[bool]:
    releases: list[bool] = []

    def release() -> bool:
        releases.append(True)
        return True

    monkeypatch.setattr(worker_claim, "release_cohere_models", release)
    return releases


@pytest.mark.parametrize(
    "errors",
    [{}, {"cohere": BackendUnavailableError("no model")}],
    ids=["cohere ran", "cohere fell back"],
)
def test_a_worker_releases_cohere_after_a_cohere_job(monkeypatch, errors) -> None:
    from tests.test_parakeet_routing import install_worker_backends

    install_worker_backends(monkeypatch, errors)
    releases = record_releases(monkeypatch)

    worker_claim.transcribe_claim_audio(claim=cohere_claim(), audio_path=Path("/tmp/a.wav"))

    assert releases == [True]


def test_a_failed_cohere_job_frees_the_model_before_the_release(monkeypatch) -> None:
    # A decode error propagates with a traceback whose frames hold the model;
    # the release must not run while they still do.
    class Model:
        pass

    held: list[weakref.ref[Model]] = []

    class FailingCohere:
        def transcribe(self, audio_path: Path, params: TranscribeParams) -> None:
            model = Model()
            held.append(weakref.ref(model))
            raise RuntimeError("decode failed")

    monkeypatch.setattr(
        worker_claim, "build_backend_service", lambda *, backend_name, model_name: FailingCohere()
    )
    alive_at_release: list[bool] = []

    def release() -> bool:
        gc.collect()
        alive_at_release.append(held[0]() is not None)
        return True

    monkeypatch.setattr(worker_claim, "release_cohere_models", release)

    with pytest.raises(RuntimeError, match="decode failed"):
        worker_claim.transcribe_claim_audio(claim=cohere_claim(), audio_path=Path("/tmp/a.wav"))

    assert alive_at_release == [False]


def test_other_worker_jobs_leave_cohere_alone(monkeypatch) -> None:
    from tests.test_parakeet_routing import install_worker_backends

    install_worker_backends(monkeypatch, {})
    releases = record_releases(monkeypatch)
    claim = {**cohere_claim(), "backend": "whispercpp", "model": "ggml-large-v3.bin"}
    claim["fallbacks"] = []

    worker_claim.transcribe_claim_audio(claim=claim, audio_path=Path("/tmp/a.wav"))

    assert releases == []


def test_a_worker_releases_cohere_before_the_admission_slot_is_returned(monkeypatch) -> None:
    from contextlib import contextmanager

    from tests.test_parakeet_routing import install_worker_backends

    install_worker_backends(monkeypatch, {})
    releases = record_releases(monkeypatch)

    @contextmanager
    def admission(lane: str, **kwargs: Any):
        yield
        raise RuntimeError("slot release failed")

    monkeypatch.setattr(worker_claim, "admit_local_inference", admission)

    with pytest.raises(RuntimeError, match="slot release failed"):
        worker_claim.transcribe_claim_audio(claim=cohere_claim(), audio_path=Path("/tmp/a.wav"))

    assert releases == [True]
