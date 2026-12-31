"""``POST /v1/audio/text-scores``: texts checked against a short clip with Cohere's decoder."""

from __future__ import annotations

import importlib.util
import json
import types
from pathlib import Path
from typing import Any

import pytest
from django.core.files.uploadedfile import SimpleUploadedFile

from tests.test_cohere import fake_cohere, write_silence  # noqa: F401
from transcriptions.backends import cohere, cohere_scores

URL = "/v1/audio/text-scores"


@pytest.fixture
def ready(fake_cohere, settings, monkeypatch) -> dict[str, Any]:  # noqa: F811
    settings.VOXHELM_BEARER_TOKENS = {"podcast": "secret"}
    settings.VOXHELM_COHERE_MODEL_DIR = str(fake_cohere["dir"])
    seen: dict[str, Any] = {}

    def score(model: Any, samples: bytes, language: str, texts: list[str]) -> list[float]:
        seen.update(model=model, seconds=len(samples) / 32000, language=language, texts=texts)
        return [-1.5 * len(text.split()) for text in texts]

    monkeypatch.setattr(cohere, "score_texts", score)
    return {**fake_cohere, "seen": seen}


def post(client, audio: Path, texts: Any, token: str = "secret", **fields: str) -> Any:
    upload = SimpleUploadedFile("clip.wav", audio.read_bytes(), content_type="audio/wav")
    data = {"file": upload, "texts": json.dumps(texts), "language": "de", **fields}
    return client.post(URL, data=data, headers={"Authorization": f"Bearer {token}"})


def test_scores_come_back_in_the_order_of_the_texts(client, ready) -> None:
    response = post(client, ready["audio"], ["ein Symfony Projekt", "Symphony"])

    assert response.status_code == 200
    assert response.json() == {"scores": [-4.5, -1.5]}
    seen = ready["seen"]
    assert (seen["model"], seen["language"], seen["seconds"]) == (ready["model"], "de", 3.0)


def test_a_wrong_token_scores_nothing(client, ready) -> None:
    assert post(client, ready["audio"], ["a"], token="other").status_code == 401
    assert not ready["seen"]


@pytest.mark.parametrize("texts", ["no list", [], ["a", " "], ["a", 1], ["a"] * 33, ["a" * 2001]])
def test_unusable_texts_are_refused(client, ready, texts) -> None:
    response = post(client, ready["audio"], texts)

    assert response.status_code == 400
    assert "'texts'" in response.json()["error"]["message"]
    assert not ready["seen"]


def test_a_clip_longer_than_one_window_is_refused(client, ready, tmp_path: Path) -> None:
    long = tmp_path / "long.wav"
    write_silence(long, 36.0)
    response = post(client, long, ["a"])

    assert response.status_code == 400
    assert "35 seconds" in response.json()["error"]["message"]


def test_a_language_cohere_does_not_know_is_refused(client, ready) -> None:
    response = post(client, ready["audio"], ["a"], language="xx")

    assert response.status_code == 400
    assert "'language'" in response.json()["error"]["message"]


def test_without_an_installed_cohere_the_answer_is_503(client, ready, settings) -> None:
    settings.VOXHELM_COHERE_MODEL_DIR = ""

    assert post(client, ready["audio"], ["a"]).status_code == 503


@pytest.mark.skipif(importlib.util.find_spec("mlx") is None, reason="needs mlx")
def test_the_sum_covers_each_texts_own_tokens_only() -> None:
    import mlx.core as mx

    vocabulary, end = 7, 6
    texts = {"short": [1], "longer": [2, 3, 4]}

    class Model:
        """Expects token n+1 after token n with probability 1/2, all others share the rest."""

        config = types.SimpleNamespace(eos_token_id=end)
        _tokenizer = types.SimpleNamespace(
            encode=lambda text, add_special_tokens: types.SimpleNamespace(ids=texts[text])
        )
        model = {
            "encoder": types.SimpleNamespace(
                subsampler=types.SimpleNamespace(
                    layers=[types.SimpleNamespace(weight=mx.zeros(1, mx.float32))]
                )
            ),
            "decoder": types.SimpleNamespace(proj=lambda encoded: encoded),
        }

        def _frontend(self, waveforms: list[Any]) -> tuple[Any, Any]:
            return waveforms[0][None], mx.array([waveforms[0].size])

        def encode(self, features: Any, lengths: Any) -> tuple[Any, Any, None]:
            return features, mx.ones((1, 4)), None

        def prompt_tokens(self, language: str, transcript_mode: str) -> list[int]:
            assert (language, transcript_mode) == ("de", "clean")
            return [0, 0]

        def make_cache(self) -> None:
            return None

        def decode(self, ids: Any, memory: Any, valid: Any, cache: None) -> Any:
            assert memory.shape[0] == valid.shape[0] == ids.shape[0]
            follows = mx.arange(vocabulary) == (ids + 1)[..., None]
            return mx.where(follows, mx.log(mx.array(0.5)), mx.log(mx.array(0.5 / 6)))

    scores = cohere_scores.score_texts(Model(), bytes(64), "de", ["longer", "short"])

    hit, miss = -0.6931, -2.4849
    # 0>2 miss, 2>3 hit, 3>4 hit, 4>end miss; 0>1 hit, 1>end miss.
    assert scores == pytest.approx([2 * hit + 2 * miss, hit + miss], abs=1e-3)
