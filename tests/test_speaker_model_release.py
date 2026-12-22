from __future__ import annotations

import gc
import sys
import types
import weakref
from typing import Any

import pytest

from transcriptions import diarization as d
from transcriptions.known_speakers import embedding_backend


@pytest.fixture(autouse=True)
def empty_caches() -> Any:
    d.get_pyannote_diarization_backend.cache_clear()
    embedding_backend.get_pyannote_embedding_backend.cache_clear()
    yield
    d.get_pyannote_diarization_backend.cache_clear()
    embedding_backend.get_pyannote_embedding_backend.cache_clear()


def fake_torch(monkeypatch: Any, *, mps: bool, cuda: bool) -> list[str]:
    emptied: list[str] = []
    torch = types.ModuleType("torch")
    torch.backends = types.SimpleNamespace(  # type: ignore[attr-defined]
        mps=types.SimpleNamespace(is_available=lambda: mps)
    )
    torch.mps = types.SimpleNamespace(empty_cache=lambda: emptied.append("mps"))  # type: ignore[attr-defined]
    torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_initialized=lambda: cuda, empty_cache=lambda: emptied.append("cuda")
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    return emptied


def cache_both() -> tuple[Any, Any]:
    pipeline = d.get_pyannote_diarization_backend(model_name="m", auth_token="t", device_name="cpu")
    embedding = embedding_backend.get_pyannote_embedding_backend(
        model_name="e", auth_token="t", device_name="cpu"
    )
    return pipeline, embedding


def test_release_drops_both_models_and_empties_the_device_cache(monkeypatch) -> None:
    emptied = fake_torch(monkeypatch, mps=True, cuda=False)
    pipeline, embedding = cache_both()
    refs = [weakref.ref(pipeline), weakref.ref(embedding)]
    del pipeline, embedding

    assert embedding_backend.release_speaker_models() is True

    gc.collect()
    assert [ref() for ref in refs] == [None, None]
    assert emptied == ["mps"]
    assert d.get_pyannote_diarization_backend.cache_info().currsize == 0
    assert embedding_backend.get_pyannote_embedding_backend.cache_info().currsize == 0


def test_release_without_models_still_empties_an_initialized_cuda_cache(monkeypatch) -> None:
    emptied = fake_torch(monkeypatch, mps=False, cuda=True)

    assert embedding_backend.release_speaker_models() is False
    assert emptied == ["cuda"]


def test_a_failing_device_cache_release_never_fails_the_job(monkeypatch, caplog) -> None:
    fake_torch(monkeypatch, mps=True, cuda=False)

    def fail() -> None:
        raise RuntimeError("pending device error")

    monkeypatch.setattr(sys.modules["torch"].mps, "empty_cache", fail)
    cache_both()

    assert embedding_backend.release_speaker_models() is True
    assert d.get_pyannote_diarization_backend.cache_info().currsize == 0
    assert "could not empty the torch device cache" in caplog.text


def test_release_without_torch_loaded_never_imports_it(monkeypatch) -> None:
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    cache_both()

    assert embedding_backend.release_speaker_models() is True
    assert "torch" not in sys.modules


def record_releases(monkeypatch) -> list[bool]:
    releases: list[bool] = []

    def release() -> bool:
        releases.append(True)
        return True

    monkeypatch.setattr(embedding_backend, "release_speaker_models", release)
    return releases


def test_block_releases_after_success(monkeypatch) -> None:
    releases = record_releases(monkeypatch)

    with embedding_backend.speaker_models_released():
        assert releases == []

    assert releases == [True]


def test_failed_block_frees_what_its_frames_held_before_the_release(monkeypatch) -> None:
    class Tensor:
        pass

    held: list[weakref.ref[Tensor]] = []
    alive_at_release: list[bool] = []

    def release() -> bool:
        gc.collect()
        alive_at_release.append(held[0]() is not None)
        return True

    monkeypatch.setattr(embedding_backend, "release_speaker_models", release)

    def diarize() -> None:
        tensor = Tensor()
        held.append(weakref.ref(tensor))
        raise RuntimeError("diarization failed")

    with pytest.raises(RuntimeError, match="diarization failed"):
        with embedding_backend.speaker_models_released():
            diarize()

    assert alive_at_release == [False]
