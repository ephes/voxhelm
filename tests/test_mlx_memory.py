"""Every MLX model of this process runs with a bounded buffer cache."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pytest

from transcriptions.backends.mlx import MlxWhisperBackend
from transcriptions.mlx_memory import MLX_CACHE_LIMIT_BYTES
from transcriptions.resident_models import ResidentModels
from transcriptions.types import TranscribeParams


@pytest.fixture
def events(monkeypatch) -> list[Any]:
    recorded: list[Any] = []
    core = types.ModuleType("mlx.core")
    core.set_cache_limit = recorded.append  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx", types.ModuleType("mlx"))
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    return recorded


def test_a_resident_model_loads_under_the_cache_limit(events, tmp_path: Path) -> None:
    # Cohere (control process, remote worker) and Parakeet (Wyoming) load here.
    (tmp_path / "weights").write_bytes(b"w")
    models = ResidentModels("Test", ("weights",))

    models.get(tmp_path, lambda directory: events.append("load"))

    assert events == [MLX_CACHE_LIMIT_BYTES, "load"]


def test_mlx_whisper_runs_under_the_cache_limit(events, monkeypatch, tmp_path: Path) -> None:
    def transcribe(audio: str, **kwargs: Any) -> dict[str, Any]:
        events.append("transcribe")
        return {"text": "Hallo", "segments": [], "language": "de"}

    whisper = types.SimpleNamespace(transcribe=transcribe)
    monkeypatch.setitem(sys.modules, "mlx_whisper", whisper)

    MlxWhisperBackend(model_name="m").transcribe(
        tmp_path / "a.wav", TranscribeParams(request_model="auto", prompt=None, language="de")
    )

    assert events == [MLX_CACHE_LIMIT_BYTES, "transcribe"]
