import sys
from types import SimpleNamespace

import pytest

from transcriptions.service import COHERE_MODEL_FILES, PARAKEET_MODEL_FILES

AUTH = {"HTTP_AUTHORIZATION": "Bearer test-token"}


@pytest.fixture(autouse=True)
def runtimes(settings, tmp_path, monkeypatch):
    settings.VOXHELM_STT_BACKEND = "whispercpp"
    settings.VOXHELM_STT_FALLBACK_BACKEND = "mlx"
    settings.VOXHELM_WHISPERCPP_MODEL = "model.bin"
    settings.VOXHELM_MODEL_CACHE_DIR = tmp_path
    settings.VOXHELM_WHISPERCPP_BIN = sys.executable
    settings.VOXHELM_FFMPEG_BIN = sys.executable
    settings.VOXHELM_PARAKEET_BIN = str(tmp_path / "cli")
    settings.VOXHELM_PARAKEET_MODEL_DIR = str(tmp_path)
    settings.VOXHELM_COHERE_MODEL_DIR = str(tmp_path)
    settings.VOXHELM_MLX_MODEL = "test/whisper"
    settings.VOXHELM_WHISPERKIT_ENABLED = True
    monkeypatch.setitem(sys.modules, "mlx_audio.stt", None)
    monkeypatch.setitem(sys.modules, "mlx_whisper", None)


def listed(client):
    response = client.get("/v1/models", **AUTH)
    assert response.status_code == 200
    assert response["Cache-Control"] == "no-store"
    payload = response.json()
    ids = [row["id"] for row in payload["data"]]
    assert ids == sorted(set(ids))
    assert payload == {
        "object": "list",
        "data": [
            {"id": name, "object": "model", "owned_by": "voxhelm", "created": 0} for name in ids
        ],
    }
    return set(ids)


def test_requires_producer_token_before_probing(client, monkeypatch):
    monkeypatch.setattr("transcriptions.views.sync_backend_available", lambda _: pytest.fail())
    for header in ("", "Bearer wrong"):
        response = client.get("/v1/models", HTTP_AUTHORIZATION=header)
        assert response.status_code == 401
        assert response.json()["error"]["type"] == "authentication_error"
    assert client.post("/v1/models", **AUTH).status_code == 405


def test_only_ready_primary_no_fallback_or_sidecar(client, settings, tmp_path):
    assert listed(client) == set()
    (tmp_path / "model.bin").touch()
    assert listed(client) == {"model.bin", "whisper-1", "gpt-4o-mini-transcribe"}
    settings.VOXHELM_STT_BACKEND = "mlx"
    settings.VOXHELM_STT_FALLBACK_BACKEND = "whispercpp"
    assert listed(client) == {"model.bin"}
    settings.VOXHELM_WHISPERCPP_BIN = str(tmp_path / "missing")
    assert listed(client) == set()


def test_cohere_needs_files_and_import_no_load(client, settings, tmp_path, monkeypatch):
    for name in COHERE_MODEL_FILES:
        (tmp_path / name).touch()
    assert listed(client) == set()
    monkeypatch.setitem(sys.modules, "mlx_audio.stt", SimpleNamespace(load=pytest.fail))
    assert listed(client) == {"cohere", settings.VOXHELM_COHERE_MODEL_NAME}
    settings.VOXHELM_COHERE_MODEL_NAME = "whisper-1"
    assert listed(client) == {"cohere"}
    (tmp_path / "tokenizer.json").unlink()
    assert listed(client) == set()


def test_parakeet_needs_executable_and_complete_directory(client, settings, tmp_path):
    for name in PARAKEET_MODEL_FILES:
        (tmp_path / name).touch()
    (tmp_path / "cli").touch(mode=0o600)
    assert listed(client) == set()
    (tmp_path / "cli").chmod(0o700)
    assert listed(client) == {"parakeet", settings.VOXHELM_PARAKEET_MODEL_NAME}
    (tmp_path / "model.safetensors").unlink()
    assert listed(client) == set()


def test_mlx_needs_local_weights(client, settings, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "mlx_whisper", SimpleNamespace(transcribe=pytest.fail))
    cache = SimpleNamespace(try_to_load_from_cache=lambda repo, file: str(tmp_path / file))
    monkeypatch.setitem(sys.modules, "huggingface_hub", cache)
    monkeypatch.setattr("shutil.which", lambda name: sys.executable)
    (tmp_path / "config.json").touch()
    assert listed(client) == set()
    (tmp_path / "weights.safetensors").touch()
    assert listed(client) == {settings.VOXHELM_MLX_MODEL}
