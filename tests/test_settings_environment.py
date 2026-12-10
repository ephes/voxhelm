import ast
import re
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ROOT / "config" / "settings.py"


@pytest.mark.parametrize("value", ["0", "-1", "invalid"])
@pytest.mark.parametrize(
    "name",
    [
        "VOXHELM_WYOMING_SAMPLES_PER_CHUNK",
        "VOXHELM_TTS_MAX_INPUT_CHARS",
        "VOXHELM_MAX_UPLOAD_BYTES",
    ],
)
def test_positive_limits_checked_at_startup(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        runpy.run_path(str(SETTINGS))


def test_unknown_tts_backend_rejected_at_startup(monkeypatch):
    monkeypatch.setenv("VOXHELM_TTS_BACKEND", "pipre")
    with pytest.raises(ValueError, match="VOXHELM_TTS_BACKEND"):
        runpy.run_path(str(SETTINGS))


@pytest.mark.parametrize(
    ("name", "value", "match"),
    [
        ("VOXHELM_STT_BACKEND", "cohere", "VOXHELM_STT_BACKEND"),
        ("VOXHELM_STT_FALLBACK_BACKEND", "cohere", "VOXHELM_STT_BACKEND"),
        ("VOXHELM_COHERE_TRANSCRIPT_MODE", "tidy", "VOXHELM_COHERE_TRANSCRIPT_MODE"),
        ("VOXHELM_DICTATION_REPLACEMENTS_SCOPE", "some", "VOXHELM_DICTATION_REPLACEMENTS_SCOPE"),
    ],
)
def test_dictation_settings_checked_at_startup(monkeypatch, name, value, match):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=match):
        runpy.run_path(str(SETTINGS))


def test_environment_settings_documented():
    names = {
        call.args[0].value
        for call in ast.walk(ast.parse(SETTINGS.read_text()))
        if isinstance(call, ast.Call)
        and call.args
        and (ast.unparse(call.func) == "os.getenv" or ast.unparse(call.func).startswith("env_"))
        and isinstance(call.args[0], ast.Constant)
    }
    documented = set(re.findall(r"\b[A-Z][A-Z_0-9]+\b", (ROOT / "README.md").read_text()))
    assert not names - documented
