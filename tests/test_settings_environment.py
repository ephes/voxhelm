import ast
import os
import re
import runpy
import shlex
from pathlib import Path
from urllib.parse import urlparse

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


def test_readme_example_environment_works(monkeypatch):
    """The optional-settings block loads, keeps HF_TOKEN and admits the README's media URLs."""
    readme = (ROOT / "README.md").read_text()
    block = readme.split("Optional settings:", 1)[1].split("```bash\n", 1)[1].split("```", 1)[0]
    exports = [
        shlex.split(line, comments=True)[1].split("=", 1)
        for line in block.splitlines()
        if line.startswith("export ")
    ]
    assert exports
    for name in [name for name in os.environ if name.startswith(("VOXHELM_", "DJANGO_"))]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("DJANGO_SECRET_KEY", "test")
    monkeypatch.setenv("HF_TOKEN", "from-hf-token")
    for name, value in exports:
        monkeypatch.setenv(name, value)

    settings = runpy.run_path(str(SETTINGS))

    assert settings["VOXHELM_HUGGINGFACE_TOKEN"] == "from-hf-token"
    urls = re.findall(r'"url": ?"([^"]+)"', readme)
    assert urls
    assert {urlparse(url).hostname for url in urls} <= settings["VOXHELM_ALLOWED_URL_HOSTS"]
