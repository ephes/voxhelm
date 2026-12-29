from __future__ import annotations

import sys
import tempfile
import wave
from pathlib import Path

import pytest

from synthesis.service import (
    ExportedAudio,
    InstalledVoice,
    PiperBackend,
    RoutingDetection,
    SynthesisResult,
    SynthesizeParams,
    VoiceRegistry,
    build_voice_metadata,
    build_voice_registry,
    detect_routing_language,
    discover_installed_voices,
    export_audio,
    synthesize_text,
)
from tests.fake_programs import write_program
from tests.real_time import (
    STUCK_SECONDS,
    announce_and_get_stuck,
    assert_interrupted,
    expire_deadline_once_exists,
)


def write_voice_fixture(tmp_path: Path, voice_name: str) -> tuple[Path, Path]:
    model_path = tmp_path / f"{voice_name}.onnx"
    config_path = tmp_path / f"{voice_name}.onnx.json"
    model_path.write_bytes(b"model")
    config_path.write_text('{"speaker_id_map": {"speaker_0": 0}}', encoding="utf-8")
    return model_path, config_path


def test_discover_installed_voices_reads_configured_voices(tmp_path: Path) -> None:
    write_voice_fixture(tmp_path, "en_US-lessac-medium")

    discovered = discover_installed_voices(
        voice_dir=tmp_path,
        configured_voices=["en_US-lessac-medium"],
    )

    assert list(discovered) == ["en_US-lessac-medium"]
    assert discovered["en_US-lessac-medium"].languages == ("en", "en_US")


def test_build_voice_metadata_reads_speakers(tmp_path: Path) -> None:
    model_path, config_path = write_voice_fixture(tmp_path, "de_DE-thorsten-high")

    metadata = build_voice_metadata(
        voice_name="de_DE-thorsten-high",
        model_path=model_path,
        config_path=config_path,
    )

    assert metadata.speakers == ("speaker_0",)


def test_piper_backend_resolves_voice_by_language(tmp_path: Path) -> None:
    model_path, config_path = write_voice_fixture(tmp_path, "en_US-lessac-medium")
    backend = PiperBackend(
        voice_dir=tmp_path,
        configured_voices=["en_US-lessac-medium"],
        default_voice="en_US-lessac-medium",
        language_voices={"en": "en_US-lessac-medium"},
    )

    resolved = backend.resolve_voice(voice=None, language="en")

    assert resolved == InstalledVoice(
        key="en_US-lessac-medium",
        name="en_US-lessac-medium",
        backend="piper",
        languages=("en", "en_US"),
        artifacts={"model": model_path, "config": config_path},
        speakers=("speaker_0",),
    )
    assert resolved.model_path == model_path
    assert resolved.config_path == config_path


def _isolated_tempdir(monkeypatch, tmp_path: Path) -> Path:
    """Route ``tempfile.NamedTemporaryFile`` into an empty dir we can inspect."""
    temp_dir = tmp_path / "tmp"
    temp_dir.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp_dir))
    return temp_dir


class _RaisingPiperVoice:
    def synthesize(self, text, syn_config=None):
        raise RuntimeError("piper exploded")


class _SilentPiperVoice:
    def synthesize(self, text, syn_config=None):
        from types import SimpleNamespace

        yield SimpleNamespace(
            sample_rate=22050,
            sample_width=2,
            sample_channels=1,
            audio_int16_bytes=b"\x00\x00" * 2205,
        )


def _piper_backend(tmp_path: Path) -> PiperBackend:
    voice_dir = tmp_path / "voices"
    voice_dir.mkdir()
    write_voice_fixture(voice_dir, "en_US-lessac-medium")
    return PiperBackend(
        voice_dir=voice_dir,
        configured_voices=["en_US-lessac-medium"],
        default_voice="en_US-lessac-medium",
        language_voices={},
    )


def _piper_params() -> SynthesizeParams:
    return SynthesizeParams(request_model="auto", voice=None, language=None, speed=1.0)


def test_piper_synthesize_failure_removes_temp_wav(monkeypatch, tmp_path: Path) -> None:
    pytest.importorskip("piper")
    temp_dir = _isolated_tempdir(monkeypatch, tmp_path)
    backend = _piper_backend(tmp_path)
    monkeypatch.setattr("synthesis.service.load_piper_voice", lambda _voice: _RaisingPiperVoice())

    with pytest.raises(RuntimeError, match="piper exploded"):
        backend.synthesize("Hello.", _piper_params())

    assert list(temp_dir.iterdir()) == []


def test_piper_synthesize_readback_failure_removes_temp_wav(monkeypatch, tmp_path: Path) -> None:
    pytest.importorskip("piper")
    temp_dir = _isolated_tempdir(monkeypatch, tmp_path)
    backend = _piper_backend(tmp_path)
    monkeypatch.setattr("synthesis.service.load_piper_voice", lambda _voice: _SilentPiperVoice())
    real_open = wave.open

    def _open(path, mode):
        if mode == "rb":
            raise wave.Error("unreadable wav")
        return real_open(path, mode)

    monkeypatch.setattr(wave, "open", _open)

    with pytest.raises(RuntimeError, match="Piper returned invalid WAV"):
        backend.synthesize("Hello.", _piper_params())

    assert list(temp_dir.iterdir()) == []


def test_piper_synthesize_success_keeps_output_for_caller(monkeypatch, tmp_path: Path) -> None:
    pytest.importorskip("piper")
    temp_dir = _isolated_tempdir(monkeypatch, tmp_path)
    backend = _piper_backend(tmp_path)
    monkeypatch.setattr("synthesis.service.load_piper_voice", lambda _voice: _SilentPiperVoice())

    result = backend.synthesize("Hello.", _piper_params())

    assert result.audio_path.parent == temp_dir
    assert result.audio_path.exists()
    assert result.duration_seconds == 0.1
    result.audio_path.unlink()


def test_export_audio_missing_ffmpeg_removes_target(monkeypatch, tmp_path: Path, settings) -> None:
    temp_dir = _isolated_tempdir(monkeypatch, tmp_path)
    wav_path = tmp_path / "speech.wav"
    wav_path.write_bytes(b"RIFF")
    result = SynthesisResult(
        audio_path=wav_path,
        backend_name="piper",
        model_name="piper",
        voice_name="en_US-lessac-medium",
        language="en",
        sample_rate=22050,
        sample_width=2,
        channels=1,
        duration_seconds=1.0,
    )
    settings.VOXHELM_FFMPEG_BIN = str(tmp_path / "no-such-ffmpeg")

    with pytest.raises(RuntimeError, match="Audio conversion could not start ffmpeg"):
        export_audio(result, output_format="mp3")

    assert list(temp_dir.iterdir()) == []
    assert wav_path.exists()


def test_build_voice_registry_lists_piper_voices(tmp_path: Path, settings) -> None:
    write_voice_fixture(tmp_path, "en_US-lessac-medium")
    settings.VOXHELM_TTS_BACKEND = "piper"
    settings.VOXHELM_PIPER_VOICE_DIR = tmp_path
    settings.VOXHELM_PIPER_VOICES = ["en_US-lessac-medium"]

    registry = build_voice_registry()

    assert [voice.key for voice in registry.voices] == ["en_US-lessac-medium"]
    assert registry.voices[0].backend == "piper"
    assert registry.default_backend == "piper"


def test_voice_registry_dispatches_known_voice_to_its_backend() -> None:
    registry = VoiceRegistry(
        voices=(
            InstalledVoice(
                key="kokoro-martin",
                name="kokoro-martin",
                backend="kokoro",
                languages=("de",),
                artifacts={},
            ),
        ),
        default_backend="piper",
    )

    assert registry.resolve_backend(voice="kokoro-martin", request_model="auto") == "kokoro"
    # Case-insensitive alias resolves to the same backend.
    assert registry.resolve_backend(voice="KOKORO-MARTIN", request_model="auto") == "kokoro"


def test_voice_registry_unknown_or_unpinned_voice_uses_default_backend() -> None:
    registry = VoiceRegistry(voices=(), default_backend="piper")

    assert registry.resolve_backend(voice=None, request_model="auto") == "piper"
    assert registry.resolve_backend(voice="", request_model="tts-1") == "piper"
    # A pinned voice the registry does not know (e.g. a language alias) also
    # falls back to the default backend so that backend resolves it internally.
    assert registry.resolve_backend(voice="de", request_model="auto") == "piper"


def test_voice_registry_default_backend_follows_configuration() -> None:
    registry = VoiceRegistry(voices=(), default_backend="kokoro")

    assert registry.resolve_backend(voice=None, request_model="auto") == "kokoro"


def test_export_audio_returns_wav_without_conversion(tmp_path: Path) -> None:
    wav_path = tmp_path / "speech.wav"
    wav_path.write_bytes(b"RIFF")
    result = SynthesisResult(
        audio_path=wav_path,
        backend_name="piper",
        model_name="piper",
        voice_name="en_US-lessac-medium",
        language="en",
        sample_rate=22050,
        sample_width=2,
        channels=1,
        duration_seconds=1.0,
    )

    exported = export_audio(result, output_format="wav")

    assert exported == ExportedAudio(path=wav_path, format_name="wav", content_type="audio/wav")


def test_export_audio_handles_non_utf8_ffmpeg_stderr(tmp_path: Path, settings, caplog) -> None:
    fake_ffmpeg = tmp_path / "fake-ffmpeg.py"
    fake_ffmpeg.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "sys.stderr.buffer.write(b'bad byte: \\xf0')\n"
        "raise SystemExit(1)\n",
        encoding="utf-8",
    )
    fake_ffmpeg.chmod(0o755)
    wav_path = tmp_path / "speech.wav"
    wav_path.write_bytes(b"RIFF")
    result = SynthesisResult(
        audio_path=wav_path,
        backend_name="piper",
        model_name="piper",
        voice_name="en_US-lessac-medium",
        language="en",
        sample_rate=22050,
        sample_width=2,
        channels=1,
        duration_seconds=1.0,
    )
    settings.VOXHELM_FFMPEG_BIN = str(fake_ffmpeg)

    with caplog.at_level("WARNING", logger="synthesis.service"):
        with pytest.raises(RuntimeError, match=r"^Audio conversion failed\.$"):
            export_audio(result, output_format="mp3")
    # Tool output reaches the operator log only, decoded with replacement.
    assert "bad byte: \ufffd" in caplog.text


def test_export_audio_rejects_unknown_format(tmp_path: Path) -> None:
    wav_path = tmp_path / "speech.wav"
    wav_path.write_bytes(b"RIFF")
    result = SynthesisResult(
        audio_path=wav_path,
        backend_name="piper",
        model_name="piper",
        voice_name="en_US-lessac-medium",
        language="en",
        sample_rate=22050,
        sample_width=2,
        channels=1,
        duration_seconds=1.0,
    )

    with pytest.raises(RuntimeError, match="Unsupported audio format"):
        export_audio(result, output_format="flac")


# --------------------------------------------------------------------------- #
# Language routing (synthesize_text)
# --------------------------------------------------------------------------- #


class CapturingBackend:
    """Backend stub that records the params it receives and echoes them back."""

    def __init__(self) -> None:
        self.params: SynthesizeParams | None = None

    def synthesize(self, text: str, params: SynthesizeParams) -> SynthesisResult:
        del text
        self.params = params
        return SynthesisResult(
            audio_path=Path("/tmp/routing-test.wav"),
            backend_name="kokoro",
            model_name="kokoro",
            voice_name=params.voice or "",
            language=params.language,
            sample_rate=24000,
            sample_width=2,
            channels=1,
            duration_seconds=1.0,
        )


def _registry_with(voice_key: str, backend: str = "kokoro") -> VoiceRegistry:
    return VoiceRegistry(
        voices=(
            InstalledVoice(
                key=voice_key, name=voice_key, backend=backend, languages=(), artifacts={}
            ),
        ),
        default_backend="piper",
    )


def _run_synthesize(monkeypatch, text: str, params: SynthesizeParams) -> CapturingBackend:
    backend = CapturingBackend()
    monkeypatch.setattr("synthesis.service.get_backend_service", lambda _params: backend)
    synthesize_text(text, params)
    return backend


def _forbid_detector(monkeypatch) -> None:
    def _fail(_text: str):  # pragma: no cover - only invoked on floor-logic bugs
        raise AssertionError("detector must not be consulted")

    monkeypatch.setattr("synthesis.service.detect_routing_language", _fail)


def test_synthesize_text_routing_off_passes_identical_params(monkeypatch, settings) -> None:
    # Regression: with routing disabled the params reach the backend unchanged
    # (same object) and the detector is never consulted.
    settings.VOXHELM_TTS_LANGUAGE_ROUTING = False
    settings.VOXHELM_TTS_LANGUAGE_VOICES = {"en": "kokoro-af_heart"}
    _forbid_detector(monkeypatch)
    params = SynthesizeParams(
        request_model="tts-1", voice="de_DE-thorsten-high", language="de", speed=1.0
    )

    backend = _run_synthesize(monkeypatch, "This is clearly English text right here.", params)

    assert backend.params is params


def test_synthesize_text_routes_german_text_to_mapped_voice(monkeypatch, settings) -> None:
    settings.VOXHELM_TTS_LANGUAGE_ROUTING = True
    settings.VOXHELM_TTS_LANGUAGE_VOICES = {"de": "kokoro-martin", "en": "kokoro-af_heart"}
    monkeypatch.setattr(
        "synthesis.service.detect_routing_language",
        lambda _text: RoutingDetection("de", 0.99),
    )
    monkeypatch.setattr(
        "synthesis.service.build_voice_registry", lambda: _registry_with("kokoro-martin")
    )
    params = SynthesizeParams(
        request_model="auto", voice="en_US-lessac-medium", language="en", speed=1.0
    )

    backend = _run_synthesize(monkeypatch, "Ein hinreichend langer deutscher Satz.", params)

    # Mapped voice AND detected language are effective end-to-end.
    assert backend.params is not None
    assert backend.params.voice == "kokoro-martin"
    assert backend.params.language == "de"


def test_synthesize_text_routes_english_text_to_mapped_voice(monkeypatch, settings) -> None:
    settings.VOXHELM_TTS_LANGUAGE_ROUTING = True
    settings.VOXHELM_TTS_LANGUAGE_VOICES = {"de": "kokoro-martin", "en": "kokoro-af_heart"}
    monkeypatch.setattr(
        "synthesis.service.detect_routing_language",
        lambda _text: RoutingDetection("en", 0.97),
    )
    monkeypatch.setattr(
        "synthesis.service.build_voice_registry", lambda: _registry_with("kokoro-af_heart")
    )
    # Pinned to a German voice/language, yet English text overrides both.
    params = SynthesizeParams(
        request_model="auto", voice="de_DE-thorsten-high", language="de", speed=1.0
    )

    backend = _run_synthesize(monkeypatch, "A sufficiently long English sentence here.", params)

    assert backend.params is not None
    assert backend.params.voice == "kokoro-af_heart"
    assert backend.params.language == "en"


def test_synthesize_text_short_text_stays_on_pinned_voice(monkeypatch, settings) -> None:
    settings.VOXHELM_TTS_LANGUAGE_ROUTING = True
    settings.VOXHELM_TTS_LANGUAGE_VOICES = {"en": "kokoro-af_heart"}
    # Below the 20-char floor: the detector must not even be consulted.
    _forbid_detector(monkeypatch)
    params = SynthesizeParams(
        request_model="auto", voice="de_DE-thorsten-high", language="de", speed=1.0
    )

    backend = _run_synthesize(monkeypatch, "Okay", params)

    assert backend.params is params


def test_synthesize_text_low_confidence_stays_on_pinned_voice(monkeypatch, settings) -> None:
    settings.VOXHELM_TTS_LANGUAGE_ROUTING = True
    settings.VOXHELM_TTS_LANGUAGE_VOICES = {"en": "kokoro-af_heart"}
    monkeypatch.setattr(
        "synthesis.service.detect_routing_language",
        lambda _text: RoutingDetection("en", 0.50),
    )
    params = SynthesizeParams(
        request_model="auto", voice="de_DE-thorsten-high", language="de", speed=1.0
    )

    backend = _run_synthesize(monkeypatch, "Ambiguous but long enough text here.", params)

    assert backend.params is params


def test_synthesize_text_unmapped_language_stays_on_pinned_voice(monkeypatch, settings) -> None:
    settings.VOXHELM_TTS_LANGUAGE_ROUTING = True
    settings.VOXHELM_TTS_LANGUAGE_VOICES = {"en": "kokoro-af_heart"}
    # Detected German, but only English is mapped -> no routing.
    monkeypatch.setattr(
        "synthesis.service.detect_routing_language",
        lambda _text: RoutingDetection("de", 0.99),
    )
    params = SynthesizeParams(
        request_model="auto", voice="de_DE-thorsten-high", language="de", speed=1.0
    )

    backend = _run_synthesize(monkeypatch, "Ein hinreichend langer deutscher Satz.", params)

    assert backend.params is params


def test_synthesize_text_unregistered_voice_warns_and_falls_back(
    monkeypatch, settings, caplog
) -> None:
    settings.VOXHELM_TTS_LANGUAGE_ROUTING = True
    settings.VOXHELM_TTS_LANGUAGE_VOICES = {"de": "kokoro-martin"}
    monkeypatch.setattr(
        "synthesis.service.detect_routing_language",
        lambda _text: RoutingDetection("de", 0.99),
    )
    # Mapped voice is not in the registry (empty registry) -> fall back + warn.
    monkeypatch.setattr(
        "synthesis.service.build_voice_registry",
        lambda: VoiceRegistry(voices=(), default_backend="piper"),
    )
    params = SynthesizeParams(
        request_model="auto", voice="de_DE-thorsten-high", language="de", speed=1.0
    )

    with caplog.at_level("WARNING"):
        backend = _run_synthesize(monkeypatch, "Ein hinreichend langer deutscher Satz.", params)

    assert backend.params is params
    assert "kokoro-martin" in caplog.text


def test_synthesize_text_registry_failure_warns_and_falls_back(
    monkeypatch, settings, caplog
) -> None:
    settings.VOXHELM_TTS_LANGUAGE_ROUTING = True
    settings.VOXHELM_TTS_LANGUAGE_VOICES = {"de": "kokoro-martin"}
    monkeypatch.setattr(
        "synthesis.service.detect_routing_language",
        lambda _text: RoutingDetection("de", 0.99),
    )

    def _broken_registry() -> VoiceRegistry:
        raise OSError("voice artifact unreadable")

    monkeypatch.setattr("synthesis.service.build_voice_registry", _broken_registry)
    params = SynthesizeParams(
        request_model="auto", voice="de_DE-thorsten-high", language="de", speed=1.0
    )

    with caplog.at_level("WARNING"):
        backend = _run_synthesize(monkeypatch, "Ein hinreichend langer deutscher Satz.", params)

    assert backend.params is params
    assert "registry lookup failed" in caplog.text


def test_synthesize_text_routing_bypass_field_skips_detection(monkeypatch, settings) -> None:
    settings.VOXHELM_TTS_LANGUAGE_ROUTING = True
    settings.VOXHELM_TTS_LANGUAGE_VOICES = {"en": "kokoro-af_heart"}
    # routing=False on the request must skip detection entirely.
    _forbid_detector(monkeypatch)
    params = SynthesizeParams(
        request_model="kokoro",
        voice="kokoro-martin",
        language=None,
        speed=1.0,
        routing=False,
    )

    backend = _run_synthesize(monkeypatch, "A sufficiently long English sentence here.", params)

    assert backend.params is params


def test_detect_routing_language_is_restricted_to_de_en() -> None:
    pytest.importorskip("lingua")

    german = detect_routing_language("Das Wetter ist heute wirklich schön und sehr warm.")
    english = detect_routing_language("The weather today is really nice and very warm.")
    french = detect_routing_language("Bonjour, comment allez-vous aujourd'hui mes chers amis?")

    assert german is not None and german.language == "de" and german.confidence >= 0.90
    assert english is not None and english.language == "en" and english.confidence >= 0.90
    # A third language is forced into one of the two restricted candidates.
    assert french is not None and french.language in {"de", "en"}


def test_synthesize_text_real_lingua_routes_english(monkeypatch, settings) -> None:
    # End-to-end routing with the REAL lingua detector (not monkeypatched).
    pytest.importorskip("lingua")
    settings.VOXHELM_TTS_LANGUAGE_ROUTING = True
    settings.VOXHELM_TTS_LANGUAGE_VOICES = {"de": "kokoro-martin", "en": "kokoro-af_heart"}
    monkeypatch.setattr(
        "synthesis.service.build_voice_registry", lambda: _registry_with("kokoro-af_heart")
    )
    params = SynthesizeParams(
        request_model="auto", voice="de_DE-thorsten-high", language="de", speed=1.0
    )

    backend = _run_synthesize(
        monkeypatch, "The weather today is really nice and very warm.", params
    )

    assert backend.params is not None
    assert backend.params.voice == "kokoro-af_heart"
    assert backend.params.language == "en"


# --------------------------------------------------------------------------- #
# Backend dispatch through the REAL registry (routing vs. explicit model)
# --------------------------------------------------------------------------- #


def _configure_real_registry(tmp_path: Path, settings) -> None:
    """Populate settings with a real Piper + Kokoro registry backed by fixtures.

    Both backends contribute one voice via on-disk artifacts so
    ``build_voice_registry`` / ``resolve_backend`` run for real (not monkeypatched)
    and the backend is chosen from the registry, not a stub.
    """
    piper_dir = tmp_path / "piper"
    piper_dir.mkdir()
    (piper_dir / "de_DE-thorsten-high.onnx").write_bytes(b"model")
    (piper_dir / "de_DE-thorsten-high.onnx.json").write_text("{}", encoding="utf-8")
    kokoro_dir = tmp_path / "kokoro"
    kokoro_dir.mkdir()
    (kokoro_dir / "kokoro-martin.onnx").write_bytes(b"onnx")
    (kokoro_dir / "voices-martin.npz").write_bytes(b"npz")

    settings.VOXHELM_TTS_BACKEND = "piper"
    settings.VOXHELM_PIPER_VOICE_DIR = piper_dir
    settings.VOXHELM_PIPER_VOICES = ["de_DE-thorsten-high"]
    settings.VOXHELM_KOKORO_MODEL_DIR = kokoro_dir
    settings.VOXHELM_KOKORO_MODELS = {
        "kokoro-martin": {
            "model": "kokoro-martin.onnx",
            "voicepack": "voices-martin.npz",
            "voicepack_key": "martin",
            "language": "de",
        }
    }
    settings.VOXHELM_KOKORO_DEFAULT_VOICE = ""
    settings.VOXHELM_ESPEAK_LIBRARY = ""


def _stub_kokoro_synthesize(monkeypatch) -> dict:
    """Stub the real KokoroBackend.synthesize (no ONNX/espeak) and echo params."""
    captured: dict = {}

    def fake_synth(self, text, params):  # noqa: ANN001 - test stub
        del text
        captured["params"] = params
        return SynthesisResult(
            audio_path=Path("/tmp/dispatch-test.wav"),
            backend_name="kokoro",
            model_name="kokoro",
            voice_name=params.voice or "",
            language=params.language,
            sample_rate=24000,
            sample_width=2,
            channels=1,
            duration_seconds=1.0,
        )

    monkeypatch.setattr("synthesis.kokoro.KokoroBackend.synthesize", fake_synth)
    return captured


def test_synthesize_text_routing_releases_pinned_model_to_kokoro_backend(
    tmp_path: Path, settings, monkeypatch
) -> None:
    # A request pinned to the Piper model, whose text routes to a Kokoro-mapped
    # voice, must dispatch to the KOKORO backend: routing releases the pinned
    # request_model so registry dispatch follows the mapped voice's backend.
    _configure_real_registry(tmp_path, settings)
    settings.VOXHELM_TTS_LANGUAGE_ROUTING = True
    settings.VOXHELM_TTS_LANGUAGE_VOICES = {"de": "kokoro-martin", "en": "kokoro-af_heart"}
    monkeypatch.setattr(
        "synthesis.service.detect_routing_language",
        lambda _text: RoutingDetection("de", 0.99),
    )
    captured = _stub_kokoro_synthesize(monkeypatch)

    params = SynthesizeParams(
        request_model="piper", voice="de_DE-thorsten-high", language="de", speed=1.0
    )
    result = synthesize_text("Ein hinreichend langer deutscher Satz.", params)

    # Real dispatch selected the Kokoro backend for the routed voice...
    assert result.backend_name == "kokoro"
    assert result.voice_name == "kokoro-martin"
    # ...and the explicitly pinned model was released to the auto name so it can
    # never hold the routed voice on the wrong (Piper) backend.
    assert captured["params"].request_model == "auto"
    assert captured["params"].voice == "kokoro-martin"
    assert captured["params"].language == "de"


def test_synthesize_text_explicit_kokoro_model_forces_backend_with_routing_off(
    tmp_path: Path, settings, monkeypatch
) -> None:
    # Existing explicit-model semantics stay intact: with routing OFF, an explicit
    # request_model="kokoro" still forces the Kokoro backend even though the
    # default backend is Piper and no Kokoro voice is pinned.
    _configure_real_registry(tmp_path, settings)
    settings.VOXHELM_TTS_LANGUAGE_ROUTING = False
    _forbid_detector(monkeypatch)
    captured = _stub_kokoro_synthesize(monkeypatch)

    params = SynthesizeParams(request_model="kokoro", voice=None, language=None, speed=1.0)
    result = synthesize_text("Ein hinreichend langer deutscher Satz.", params)

    assert result.backend_name == "kokoro"
    # request_model reaches the backend unchanged (routing did not touch it).
    assert captured["params"].request_model == "kokoro"


@pytest.mark.parametrize("changed_artifact", ["model", "config"])
def test_piper_cache_tracks_artifact_identity(monkeypatch, tmp_path, changed_artifact):
    import sys
    from types import SimpleNamespace

    from synthesis import service

    service._PIPER_VOICE_CACHE.clear()
    calls = []

    def load(model, *, config_path):
        loaded = object()
        calls.append((model, config_path, loaded))
        return loaded

    monkeypatch.setitem(
        sys.modules, "piper", SimpleNamespace(PiperVoice=SimpleNamespace(load=load))
    )

    def voice_at(root):
        root.mkdir()
        model = root / "voice.onnx"
        config = root / "voice.json"
        model.write_bytes(b"model")
        config.write_text("{}")
        return InstalledVoice(
            key="same",
            name="same",
            backend="piper",
            languages=("en",),
            artifacts={"model": model, "config": config},
        )

    try:
        a = voice_at(tmp_path / "a")
        b = voice_at(tmp_path / "b")
        first = service.load_piper_voice(a)
        assert service.load_piper_voice(a) is first
        second = service.load_piper_voice(b)
        assert second is not first
        assert service.load_piper_voice(b) is second
        # Atomic replacement with identical bytes still changes the inode.
        artifact = a.artifacts[changed_artifact]
        replacement = artifact.with_suffix(".replacement")
        replacement.write_bytes(artifact.read_bytes())
        replacement.replace(artifact)
        third = service.load_piper_voice(a)
        assert third is not first
        assert service.load_piper_voice(a) is third
        # Explicit timestamp change avoids relying on clock resolution or sleeps.
        import os

        old_stat = artifact.stat()
        artifact.write_bytes(b"changed")
        os.utime(artifact, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns + 1_000_000_000))
        fourth = service.load_piper_voice(a)
        assert fourth is not third
        assert service.load_piper_voice(a) is fourth
        assert len(calls) == 4
    finally:
        service._PIPER_VOICE_CACHE.clear()


@pytest.mark.parametrize("output_format", ["mp3", "ogg"])
@pytest.mark.parametrize(
    "failure", ["timeout", "startup", "nonzero", "empty", "symlink", "success"]
)
def test_export_audio_deadline_and_owned_cleanup(
    monkeypatch, tmp_path, settings, output_format, failure
):
    temp_dir = _isolated_tempdir(monkeypatch, tmp_path)
    source = tmp_path / "source.wav"
    source.write_bytes(b"RIFF")
    result = SynthesisResult(
        audio_path=source,
        backend_name="piper",
        model_name="piper",
        voice_name="test",
        language="en",
        sample_rate=22050,
        sample_width=2,
        channels=1,
        duration_seconds=1.0,
    )
    settings.VOXHELM_AUDIO_EXPORT_TIMEOUT_SECONDS = 2 * STUCK_SECONDS
    expire_deadline_once_exists(monkeypatch, tmp_path / "ready")
    calls = tmp_path / "calls"
    fake_ffmpeg = tmp_path / "fake-ffmpeg"
    body = {
        "timeout": announce_and_get_stuck(tmp_path / "ready"),
        "nonzero": "sys.stderr.write('failed'); raise SystemExit(1)",
        "symlink": "target.unlink()\ntarget.symlink_to(sys.argv[sys.argv.index('-i') + 1])",
        "success": "pathlib.Path(sys.argv[-1]).write_bytes(b'converted')",
    }.get(failure, "")
    partial = "target.write_bytes(b'partial')\n" if failure in {"timeout", "nonzero"} else ""
    write_program(
        fake_ffmpeg,
        "import pathlib, sys, time\n"
        f"open({str(calls)!r}, 'a').write('call\\n')\n"
        "target = pathlib.Path(sys.argv[-1])\n"
        f"{partial}"
        f"{body}\n",
    )
    settings.VOXHELM_FFMPEG_BIN = str(
        tmp_path / "missing-ffmpeg" if failure == "startup" else fake_ffmpeg
    )
    if failure == "success":
        exported = export_audio(result, output_format=output_format)
        assert exported.path.read_bytes() == b"converted"
        exported.path.unlink()
    else:
        with assert_interrupted(), pytest.raises(RuntimeError, match="Audio conversion"):
            export_audio(result, output_format=output_format)
    if failure != "startup":
        assert calls.read_text() == "call\n"
    assert list(temp_dir.iterdir()) == []
    assert source.read_bytes() == b"RIFF"


def test_piper_cache_reuses_resolved_artifacts_and_evicts_lru(monkeypatch, tmp_path):
    from dataclasses import replace
    from types import SimpleNamespace

    from synthesis import service

    monkeypatch.setattr(service, "_PIPER_CACHE_LIMIT", 2)
    monkeypatch.setattr(service, "_PIPER_VOICE_CACHE", service.OrderedDict())
    monkeypatch.setitem(
        sys.modules,
        "piper",
        SimpleNamespace(PiperVoice=SimpleNamespace(load=lambda *args, **kwargs: object())),
    )
    voices = []
    for i in range(3):
        model, config = write_voice_fixture(tmp_path, str(i))
        voices.append(build_voice_metadata(voice_name=str(i), model_path=model, config_path=config))
    first = service.load_piper_voice(voices[0])
    second = service.load_piper_voice(voices[1])
    alias = tmp_path / "alias.onnx"
    alias.symlink_to(voices[0].model_path)
    same_artifacts = replace(
        voices[0], key="alias", artifacts={"model": alias, "config": voices[0].config_path}
    )
    assert service.load_piper_voice(same_artifacts) is first  # refresh recency
    service.load_piper_voice(voices[2])
    assert len(service._PIPER_VOICE_CACHE) == 2
    assert service.load_piper_voice(voices[0]) is first
    assert service.load_piper_voice(voices[1]) is not second
