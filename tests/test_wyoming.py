from __future__ import annotations

import asyncio
import importlib.metadata
import io
import json
import wave
from dataclasses import replace
from pathlib import Path

import pytest
from django.core.exceptions import ImproperlyConfigured
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.error import Error
from wyoming.event import Event, read_event, write_event
from wyoming.info import Describe, Info
from wyoming.tts import Synthesize, SynthesizeVoice

from synthesis.service import SynthesizeParams
from transcriptions.types import TranscribeParams, TranscriptionResult
from transcriptions.wyoming import (
    WyomingSttEventHandler,
    build_wyoming_info,
    warm_up_stt,
    wyoming_tts_voice,
)
from transcriptions.wyoming_config import WyomingSttConfig, get_wyoming_stt_config


class DummyWriter:
    def __init__(self) -> None:
        self.buffer = bytearray()

    def writelines(self, chunks) -> None:
        for chunk in chunks:
            self.write(chunk)

    def write(self, chunk: bytes) -> None:
        self.buffer.extend(chunk)

    async def drain(self) -> None:
        return None

    def close(self) -> None:
        return None


def decode_single_event(writer: DummyWriter):
    return read_event(io.BytesIO(bytes(writer.buffer)))


def decode_all_events(writer: DummyWriter) -> list[Event]:
    stream = io.BytesIO(bytes(writer.buffer))
    events: list[Event] = []
    while True:
        event = read_event(stream)
        if event is None:
            return events
        events.append(event)


def limit_config(max_audio_seconds: int = 1) -> WyomingSttConfig:
    return WyomingSttConfig(
        host="127.0.0.1",
        port=10300,
        backend="whispercpp",
        model="ggml-large-v3.bin",
        language="de",
        languages=("de",),
        prompt=None,
        max_audio_seconds=max_audio_seconds,
    )


# One second of 16 kHz, 16-bit, mono PCM.
ONE_SECOND_PCM = b"\x01\x00" * 16000


def pcm_chunk(audio: bytes):
    return AudioChunk(rate=16000, width=2, channels=1, audio=audio).event()


def test_get_wyoming_stt_config_uses_dedicated_defaults(settings) -> None:
    settings.VOXHELM_STT_BACKEND = "whispercpp"
    settings.VOXHELM_WHISPERCPP_MODEL = "ggml-large-v3.bin"
    settings.VOXHELM_WYOMING_STT_BACKEND = "mlx"
    settings.VOXHELM_MLX_MODEL = "mlx-community/whisper-large-v3-mlx"
    settings.VOXHELM_WYOMING_STT_MODEL = ""
    settings.VOXHELM_WYOMING_STT_LANGUAGE = "de"
    settings.VOXHELM_WYOMING_STT_LANGUAGES = ["de", "en"]
    settings.VOXHELM_WYOMING_STT_PROMPT = "Home Assistant command"

    config = get_wyoming_stt_config()

    assert config.backend == "mlx"
    assert config.model == "mlx-community/whisper-large-v3-mlx"
    assert config.language == "de"
    assert config.languages == ("de", "en")
    assert config.prompt == "Home Assistant command"


def test_build_wyoming_info_announces_model_and_languages() -> None:
    info = build_wyoming_info(
        WyomingSttConfig(
            host="0.0.0.0",
            port=10300,
            backend="whispercpp",
            model="ggml-large-v3.bin",
            language="de",
            languages=("de", "en"),
            prompt=None,
        )
    )

    asr_program = info.asr[0]
    assert asr_program.name == "voxhelm"
    assert asr_program.models[0].name == "ggml-large-v3.bin"
    assert asr_program.models[0].languages == ["de", "en"]
    assert info.tts[0].name == "voxhelm"


def test_wyoming_handler_describe_returns_info() -> None:
    writer = DummyWriter()
    config = WyomingSttConfig(
        host="127.0.0.1",
        port=10300,
        backend="whispercpp",
        model="ggml-large-v3.bin",
        language="de",
        languages=("de",),
        prompt=None,
    )

    async def run_flow() -> None:
        handler = WyomingSttEventHandler(
            config,
            build_wyoming_info(config),
            asyncio.StreamReader(),
            writer,
        )
        await handler.handle_event(Describe().event())

    asyncio.run(run_flow())

    event = decode_single_event(writer)
    assert event is not None
    assert Info.is_type(event.type)


def test_wyoming_handler_transcribes_audio(monkeypatch) -> None:
    writer = DummyWriter()
    config = WyomingSttConfig(
        host="127.0.0.1",
        port=10300,
        backend="whispercpp",
        model="ggml-large-v3.bin",
        language="de",
        languages=("de",),
        prompt=None,
    )
    calls: list[tuple[Path, TranscribeParams]] = []

    def fake_transcribe(audio_path: Path, params: TranscribeParams) -> TranscriptionResult:
        calls.append((audio_path, params))
        with wave.open(str(audio_path), "rb") as wav_file:
            assert wav_file.getframerate() == 16000
            assert wav_file.getsampwidth() == 2
            assert wav_file.getnchannels() == 1
        return TranscriptionResult(text="hallo welt", language="de", segments=[])

    monkeypatch.setattr("transcriptions.wyoming.transcribe_audio", fake_transcribe)

    async def run_flow() -> None:
        handler = WyomingSttEventHandler(
            config,
            build_wyoming_info(config),
            asyncio.StreamReader(),
            writer,
        )
        await handler.handle_event(Transcribe(name="ggml-large-v3.bin", language="de").event())
        await handler.handle_event(AudioStart(rate=8000, width=2, channels=2).event())
        await handler.handle_event(
            AudioChunk(
                rate=8000,
                width=2,
                channels=2,
                audio=b"\x01\x00\x01\x00" * 320,
            ).event()
        )
        await handler.handle_event(AudioStop().event())

    asyncio.run(run_flow())

    event = decode_single_event(writer)
    assert event is not None
    assert Transcript.is_type(event.type)
    transcript = Transcript.from_event(event)
    assert transcript.text == "hallo welt"
    assert calls[0][1].request_model == "ggml-large-v3.bin"
    assert calls[0][1].language == "de"
    assert calls[0][1].scheduler_lane == "interactive"


def test_wyoming_handler_emits_debug_log(monkeypatch) -> None:
    writer = DummyWriter()
    config = WyomingSttConfig(
        host="127.0.0.1",
        port=10300,
        backend="mlx",
        model="mlx-community/whisper-large-v3-mlx",
        language="en",
        languages=("en",),
        prompt="Home Assistant command",
    )
    debug_calls: list[dict[str, object]] = []

    monkeypatch.setattr(
        "transcriptions.wyoming.transcribe_audio",
        lambda audio_path, params: TranscriptionResult(
            text="turn on the office light",
            language="en",
            segments=[],
            backend_name="mlx-whisper",
            model_name="mlx-community/whisper-large-v3-mlx",
        ),
    )
    monkeypatch.setattr(
        "transcriptions.wyoming.emit_transcription_debug_log",
        lambda **kwargs: debug_calls.append(kwargs),
    )

    async def run_flow() -> None:
        handler = WyomingSttEventHandler(
            config,
            build_wyoming_info(config),
            asyncio.StreamReader(),
            writer,
        )
        await handler.handle_event(Transcribe(language="en").event())
        await handler.handle_event(AudioStart(rate=8000, width=2, channels=2).event())
        await handler.handle_event(
            AudioChunk(
                rate=8000,
                width=2,
                channels=2,
                audio=b"\x01\x00\x01\x00" * 320,
            ).event()
        )
        await handler.handle_event(AudioStop().event())

    asyncio.run(run_flow())

    assert len(debug_calls) == 1
    debug_payload = debug_calls[0]
    assert debug_payload["source"] == "wyoming"
    assert debug_payload["request_model"] == "mlx-community/whisper-large-v3-mlx"
    assert debug_payload["request_language"] == "en"
    assert debug_payload["prompt"] == "Home Assistant command"
    assert debug_payload["audio_shape"] == {
        "input": {
            "bytes": 1280,
            "channels": 2,
            "duration_seconds": 0.04,
            "rate": 8000,
            "width": 2,
        },
        "converted": {
            "bytes": 1278,
            "channels": 1,
            "duration_seconds": 0.04,
            "rate": 16000,
            "width": 2,
        },
    }


def test_wyoming_handler_normalizes_leading_fillers(monkeypatch, settings) -> None:
    writer = DummyWriter()
    settings.VOXHELM_WYOMING_STT_NORMALIZE_TRANSCRIPT = True
    config = WyomingSttConfig(
        host="127.0.0.1",
        port=10300,
        backend="mlx",
        model="mlx-community/whisper-large-v3-mlx",
        language="de",
        languages=("de", "en"),
        prompt=None,
    )

    monkeypatch.setattr(
        "transcriptions.wyoming.transcribe_audio",
        lambda audio_path, params: TranscriptionResult(
            text="Okay wie ist denn die Temperatur im Wintergarten?",
            language="de",
            segments=[],
            backend_name="mlx-whisper",
            model_name="mlx-community/whisper-large-v3-mlx",
        ),
    )

    async def run_flow() -> None:
        handler = WyomingSttEventHandler(
            config,
            build_wyoming_info(config),
            asyncio.StreamReader(),
            writer,
        )
        await handler.handle_event(Transcribe(language="de").event())
        await handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event())
        await handler.handle_event(
            AudioChunk(
                rate=16000,
                width=2,
                channels=1,
                audio=b"\x01\x00" * 320,
            ).event()
        )
        await handler.handle_event(AudioStop().event())

    asyncio.run(run_flow())

    event = decode_single_event(writer)
    assert event is not None
    assert Transcript.is_type(event.type)
    transcript = Transcript.from_event(event)
    assert transcript.text == "wie ist die Temperatur im Wintergarten?"


def test_wyoming_handler_returns_error_for_empty_audio() -> None:
    writer = DummyWriter()
    config = WyomingSttConfig(
        host="127.0.0.1",
        port=10300,
        backend="whispercpp",
        model="ggml-large-v3.bin",
        language=None,
        languages=("en",),
        prompt=None,
    )

    async def run_flow() -> None:
        handler = WyomingSttEventHandler(
            config,
            build_wyoming_info(config),
            asyncio.StreamReader(),
            writer,
        )
        await handler.handle_event(AudioStop().event())

    asyncio.run(run_flow())

    event = decode_single_event(writer)
    assert event is not None
    assert Error.is_type(event.type)
    assert Error.from_event(event).code == "empty_audio"


def test_wyoming_handler_synthesizes_audio(monkeypatch, tmp_path: Path) -> None:
    writer = DummyWriter()
    config = WyomingSttConfig(
        host="127.0.0.1",
        port=10300,
        backend="whispercpp",
        model="ggml-large-v3.bin",
        language="en",
        languages=("en",),
        prompt=None,
    )
    speech_path = tmp_path / "speech.wav"
    with wave.open(str(speech_path), "wb") as wav_file:
        wav_file.setframerate(22050)
        wav_file.setsampwidth(2)
        wav_file.setnchannels(1)
        wav_file.writeframes(b"\x01\x00" * 2205)

    calls: list[tuple[str, SynthesizeParams]] = []

    def fake_synthesize(text: str, params: SynthesizeParams):
        calls.append((text, params))
        return type("SpeechResult", (), {"audio_path": speech_path})()

    monkeypatch.setattr(
        "transcriptions.wyoming.synthesize_text",
        fake_synthesize,
    )
    monkeypatch.setattr(
        "transcriptions.wyoming.cleanup_paths",
        lambda *paths: None,
    )

    async def run_flow() -> None:
        handler = WyomingSttEventHandler(
            config,
            build_wyoming_info(config),
            asyncio.StreamReader(),
            writer,
        )
        await handler.handle_event(Synthesize(text="Hello world").event())

    asyncio.run(run_flow())

    stream = io.BytesIO(bytes(writer.buffer))
    events: list[Event] = []
    while True:
        event = read_event(stream)
        if event is None:
            break
        events.append(event)

    assert len(events) >= 2
    assert AudioStart.is_type(events[0].type)
    assert AudioStop.is_type(events[-1].type)
    assert calls[0][1].scheduler_lane == "interactive"


@pytest.mark.parametrize("missing_bytes", [0, 2, 3])
def test_wyoming_handler_requires_complete_synthesized_frames(
    monkeypatch, settings, tmp_path: Path, missing_bytes: int
) -> None:
    settings.VOXHELM_WYOMING_SAMPLES_PER_CHUNK = 2
    settings.VOXHELM_WYOMING_TTS_TARGET_DBFS = None
    speech_path = tmp_path / "speech.wav"
    with wave.open(str(speech_path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        # The successful case explicitly covers a valid zero-frame WAV.
        wav.writeframes(b"\x01\x00" * 4 if missing_bytes else b"")
    if missing_bytes:
        speech_path.write_bytes(speech_path.read_bytes()[:-missing_bytes])

    monkeypatch.setattr(
        "transcriptions.wyoming.synthesize_text",
        lambda text, params: type("SpeechResult", (), {"audio_path": speech_path})(),
    )
    writer = DummyWriter()
    config = limit_config()

    async def run_flow() -> None:
        handler = WyomingSttEventHandler(
            config, build_wyoming_info(config), asyncio.StreamReader(), writer
        )
        await handler.handle_event(Synthesize(text="Hello world").event())

    asyncio.run(run_flow())

    events = decode_all_events(writer)
    assert AudioStart.is_type(events[0].type)
    if missing_bytes:
        assert not any(AudioStop.is_type(event.type) for event in events)
        assert Error.from_event(events[-1]).code == "synthesis_failed"
        assert all(len(AudioChunk.from_event(event).audio) % 2 == 0 for event in events[1:-1])
    else:
        assert [event.type for event in events] == ["audio-start", "audio-stop"]
    assert not speech_path.exists()


def test_wyoming_handler_cleans_up_audio_after_synthesis_write_failure(
    monkeypatch, tmp_path: Path
) -> None:
    writer = DummyWriter()
    config = WyomingSttConfig(
        host="127.0.0.1",
        port=10300,
        backend="whispercpp",
        model="ggml-large-v3.bin",
        language="en",
        languages=("en",),
        prompt=None,
    )
    speech_path = tmp_path / "speech.wav"
    speech_path.write_bytes(b"RIFFboom")
    cleaned_paths: list[Path] = []

    monkeypatch.setattr(
        "transcriptions.wyoming.synthesize_text",
        lambda text, params: type("SpeechResult", (), {"audio_path": speech_path})(),
    )

    async def fail_write_audio(self, audio_path: Path) -> None:
        del self, audio_path
        raise RuntimeError("write exploded")

    monkeypatch.setattr(
        WyomingSttEventHandler,
        "_write_synthesized_audio",
        fail_write_audio,
    )
    monkeypatch.setattr(
        "transcriptions.wyoming.cleanup_paths",
        lambda *paths: cleaned_paths.extend(paths),
    )

    async def run_flow() -> None:
        handler = WyomingSttEventHandler(
            config,
            build_wyoming_info(config),
            asyncio.StreamReader(),
            writer,
        )
        await handler.handle_event(Synthesize(text="Hello world").event())

    asyncio.run(run_flow())

    event = decode_single_event(writer)
    assert event is not None
    assert Error.is_type(event.type)
    assert Error.from_event(event).code == "synthesis_failed"
    assert cleaned_paths == [speech_path]


def test_get_wyoming_stt_config_reads_max_audio_seconds(settings) -> None:
    settings.VOXHELM_WYOMING_STT_MAX_AUDIO_SECONDS = 45

    config = get_wyoming_stt_config()

    assert config.max_audio_seconds == 45
    assert config.max_audio_bytes == 45 * 32000


@pytest.mark.parametrize("value", [0, -5])
def test_get_wyoming_stt_config_rejects_non_positive_max_audio_seconds(settings, value) -> None:
    settings.VOXHELM_WYOMING_STT_MAX_AUDIO_SECONDS = value

    with pytest.raises(ImproperlyConfigured):
        get_wyoming_stt_config()


def test_wyoming_config_defaults_to_120_second_audio_cap() -> None:
    config = WyomingSttConfig(
        host="127.0.0.1",
        port=10300,
        backend="whispercpp",
        model="ggml-large-v3.bin",
        language=None,
        languages=("en",),
        prompt=None,
    )

    assert config.max_audio_seconds == 120


def test_wyoming_handler_rejects_audio_over_cap(monkeypatch) -> None:
    writer = DummyWriter()
    config = limit_config(max_audio_seconds=1)
    calls: list[Path] = []
    monkeypatch.setattr(
        "transcriptions.wyoming.transcribe_audio",
        lambda audio_path, params: calls.append(audio_path),
    )
    results: list[bool] = []

    async def run_flow() -> WyomingSttEventHandler:
        handler = WyomingSttEventHandler(
            config,
            build_wyoming_info(config),
            asyncio.StreamReader(),
            writer,
        )
        results.append(await handler.handle_event(Transcribe(language="de").event()))
        results.append(
            await handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event())
        )
        results.append(await handler.handle_event(pcm_chunk(ONE_SECOND_PCM[:-2])))
        results.append(await handler.handle_event(pcm_chunk(b"\x01\x00\x01\x00")))
        return handler

    handler = asyncio.run(run_flow())

    assert results == [True, True, True, False]
    events = decode_all_events(writer)
    assert len(events) == 1
    assert Error.is_type(events[0].type)
    error = Error.from_event(events[0])
    assert error.code == "audio_too_long"
    assert "1 second limit" in (error.text or "")
    assert calls == []
    assert handler.audio_buffer.tell() == 0
    assert handler.audio_shape.converted_bytes == 0


def test_wyoming_handler_cap_applies_to_converted_audio(monkeypatch) -> None:
    """The cap is checked after conversion to 16 kHz mono, not on the raw input bytes."""
    writer = DummyWriter()
    config = limit_config(max_audio_seconds=1)
    calls: list[Path] = []

    def fake_transcribe(audio_path: Path, params: TranscribeParams) -> TranscriptionResult:
        calls.append(audio_path)
        return TranscriptionResult(text="ok", language="de", segments=[])

    monkeypatch.setattr("transcriptions.wyoming.transcribe_audio", fake_transcribe)

    async def run_flow() -> None:
        handler = WyomingSttEventHandler(
            config,
            build_wyoming_info(config),
            asyncio.StreamReader(),
            writer,
        )
        await handler.handle_event(Transcribe(language="de").event())
        await handler.handle_event(AudioStart(rate=16000, width=2, channels=2).event())
        # 0.75 s of 16 kHz stereo: 48000 raw bytes (over the 32000-byte cap) but only
        # 24000 bytes once converted to mono.
        assert await handler.handle_event(
            AudioChunk(rate=16000, width=2, channels=2, audio=b"\x01\x00\x01\x00" * 12000).event()
        )
        await handler.handle_event(AudioStop().event())

    asyncio.run(run_flow())

    events = decode_all_events(writer)
    assert len(events) == 1
    assert Transcript.is_type(events[0].type)
    assert len(calls) == 1


def test_wyoming_handler_transcribes_audio_exactly_at_cap(monkeypatch) -> None:
    writer = DummyWriter()
    config = limit_config(max_audio_seconds=1)
    received: list[int] = []

    def fake_transcribe(audio_path: Path, params: TranscribeParams) -> TranscriptionResult:
        with wave.open(str(audio_path), "rb") as wav_file:
            received.append(wav_file.getnframes())
        return TranscriptionResult(text="hallo", language="de", segments=[])

    monkeypatch.setattr("transcriptions.wyoming.transcribe_audio", fake_transcribe)

    async def run_flow() -> None:
        handler = WyomingSttEventHandler(
            config,
            build_wyoming_info(config),
            asyncio.StreamReader(),
            writer,
        )
        await handler.handle_event(Transcribe(language="de").event())
        await handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event())
        assert await handler.handle_event(pcm_chunk(ONE_SECOND_PCM[:16000]))
        assert await handler.handle_event(pcm_chunk(ONE_SECOND_PCM[16000:]))
        await handler.handle_event(AudioStop().event())

    asyncio.run(run_flow())

    events = decode_all_events(writer)
    assert len(events) == 1
    assert Transcript.is_type(events[0].type)
    assert Transcript.from_event(events[0]).text == "hallo"
    assert received == [16000]


def test_wyoming_handler_rejects_text_over_tts_limit(monkeypatch, settings) -> None:
    writer = DummyWriter()
    settings.VOXHELM_TTS_MAX_INPUT_CHARS = 10
    config = limit_config()
    calls: list[str] = []
    monkeypatch.setattr(
        "transcriptions.wyoming.synthesize_text",
        lambda text, params: calls.append(text),
    )

    async def run_flow() -> bool:
        handler = WyomingSttEventHandler(
            config,
            build_wyoming_info(config),
            asyncio.StreamReader(),
            writer,
        )
        return await handler.handle_event(Synthesize(text="x" * 11).event())

    keep_open = asyncio.run(run_flow())

    assert keep_open is False
    events = decode_all_events(writer)
    assert len(events) == 1
    assert Error.is_type(events[0].type)
    error = Error.from_event(events[0])
    assert error.code == "text_too_long"
    assert "10 character limit" in (error.text or "")
    assert calls == []


def test_wyoming_handler_accepts_text_at_tts_limit(monkeypatch, settings, tmp_path: Path) -> None:
    writer = DummyWriter()
    settings.VOXHELM_TTS_MAX_INPUT_CHARS = 10
    config = limit_config()
    speech_path = tmp_path / "speech.wav"
    with wave.open(str(speech_path), "wb") as wav_file:
        wav_file.setframerate(22050)
        wav_file.setsampwidth(2)
        wav_file.setnchannels(1)
        wav_file.writeframes(b"\x01\x00" * 100)
    calls: list[str] = []

    def fake_synthesize(text: str, params: SynthesizeParams):
        calls.append(text)
        return type("SpeechResult", (), {"audio_path": speech_path})()

    monkeypatch.setattr("transcriptions.wyoming.synthesize_text", fake_synthesize)
    monkeypatch.setattr("transcriptions.wyoming.cleanup_paths", lambda *paths: None)

    async def run_flow() -> bool:
        handler = WyomingSttEventHandler(
            config,
            build_wyoming_info(config),
            asyncio.StreamReader(),
            writer,
        )
        # Surrounding whitespace is not counted, matching the HTTP endpoint.
        return await handler.handle_event(Synthesize(text="  " + "x" * 10 + "  ").event())

    keep_open = asyncio.run(run_flow())

    assert keep_open is True
    assert calls == ["x" * 10]
    events = decode_all_events(writer)
    assert AudioStart.is_type(events[0].type)
    assert AudioStop.is_type(events[-1].type)


def test_wyoming_handler_passes_stripped_text_to_synthesis(monkeypatch, settings) -> None:
    """Stripped padding is neither counted nor passed to the synthesis backend."""
    writer = DummyWriter()
    settings.VOXHELM_TTS_MAX_INPUT_CHARS = 10
    config = limit_config()
    calls: list[str] = []

    def fake_synthesize(text: str, params: SynthesizeParams):
        calls.append(text)
        raise RuntimeError("stop after capturing input")

    monkeypatch.setattr("transcriptions.wyoming.synthesize_text", fake_synthesize)

    async def run_flow() -> None:
        handler = WyomingSttEventHandler(
            config,
            build_wyoming_info(config),
            asyncio.StreamReader(),
            writer,
        )
        await handler.handle_event(Synthesize(text=" " * 100_000 + "hello" + " " * 100_000).event())

    asyncio.run(run_flow())

    assert calls == ["hello"]


@pytest.mark.parametrize(
    ("voice", "expected"),
    [
        (None, "kokoro-martin"),
        (SynthesizeVoice(language="de"), "kokoro-martin"),
        (SynthesizeVoice(language="en"), "kokoro-af_heart"),
        (SynthesizeVoice(name="de_DE-thorsten-high"), "de_DE-thorsten-high"),
    ],
)
def test_wyoming_handler_fills_in_a_missing_voice(monkeypatch, settings, voice, expected) -> None:
    """A request without a voice uses the language voice or the Wyoming default voice."""
    settings.VOXHELM_TTS_LANGUAGE_VOICES = {"de": "kokoro-martin", "en": "kokoro-af_heart"}
    settings.VOXHELM_WYOMING_TTS_DEFAULT_VOICE = "kokoro-martin"
    config = limit_config()
    voices: list[str | None] = []

    def fake_synthesize(text: str, params: SynthesizeParams):
        voices.append(params.voice)
        raise RuntimeError("stop after capturing the voice")

    monkeypatch.setattr("transcriptions.wyoming.synthesize_text", fake_synthesize)

    async def run_flow() -> None:
        handler = WyomingSttEventHandler(
            config, build_wyoming_info(config), asyncio.StreamReader(), DummyWriter()
        )
        await handler.handle_event(Synthesize(text="Ich bin noch dran.", voice=voice).event())

    asyncio.run(run_flow())

    assert voices == [expected]


def test_wyoming_tts_voice_keeps_backend_default_without_settings(settings) -> None:
    settings.VOXHELM_TTS_LANGUAGE_VOICES = {}
    settings.VOXHELM_WYOMING_TTS_DEFAULT_VOICE = ""

    assert wyoming_tts_voice(None, None) is None
    assert wyoming_tts_voice(None, "de") is None


# --- Per-event size limits (bounded reader) ---------------------------------------------


class ClosingWriter(DummyWriter):
    def __init__(self) -> None:
        super().__init__()
        self.closed = False

    def close(self) -> None:
        self.closed = True


def encode_events(*events: Event) -> bytes:
    stream = io.BytesIO()
    for event in events:
        write_event(event, stream)
    return stream.getvalue()


def run_handler_on_stream(
    raw: bytes,
    *,
    config: WyomingSttConfig | None = None,
    eof: bool = True,
) -> tuple[ClosingWriter, WyomingSttEventHandler]:
    writer = ClosingWriter()
    resolved_config = config or limit_config(max_audio_seconds=1)

    async def run_flow() -> WyomingSttEventHandler:
        reader = asyncio.StreamReader()
        reader.feed_data(raw)
        if eof:
            reader.feed_eof()
        handler = WyomingSttEventHandler(
            resolved_config,
            build_wyoming_info(resolved_config),
            reader,
            writer,
        )
        # Without EOF the loop would hang if the body were awaited; a refusal must return.
        await asyncio.wait_for(handler.run(), timeout=5)
        return handler

    handler = asyncio.run(run_flow())
    return writer, handler


def header_line(header: dict) -> bytes:
    return json.dumps(header).encode() + b"\n"


def assert_single_error(writer: ClosingWriter, code: str) -> Error:
    events = decode_all_events(writer)
    assert len(events) == 1
    assert Error.is_type(events[0].type)
    error = Error.from_event(events[0])
    assert error.code == code
    assert writer.closed
    return error


def test_wyoming_library_version_is_pinned() -> None:
    """`WyomingSttEventHandler.run` and `read_bounded_event` replace wyoming 1.8.0 internals.

    On a library upgrade, re-check `AsyncEventHandler.run` and `async_read_event` (wire
    format, `_is_running`), then widen the `<1.9` bound in pyproject.toml and bump this
    version.
    """
    assert importlib.metadata.version("wyoming") == "1.8.0"


def test_wyoming_config_derives_event_limits_from_audio_cap() -> None:
    config = limit_config(max_audio_seconds=2)

    assert config.max_event_data_bytes == 256 * 1024
    assert config.max_event_payload_bytes == 2 * 16000 * 2


def test_get_wyoming_stt_config_reads_event_limits(settings) -> None:
    settings.VOXHELM_WYOMING_MAX_EVENT_DATA_BYTES = 4096
    settings.VOXHELM_WYOMING_MAX_EVENT_PAYLOAD_BYTES = 8192

    config = get_wyoming_stt_config()

    assert config.max_event_data_bytes == 4096
    assert config.max_event_payload_bytes == 8192


def test_get_wyoming_stt_config_defaults_event_payload_limit_to_audio_cap(settings) -> None:
    settings.VOXHELM_WYOMING_STT_MAX_AUDIO_SECONDS = 3
    settings.VOXHELM_WYOMING_MAX_EVENT_PAYLOAD_BYTES = None

    config = get_wyoming_stt_config()

    assert config.max_event_payload_bytes == 3 * 16000 * 2


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("VOXHELM_WYOMING_MAX_EVENT_DATA_BYTES", 0),
        ("VOXHELM_WYOMING_MAX_EVENT_DATA_BYTES", -1),
        ("VOXHELM_WYOMING_MAX_EVENT_PAYLOAD_BYTES", 0),
        ("VOXHELM_WYOMING_MAX_EVENT_PAYLOAD_BYTES", -1),
    ],
)
def test_get_wyoming_stt_config_rejects_non_positive_event_limits(settings, name, value) -> None:
    setattr(settings, name, value)

    with pytest.raises(ImproperlyConfigured, match=name):
        get_wyoming_stt_config()


def test_wyoming_run_refuses_huge_declared_data_length() -> None:
    # No body follows and the stream stays open: reading it would block forever.
    raw = header_line({"type": "synthesize", "data_length": 10**12})

    writer, _ = run_handler_on_stream(raw, eof=False)

    error = assert_single_error(writer, "event_too_large")
    assert "data_length" in (error.text or "")


def test_wyoming_run_refuses_huge_declared_payload_length() -> None:
    raw = header_line({"type": "audio-chunk", "payload_length": 10**12})

    writer, _ = run_handler_on_stream(raw, eof=False)

    error = assert_single_error(writer, "event_too_large")
    assert "payload_length" in (error.text or "")


def test_wyoming_run_refuses_payload_just_over_limit() -> None:
    config = limit_config(max_audio_seconds=1)
    raw = header_line(
        {
            "type": "audio-chunk",
            "data": {"rate": 16000, "width": 2, "channels": 1},
            "payload_length": config.max_event_payload_bytes + 1,
        }
    )

    writer, _ = run_handler_on_stream(raw, config=config, eof=False)

    assert_single_error(writer, "event_too_large")


def test_wyoming_run_refuses_data_over_configured_limit() -> None:
    config = replace(limit_config(), max_event_data_bytes=16)
    raw = encode_events(Synthesize(text="this text is longer than sixteen bytes").event())

    writer, _ = run_handler_on_stream(raw, config=config, eof=False)

    assert_single_error(writer, "event_too_large")


@pytest.mark.parametrize("key", ["data_length", "payload_length"])
@pytest.mark.parametrize("value", [-1, 1.5, "10", True, [1]])
def test_wyoming_run_refuses_invalid_declared_length(key, value) -> None:
    raw = header_line({"type": "describe", key: value})

    writer, _ = run_handler_on_stream(raw, eof=False)

    assert_single_error(writer, "invalid_event")


@pytest.mark.parametrize(
    "raw",
    [
        b"not json\n",
        b"[1, 2]\n",
        b'{"data": {}}\n',
        b'{"type": "describe", "data": [1]}\n',
        b'{"type": "describe", "data_length": 2}\n[]',
        b'{"type": "describe", "data_length": 2}\n{x',
    ],
)
def test_wyoming_run_refuses_malformed_event(raw) -> None:
    writer, _ = run_handler_on_stream(raw)

    assert_single_error(writer, "invalid_event")


def test_wyoming_run_refuses_header_line_over_stream_limit() -> None:
    raw = b'{"type": "describe", "pad": "' + b"x" * (2**16 + 10) + b'"}\n'

    writer, _ = run_handler_on_stream(raw)

    assert_single_error(writer, "event_too_large")


def test_wyoming_run_stops_quietly_on_truncated_event() -> None:
    raw = header_line({"type": "audio-chunk", "payload_length": 100}) + b"\x00" * 10

    writer, _ = run_handler_on_stream(raw)

    assert decode_all_events(writer) == []
    assert writer.closed


def test_wyoming_run_answers_describe_until_eof() -> None:
    writer, _ = run_handler_on_stream(encode_events(Describe().event()))

    events = decode_all_events(writer)
    assert len(events) == 1
    assert Info.is_type(events[0].type)
    assert writer.closed


def test_wyoming_run_transcribes_audio_round_trip(monkeypatch) -> None:
    config = limit_config(max_audio_seconds=1)
    monkeypatch.setattr(
        "transcriptions.wyoming.transcribe_audio",
        lambda audio_path, params: TranscriptionResult(
            text="hallo welt", language="de", segments=[]
        ),
    )
    # A chunk exactly at the per-event payload limit is accepted.
    raw = encode_events(
        Transcribe(language="de").event(),
        AudioStart(rate=16000, width=2, channels=1).event(),
        pcm_chunk(b"\x01\x00" * (config.max_event_payload_bytes // 2)),
        AudioStop().event(),
    )

    writer, _ = run_handler_on_stream(raw, config=config)

    events = decode_all_events(writer)
    assert len(events) == 1
    assert Transcript.is_type(events[0].type)
    assert Transcript.from_event(events[0]).text == "hallo welt"
    assert writer.closed


def test_wyoming_run_synthesizes_audio_round_trip(monkeypatch, tmp_path: Path) -> None:
    speech_path = tmp_path / "speech.wav"
    with wave.open(str(speech_path), "wb") as wav_file:
        wav_file.setframerate(22050)
        wav_file.setsampwidth(2)
        wav_file.setnchannels(1)
        wav_file.writeframes(b"\x01\x00" * 2205)
    texts: list[str] = []

    def fake_synthesize(text: str, params: SynthesizeParams):
        texts.append(text)
        return type("SpeechResult", (), {"audio_path": speech_path})()

    monkeypatch.setattr("transcriptions.wyoming.synthesize_text", fake_synthesize)
    monkeypatch.setattr("transcriptions.wyoming.cleanup_paths", lambda *paths: None)

    writer, _ = run_handler_on_stream(encode_events(Synthesize(text="Hello world").event()))

    events = decode_all_events(writer)
    assert texts == ["Hello world"]
    assert AudioStart.is_type(events[0].type)
    assert AudioChunk.is_type(events[1].type)
    assert AudioStop.is_type(events[-1].type)


@pytest.mark.parametrize(
    ("event_type", "data"),
    [
        ("synthesize", {}),
        ("synthesize", {"text": 42}),
        ("synthesize", {"text": "hello", "voice": "voice"}),
        ("synthesize", {"text": "hello", "voice": {"name": 42}}),
        ("synthesize", {"text": "hello", "voice": {"language": []}}),
        ("transcribe", {"name": 42}),
        ("transcribe", {"language": []}),
        ("audio-start", {"rate": 16000, "width": 2}),
        ("audio-start", {"rate": True, "width": 2, "channels": 1}),
        ("audio-start", {"rate": "16000", "width": 2, "channels": 1}),
        ("audio-chunk", {"rate": 16000, "width": [], "channels": 1}),
        ("audio-stop", {"timestamp": "now"}),
    ],
)
def test_wyoming_typed_event_rejection_precedes_state_and_inference(
    monkeypatch, event_type, data
) -> None:
    def unexpected_backend(*args, **kwargs):
        pytest.fail("malformed event reached inference")

    monkeypatch.setattr("transcriptions.wyoming.transcribe_audio", unexpected_backend)
    monkeypatch.setattr("transcriptions.wyoming.synthesize_text", unexpected_backend)
    raw = encode_events(Event(type=event_type, data=data), Describe().event())
    writer, handler = run_handler_on_stream(raw)

    assert_single_error(writer, "invalid_event")
    assert handler.audio_buffer.getvalue() == b""
    assert handler.audio_shape.input_rate is None
    assert handler.request_model == limit_config().model


@pytest.mark.parametrize("slow_phase", ["header", "data", "payload", "trickle"])
def test_wyoming_event_deadline_covers_entire_read(monkeypatch, slow_phase) -> None:
    """Advance the loop clock without depending on wall time or real sockets."""
    writer = ClosingWriter()
    config = limit_config()

    async def run_flow() -> None:
        loop = asyncio.get_running_loop()
        clock = [loop.time()]
        monkeypatch.setattr(loop, "time", lambda: clock[0])

        class TimedReader:
            phase = "header"

            async def delay(self, phase):
                # Each individual trickled phase is short, but the whole event is not.
                ticks = 12 if slow_phase == "trickle" else (40 if slow_phase == phase else 0)
                for _ in range(ticks):
                    clock[0] += 1
                    await asyncio.sleep(0)
                    await asyncio.sleep(0)

            async def readline(self):
                await self.delay("header")
                return header_line({"type": "describe", "data_length": 2, "payload_length": 2})

            async def readexactly(self, count):
                phase = "data" if self.phase == "header" else "payload"
                self.phase = phase
                await self.delay(phase)
                return b"{}" if phase == "data" else b"ab"

        handler = WyomingSttEventHandler(config, build_wyoming_info(config), TimedReader(), writer)

        # One event suffices on the old code too, so a missing deadline fails without hanging.
        async def finish(event):
            return False

        monkeypatch.setattr(handler, "handle_event", finish)
        try:
            await handler.run()
        finally:
            monkeypatch.undo()

    asyncio.run(run_flow())
    assert_single_error(writer, "event_timeout")


@pytest.mark.parametrize(
    ("start", "chunk"),
    [
        (None, AudioChunk(rate=16000, width=2, channels=1, audio=b"\0\0")),
        (
            AudioStart(rate=16000, width=2, channels=1),
            AudioChunk(rate=48000, width=2, channels=1, audio=b"\0\0"),
        ),
        (
            AudioStart(rate=16000, width=2, channels=1),
            AudioChunk(rate=16000, width=1, channels=1, audio=b"\0\0"),
        ),
        (
            AudioStart(rate=16000, width=2, channels=1),
            AudioChunk(rate=16000, width=2, channels=2, audio=b"\0" * 4),
        ),
        (
            AudioStart(rate=16000, width=2, channels=1),
            AudioChunk(rate=16000, width=2, channels=1, audio=b"\0"),
        ),
        (
            AudioStart(rate=16000, width=2, channels=2),
            AudioChunk(rate=16000, width=2, channels=2, audio=b"\0" * 6),
        ),
    ],
)
def test_wyoming_chunk_geometry_rejected_before_conversion(monkeypatch, start, chunk) -> None:
    def unexpected(*args, **kwargs):
        pytest.fail("invalid geometry reached conversion or inference")

    monkeypatch.setattr("transcriptions.wyoming.AudioChunkConverter.convert", unexpected)
    monkeypatch.setattr("transcriptions.wyoming.transcribe_audio", unexpected)
    events = [] if start is None else [start.event()]
    events.extend([chunk.event(), AudioStop().event()])
    writer, handler = run_handler_on_stream(encode_events(*events))
    assert_single_error(writer, "invalid_event")
    assert handler.audio_buffer.getvalue() == b""
    assert handler.audio_shape.input_bytes == 0


@pytest.mark.parametrize(
    ("rate", "width", "channels"),
    [(1, 2, 1), (192001, 2, 1), (16000, 3, 1), (16000, 5, 1), (16000, 2, 3)],
)
def test_wyoming_unsupported_audio_start_is_rejected(rate, width, channels) -> None:
    writer, handler = run_handler_on_stream(
        encode_events(AudioStart(rate=rate, width=width, channels=channels).event())
    )
    assert_single_error(writer, "invalid_event")
    assert handler.audio_shape.input_rate is None


@pytest.mark.parametrize("prefix_frames", [0, 4000])
def test_wyoming_frame_budget_precedes_conversion(monkeypatch, prefix_frames) -> None:
    from wyoming.audio import AudioChunkConverter

    convert = AudioChunkConverter.convert
    converted_frames = []

    def guarded_convert(self, chunk):
        converted_frames.append(chunk.samples)
        # Return cheap synthetic output even on the old code; no large allocation needed.
        if chunk.samples > prefix_frames:
            return AudioChunk(rate=16000, width=2, channels=1, audio=b"\0\0")
        return convert(self, chunk)

    monkeypatch.setattr(AudioChunkConverter, "convert", guarded_convert)
    events = [AudioStart(rate=8000, width=2, channels=1).event()]
    if prefix_frames:
        events.append(
            AudioChunk(rate=8000, width=2, channels=1, audio=b"\0\0" * prefix_frames).event()
        )
    events.append(
        AudioChunk(rate=8000, width=2, channels=1, audio=b"\0\0" * (8001 - prefix_frames)).event()
    )
    writer, handler = run_handler_on_stream(encode_events(*events))
    assert_single_error(writer, "audio_too_long")
    assert converted_frames == ([prefix_frames] if prefix_frames else [])
    assert handler.audio_buffer.getvalue() == b""


@pytest.mark.parametrize("restart", ["audio-start", "transcribe"])
def test_wyoming_utterance_restart_resets_resampler(restart) -> None:
    from wyoming.audio import AudioChunkConverter

    async def run_flow():
        config = limit_config()
        handler = WyomingSttEventHandler(
            config, build_wyoming_info(config), asyncio.StreamReader(), DummyWriter()
        )
        start = AudioStart(rate=8000, width=2, channels=1).event()
        await handler.handle_event(start)
        await handler.handle_event(
            AudioChunk(rate=8000, width=2, channels=1, audio=b"\xff\x1f" * 10).event()
        )
        if restart == "transcribe":
            await handler.handle_event(Transcribe().event())
        await handler.handle_event(start)
        audio = b"\x00\x01\x00\x02" * 20
        for part in (audio[:30], audio[30:]):
            assert await handler.handle_event(
                AudioChunk(rate=8000, width=2, channels=1, audio=part).event()
            )
        fresh = AudioChunkConverter(rate=16000, width=2, channels=1)
        expected = fresh.convert(AudioChunk(rate=8000, width=2, channels=1, audio=audio)).audio
        assert handler.audio_buffer.getvalue() == expected
        assert handler.audio_shape.input_bytes == len(audio)

    asyncio.run(run_flow())


@pytest.mark.parametrize("rate", [8000, 16000, 44100, 48000, 192000])
def test_wyoming_resampled_audio_at_duration_limit(rate) -> None:
    from wyoming.audio import AudioChunkConverter

    async def run_flow():
        config = limit_config()
        handler = WyomingSttEventHandler(
            config, build_wyoming_info(config), asyncio.StreamReader(), DummyWriter()
        )
        assert await handler.handle_event(AudioStart(rate=rate, width=2, channels=1).event())
        audio = b"\x00\x01" * rate
        for part in (audio[:rate], audio[rate:]):
            assert await handler.handle_event(
                AudioChunk(rate=rate, width=2, channels=1, audio=part).event()
            )
        fresh = AudioChunkConverter(rate=16000, width=2, channels=1)
        expected = fresh.convert(AudioChunk(rate=rate, width=2, channels=1, audio=audio)).audio
        assert handler.audio_buffer.getvalue() == expected
        assert len(expected) <= config.max_audio_bytes
        # Upsampling can retain the final interpolation frame until more input arrives.
        assert len(expected) >= config.max_audio_bytes - 2

    asyncio.run(run_flow())


def test_get_wyoming_stt_config_reads_warm_up_setting(settings) -> None:
    settings.VOXHELM_WYOMING_STT_WARMUP = True
    assert get_wyoming_stt_config().warm_up is True
    settings.VOXHELM_WYOMING_STT_WARMUP = False
    assert get_wyoming_stt_config().warm_up is False


def test_warm_up_stt_transcribes_one_second_of_silence(monkeypatch) -> None:
    seen: list[tuple[int, TranscribeParams]] = []

    def fake_transcribe(audio_path: Path, params: TranscribeParams) -> TranscriptionResult:
        with wave.open(str(audio_path), "rb") as wav_file:
            frames = wav_file.readframes(wav_file.getnframes())
            assert wav_file.getframerate() == 16000
        assert frames == bytes(len(frames))
        seen.append((len(frames), params))
        return TranscriptionResult(text="", language="de", segments=[])

    monkeypatch.setattr("transcriptions.wyoming.transcribe_audio", fake_transcribe)
    config = replace(limit_config(), language=None, languages=("de", "en"))

    warm_up_stt(config)

    assert len(seen) == 1
    size, params = seen[0]
    assert size == 32000
    assert params.request_model == "ggml-large-v3.bin"
    assert params.language == "de"
    assert params.scheduler_lane == "interactive"


def test_warm_up_stt_logs_and_swallows_backend_errors(monkeypatch, caplog) -> None:
    def failing_transcribe(audio_path: Path, params: TranscribeParams) -> TranscriptionResult:
        raise RuntimeError("model missing")

    monkeypatch.setattr("transcriptions.wyoming.transcribe_audio", failing_transcribe)

    warm_up_stt(limit_config())

    assert "Wyoming STT warm-up failed" in caplog.text
