from __future__ import annotations

import array
import json
import math
import os
from pathlib import Path

import pytest

from synthesis.loudness import normalize_loudness
from synthesis.service import RoutingDetection
from transcriptions import interactive_text, voice_turns, wyoming
from transcriptions.interactive_text import needs_language_retry
from transcriptions.types import TranscribeParams, TranscriptionResult
from transcriptions.wyoming import transcribe_pcm, warm_up_stt
from transcriptions.wyoming_config import WyomingSttConfig


def tone(amplitude: int, samples: int = 16000) -> bytes:
    return array.array(
        "h", (round(amplitude * math.sin(2 * math.pi * 440 * i / 16000)) for i in range(samples))
    ).tobytes()


def rms_dbfs(audio: bytes) -> float:
    values = array.array("h")
    values.frombytes(audio)
    return 20 * math.log10(math.sqrt(sum(v * v for v in values) / len(values)) / 32768)


def peak(audio: bytes) -> int:
    values = array.array("h")
    values.frombytes(audio)
    return max(abs(v) for v in values)


def test_quiet_voice_is_raised_to_the_target() -> None:
    quiet = tone(2000)  # about -27 dBFS RMS
    out = normalize_loudness(quiet, width=2, target_dbfs=-19.0)
    # -27 dBFS needs +8 dB, exactly the boost limit.
    assert rms_dbfs(out) == pytest.approx(min(-19.0, rms_dbfs(quiet) + 8.0), abs=0.2)


def test_loud_voice_is_lowered_to_the_target() -> None:
    out = normalize_loudness(tone(12000), width=2, target_dbfs=-19.0)
    assert rms_dbfs(out) == pytest.approx(-19.0, abs=0.2)


def test_boost_never_lifts_peaks_above_the_ceiling() -> None:
    # A spiky signal: low RMS, one full-scale peak.
    values = array.array("h", [100] * 16000)
    values[100] = 30000
    out = normalize_loudness(values.tobytes(), width=2, target_dbfs=-19.0)
    assert peak(out) <= round(0.89 * 32767) + 1


@pytest.mark.parametrize(
    ("audio", "width", "target"),
    [(bytes(3200), 2, -19.0), (tone(2000), 2, None), (b"\x10\x20\x30", 1, -19.0)],
)
def test_silence_disabled_and_other_widths_pass_unchanged(audio, width, target) -> None:
    assert normalize_loudness(audio, width=width, target_dbfs=target) == audio


@pytest.mark.parametrize(
    ("text", "language", "detected", "expected"),
    [
        ("Uh, that's linking.", "de", "en", True),
        ("Yep.", "de", "en", True),
        ("Das linke.", "de", "de", False),
        ("Turn the light off.", "en", "en", False),
        ("", "de", "en", False),
        ("Yep.", None, "en", False),
        ("Yep.", "fr", "en", False),
    ],
)
def test_needs_language_retry(monkeypatch, text, language, detected, expected) -> None:
    monkeypatch.setattr(
        interactive_text, "detect_routing_language", lambda value: RoutingDetection(detected, 0.6)
    )
    assert needs_language_retry(text, language) is expected


def test_needs_language_retry_is_false_without_a_detector(monkeypatch) -> None:
    def broken(value: str):
        raise ImportError("lingua")

    monkeypatch.setattr(interactive_text, "detect_routing_language", broken)
    assert needs_language_retry("Yep.", "de") is False


def test_parakeet_english_transcript_is_retried_with_whisper_in_german(
    monkeypatch, settings
) -> None:
    settings.VOXHELM_MLX_MODEL = "mlx-community/whisper-large-v3-mlx"
    calls: list[TranscribeParams] = []

    def fake_transcribe(audio_path: Path, params: TranscribeParams) -> TranscriptionResult:
        calls.append(params)
        if params.backend == "parakeet-mlx":
            return TranscriptionResult(
                text="Uh, that's linking.", language=None, segments=[], backend_name="parakeet-mlx"
            )
        return TranscriptionResult(
            text="Das linke.", language="de", segments=[], backend_name="mlx-whisper"
        )

    monkeypatch.setattr(wyoming, "transcribe_audio", fake_transcribe)
    monkeypatch.setattr(
        interactive_text, "detect_routing_language", lambda value: RoutingDetection("en", 0.7)
    )

    result = transcribe_pcm(
        bytes(3200),
        request_model="parakeet-tdt-0.6b-v3",
        prompt=None,
        language="de",
        backend="parakeet-mlx",
    )

    assert result.text == "Das linke."
    assert [(p.backend, p.language, p.request_model) for p in calls] == [
        ("parakeet-mlx", "de", "parakeet-tdt-0.6b-v3"),
        ("mlx", "de", "mlx-community/whisper-large-v3-mlx"),
    ]


def test_whisper_fallback_result_is_not_retried(monkeypatch) -> None:
    calls: list[TranscribeParams] = []

    def fake_transcribe(audio_path: Path, params: TranscribeParams) -> TranscriptionResult:
        calls.append(params)
        return TranscriptionResult(
            text="Yep.", language="de", segments=[], backend_name="mlx-whisper"
        )

    monkeypatch.setattr(wyoming, "transcribe_audio", fake_transcribe)
    monkeypatch.setattr(
        interactive_text, "detect_routing_language", lambda value: RoutingDetection("en", 0.7)
    )
    transcribe_pcm(
        bytes(3200), request_model="m", prompt=None, language="de", backend="parakeet-mlx"
    )
    assert len(calls) == 1


def test_parakeet_warm_up_also_loads_whisper(monkeypatch, settings) -> None:
    settings.VOXHELM_MLX_MODEL = "mlx-community/whisper-large-v3-mlx"
    seen: list[str | None] = []

    def fake_transcribe(audio_path: Path, params: TranscribeParams) -> TranscriptionResult:
        seen.append(params.backend)
        return TranscriptionResult(text="", language="de", segments=[], backend_name="x")

    monkeypatch.setattr(wyoming, "transcribe_audio", fake_transcribe)
    config = WyomingSttConfig(
        host="127.0.0.1",
        port=10300,
        backend="parakeet-mlx",
        model="parakeet-tdt-0.6b-v3",
        language=None,
        languages=("de", "en"),
        prompt=None,
    )
    warm_up_stt(config)
    assert seen == ["parakeet-mlx", "mlx"]


def test_automatic_backend_warm_up_keeps_configured_fallback(monkeypatch) -> None:
    seen: list[TranscribeParams] = []

    def fake_transcribe(audio_path: Path, params: TranscribeParams) -> TranscriptionResult:
        seen.append(params)
        return TranscriptionResult(text="", language="de", segments=[], backend_name="x")

    monkeypatch.setattr(wyoming, "transcribe_audio", fake_transcribe)
    config = WyomingSttConfig(
        host="127.0.0.1",
        port=10300,
        backend="whispercpp",
        model="ggml-large-v3.bin",
        language="de",
        languages=("de",),
        prompt=None,
    )
    warm_up_stt(config)
    assert [(params.backend, params.allow_backend_fallback) for params in seen] == [(None, True)]


def test_parakeet_warm_up_targets_each_backend_without_fallback(monkeypatch, settings) -> None:
    seen: list[TranscribeParams] = []

    def fake_transcribe(audio_path: Path, params: TranscribeParams) -> TranscriptionResult:
        seen.append(params)
        return TranscriptionResult(text="", language="de", segments=[], backend_name="x")

    monkeypatch.setattr(wyoming, "transcribe_audio", fake_transcribe)
    config = WyomingSttConfig(
        host="127.0.0.1",
        port=10300,
        backend="parakeet-mlx",
        model="parakeet-tdt-0.6b-v3",
        language="de",
        languages=("de",),
        prompt=None,
    )
    warm_up_stt(config)
    assert [(params.backend, params.allow_backend_fallback) for params in seen] == [
        ("parakeet-mlx", False),
        ("mlx", False),
    ]


def test_record_voice_turn_is_off_by_default(settings, tmp_path) -> None:
    settings.VOXHELM_WYOMING_STT_RECORD_DIR = ""
    voice_turns.record_voice_turn(bytes(320), text="x", backend="b", language="de")
    assert list(tmp_path.iterdir()) == []


def test_record_voice_turn_keeps_newest_owner_only(settings, tmp_path) -> None:
    import json
    import os
    import stat
    import wave

    target = tmp_path / "rec"
    settings.VOXHELM_WYOMING_STT_RECORD_DIR = str(target)
    settings.VOXHELM_WYOMING_STT_RECORD_MAX = 2
    target.mkdir(mode=0o750)
    (target / "legacy.wav").write_bytes(b"legacy audio")
    (target / "legacy.json").write_text("legacy metadata")
    root = target / "voxhelm-turns"
    root.mkdir()
    incomplete = root / "00000000000000000001-00000000000000000000000000000000"
    incomplete.mkdir()
    (incomplete / "audio.wav").write_bytes(b"incomplete")
    (root / "other.wav").write_bytes(b"unrelated")
    for index in range(3):
        voice_turns.record_voice_turn(
            bytes(320), text=f"t{index}", backend="parakeet-mlx", language="de"
        )
    assert (target / "legacy.wav").read_bytes() == b"legacy audio"
    assert (target / "legacy.json").read_text() == "legacy metadata"
    assert (incomplete / "audio.wav").read_bytes() == b"incomplete"
    assert (root / "other.wav").read_bytes() == b"unrelated"
    assert stat.S_IMODE(target.stat().st_mode) == 0o750
    wavs = sorted(root.glob("*/metadata.json"))
    wavs = [path.with_name("audio.wav") for path in wavs]
    assert len(wavs) == 2
    assert stat.S_IMODE(os.stat(root).st_mode) == 0o700
    assert stat.S_IMODE(os.stat(wavs[0]).st_mode) == 0o600
    texts = [json.loads(w.with_name("metadata.json").read_text())["text"] for w in wavs]
    assert texts == ["t1", "t2"]
    with wave.open(str(wavs[0]), "rb") as wav_file:
        assert wav_file.getframerate() == 16000


def test_recording_publishes_complete_turn_and_recovers_pending(settings, tmp_path, monkeypatch):
    settings.VOXHELM_WYOMING_STT_RECORD_DIR = str(tmp_path)
    root = tmp_path / "voxhelm-turns"
    record = voice_turns.record_voice_turn

    record(bytes(320), text="first", backend="b", language="de")
    first = next(root.glob("[0-9]*"))
    original_open = voice_turns.os.open

    def fail_metadata(path, *args, **kwargs):
        if getattr(path, "name", None) == "metadata.json":
            raise OSError("simulated disk failure")
        return original_open(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(voice_turns.os, "open", fail_metadata)
        record(bytes(320), text="failed", backend="b", language="de")
    assert list(root.glob("[0-9]*")) == [first]

    abandoned = root / (".pending-" + first.name)
    abandoned.mkdir()
    (abandoned / "audio.wav").write_bytes(b"interrupted write")
    unrelated = root / ".pending-elsewhere"
    unrelated.mkdir()
    record(bytes(320), text="next", backend="b", language="de")
    assert first.is_dir()
    assert not abandoned.exists()
    assert unrelated.is_dir()
    assert len(list(root.glob("[0-9]*/metadata.json"))) == 2


def test_recording_retains_latest_turn_after_clock_moves_backwards(settings, tmp_path, monkeypatch):
    settings.VOXHELM_WYOMING_STT_RECORD_DIR = str(tmp_path)
    settings.VOXHELM_WYOMING_STT_RECORD_MAX = 1
    root = tmp_path / "voxhelm-turns"
    record = voice_turns.record_voice_turn

    monkeypatch.setattr(voice_turns.time, "time_ns", lambda: 100)
    record(bytes(320), text="first", backend="b", language="de")
    foreign = root / f"{900:020d}-{'a' * 32}"
    foreign.mkdir()
    record(bytes(320), text="second", backend="b", language="de")
    monkeypatch.setattr(voice_turns.time, "time_ns", lambda: 90)
    record(bytes(320), text="third", backend="b", language="de")

    (retained,) = root.glob("*/metadata.json")
    assert json.loads(retained.read_bytes())["text"] == "third"
    assert int(retained.parent.name.split("-")[0]) == 102
    assert foreign.is_dir()


@pytest.mark.parametrize("fail_parent_sync", [False, True])
def test_recording_syncs_published_turn_before_retirement(
    settings, tmp_path, monkeypatch, caplog, fail_parent_sync
):
    settings.VOXHELM_WYOMING_STT_RECORD_DIR = str(tmp_path)
    settings.VOXHELM_WYOMING_STT_RECORD_MAX = 1
    root = tmp_path / "voxhelm-turns"
    record = voice_turns.record_voice_turn
    record(bytes(320), text="old", backend="b", language="de")
    (old,) = root.glob("[0-9]*")
    root_inode = root.stat().st_ino
    original_sync = os.fsync
    original_rename = Path.rename
    events: list[str] = []

    def track_sync(fd):
        inode = os.fstat(fd).st_ino
        if inode == root_inode:
            events.append("sync parent")
            if fail_parent_sync:
                raise OSError("simulated directory sync failure")
        else:
            (stage,) = root.glob(".pending-*")
            entry = next(path for path in (stage, *stage.iterdir()) if path.stat().st_ino == inode)
            events.append("sync stage" if entry == stage else f"sync {entry.name}")
        original_sync(fd)

    def track_rename(source, destination):
        events.append("publish" if source.name.startswith(".pending-") else "retire")
        return original_rename(source, destination)

    monkeypatch.setattr(os, "fsync", track_sync)
    monkeypatch.setattr(Path, "rename", track_rename)
    record(bytes(320), text="new", backend="b", language="de")

    if fail_parent_sync:
        assert (old / "audio.wav").is_file()
        assert (old / "metadata.json").is_file()
        assert "Wyoming STT recording failed" in caplog.text
        assert "simulated directory sync failure" not in caplog.text
    else:
        assert not old.exists()
    expected = ["sync audio.wav", "sync metadata.json", "sync stage", "publish", "sync parent"]
    assert events == (expected if fail_parent_sync else [*expected, "retire"])


def test_recording_retains_newest_complete_turns_within_byte_budget(settings, tmp_path, caplog):
    settings.VOXHELM_WYOMING_STT_RECORD_DIR = str(tmp_path)
    settings.VOXHELM_WYOMING_STT_RECORD_MAX = 10
    settings.VOXHELM_WYOMING_STT_RECORD_MAX_BYTES = 1000
    root = tmp_path / "voxhelm-turns"
    record = voice_turns.record_voice_turn

    for name, size in [("first", 120), ("large", 440), ("newest", 460), ("oversized", 1100)]:
        record(bytes(size), text=name, backend="b", language="de")

    files = sorted(root.glob("[0-9]*/metadata.json"))
    assert [json.loads(path.read_bytes())["text"] for path in files] == ["first", "newest"]
    assert sum(path.stat().st_size for path in root.glob("[0-9]*/*")) <= 1000
    assert "Wyoming STT recording exceeds byte budget" in caplog.text


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("nan", None),
        ("inf", None),
        ("-inf", None),
        ("0.1", None),
        ("-96.1", None),
        ("-96", -96.0),
        ("0", 0.0),
        ("-19", -19.0),
        (" ", None),
    ],
)
def test_wyoming_target_dbfs_settings(monkeypatch, target, expected):
    import runpy

    from django.core.exceptions import ImproperlyConfigured

    monkeypatch.setenv("VOXHELM_WYOMING_TTS_TARGET_DBFS", target)
    if expected is None and target.strip():
        with pytest.raises(ImproperlyConfigured, match="VOXHELM_WYOMING_TTS_TARGET_DBFS"):
            runpy.run_path("config/settings.py")
    else:
        assert runpy.run_path("config/settings.py")["VOXHELM_WYOMING_TTS_TARGET_DBFS"] == expected


@pytest.mark.parametrize("failure", ["unavailable", "cancelled", "inference"])
def test_parakeet_retry_only_recovers_backend_unavailability(
    monkeypatch, settings, caplog, failure
):
    from lane_scheduler import InferenceCancelled
    from transcriptions.backends.mlx import MlxWhisperBackend
    from transcriptions.backends.parakeet import ParakeetInProcessBackend
    from transcriptions.types import BackendUnavailableError

    settings.VOXHELM_LANE_SCHEDULER_ENABLED = False
    first = TranscriptionResult(
        text="Yes.", language="en", segments=[], backend_name="parakeet-mlx"
    )

    def fail_retry(*args):
        raise {
            "unavailable": BackendUnavailableError("synthetic missing backend"),
            "cancelled": InferenceCancelled("synthetic cancellation"),
            "inference": RuntimeError("synthetic inference failure"),
        }[failure]

    monkeypatch.setattr(ParakeetInProcessBackend, "transcribe", lambda *args: first)
    monkeypatch.setattr(MlxWhisperBackend, "transcribe", fail_retry)
    monkeypatch.setattr(wyoming, "needs_language_retry", lambda *args: True)

    def run():
        return transcribe_pcm(
            bytes(320), request_model="m", prompt=None, language="de", backend="parakeet-mlx"
        )

    if failure == "unavailable":
        result = run()
        assert result.text == first.text
        assert result.language == first.language
        assert "serving first pass" in caplog.text
    else:
        error_type = InferenceCancelled if failure == "cancelled" else RuntimeError
        with pytest.raises(error_type, match="synthetic"):
            run()


@pytest.mark.parametrize("unavailable", [False, True])
def test_parakeet_warm_up_attempts_fallback_once_after_primary_failure(
    monkeypatch, settings, caplog, unavailable
):
    import logging

    from transcriptions.backends.mlx import MlxWhisperBackend
    from transcriptions.backends.parakeet import ParakeetInProcessBackend
    from transcriptions.types import BackendUnavailableError

    settings.VOXHELM_LANE_SCHEDULER_ENABLED = False
    calls: list[str] = []

    def primary(*args):
        calls.append("parakeet-mlx")
        error = BackendUnavailableError if unavailable else RuntimeError
        raise error("synthetic model load failure")

    def fallback(*args):
        calls.append("mlx")
        return TranscriptionResult(text="", language=None, segments=[], backend_name="mlx-whisper")

    monkeypatch.setattr(ParakeetInProcessBackend, "transcribe", primary)
    monkeypatch.setattr(MlxWhisperBackend, "transcribe", fallback)
    config = WyomingSttConfig(
        host="127.0.0.1",
        port=10300,
        backend="parakeet-mlx",
        model="m",
        language="de",
        languages=("de",),
        prompt=None,
    )
    with caplog.at_level(logging.INFO, logger=wyoming.__name__):
        warm_up_stt(config)

    assert calls == ["parakeet-mlx", "mlx"]
    assert "warm-up failed backend=parakeet-mlx" in caplog.text
    assert "warm-up finished backend=mlx" in caplog.text
