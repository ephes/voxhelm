import shutil
import subprocess
import wave
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from jobs import diarization_run
from jobs.diarization_run import decode_reference_windows, load_known_speaker_references
from jobs.media import DownloadedMedia
from tests.real_time import STUCK_SECONDS, assert_interrupted
from transcriptions.known_speakers import config, samples


@pytest.mark.parametrize(
    "start,end", [(0.0, 0.02), (0.01253125, 0.04378125), (3.222222, 3.444444), (4.9, 6), (6, 7)]
)
@pytest.mark.parametrize("rate", [16000, 44100, 48000])
@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("encoding", ["wav", "mp3", "m4a"])
def test_interval_samples_match_full_decode(
    synthetic_source, settings, start, end, rate, channels, encoding
):
    settings.VOXHELM_FFMPEG_BIN = require_ffmpeg()
    source, full = synthetic_source(rate, channels, encoding)
    interval = samples.decode_mono_16k(source, start=start, end=end)
    np.testing.assert_array_equal(interval, samples.slice_samples(full, 16000, start, end))


def require_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None, "Install ffmpeg to run synthetic audio codec regressions."
    return ffmpeg


@pytest.fixture(scope="module")
def synthetic_source(tmp_path_factory):
    """Build and fully decode each synthetic source once; the intervals share it."""

    @cache
    def build(rate: int, channels: int, encoding: str):
        source = encode_source(tmp_path_factory.mktemp("source"), rate, channels, encoding)
        full = samples.decode_mono_16k(source)
        full.setflags(write=False)
        return source, full

    return build


def encode_source(directory: Path, rate: int, channels: int, encoding: str) -> Path:
    source = directory / "synthetic.wav"
    pcm = (np.sin(np.arange(rate * 5) * 2 * np.pi * 440 / rate) * 10000).astype("<i2")
    with wave.open(str(source), "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(rate)
        if channels == 2:
            pcm = np.column_stack([pcm, pcm // 2]).astype("<i2")
        out.writeframes(pcm.tobytes())
    if encoding != "wav":
        encoded = source.with_suffix(f".{encoding}")
        codec = "libmp3lame" if encoding == "mp3" else "aac"
        subprocess.run(
            [require_ffmpeg(), "-nostdin", "-y", "-i", str(source), "-c:a", codec, str(encoded)],
            check=True,
            capture_output=True,
            timeout=30,
        )
        source = encoded
    return source


def test_long_source_range_bounds_pcm_materialization(tmp_path, monkeypatch):
    seen = []

    def run(argv, **kwargs):
        seen.append(argv)
        assert argv.index("-i") < argv.index("-ss")
        assert argv[argv.index("-ss") + 1] == "36000.0"
        assert argv[argv.index("-t") + 1] == "2.0"
        assert kwargs["timeout"] > 0
        with wave.open(argv[-1], "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(16000)
            out.writeframes(b"\0\0" * 32000)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(samples, "_run_audio_decode", run)
    decoded = samples.decode_mono_16k(tmp_path / "ten-hours.wav", start=36000, end=36002)
    assert decoded.shape == (32000,)
    assert decoded.nbytes == 128000
    assert not Path(seen[0][-1]).parent.exists()


@pytest.mark.parametrize("failure", ["timeout", "decode"])
def test_interval_failure_cleans_tempfiles(tmp_path, monkeypatch, failure):
    outputs = []

    def run(argv, **kwargs):
        outputs.append(Path(argv[-1]))
        outputs[-1].write_bytes(b"partial")
        if failure == "timeout":
            raise subprocess.TimeoutExpired(argv, 1)
        raise subprocess.CalledProcessError(1, argv)

    monkeypatch.setattr(samples, "_run_audio_decode", run)
    with pytest.raises(config.KnownSpeakerError):
        samples.decode_mono_16k(tmp_path / "source.wav", start=4, end=5)
    assert not outputs[0].parent.exists()


@pytest.mark.parametrize("reuse_main", [False, True])
def test_reference_sources_are_job_scoped_snapshots(tmp_path, monkeypatch, settings, reuse_main):
    settings.VOXHELM_ALLOWED_URL_HOSTS = ["media.example.com"]
    url = "https://media.example.com/input.wav"
    other = "https://media.example.com/other.wav"
    caller = tmp_path / "caller.wav"
    caller.write_bytes(b"caller")
    fetched = {url: caller} if reuse_main else {}
    downloaded: list[tuple[str, Path]] = []
    decoded = []

    def download(*, source_url):
        path = tmp_path / f"download-{len(downloaded)}.wav"
        path.write_bytes(source_url.encode())
        downloaded.append((source_url, path))
        return DownloadedMedia(path, "audio/wav", source_url)

    def decode(path, **kwargs):
        decoded.append((path, path.read_bytes(), kwargs))
        return np.zeros(32000, dtype="float32")

    monkeypatch.setattr(diarization_run, "download_allowed_media", download)
    monkeypatch.setattr(diarization_run, "decode_mono_16k", decode)
    diarization = {
        "known_speakers": [
            {
                "id": str(n),
                "name": f"Speaker {n}",
                "references": [
                    {
                        "kind": "source_range",
                        "audio": {"kind": "url", "url": source},
                        "start": n,
                        "end": n + 2,
                    }
                ],
            }
            for n, source in enumerate([url, url, other])
        ]
    }
    references = load_known_speaker_references(diarization, fetched=fetched)
    assert len(references) == 3
    assert [entry[0] for entry in downloaded] == ([other] if reuse_main else [url, other])
    assert decoded[0][0] == decoded[1][0]
    assert decoded[0][1] == decoded[1][1]
    assert decoded[0][2] == {
        "start": 0.0,
        "end": 2.0,
        "max_frames": samples.REFERENCE_MAX_FRAMES,
    }
    assert all(not path.exists() for _, path in downloaded)
    assert caller.read_bytes() == b"caller"
    # A second collection creates a new snapshot, never a global URL cache.
    load_known_speaker_references(diarization, fetched=fetched)
    assert len(downloaded) == (2 if reuse_main else 4)


def test_reference_partial_failure_cleans_owned_sources(tmp_path, monkeypatch, settings):
    settings.VOXHELM_ALLOWED_URL_HOSTS = ["media.example.com"]
    path = tmp_path / "owned.wav"
    path.write_bytes(b"media")
    caller = tmp_path / "caller.wav"
    caller.write_bytes(b"caller")
    fetched = {"https://media.example.com/caller.wav": caller}
    monkeypatch.setattr(
        diarization_run, "download_allowed_media", lambda **kw: DownloadedMedia(path, "audio/wav")
    )

    def decode(*args, **kwargs):
        raise RuntimeError("synthetic decode failure")

    monkeypatch.setattr(diarization_run, "decode_mono_16k", decode)
    diarization = {
        "known_speakers": [
            {
                "id": "1",
                "name": "Synthetic",
                "references": [
                    {
                        "kind": "clip_artifact",
                        "audio": {"kind": "url", "url": "https://media.example.com/owned.wav"},
                    }
                ],
            }
        ]
    }
    with pytest.raises(RuntimeError, match="synthetic decode"):
        load_known_speaker_references(diarization, fetched=fetched)
    assert not path.exists()
    assert caller.exists()


def test_reused_source_still_checks_allowlist(tmp_path, settings):
    from transcriptions.errors import ApiError

    settings.VOXHELM_ALLOWED_URL_HOSTS = []
    caller = tmp_path / "caller.wav"
    caller.write_bytes(b"caller")
    url = "https://denied.example/input.wav"
    diarization = {
        "known_speakers": [
            {
                "id": "1",
                "name": "Synthetic",
                "references": [{"kind": "clip_artifact", "audio": {"kind": "url", "url": url}}],
            }
        ]
    }
    with pytest.raises(ApiError):
        load_known_speaker_references(diarization, fetched={url: caller})
    assert caller.read_bytes() == b"caller"


@pytest.mark.parametrize("kind", ["clip_artifact", "source_range"])
def test_reference_callers_request_frame_ceiling(tmp_path, monkeypatch, kind):
    source = tmp_path / "reference.wav"
    source.write_bytes(b"synthetic")
    seen = []

    def decode(path, **kwargs):
        seen.append(kwargs)
        return np.zeros(16000, dtype="float32")

    monkeypatch.setattr(diarization_run, "decode_mono_16k", decode)
    decode_reference_windows({"kind": kind, "start": 0, "end": 1}, source=source)
    assert seen[0]["max_frames"] == samples.REFERENCE_MAX_FRAMES


@pytest.mark.parametrize("frames", [16, 17, 2**30])
def test_reference_header_ceiling_precedes_read_and_conversion(tmp_path, monkeypatch, frames):
    from unittest.mock import Mock

    wav = Mock()
    wav.getnchannels.return_value = 1
    wav.getsampwidth.return_value = 2
    wav.getframerate.return_value = 16000
    wav.getnframes.return_value = frames
    wav.readframes.return_value = b"\0\0" * 16
    context = Mock()
    context.__enter__ = Mock(return_value=wav)
    context.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(samples.wave, "open", lambda *args: context)
    monkeypatch.setattr(samples, "_run_audio_decode", lambda *args, **kwargs: None)
    if frames > 16:
        with pytest.raises(config.KnownSpeakerError, match="decoded frame limit"):
            samples.decode_mono_16k(tmp_path / "synthetic", max_frames=16)
        wav.readframes.assert_not_called()
    else:
        decoded = samples.decode_mono_16k(tmp_path / "synthetic", max_frames=16)
        assert decoded.shape == (16,)
        wav.readframes.assert_called_once_with(16)


@pytest.mark.parametrize("encoding", ["wav", "mp3", "m4a"])
def test_compressed_reference_ceiling(tmp_path, settings, encoding):
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg
    settings.VOXHELM_FFMPEG_BIN = ffmpeg
    source = tmp_path / "synthetic.wav"
    with wave.open(str(source), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\0\0" * 32000)
    if encoding != "wav":
        target = source.with_suffix(f".{encoding}")
        subprocess.run(
            [ffmpeg, "-y", "-i", str(source), str(target)], check=True, capture_output=True
        )
        source = target
    with pytest.raises(config.KnownSpeakerError, match="decoded frame limit"):
        samples.decode_mono_16k(source, max_frames=16000)
    assert len(samples.decode_mono_16k(source)) >= 32000


@pytest.mark.parametrize("mode", ["stdout", "stderr", "nonzero", "timeout"])
def test_decoder_diagnostics_are_bounded_and_process_reaped(tmp_path, settings, monkeypatch, mode):
    import sys

    script = tmp_path / "decoder.py"
    script.write_text(
        "import os, pathlib, sys, time\n"
        "pathlib.Path(sys.argv[-1]).write_bytes(b'partial')\n"
        + (
            f"os.write({1 if mode == 'stdout' else 2}, b'synthetic-private-diagnostic' * 100000)\n"
            if mode in {"stdout", "stderr"}
            else ""
        )
        + ("sys.exit(1)\n" if mode == "nonzero" else f"time.sleep({STUCK_SECONDS})\n")
    )
    original = subprocess.Popen
    owned = []
    argv_seen = []

    def spawn(argv, **kwargs):
        argv_seen.append(argv)
        proc = original([sys.executable, str(script), *argv[1:]], **kwargs)
        owned.append(proc)
        return proc

    monkeypatch.setattr(samples.subprocess, "Popen", spawn)
    settings.VOXHELM_AUDIO_DECODE_TIMEOUT_SECONDS = 0.5 if mode == "timeout" else 2 * STUCK_SECONDS
    message = {"nonzero": "Could not decode", "timeout": "configured decode deadline"}.get(
        mode, "diagnostic byte limit"
    )
    with (
        assert_interrupted(),
        pytest.raises(config.KnownSpeakerError, match=message) as caught,
    ):
        samples.decode_mono_16k(tmp_path / "source", max_frames=16000)
    assert "synthetic-private" not in str(caught.value)
    assert len(owned) == 1 and owned[0].poll() is not None
    assert owned[0].stdout is not None and owned[0].stderr is not None
    assert owned[0].stdout.closed and owned[0].stderr.closed
    assert not Path(argv_seen[0][-1]).parent.exists()
    assert "-loglevel" in argv_seen[0] and "-nostats" in argv_seen[0]
    if mode in {"stdout", "stderr"}:
        assert "diagnostic byte limit" in str(caught.value)
        assert caught.value.__cause__ is None


@pytest.mark.parametrize("start", [0, 0.5])
@pytest.mark.parametrize("frames", [16000, 16001])
@pytest.mark.parametrize("rate", [32000, 48000])
def test_real_reference_frame_boundary(tmp_path, settings, start, frames, rate):
    settings.VOXHELM_FFMPEG_BIN = shutil.which("ffmpeg")
    assert settings.VOXHELM_FFMPEG_BIN
    source = tmp_path / "boundary.wav"
    with wave.open(str(source), "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(b"\0\0" * round((start + frames / 16000) * rate))
    interval = {"start": start, "end": start + frames / 16000} if start else {}
    if frames > 16000:
        with pytest.raises(config.KnownSpeakerError, match="decoded frame limit"):
            samples.decode_mono_16k(source, max_frames=16000, **interval)
    else:
        assert len(samples.decode_mono_16k(source, max_frames=16000, **interval)) == frames


def test_full_job_decoder_discards_diagnostics_without_reference_limit(tmp_path, monkeypatch):
    import sys

    script = tmp_path / "decoder.py"
    script.write_text(
        "import os, sys, wave\n"
        "os.write(2, b'x' * 100000)\n"
        "with wave.open(sys.argv[-1], 'wb') as wav:\n"
        "    wav.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))\n"
        "    wav.writeframes(b'\\0\\0' * 16000)\n"
    )
    original = subprocess.Popen

    def spawn(argv, **kwargs):
        return original([sys.executable, str(script), *argv[1:]], **kwargs)

    monkeypatch.setattr(samples.subprocess, "Popen", spawn)
    assert len(samples.decode_mono_16k(tmp_path / "source")) == 16000
