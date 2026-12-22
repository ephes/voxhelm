"""Brings 16-bit speech to a target loudness, with gain and peak limits."""

from __future__ import annotations

import array
import math
import sys
import wave
from pathlib import Path

_TTS_MAX_BOOST_DB = 8.0
_TTS_MAX_CUT_DB = 8.0
_TTS_PEAK_CEILING = 0.89  # about -1 dBFS
_TTS_MEASUREMENT_BLOCK_BYTES = 64 * 1024


def _pcm16_samples(audio: bytes) -> array.array[int]:
    samples = array.array("h")
    samples.frombytes(audio[: len(audio) - len(audio) % 2])
    if sys.byteorder != "little":
        samples.byteswap()
    return samples


def _loudness_gain(*, peak: int, squares: int, count: int, target_dbfs: float) -> float:
    if peak == 0:
        return 1.0
    rms = math.sqrt(squares / count)
    gain_db = target_dbfs - 20 * math.log10(rms / 32768)
    gain_db = max(-_TTS_MAX_CUT_DB, min(_TTS_MAX_BOOST_DB, gain_db))
    return min(10 ** (gain_db / 20), _TTS_PEAK_CEILING * 32767 / peak)


def open_measured_wav(audio_path: Path, target_dbfs: float) -> tuple[wave.Wave_read, float]:
    reader = wave.open(str(audio_path), "rb")
    try:
        gain = 1.0
        if reader.getsampwidth() == 2:
            gain = _measure_wav_gain(reader, target_dbfs)
            reader.rewind()
        return reader, gain
    except BaseException:
        reader.close()
        raise


def _measure_wav_gain(reader: wave.Wave_read, target_dbfs: float) -> float:
    peak = squares = count = 0
    frames = max(1, _TTS_MEASUREMENT_BLOCK_BYTES // (2 * reader.getnchannels()))
    while audio := reader.readframes(frames):
        samples = _pcm16_samples(audio)
        peak = max(peak, max(map(abs, samples), default=0))
        squares += sum(sample * sample for sample in samples)
        count += len(samples)
    return _loudness_gain(peak=peak, squares=squares, count=count, target_dbfs=target_dbfs)


def apply_pcm16_gain(audio: bytes, gain: float) -> bytes:
    if abs(gain - 1.0) < 0.01:
        return audio
    samples = _pcm16_samples(audio)
    scaled = array.array("h", (max(-32768, min(32767, round(sample * gain))) for sample in samples))
    if sys.byteorder != "little":
        scaled.byteswap()
    return scaled.tobytes()


def normalize_loudness(audio: bytes, *, width: int, target_dbfs: float | None) -> bytes:
    """Scale 16-bit PCM towards the target RMS, with the Wyoming gain and peak limits."""
    if target_dbfs is None or width != 2:
        return audio
    samples = _pcm16_samples(audio)
    gain = _loudness_gain(
        peak=max(map(abs, samples), default=0),
        squares=sum(sample * sample for sample in samples),
        count=len(samples),
        target_dbfs=target_dbfs,
    )
    return apply_pcm16_gain(audio, gain)
