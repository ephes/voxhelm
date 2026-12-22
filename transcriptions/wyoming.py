"""The Wyoming STT/TTS listener: connections, sessions, inference and shutdown."""

from __future__ import annotations

import asyncio
import io
import logging
import os
import signal
import tempfile
import threading
import time
import wave
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path

from django.conf import settings
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioChunkConverter, AudioStart, AudioStop
from wyoming.error import Error
from wyoming.event import Event, async_write_event
from wyoming.info import (
    AsrModel,
    AsrProgram,
    Attribution,
    Describe,
    Info,
    TtsProgram,
    TtsVoice,
    TtsVoiceSpeaker,
)
from wyoming.server import AsyncEventHandler, AsyncServer
from wyoming.tts import Synthesize

from lane_scheduler import LANE_INTERACTIVE, InferenceCancelled
from synthesis.loudness import apply_pcm16_gain, open_measured_wav
from synthesis.service import (
    SynthesisInputError,
    SynthesizeParams,
    build_voice_registry,
    cleanup_paths,
    normalize_language_key,
    synthesize_text,
)
from transcriptions.backends.parakeet import PARAKEET_INPROCESS_BACKEND_NAME
from transcriptions.errors import ApiError
from transcriptions.interactive_text import needs_language_retry, normalize_interactive_transcript
from transcriptions.observability import best_effort_warning, emit_transcription_debug_log
from transcriptions.service import transcribe_audio
from transcriptions.types import BackendUnavailableError, TranscribeParams
from transcriptions.voice_turns import RecordingWriter, record_voice_turn
from transcriptions.wyoming_config import (
    DEFAULT_MAX_CONNECTIONS,
    DEFAULT_MAX_INFERENCE_THREADS,
    PCM_BYTES_PER_SECOND,
    PCM_CHANNELS,
    PCM_RATE,
    PCM_WIDTH,
    WyomingSttConfig,
    get_wyoming_stt_config,
)
from transcriptions.wyoming_events import (
    WyomingEventRejected,
    read_bounded_event,
    validate_typed_event,
)

_LOGGER = logging.getLogger(__name__)
EVENT_WRITE_TIMEOUT_SECONDS = 30
_PIPER_ATTRIBUTION = Attribution(
    name="Piper",
    url="https://github.com/OHF-Voice/piper1-gpl",
)
_VOXHELM_ATTRIBUTION = Attribution(
    name="Voxhelm",
    url="https://github.com/jochen/Voxhelm",
)
_KOKORO_ATTRIBUTION = Attribution(
    name="Kokoro",
    url="https://github.com/thewh1teagle/kokoro-onnx",
)


def _tts_voice_attribution(backend: str) -> Attribution:
    if backend == "piper":
        return _PIPER_ATTRIBUTION
    if backend == "kokoro":
        return _KOKORO_ATTRIBUTION
    return _VOXHELM_ATTRIBUTION


@dataclass
class WyomingAudioShape:
    input_rate: int | None = None
    input_width: int | None = None
    input_channels: int | None = None
    input_bytes: int = 0
    converted_rate: int = 16000
    converted_width: int = 2
    converted_channels: int = 1
    converted_bytes: int = 0

    def as_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "converted": {
                "bytes": self.converted_bytes,
                "channels": self.converted_channels,
                "duration_seconds": _audio_duration_seconds(
                    byte_count=self.converted_bytes,
                    rate=self.converted_rate,
                    width=self.converted_width,
                    channels=self.converted_channels,
                ),
                "rate": self.converted_rate,
                "width": self.converted_width,
            }
        }
        if self.input_rate is not None:
            payload["input"] = {
                "bytes": self.input_bytes,
                "channels": self.input_channels,
                "duration_seconds": _audio_duration_seconds(
                    byte_count=self.input_bytes,
                    rate=self.input_rate,
                    width=self.input_width,
                    channels=self.input_channels,
                ),
                "rate": self.input_rate,
                "width": self.input_width,
            }
        return payload


def _audio_duration_seconds(
    *,
    byte_count: int,
    rate: int | None,
    width: int | None,
    channels: int | None,
) -> float | None:
    if not rate or not width or not channels:
        return None
    bytes_per_second = rate * width * channels
    if bytes_per_second <= 0:
        return None
    return round(byte_count / bytes_per_second, 3)


def build_wyoming_info(config: WyomingSttConfig) -> Info:
    return Info(
        asr=[
            AsrProgram(
                name="voxhelm",
                description="Voxhelm Wyoming speech-to-text",
                attribution=Attribution(
                    name="Voxhelm",
                    url="https://github.com/jochen/Voxhelm",
                ),
                installed=True,
                version="0.1.0",
                models=[
                    AsrModel(
                        name=config.model,
                        description=f"{config.backend} via Voxhelm",
                        attribution=Attribution(
                            name=config.backend,
                            url="https://github.com/rhasspy/wyoming",
                        ),
                        installed=True,
                        languages=list(config.languages),
                        version="0.1.0",
                    )
                ],
            )
        ],
        tts=[
            TtsProgram(
                name="voxhelm",
                description="Voxhelm Wyoming text-to-speech",
                attribution=Attribution(
                    name="Voxhelm",
                    url="https://github.com/jochen/Voxhelm",
                ),
                installed=True,
                version="0.1.0",
                voices=[
                    TtsVoice(
                        name=voice.key,
                        description=voice.name,
                        attribution=_tts_voice_attribution(voice.backend),
                        installed=True,
                        version="0.1.0",
                        languages=list(voice.languages),
                        speakers=[TtsVoiceSpeaker(name=speaker) for speaker in voice.speakers]
                        or None,
                    )
                    for voice in build_voice_registry().voices
                ],
                supports_synthesize_streaming=False,
            )
        ],
    )


@dataclass
class WyomingAdmission:
    """Process-wide connection and inference-thread admission for one server.

    The inference count is released by the worker thread itself when it finishes,
    so threads that outlive a cancelled or disconnected request keep counting.
    """

    max_connections: int = DEFAULT_MAX_CONNECTIONS
    max_inference_threads: int = DEFAULT_MAX_INFERENCE_THREADS
    connections: int = 0
    inference_threads: int = 0
    closing: bool = False
    handlers: dict[asyncio.Task, WyomingSttEventHandler] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def try_open_connection(self) -> bool:
        with self.lock:
            if self.connections >= self.max_connections:
                return False
            self.connections += 1
            return True

    def close_connection(self) -> None:
        with self.lock:
            self.connections -= 1

    def try_start_inference(self) -> bool:
        with self.lock:
            if self.inference_threads >= self.max_inference_threads:
                return False
            self.inference_threads += 1
            return True

    def finish_inference(self) -> None:
        with self.lock:
            self.inference_threads -= 1


class WyomingInferenceBusy(Exception):
    """No inference thread could be admitted for this request."""


class WyomingWriteTimeout(Exception):
    """A client did not accept an outbound event before the write deadline."""


class _OwnedResult:
    """Hand a worker result to its awaiting request, or clean it up if abandoned."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.abandoned = False
        self.result: object | None = None


async def _run_owned_worker[T](
    func: Callable[[], T],
    *,
    admission: WyomingAdmission | None = None,
    cleanup: Callable[[T], None] | None = None,
) -> T:
    """Run ``func`` in a thread and retire abandoned results on cancellation.

    Cancellation cannot stop the thread. If the awaiting request is cancelled first,
    the thread cleans up its own result when it finishes; if the thread finished
    first, the cancelled request cleans it up. Cleanup never depends on the event
    loop still running.
    """
    if admission is not None and not admission.try_start_inference():
        raise WyomingInferenceBusy
    owned = _OwnedResult()

    def call() -> T:
        try:
            result = func()
            with owned.lock:
                if not owned.abandoned:
                    owned.result = result
                    return result
            if cleanup is not None:
                cleanup(result)
            return result
        finally:
            if admission is not None:
                admission.finish_inference()

    try:
        return await asyncio.to_thread(call)
    except asyncio.CancelledError:
        with owned.lock:
            owned.abandoned = True
            delivered = owned.result
            owned.result = None
        if delivered is not None and cleanup is not None:
            cleanup(delivered)  # type: ignore[arg-type]
        raise


def _cleanup_speech_result(result: object) -> None:
    cleanup_paths(result.audio_path)  # type: ignore[attr-defined]


def _public_failure_text(exc: Exception, fallback: str) -> str:
    """Only request errors are client-facing; other diagnostics stay in the server log."""
    if isinstance(exc, ApiError):
        return exc.message
    if isinstance(exc, SynthesisInputError):
        return str(exc)
    return fallback


class WyomingSttEventHandler(AsyncEventHandler):
    def __init__(
        self,
        config: WyomingSttConfig,
        info: Info,
        *args,
        admission: WyomingAdmission | None = None,
        recording_writer: RecordingWriter | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.config = config
        self.admission = admission or WyomingAdmission(
            max_connections=config.max_connections,
            max_inference_threads=config.max_inference_threads,
        )
        self.recording_writer = recording_writer
        self.info_event = info.event()
        self._reset_audio()
        self.request_model = config.model
        self.request_language = config.language

    def _reset_audio(self) -> None:
        self.audio_buffer = io.BytesIO()
        self.audio_converter = AudioChunkConverter(
            rate=PCM_RATE,
            width=PCM_WIDTH,
            channels=PCM_CHANNELS,
        )
        self.audio_shape = WyomingAudioShape()

    async def run(self) -> None:
        """Receive events like ``AsyncEventHandler.run``, but through the bounded reader.

        Replaces the library loop (wyoming 1.8.0) so that a client-declared length can never
        make the process buffer more than the configured per-event limits, and closes the
        connection when the loop ends.
        """
        self._is_running = True
        task = asyncio.current_task()
        admitted = not self.admission.closing and self.admission.try_open_connection()
        if task is not None:
            self.admission.handlers[task] = self
        try:
            if not admitted:
                if self.admission.closing:
                    _LOGGER.info("Wyoming connection refused: server is shutting down")
                else:
                    _LOGGER.warning(
                        "Wyoming connection refused: %s active connections",
                        self.config.max_connections,
                    )
                await self.write_event(
                    Error(text="Too many active connections.", code="server_busy").event()
                )
                return
            while self._is_running:
                try:
                    event = await read_bounded_event(
                        self.reader,
                        max_data_bytes=self.config.max_event_data_bytes,
                        max_payload_bytes=self.config.max_event_payload_bytes,
                    )
                except WyomingEventRejected as exc:
                    _LOGGER.warning("Wyoming event rejected (%s): %s", exc.code, exc.text)
                    await self.write_event(Error(text=exc.text, code=exc.code).event())
                    break
                if event is None:
                    break
                if not (await self.handle_event(event)):
                    break
        except (WyomingWriteTimeout, ConnectionError) as exc:
            _LOGGER.warning("Wyoming client write failed: %s", type(exc).__name__)
        finally:
            if admitted:
                self.admission.close_connection()
            if task is not None:
                self.admission.handlers.pop(task, None)
            try:
                await self.disconnect()
            finally:
                # The library leaves the transport open when the loop ends; close it so
                # a refused, finished or cancelled client does not keep the socket.
                self.writer.close()

    def abort(self) -> None:
        """Drop the connection immediately, discarding any unsent output."""
        self._is_running = False
        transport = getattr(self.writer, "transport", None)
        if transport is not None:
            transport.abort()
        else:
            self.writer.close()

    async def write_event(self, event: Event) -> None:
        """Write one event, aborting the connection if the client stops reading."""
        try:
            async with asyncio.timeout(EVENT_WRITE_TIMEOUT_SECONDS):
                await async_write_event(event, self.writer)
        except TimeoutError as exc:
            self.abort()
            raise WyomingWriteTimeout("Outbound event write deadline exceeded.") from exc

    async def _write_busy(self) -> None:
        _LOGGER.warning(
            "Wyoming inference refused: %s inference threads active",
            self.config.max_inference_threads,
        )
        await self.write_event(Error(text="Inference capacity is busy.", code="busy").event())

    async def handle_event(self, event: Event) -> bool:
        try:
            validate_typed_event(event)
        except WyomingEventRejected as exc:
            _LOGGER.warning("Wyoming event rejected (%s): %s", exc.code, exc.text)
            await self.write_event(Error(text=exc.text, code=exc.code).event())
            return False

        if Describe.is_type(event.type):
            await self.write_event(self.info_event)
            return True

        if Synthesize.is_type(event.type):
            synthesize = Synthesize.from_event(event)
            # Strip once and synthesize the validated text, as the HTTP endpoint does.
            text = synthesize.text.strip()
            max_chars = settings.VOXHELM_TTS_MAX_INPUT_CHARS
            if len(text) > max_chars:
                _LOGGER.warning(
                    "Wyoming TTS text rejected: %s characters exceeds limit of %s",
                    len(text),
                    max_chars,
                )
                await self.write_event(
                    Error(
                        text=f"Input text exceeded the configured {max_chars} character limit.",
                        code="text_too_long",
                    ).event()
                )
                return False
            requested_voice = None
            requested_language = None
            speech_result = None
            # Read the raw voice dict: wyoming's SynthesizeVoice.from_dict turns
            # {"language": "de"} into name="de".
            raw_voice = (event.data or {}).get("voice")
            if isinstance(raw_voice, dict):
                name = raw_voice.get("name")
                language = raw_voice.get("language")
                requested_voice = name if isinstance(name, str) else None
                requested_language = language if isinstance(language, str) else None
            requested_voice = wyoming_tts_voice(requested_voice, requested_language)
            params = SynthesizeParams(
                request_model="auto",
                voice=requested_voice,
                language=requested_language,
                speed=1.0,
                scheduler_lane=LANE_INTERACTIVE,
            )
            try:
                speech_result = await _run_owned_worker(
                    lambda: synthesize_text(text, params),
                    admission=self.admission,
                    cleanup=_cleanup_speech_result,
                )
                await self._write_synthesized_audio(speech_result.audio_path)
            except WyomingInferenceBusy:
                await self._write_busy()
                return False
            except WyomingWriteTimeout, ConnectionError:
                raise
            except Exception as exc:
                _LOGGER.exception("Wyoming TTS synthesis failed")
                await self.write_event(
                    Error(
                        text=_public_failure_text(exc, "Speech synthesis failed."),
                        code="synthesis_failed",
                    ).event()
                )
            finally:
                if speech_result is not None:
                    cleanup_paths(speech_result.audio_path)
            return True

        if Transcribe.is_type(event.type):
            transcribe = Transcribe.from_event(event)
            self.request_model = (transcribe.name or self.config.model).strip()
            self.request_language = transcribe.language or self.config.language
            self._reset_audio()
            return True

        if AudioStart.is_type(event.type):
            start = AudioStart.from_event(event)
            self._reset_audio()
            self.audio_shape = WyomingAudioShape(
                input_rate=start.rate,
                input_width=start.width,
                input_channels=start.channels,
            )
            return True

        if AudioChunk.is_type(event.type):
            raw_chunk = AudioChunk.from_event(event)
            if (raw_chunk.rate, raw_chunk.width, raw_chunk.channels) != (
                self.audio_shape.input_rate,
                self.audio_shape.input_width,
                self.audio_shape.input_channels,
            ) or len(raw_chunk.audio) % (raw_chunk.width * raw_chunk.channels):
                await self.write_event(
                    Error(
                        text="Invalid audio chunk geometry or sequence.", code="invalid_event"
                    ).event()
                )
                return False

            input_bytes = self.audio_shape.input_bytes + len(raw_chunk.audio)
            input_frames = input_bytes // (raw_chunk.width * raw_chunk.channels)
            # A fresh fixed-geometry stream produces at most ceil(N * out_rate / in_rate)
            # frames. Use cumulative frames so chunk rounding cannot erode the budget.
            output_frames_bound = (input_frames * PCM_RATE + raw_chunk.rate - 1) // raw_chunk.rate
            max_audio_bytes = self.config.max_audio_bytes
            if output_frames_bound * PCM_WIDTH > max_audio_bytes:
                _LOGGER.warning(
                    "Wyoming STT audio rejected: buffered audio exceeds limit of %s seconds",
                    self.config.max_audio_seconds,
                )
                self._reset_audio()
                await self.write_event(
                    Error(
                        text=(
                            "Audio exceeded the configured "
                            f"{self.config.max_audio_seconds} second limit."
                        ),
                        code="audio_too_long",
                    ).event()
                )
                return False
            chunk = self.audio_converter.convert(raw_chunk)
            self.audio_shape.input_bytes = input_bytes
            self.audio_shape.converted_bytes += len(chunk.audio)
            self.audio_buffer.write(chunk.audio)
            return True

        if AudioStop.is_type(event.type):
            if self.audio_buffer.tell() == 0:
                await self.write_event(
                    Error(text="No audio payload received.", code="empty_audio").event()
                )
                return False

            audio_bytes = self.audio_buffer.getvalue()
            try:
                started_at = time.monotonic()
                result = await _run_owned_worker(
                    lambda: self._transcribe_current_audio(audio_bytes),
                    admission=self.admission,
                )
                raw_transcript = result.text
                if settings.VOXHELM_WYOMING_STT_NORMALIZE_TRANSCRIPT:
                    normalized_text = normalize_interactive_transcript(
                        result.text,
                        language=result.language or self.request_language,
                    )
                    if normalized_text and normalized_text != result.text:
                        result = replace(result, text=normalized_text)
            except WyomingInferenceBusy:
                await self._write_busy()
                return False
            except Exception as exc:
                _LOGGER.exception(
                    "Wyoming STT transcription failed model=%s language=%s audio=%s",
                    self.request_model,
                    self.request_language or "auto",
                    self.audio_shape.as_dict(),
                )
                await self.write_event(
                    Error(
                        text=_public_failure_text(exc, "Transcription failed."),
                        code="transcription_failed",
                    ).event()
                )
                return False

            if self.recording_writer is not None:
                self.recording_writer.submit(
                    partial(
                        record_voice_turn,
                        audio_bytes,
                        text=result.text,
                        backend=result.backend_name,
                        language=self.request_language,
                        raw_text=raw_transcript,
                        result_language=result.language,
                    )
                )
            emit_transcription_debug_log(
                source="wyoming",
                audio_shape=self.audio_shape.as_dict(),
                request_model=self.request_model,
                request_language=self.request_language,
                prompt=self.config.prompt,
                result=result,
                duration_ms=int((time.monotonic() - started_at) * 1000),
                raw_transcript=raw_transcript,
            )
            await self.write_event(
                Transcript(
                    text=result.text,
                    language=result.language or self.request_language,
                ).event()
            )
            return False

        return True

    def _transcribe_current_audio(self, audio_bytes: bytes):
        return transcribe_pcm(
            audio_bytes,
            request_model=self.request_model,
            prompt=self.config.prompt,
            language=self.request_language,
            backend=explicit_backend(self.config),
        )

    async def _write_synthesized_audio(self, audio_path: Path) -> None:
        target = settings.VOXHELM_WYOMING_TTS_TARGET_DBFS
        if target is None:
            reader, gain = wave.open(str(audio_path), "rb"), 1.0
        else:
            reader, gain = await _run_owned_worker(
                lambda: open_measured_wav(audio_path, target),
                cleanup=lambda result: result[0].close(),
            )

        with reader as wav_reader:
            rate = wav_reader.getframerate()
            width = wav_reader.getsampwidth()
            channels = wav_reader.getnchannels()

            await self.write_event(
                AudioStart(
                    rate=rate,
                    width=width,
                    channels=channels,
                ).event()
            )

            frames_per_chunk = settings.VOXHELM_WYOMING_SAMPLES_PER_CHUNK
            frame_size = width * channels
            frames_read = 0
            while audio := wav_reader.readframes(frames_per_chunk):
                frames, remainder = divmod(len(audio), frame_size)
                if remainder:
                    raise wave.Error("Synthesized WAV contains a partial frame")
                frames_read += frames
                await self.write_event(
                    AudioChunk(
                        audio=apply_pcm16_gain(audio, gain),
                        rate=rate,
                        width=width,
                        channels=channels,
                    ).event()
                )
            if frames_read != wav_reader.getnframes():
                raise wave.Error("Synthesized WAV frame count does not match its header")

        await self.write_event(AudioStop().event())


def transcribe_pcm(
    audio_bytes: bytes,
    *,
    request_model: str,
    prompt: str | None,
    language: str | None,
    backend: str | None = None,
    warm_up_only: bool = False,
    cancel_event: threading.Event | None = None,
):
    """Transcribe 16 kHz mono 16-bit PCM on the interactive lane."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
        temp_path = Path(handle.name)
    try:
        with wave.open(str(temp_path), "wb") as wav_file:
            wav_file.setframerate(PCM_RATE)
            wav_file.setsampwidth(PCM_WIDTH)
            wav_file.setnchannels(PCM_CHANNELS)
            wav_file.writeframes(audio_bytes)

        result = transcribe_audio(
            temp_path,
            TranscribeParams(
                request_model=request_model,
                prompt=prompt,
                language=language,
                scheduler_lane=LANE_INTERACTIVE,
                backend=backend,
                # Warm-up targets an explicit backend once each; an automatic
                # backend keeps its configured fallback so that one gets warm.
                allow_backend_fallback=not (warm_up_only and backend is not None),
                cancel_event=cancel_event,
            ),
        )
        if (
            not warm_up_only
            and backend == PARAKEET_INPROCESS_BACKEND_NAME
            and result.backend_name == PARAKEET_INPROCESS_BACKEND_NAME
            and needs_language_retry(result.text, language)
        ):
            try:
                result = transcribe_audio(
                    temp_path,
                    TranscribeParams(
                        request_model=settings.VOXHELM_MLX_MODEL,
                        prompt=prompt,
                        language=language,
                        scheduler_lane=LANE_INTERACTIVE,
                        backend="mlx",
                        cancel_event=cancel_event,
                    ),
                )
            except BackendUnavailableError:
                best_effort_warning(
                    _LOGGER, "Wyoming STT language retry unavailable; serving first pass"
                )
            else:
                with suppress(Exception):
                    _LOGGER.info("Wyoming STT language retry succeeded; serving retry pass")
        return result
    finally:
        temp_path.unlink(missing_ok=True)


def wyoming_tts_voice(voice: str | None, language: str | None) -> str | None:
    """Pick the voice for a Wyoming TTS request that may name none.

    A named voice wins. Without one, a requested language uses its
    VOXHELM_TTS_LANGUAGE_VOICES entry, else VOXHELM_WYOMING_TTS_DEFAULT_VOICE
    applies; with neither the backend default stays. Short texts skip language
    routing, so without this they came out in the English Piper default voice.
    """
    if voice and voice.strip():
        return voice
    if language and language.strip():
        wanted = normalize_language_key(language)
        for key, mapped in settings.VOXHELM_TTS_LANGUAGE_VOICES.items():
            if normalize_language_key(key) == wanted and mapped.strip():
                return mapped.strip()
    return settings.VOXHELM_WYOMING_TTS_DEFAULT_VOICE or None


def explicit_backend(config: WyomingSttConfig) -> str | None:
    """Backends the model name cannot select are passed to the service by name."""
    if config.backend == PARAKEET_INPROCESS_BACKEND_NAME:
        return config.backend
    return None


def warm_up_stt(config: WyomingSttConfig, *, cancel_event: threading.Event | None = None) -> None:
    """Load the STT model with one second of silence; the transcript is discarded."""
    primary_backend = explicit_backend(config)
    targets = [(primary_backend, config.model)]
    if primary_backend == PARAKEET_INPROCESS_BACKEND_NAME:
        targets.append(("mlx", settings.VOXHELM_MLX_MODEL))

    for backend, model in targets:
        if cancel_event is not None and cancel_event.is_set():
            break
        started = time.monotonic()
        try:
            transcribe_pcm(
                bytes(PCM_BYTES_PER_SECOND),
                request_model=model,
                prompt=config.prompt,
                language=config.language or next(iter(config.languages), None),
                backend=backend,
                warm_up_only=True,
                cancel_event=cancel_event,
            )
        except InferenceCancelled:
            with suppress(Exception):
                _LOGGER.info("Wyoming STT warm-up cancelled backend=%s", backend or config.backend)
            break
        except Exception:
            with suppress(Exception):
                _LOGGER.exception(
                    "Wyoming STT warm-up failed backend=%s", backend or config.backend
                )
        else:
            with suppress(Exception):
                _LOGGER.info(
                    "Wyoming STT warm-up finished backend=%s seconds=%.1f",
                    backend or config.backend,
                    time.monotonic() - started,
                )


_WARM_UP_DRAIN_SECONDS = 2


class _WarmUp:
    """Track completion in the native worker, independently of listener cancellation."""

    def __init__(self, config: WyomingSttConfig) -> None:
        self.cancel_event = threading.Event()
        self.finished = asyncio.Event()
        loop = asyncio.get_running_loop()

        def run() -> None:
            try:
                warm_up_stt(config, cancel_event=self.cancel_event)
            except Exception:
                best_effort_warning(_LOGGER, "Wyoming STT warm-up worker failed")
            finally:
                if self.cancel_event.is_set():
                    with suppress(Exception):
                        _LOGGER.info("Wyoming STT warm-up thread retired")
                # The listener and its loop may already have exited after a timeout.
                with suppress(RuntimeError):
                    loop.call_soon_threadsafe(self.finished.set)

        # Native model loading may ignore cancellation. A detached warm-up does
        # not hold up asyncio's default-executor shutdown or keep the process alive.
        threading.Thread(target=run, name="wyoming-stt-warm-up", daemon=True).start()

    async def drain(self) -> None:
        try:
            async with asyncio.timeout(_WARM_UP_DRAIN_SECONDS):
                await self.finished.wait()
        except TimeoutError:
            best_effort_warning(_LOGGER, "Wyoming STT warm-up still running at shutdown; detached")


async def run_wyoming_stt_server(*, config: WyomingSttConfig | None = None) -> None:
    resolved_config = config or get_wyoming_stt_config()
    info = build_wyoming_info(resolved_config)
    server = AsyncServer.from_uri(resolved_config.uri)
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    admission = WyomingAdmission(
        max_connections=resolved_config.max_connections,
        max_inference_threads=resolved_config.max_inference_threads,
    )

    recording_writer = RecordingWriter() if settings.VOXHELM_WYOMING_STT_RECORD_DIR else None

    def request_stop() -> None:
        stop_event.set()

    installed_signals: list[signal.Signals] = []
    for handled_signal in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(handled_signal, request_stop)
        except NotImplementedError, RuntimeError, ValueError:  # pragma: no cover
            continue
        installed_signals.append(handled_signal)

    def handler_factory(
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> WyomingSttEventHandler:
        return WyomingSttEventHandler(
            resolved_config,
            info,
            reader,
            writer,
            admission=admission,
            recording_writer=recording_writer,
        )

    recording_task: asyncio.Task[None] | None = None
    warm_up: _WarmUp | None = None
    try:
        await server.start(handler_factory)
        # Everything after a successful start runs under the finally, so a logging
        # failure or cancellation still stops the listener and owned handlers.
        try:
            if recording_writer is not None:
                recording_task = asyncio.create_task(recording_writer.run())
            _LOGGER.info(
                "Wyoming STT/TTS listening on %s:%s using backend=%s model=%s language=%s",
                resolved_config.host,
                resolved_config.port,
                resolved_config.backend,
                resolved_config.model,
                resolved_config.language or "auto",
            )
            if resolved_config.warm_up:
                # In a thread so the listener answers describe/info at once; a voice
                # turn that arrives meanwhile waits on the same model lock.
                warm_up = _WarmUp(resolved_config)
            await stop_event.wait()
        finally:
            if warm_up is not None:
                warm_up.cancel_event.set()
            try:
                await shutdown_wyoming_server(server, admission)
            finally:
                try:
                    if warm_up is not None:
                        await warm_up.drain()
                finally:
                    if recording_writer is not None and recording_task is not None:
                        await recording_writer.close(recording_task)
    finally:
        # Remove the SIGINT/SIGTERM handlers installed above so the caller's loop keeps
        # no stale reference to this server's stop event, but leave a handler someone
        # registered after us (another sidecar on the same loop) in place. asyncio has
        # one handler per signal and no public lookup, so a handler registered before
        # is replaced while the sidecar runs and not restored afterwards.
        for handled_signal in installed_signals:
            if _loop_signal_callback(loop, handled_signal) in (request_stop, None):
                loop.remove_signal_handler(handled_signal)


def _loop_signal_callback(loop: asyncio.AbstractEventLoop, handled: signal.Signals) -> object:
    """The callback currently registered for ``handled`` on ``loop``, if visible.

    Reads the private registry of the Unix selector loop; ``None`` when it is not
    available (other loop implementations), in which case the caller removes the
    handler it installed.
    """
    handlers = getattr(loop, "_signal_handlers", None)
    if not isinstance(handlers, dict):
        return None
    return getattr(handlers.get(handled), "_callback", None)


async def shutdown_wyoming_server(server: AsyncServer, admission: WyomingAdmission) -> None:
    """Abort and cancel every handler, stop listening, then drop late arrivals.

    Aborting (rather than closing) discards output buffered for a client that stopped
    reading, so no half-closed transport lingers. Runs on normal stop and when the
    serving task is cancelled. Inference threads cannot be interrupted; their results
    are cleaned up when they finish.
    """

    async def cancel_handlers() -> None:
        handlers = list(admission.handlers.items())
        for task, handler in handlers:
            handler.abort()
            task.cancel()
        if handlers:
            await asyncio.gather(*(task for task, _ in handlers), return_exceptions=True)

    async def shutdown() -> None:
        # Handlers that start from now on refuse immediately and close.
        admission.closing = True
        await cancel_handlers()
        await server.stop()
        # Best effort for handlers that already started; any later one sees
        # ``closing`` and refuses on its own, so correctness does not rely on this yield.
        await asyncio.sleep(0)
        await cancel_handlers()

    await asyncio.shield(shutdown())


def main() -> None:
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    asyncio.run(run_wyoming_stt_server())
