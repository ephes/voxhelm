"""Cohere Transcribe 2 through mlx-audio, resident in this process."""

from __future__ import annotations

import gc
import logging
import re
import sys
import threading
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from itertools import groupby
from pathlib import Path
from typing import Any

from transcriptions.audio_decode import normalize_audio_to_wav_16k_mono
from transcriptions.backends.cohere_scores import read_clip, score_texts
from transcriptions.backends.cohere_seams import splice_seam, window_cuts, write_seam_audio
from transcriptions.backends.mlx import MLX_LOCK
from transcriptions.cancellation import raise_if_cancelled
from transcriptions.languages import COHERE_LANGUAGES, normalize_language_code
from transcriptions.owned_process import process_output_directory
from transcriptions.resident_models import ResidentModels
from transcriptions.types import (
    BackendUnavailableError,
    TranscribeParams,
    TranscriptionResult,
    TranscriptionSegment,
    TranscriptionWord,
    finite_seconds,
)

_LOGGER = logging.getLogger(__name__)

# Cohere Transcribe 2 through mlx-audio, loaded once into this process; needs
# the ``cohere`` extra. Sync requests and batch jobs select it by its model
# names (``model=cohere``), never the automatic chain.
COHERE_BACKEND_NAME = "cohere"
# mlx-audio reads all of these when it loads the model; together they make up
# the generation a resident model is checked against.
COHERE_MODEL_FILES = (
    "config.json",
    "model.safetensors",
    "processor_config.json",
    "tokenizer.json",
)
# A Cohere segment ends after a word with sentence-final punctuation (closing
# quotes or brackets may follow) or before it would grow past this length.
COHERE_MAX_SEGMENT_SECONDS = 30.0
_SENTENCE_END = re.compile(r"[.!?…。！？][\s\"'»«›‹“”’)\]」』）］】》〉]*$")
_OPENING = "([{¿¡“„‚「『（［【《〈"
# Quotes that open only after whitespace: guillemets close in German (»Ja.«)
# and French spaces them (« Oui. »).
_SPACED_OPENING = "\"'«»‹›"
# Chinese characters and kana, as mlx-audio counts them for Cohere.
_CJK = re.compile(
    "[\u3040-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff66-\uff9f"
    "\U00020000-\U0002a6df\U0002a700-\U0002ceaf\U0002f800-\U0002fa1f]"
)
COHERE_MODELS = ResidentModels("Cohere", COHERE_MODEL_FILES)


def release_cohere_models() -> bool:
    """Drop the resident Cohere models and hand MLX's freed buffers back.

    For the remote worker, which runs a Cohere job every few minutes at most:
    keeping the model (about 4 GB, more during a run) between jobs would hold
    a second copy next to the control service on the same host. The next job
    loads it again (seconds, against a minute or more of transcription).
    Returns whether a model was resident. MLX's cache is emptied either way:
    a load whose model was rejected (changed while loading) left its freed
    buffers there without a registry entry.
    """
    with MLX_LOCK:
        released = bool(COHERE_MODELS)
        COHERE_MODELS.clear()
        # The model's arrays go with their last reference; mlx keeps the freed
        # buffers in its cache until asked to give them back.
        gc.collect()
        # Without an imported mlx this process holds no MLX buffers.
        mx = sys.modules.get("mlx.core")
        if mx is not None:
            mx.clear_cache()
    return released


def check_cohere_model_dir(model_dir: str) -> None:
    """Raise ``BackendUnavailableError`` unless ``model_dir`` holds the model files."""
    if not model_dir:
        raise BackendUnavailableError("Cohere is not configured.")
    COHERE_MODELS.installed_generation(Path(model_dir).expanduser().absolute())


class CohereBackend:
    """Cohere Transcribe 2 through ``mlx_audio`` in this process, model kept loaded.

    For dictation on the sync endpoint and for batch jobs that name it: the
    resident model answers a 10 s dictation in about 0.3 s, where a
    per-request load would cost seconds. The
    model directory is deployed at a pinned revision and loaded from its local
    path only, so mlx-audio never contacts the Hugging Face Hub. Inference
    shares ``MLX_LOCK`` with mlx-whisper: one MLX model runs at a time in this
    process. The first request after a start or a model update loads it.
    """

    def __init__(self, *, model_dir: str, model_name: str, transcript_mode: str) -> None:
        self.model_dir = model_dir
        self.model_name = model_name
        self.transcript_mode = transcript_mode

    def _configured_loader(self) -> tuple[Path, Callable[[Path], Any]]:
        """The model directory and what loads it; raises when Cohere cannot run here."""
        try:
            from mlx_audio.stt import load
        except ModuleNotFoundError as exc:
            raise BackendUnavailableError(
                "mlx-audio is not installed. Install the 'cohere' extra."
            ) from exc
        if not self.model_dir:
            raise BackendUnavailableError(
                "Cohere is not configured. Set VOXHELM_COHERE_MODEL_DIR to the deployed model."
            )

        def load_model(directory: Path) -> Any:
            try:
                # A Path, never a str: a str is resolved as a Hub repo id first.
                # strict: a weights file missing a tensor fails instead of
                # leaving that tensor randomly initialized.
                return load(directory, strict=True)
            except Exception as exc:
                # An incomplete or damaged model directory: answer
                # with the Whisper chain instead of failing.
                raise BackendUnavailableError(
                    f"Cohere model could not be loaded: {type(exc).__name__}."
                ) from exc

        return Path(self.model_dir).expanduser().absolute(), load_model

    def score_texts(
        self,
        audio_path: Path,
        language: str,
        texts: Sequence[str],
        cancel_event: threading.Event | None = None,
    ) -> list[float]:
        """How well each text fits a short clip, both in ``language`` (see ``cohere_scores``)."""
        configured, load_model = self._configured_loader()
        with process_output_directory(prefix="voxhelm-cohere-") as temp_dir:
            normalized_audio_path = Path(temp_dir) / "input.wav"
            normalize_audio_to_wav_16k_mono(
                input_path=audio_path, output_path=normalized_audio_path
            )
            samples = read_clip(normalized_audio_path)
            with MLX_LOCK:
                raise_if_cancelled(cancel_event)
                model = COHERE_MODELS.get(configured, load_model)
                raise_if_cancelled(cancel_event)
                return score_texts(model, samples, language, texts)

    def transcribe(self, audio_path: Path, params: TranscribeParams) -> TranscriptionResult:
        language = normalize_language_code(params.language) or "auto"
        if language != "auto" and language not in COHERE_LANGUAGES:
            raise BackendUnavailableError(f"Cohere does not support language '{params.language}'.")
        configured, load_model = self._configured_loader()

        with process_output_directory(prefix="voxhelm-cohere-") as temp_dir:
            # mlx-audio decodes only WAV, FLAC, MP3 and Vorbis; ffmpeg takes the rest (m4a).
            normalized_audio_path = Path(temp_dir) / "input.wav"
            normalize_audio_to_wav_16k_mono(
                input_path=audio_path, output_path=normalized_audio_path
            )
            with MLX_LOCK:
                raise_if_cancelled(params.cancel_event)
                model = COHERE_MODELS.get(configured, load_model)
                raise_if_cancelled(params.cancel_event)
                output = None
                seams: list[tuple[float, object]] = []
                if params.segment_timings or params.word_timestamps:
                    try:
                        # Word timings from the checkpoint's alignment heads cut
                        # the 35 s decode windows into sentences (subtitle cues,
                        # speaker turns, the known-speaker re-cut).
                        output = model.generate(
                            str(normalized_audio_path),
                            language=language,
                            transcript_mode=self.transcript_mode,
                            word_timestamps=True,
                        )
                        seams = self._hear_seams(
                            model, output, normalized_audio_path, language, params
                        )
                    except ValueError as exc:
                        # A checkpoint without the heads, or a window the aligner
                        # cannot place: keep the transcript with window segments.
                        _LOGGER.warning("cohere word timestamps unavailable: %s", exc)
                        raise_if_cancelled(params.cancel_event)
                if output is None:
                    output = model.generate(
                        str(normalized_audio_path),
                        language=language,
                        transcript_mode=self.transcript_mode,
                    )
        raise_if_cancelled(params.cancel_event)
        return normalize_cohere_output(
            output,
            language=language if language != "auto" else None,
            model_name=self.model_name,
            include_words=params.word_timestamps,
            seams=seams,
        )

    def _hear_seams(
        self,
        model: Any,
        output: object,
        audio_path: Path,
        language: str,
        params: TranscribeParams,
    ) -> list[tuple[float, object]]:
        """Decode the audio around every window cut again (see ``cohere_seams``)."""
        seams: list[tuple[float, object]] = []
        seam_path = audio_path.with_name("seam.wav")
        for cut in window_cuts(getattr(output, "segments", None)):
            raise_if_cancelled(params.cancel_event)
            offset = write_seam_audio(audio_path, seam_path, cut)
            try:
                heard = model.generate(
                    str(seam_path),
                    language=language,
                    transcript_mode=self.transcript_mode,
                    word_timestamps=True,
                )
            except ValueError as exc:
                # The aligner cannot place this one: the first hearing stays.
                _LOGGER.warning("cohere second hearing at %.1f s failed: %s", cut, exc)
                continue
            seams.append((cut, _shifted_segment(heard, offset)))
        return seams


def _shifted_segment(output: object, offset: float) -> object:
    """The only window of a short decode, its word times moved by ``offset``."""
    raw_segments = getattr(output, "segments", None)
    if not isinstance(raw_segments, list) or len(raw_segments) != 1:
        return None
    segment = raw_segments[0]
    words = cohere_window_words(segment.get("words")) if isinstance(segment, dict) else []
    return {
        "text": segment.get("text") if isinstance(segment, dict) else None,
        "words": [
            {"text": word.text, "start": word.start + offset, "end": word.end + offset}
            for word in words
        ],
    }


def normalize_cohere_output(
    output: object,
    *,
    language: str | None,
    model_name: str,
    include_words: bool = False,
    seams: Sequence[tuple[float, object]] = (),
) -> TranscriptionResult:
    """Sentence segments from Cohere's word timings.

    mlx-audio decodes windows of at most 35 s, split at quiet points. A window
    with word timings is cut into sentences (see ``cohere_sentences``); a
    window without them stays one segment. A sentence's text is cut from the
    decoded window text, so punctuation the aligner leaves out and the spacing
    stay as decoded. The words stay on the segments only when asked for
    (``include_words``), as for the other backends. ``seams`` holds the second
    hearing of the audio around window cuts; it replaces the words there.
    """
    raw_text = getattr(output, "text", None)
    text = " ".join(raw_text.split()) if isinstance(raw_text, str) else ""
    no_space = language in {"ja", "zh"} or (language is None and mostly_cjk(text))
    separator = "" if no_space else " "
    segments: list[TranscriptionSegment] = []
    pending: list[_CohereWord] = []
    heard_again: list[tuple[float, list[_CohereWord]]] = []
    for number, (cut, seam) in enumerate(seams, start=1):
        if not isinstance(seam, dict) or not isinstance(seam.get("text"), str):
            continue
        # Negative window numbers keep these words apart from the first hearing's.
        heard_again.append(
            (
                cut,
                cohere_word_spans(
                    -number, seam["text"].strip(), cohere_window_words(seam["words"])
                ),
            )
        )

    repaired = False

    def flush() -> None:
        nonlocal repaired
        words = list(pending)
        for cut, heard in heard_again:
            spliced = splice_seam(words, heard, cut)
            repaired = repaired or spliced != words
            words = spliced
        for sentence in cohere_sentences(words):
            pieces: list[str] = []
            for _window, group in groupby(sentence, key=lambda item: item.window):
                items = list(group)
                first, last = items[0], items[-1]
                pieces.append(first.window_text[first.span[0] : last.span[1]].strip())
            segments.append(
                TranscriptionSegment(
                    id=len(segments),
                    start=sentence[0].word.start,
                    end=sentence[-1].word.end,
                    text=separator.join(piece for piece in pieces if piece),
                    words=tuple(item.word for item in sentence) if include_words else (),
                )
            )
        pending.clear()

    raw_segments = getattr(output, "segments", None)
    if isinstance(raw_segments, list):
        for window, raw_segment in enumerate(raw_segments):
            if not isinstance(raw_segment, dict):
                continue
            segment_text = raw_segment.get("text")
            start = finite_seconds(raw_segment.get("start"))
            end = finite_seconds(raw_segment.get("end"))
            if not isinstance(segment_text, str) or not segment_text.strip():
                continue
            if start is None or end is None:
                continue
            words = cohere_window_words(raw_segment.get("words"))
            if words:
                # A sentence may run on into the next window.
                pending.extend(cohere_word_spans(window, segment_text.strip(), words))
                continue
            flush()
            segments.append(
                TranscriptionSegment(
                    id=len(segments), start=start, end=max(end, start), text=segment_text.strip()
                )
            )
    flush()
    if not text or repaired:
        text = separator.join(segment.text for segment in segments)
    return TranscriptionResult(
        text=text,
        language=language,
        segments=segments,
        backend_name=COHERE_BACKEND_NAME,
        model_name=model_name,
    )


def mostly_cjk(text: str) -> bool:
    """Whether most letters are Chinese characters or kana, mlx-audio's test for
    joining Cohere windows without spaces under automatic language detection."""
    letters = [char for char in text if unicodedata.category(char).startswith("L")]
    return 2 * sum(bool(_CJK.match(char)) for char in letters) > len(letters)


@dataclass(frozen=True)
class _CohereWord:
    word: TranscriptionWord
    window: int
    # The decoded text of the word's window and the word's part of it: from the
    # word to the next one (punctuation of its own included), the first word
    # from the start of the window, the last word to its end.
    window_text: str
    span: tuple[int, int]


def cohere_word_spans(
    window: int, window_text: str, words: list[TranscriptionWord]
) -> list[_CohereWord]:
    """Place each word in its window's text, in order.

    A word that cannot be found there (the aligner decodes word pieces on
    their own) makes the window fall back to its words joined by spaces.
    """
    starts: list[int] = []
    cursor = 0
    for word in words:
        index = window_text.find(word.text, cursor)
        if index < 0:
            return cohere_word_spans(window, " ".join(word.text for word in words), words)
        starts.append(index)
        cursor = index + len(word.text)
    bounds = [0, *(opening_start(window_text, start) for start in starts[1:]), len(window_text)]
    return [
        _CohereWord(
            # The word as decoded, with its own punctuation: the known-speaker
            # re-cut rebuilds the text of split segments from these.
            word=replace(word, text=window_text[bounds[i] : bounds[i + 1]].strip() or word.text),
            window=window,
            window_text=window_text,
            span=(bounds[i], bounds[i + 1]),
        )
        for i, word in enumerate(words)
    ]


def opening_start(text: str, start: int) -> int:
    """Move a word's start back over opening punctuation before it.

    That is an opener right before the word, a quote or guillemet after
    whitespace right before the word (»Ja), or a French « ‹ after whitespace
    and before the word's space (« Oui). A » after whitespace and before a
    space closes a French quote and stays with the previous word.
    """

    def after_space(index: int) -> bool:
        return index == 0 or text[index - 1].isspace()

    while start > 0:
        before = text[start - 1]
        if before in _OPENING or (before in _SPACED_OPENING and after_space(start - 1)):
            start -= 1
            continue
        spaced = len(text[:start]) - len(text[:start].rstrip())
        quote = start - spaced - 1
        if spaced and quote >= 0 and text[quote] in "«‹" and after_space(quote):
            start = quote
            continue
        return start
    return start


def cohere_window_words(raw_words: object) -> list[TranscriptionWord]:
    """The words of one decoded window, or none if any of them is malformed."""
    if not isinstance(raw_words, list):
        return []
    words: list[TranscriptionWord] = []
    for raw_word in raw_words:
        if not isinstance(raw_word, dict):
            return []
        text = raw_word.get("text")
        start = finite_seconds(raw_word.get("start"))
        end = finite_seconds(raw_word.get("end"))
        if not isinstance(text, str) or start is None or end is None:
            return []
        if text.strip():
            words.append(TranscriptionWord(start=start, end=max(end, start), text=text.strip()))
    return words


def cohere_sentences(words: list[_CohereWord]) -> list[list[_CohereWord]]:
    """Group words into sentences of at most ``COHERE_MAX_SEGMENT_SECONDS``."""
    sentences: list[list[_CohereWord]] = []
    current: list[_CohereWord] = []
    for item in words:
        if current and item.word.end - current[0].word.start > COHERE_MAX_SEGMENT_SECONDS:
            sentences.append(current)
            current = []
        current.append(item)
        if _SENTENCE_END.search(item.window_text[item.span[0] : item.span[1]].rstrip()):
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)
    return sentences
