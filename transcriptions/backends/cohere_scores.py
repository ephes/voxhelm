"""How well given texts fit a short clip, by Cohere's own decoder.

For checking a proposed correction at the sound: "Symphony" and "Symfony" sound
alike, "Symphony" and "Orchester" do not. The clip is encoded once, then the
decoder is made to read each text and adds up the log-probabilities of its
tokens. The numbers mean nothing alone; the difference between two texts that
differ in a word or two says which one the sound supports, and how clearly.
"""

from __future__ import annotations

import wave
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from transcriptions.errors import TranscriptionError

# One decode window of the model.
MAX_CLIP_SECONDS = 35.0
# Texts per decoder call; more only needs more memory at once.
_BATCH = 8


def read_clip(path: Path) -> bytes:
    """The samples (16-bit PCM) of a normalized WAV file no longer than one window."""
    with wave.open(str(path), "rb") as reader:
        frames = reader.getnframes()
        if not 0 < frames <= MAX_CLIP_SECONDS * reader.getframerate():
            raise ClipLengthError(
                f"The audio must be between 0 and {MAX_CLIP_SECONDS:.0f} seconds long."
            )
        return reader.readframes(frames)


class ClipLengthError(TranscriptionError):
    """The clip is empty or longer than the model hears at once."""


def score_texts(model: Any, samples: bytes, language: str, texts: Sequence[str]) -> list[float]:
    """The log-probability of each text, end of text included, given the clip."""
    import mlx.core as mx
    import numpy as np

    waveform = mx.array(np.frombuffer(samples, np.int16).astype(np.float32) / 32768)
    features, lengths = model._frontend([waveform])
    dtype = model.model["encoder"].subsampler.layers[0].weight.dtype
    encoded, valid, _ = model.encode(features.astype(dtype), lengths)
    memory = model.model["decoder"].proj(encoded)
    # "clean", as published transcripts are made: fillers are not expected.
    prompt = model.prompt_tokens(language, "clean")
    end = model.config.eos_token_id
    tokens = [[*model._tokenizer.encode(text, add_special_tokens=False).ids, end] for text in texts]
    scores = [0.0] * len(tokens)
    by_length = sorted(range(len(tokens)), key=lambda index: len(tokens[index]))
    for first in range(0, len(by_length), _BATCH):
        batch = by_length[first : first + _BATCH]
        longest = max(len(tokens[index]) for index in batch)
        # Padding on the right: the decoder never looks ahead, so it changes nothing.
        targets = mx.array(
            [tokens[index] + [end] * (longest - len(tokens[index])) for index in batch]
        )
        prompts = mx.broadcast_to(mx.array([prompt]), (len(batch), len(prompt)))
        logits = model.decode(
            mx.concatenate([prompts, targets[:, :-1]], axis=1),
            mx.broadcast_to(memory, (len(batch), *memory.shape[1:])),
            mx.broadcast_to(valid, (len(batch), *valid.shape[1:])),
            model.make_cache(),
        )[:, len(prompt) - 1 :].astype(mx.float32)
        chosen = mx.take_along_axis(logits, targets[..., None], axis=-1)[..., 0]
        per_token: Any = (chosen - mx.logsumexp(logits, axis=-1)).tolist()
        for index, values in zip(batch, per_token, strict=True):
            scores[index] = float(sum(values[: len(tokens[index])]))
    return scores
