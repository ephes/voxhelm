"""The second hearing around the cuts between Cohere's decode windows."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import pytest

from tests import test_cohere
from tests.test_cohere import backend_for, write_silence
from tests.test_cohere_batch import output, window, word
from transcriptions.backends.cohere import normalize_cohere_output
from transcriptions.backends.cohere_seams import window_cuts, write_seam_audio
from transcriptions.types import TranscribeParams

fake_cohere = test_cohere.fake_cohere
CUT = 30.0


def spoken(text: str, start: float, step: float = 0.5) -> list[dict[str, Any]]:
    return [
        word(item, start + index * step, start + index * step + 0.4)
        for index, item in enumerate(text.split())
    ]


# One word every half second: "eins" starts at 24 s, the cut is after "zwölf".
LEFT = "eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf"
RIGHT = "aha soso jaja nun denn also gut dann bis bald ciao"


def transcript(left: str, right: str, heard: str, heard_from: float = 24.0) -> str:
    seam = {"text": heard, "words": spoken(heard, heard_from)}
    return normalize_cohere_output(
        output(window(0.0, CUT, *spoken(left, 24.0)), window(CUT, 60.0, *spoken(right, 30.0))),
        language="de",
        model_name="m",
        include_words=True,
        seams=[(CUT, seam)],
    ).text


def test_the_second_hearing_replaces_the_words_at_the_cut() -> None:
    # "zwölf" was heard twice and "aha" was misheard at the cut.
    left, right = f"{LEFT}", RIGHT.replace("aha", "zwölf", 1)
    assert transcript(left, right, f"{LEFT} {RIGHT}") == f"{LEFT} {RIGHT}"


def test_differences_away_from_the_cut_stay_as_first_heard() -> None:
    heard = f"{LEFT} {RIGHT}".replace("drei", "frei").replace("bis bald", "bitte halt")
    assert transcript(LEFT, RIGHT, heard) == f"{LEFT} {RIGHT}"


def test_punctuation_and_words_of_the_second_hearing_make_the_sentences() -> None:
    heard = f"{LEFT}. {RIGHT}".replace("aha", "Aha")
    result = normalize_cohere_output(
        output(window(0.0, CUT, *spoken(LEFT, 24.0)), window(CUT, 60.0, *spoken(RIGHT, 30.0))),
        language="de",
        model_name="m",
        include_words=True,
        seams=[(CUT, {"text": heard, "words": spoken(heard, 24.0)})],
    )
    assert [segment.text for segment in result.segments] == [
        f"{LEFT}.",
        RIGHT.replace("aha", "Aha"),
    ]
    assert result.text == heard
    words = [item for segment in result.segments for item in segment.words]
    assert [item.start for item in words] == sorted(item.start for item in words)


@pytest.mark.parametrize(
    "heard,heard_from",
    [
        # Nothing in common on either side, on the right side, or only at other times.
        ("ganz andere Wörter als vorher", 26.0),
        (f"{LEFT} völlig falsch gehört und noch mehr davon", 24.0),
        (f"{LEFT} {RIGHT}".replace("aha", "oho"), 26.0),
        ("", 24.0),
    ],
)
def test_without_agreement_on_both_sides_the_first_hearing_stays(
    heard: str, heard_from: float
) -> None:
    assert transcript(LEFT, RIGHT, heard, heard_from) == f"{LEFT} {RIGHT}"


def test_repeated_words_beside_the_cut_are_neither_doubled_nor_lost() -> None:
    # Said quickly about 2 s before and after the cut, and heard alike both times.
    left = [word("ja", 26.0 + 0.3 * index, 26.2 + 0.3 * index) for index in range(7)]
    left += [word("und", 29.0, 29.3), word("dann", 29.4, 29.8)]
    right = [word("kam", 30.1, 30.5)]
    right += [word("nein", 31.5 + 0.3 * index, 31.7 + 0.3 * index) for index in range(7)]
    both = [*left, *right]
    seam = {"text": " ".join(item["text"] for item in both), "words": both}
    result = normalize_cohere_output(
        output(window(0.0, CUT, *left), window(CUT, 60.0, *right)),
        language="de",
        model_name="m",
        seams=[(CUT, seam)],
    )
    assert result.text == seam["text"]


def test_a_missing_second_hearing_changes_nothing() -> None:
    result = normalize_cohere_output(
        output(window(0.0, CUT, *spoken(LEFT, 24.0)), window(CUT, 60.0, *spoken(RIGHT, 30.0))),
        language="de",
        model_name="m",
        seams=[(CUT, None)],
    )
    assert result.text == f"{LEFT} {RIGHT}"


def test_only_adjoining_windows_have_a_cut() -> None:
    windows = [window(0.0, 30.0), window(30.0, 61.5), window(70.0, 80.0)]
    assert window_cuts(windows) == [30.0]
    assert window_cuts(windows[:1]) == window_cuts(None) == window_cuts(["x", "y"]) == []


@pytest.mark.parametrize(
    "cut,start,seconds", [(20.0, 8.0, 24.0), (5.0, 0.0, 17.0), (35.0, 23.0, 17.0)]
)
def test_the_seam_audio_surrounds_the_cut(
    tmp_path: Path, cut: float, start: float, seconds: float
) -> None:
    source, target = tmp_path / "input.wav", tmp_path / "seam.wav"
    rate = 100
    with wave.open(str(source), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(b"".join(i.to_bytes(2, "little") for i in range(40 * rate)))
    assert write_seam_audio(source, target, cut) == start
    with wave.open(str(target), "rb") as reader:
        assert reader.getnframes() == seconds * rate
        assert reader.readframes(1) == int(start * rate).to_bytes(2, "little")


class SeamModel:
    """Two windows for the whole recording, one for the audio around their cut."""

    def __init__(self, seam: Any) -> None:
        self.seam = seam
        self.heard: list[tuple[str, float]] = []

    def generate(self, audio: str, **kwargs: Any) -> Any:
        assert kwargs == {"language": "de", "transcript_mode": "clean", "word_timestamps": True}
        with wave.open(audio, "rb") as reader:
            self.heard.append((Path(audio).name, reader.getnframes() / reader.getframerate()))
        if Path(audio).name == "input.wav":
            return output(
                window(0.0, CUT, *spoken(LEFT, 24.0)),
                window(CUT, 45.0, *spoken(RIGHT.replace("aha", "zwölf"), 30.0)),
            )
        if isinstance(self.seam, Exception):
            raise self.seam
        return self.seam


@pytest.mark.parametrize(
    "seam,first_word",
    [
        # The seam audio starts at 18 s, so "eins" is 6 s into it.
        (output(window(0.0, 24.0, *spoken(f"{LEFT} {RIGHT}", 6.0))), "aha"),
        (ValueError("No feasible word boundary alignment"), "zwölf"),
    ],
)
def test_the_backend_hears_every_cut_again(
    fake_cohere: dict[str, Any], seam: Any, first_word: str
) -> None:
    write_silence(fake_cohere["audio"], 45.0)
    model = SeamModel(seam)
    fake_cohere["model"].generate = model.generate
    result = backend_for(fake_cohere["dir"], "clean").transcribe(
        fake_cohere["audio"],
        TranscribeParams(request_model="cohere", prompt=None, language="de", word_timestamps=True),
    )
    assert model.heard == [("input.wav", 45.0), ("seam.wav", 24.0)]
    assert result.text == f"{LEFT} {RIGHT.replace('aha', first_word)}"
    changed = result.segments[0].words[12]
    assert (changed.text, changed.start) == (first_word, 30.0)
