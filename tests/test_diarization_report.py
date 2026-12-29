from __future__ import annotations

import copy
import json
import math
from typing import Any

import pytest

from transcriptions.diarization import Diarization, DiarizationParams, SpeakerTurn
from transcriptions.diarization_report import (
    MAX_EXCLUSIVE_TURNS,
    build_diarization_report,
    sanitize_diarization_report,
)


def warnings(turns: list[SpeakerTurn], **params: int) -> list[str]:
    report = build_diarization_report(Diarization(turns), DiarizationParams(**params))
    return report["quality"]["warnings"]


def test_exclusive_turns_use_the_labels_of_the_transcript() -> None:
    # The first speaker of the exclusive turns is not the first of the regular ones.
    report = build_diarization_report(
        Diarization(
            [SpeakerTurn(0.0, 3.0, "B"), SpeakerTurn(0.5, 4.0, "A")],
            exclusive_turns=[SpeakerTurn(2.0, 4.0, "B"), SpeakerTurn(0.5, 2.0, "A")],
        )
    )
    assert report["exclusive_turns"] == [
        {"start": 0.5, "end": 2.0, "speaker": "Speaker 2"},
        {"start": 2.0, "end": 4.0, "speaker": "Speaker 1"},
    ]


def test_exclusive_turns_never_overlap_and_survive_the_control_plane() -> None:
    report = build_diarization_report(
        Diarization(
            [SpeakerTurn(0.0, 9.0, "A"), SpeakerTurn(1.0, 9.0, "B")],
            exclusive_turns=[
                SpeakerTurn(-0.01, 1.00049, "A"),
                SpeakerTurn(1.0002, 2.0, "B"),
                SpeakerTurn(2.0, 2.0001, "A"),
                SpeakerTurn(1.5, 3.0, "A"),
                SpeakerTurn(4.0, math.nan, "A"),
                SpeakerTurn(5.0, 6.0, "unknown"),
            ],
        )
    )
    assert report["exclusive_turns"] == [
        {"start": 0.0, "end": 1.0, "speaker": "Speaker 1"},
        {"start": 1.0, "end": 2.0, "speaker": "Speaker 2"},
        {"start": 2.0, "end": 3.0, "speaker": "Speaker 1"},
    ]
    assert sanitize_diarization_report(json.loads(json.dumps(report))) == report


def test_too_many_exclusive_turns_are_left_out_and_the_limit_fits_a_response() -> None:
    def report(count: int) -> dict[str, Any]:
        start = 14_399 - count
        turns = [SpeakerTurn(start + i + 0.001, start + i + 0.999, "A") for i in range(count)]
        return build_diarization_report(Diarization(turns, exclusive_turns=turns))

    assert "exclusive_turns" not in report(MAX_EXCLUSIVE_TURNS + 1)
    largest = report(MAX_EXCLUSIVE_TURNS)
    assert len(largest["exclusive_turns"]) == MAX_EXCLUSIVE_TURNS
    # Half of the 1 MiB that django-cast reads stays for the transcript text.
    assert len(json.dumps(largest)) < 600 * 1024


def test_a_label_with_hardly_any_speech_is_a_warning() -> None:
    assert warnings([SpeakerTurn(0, 98, "A"), SpeakerTurn(98, 100, "B")]) == []
    assert warnings([SpeakerTurn(0, 99, "A"), SpeakerTurn(99, 100, "B")]) == [
        "imbalanced_speaker_clusters"
    ]
    assert warnings([SpeakerTurn(0, 1, "A")]) == []


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        ({}, False),
        ({"num_speakers": 2}, False),
        ({"num_speakers": 3}, True),
        ({"min_speakers": 2, "max_speakers": 4}, False),
        ({"min_speakers": 3}, True),
        ({"max_speakers": 1}, True),
    ],
)
def test_another_speaker_count_than_requested_is_a_warning(
    params: dict[str, int], expected: bool
) -> None:
    turns = [SpeakerTurn(0, 5, "A"), SpeakerTurn(5, 10, "B")]
    assert ("speaker_count_mismatch" in warnings(turns, **params)) is expected


def test_no_usable_turns_give_no_report() -> None:
    assert build_diarization_report(Diarization([])) == {}
    assert build_diarization_report(Diarization([SpeakerTurn(1, 1, "A")], [])) == {}


def valid_report() -> dict[str, Any]:
    turns = [SpeakerTurn(0.0, 2.0, "A"), SpeakerTurn(2.0, 4.0, "B")]
    return build_diarization_report(Diarization(turns, turns), DiarizationParams(num_speakers=3))


def test_sanitizer_drops_foreign_keys_and_unknown_warnings() -> None:
    expected = valid_report()
    report = copy.deepcopy(expected) | {"claim": "secret"}
    report["quality"]["warnings"].append("https://example.com/private")
    report["quality"]["speakers"]["Speaker 1"]["url"] = "secret"
    report["exclusive_turns"][0]["url"] = "secret"
    assert sanitize_diarization_report(report) == expected


@pytest.mark.parametrize(
    "turns",
    [
        None,
        "text",
        [None],
        [{"start": 0, "end": 1, "speaker": "https://example.com/x"}],
        [{"start": 0, "end": 1}],
        [{"start": 1, "end": 1, "speaker": "Speaker 1"}],
        [{"start": -1, "end": 1, "speaker": "Speaker 1"}],
        [{"start": 0, "end": True, "speaker": "Speaker 1"}],
        [{"start": 0, "end": math.inf, "speaker": "Speaker 1"}],
        [
            {"start": 0, "end": 2, "speaker": "Speaker 1"},
            {"start": 1, "end": 3, "speaker": "Speaker 2"},
        ],
        [
            {"start": i, "end": i + 1, "speaker": "Speaker 1"}
            for i in range(MAX_EXCLUSIVE_TURNS + 1)
        ],
    ],
)
def test_sanitizer_leaves_out_malformed_turns_and_keeps_the_rest(turns: object) -> None:
    report = valid_report()
    quality = copy.deepcopy(report["quality"])
    assert sanitize_diarization_report(report | {"exclusive_turns": turns}) == {"quality": quality}


@pytest.mark.parametrize(
    "quality",
    [
        None,
        {},
        {"speakers": {}, "warnings": []},
        {"speakers": {"Speaker 1": {"seconds": 1, "turns": 1}}, "warnings": "x"},
        {"speakers": {"https://x/y": {"seconds": 1, "turns": 1}}, "warnings": []},
        {"speakers": {"Speaker 1": {"seconds": math.nan, "turns": 1}}, "warnings": []},
        {"speakers": {"Speaker 1": {"seconds": 1, "turns": 1.5}}, "warnings": []},
    ],
)
def test_sanitizer_leaves_out_malformed_quality_and_keeps_the_rest(quality: object) -> None:
    report = valid_report()
    turns = copy.deepcopy(report["exclusive_turns"])
    assert sanitize_diarization_report(report | {"quality": quality}) == {"exclusive_turns": turns}
    assert sanitize_diarization_report(None) == {}
