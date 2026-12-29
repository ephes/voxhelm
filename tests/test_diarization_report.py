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


def build_report(
    turns: list[SpeakerTurn],
    exclusive: list[SpeakerTurn] | None = None,
    *,
    text: str = "",
    **params: Any,
) -> dict[str, Any]:
    return build_diarization_report(
        Diarization(turns, exclusive), DiarizationParams(**params), text=text
    )


def warnings(turns: list[SpeakerTurn], **params: Any) -> list[str]:
    return build_report(turns, **params)["quality"]["warnings"]


def test_exclusive_turns_use_the_labels_of_the_transcript() -> None:
    # The first speaker of the exclusive turns is not the first of the regular ones.
    report = build_report(
        [SpeakerTurn(0.0, 3.0, "B"), SpeakerTurn(0.5, 4.0, "A")],
        [SpeakerTurn(2.0, 4.0, "B"), SpeakerTurn(0.5, 2.0, "A")],
    )
    assert report["exclusive_turns"] == [
        {"start": 0.5, "end": 2.0, "speaker": "Speaker 2"},
        {"start": 2.0, "end": 4.0, "speaker": "Speaker 1"},
    ]


def test_exclusive_turns_never_overlap_and_survive_the_control_plane() -> None:
    report = build_report(
        [SpeakerTurn(0.0, 9.0, "A"), SpeakerTurn(1.0, 9.0, "B")],
        [
            SpeakerTurn(-0.01, 1.00049, "A"),
            SpeakerTurn(1.0002, 2.0, "B"),
            SpeakerTurn(2.0, 2.0001, "A"),
            SpeakerTurn(1.5, 3.0, "A"),
            SpeakerTurn(4.0, math.nan, "A"),
            SpeakerTurn(5.0, 6.0, "unknown"),
        ],
    )
    assert report["exclusive_turns"] == [
        {"start": 0.0, "end": 1.0, "speaker": "Speaker 1"},
        {"start": 1.0, "end": 2.0, "speaker": "Speaker 2"},
        {"start": 2.0, "end": 3.0, "speaker": "Speaker 1"},
    ]
    assert sanitize_diarization_report(json.loads(json.dumps(report))) == report


@pytest.mark.parametrize(
    ("count", "text", "published"),
    [
        (MAX_EXCLUSIVE_TURNS, "Hallo Welt! " * 20_000, True),
        (MAX_EXCLUSIVE_TURNS + 1, "", False),
        # About 3.5 hours of Russian: 6 bytes per letter in the job response.
        (1700, "\u0444" * 160_000, False),
    ],
)
def test_exclusive_turns_never_push_a_job_response_over_the_client_limit(
    count: int, text: str, published: bool
) -> None:
    turns = [SpeakerTurn(6000 + i + 0.001, 6000 + i + 0.999, "A") for i in range(count)]
    report = build_report(turns, turns, text=text)

    assert ("exclusive_turns" in report) is published
    assert report["quality"]["speakers"]["Speaker 1"]["turns"] == count
    assert len(json.dumps({"text": text, "metadata": report})) < 1000 * 1024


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
    assert build_report([]) == {}
    assert build_report([SpeakerTurn(1, 1, "A")], []) == {}


def valid_report() -> dict[str, Any]:
    turns = [SpeakerTurn(0.0, 2.0, "A"), SpeakerTurn(2.0, 4.0, "B")]
    return build_report(turns, turns, num_speakers=3)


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
