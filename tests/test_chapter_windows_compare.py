"""The D-29 comparison tool with synthetic references and a stub window run."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pytest

from evals import chapter_windows_compare as compare
from transcriptions.chapter_windows import ChapterWindows

pytestmark = pytest.mark.django_db

# Two edges share the mark 12000 ms: two references, one window.
EDGES = [
    {"key": "ep1", "id": "ep1#a", "t": 12.0},
    {"key": "ep1", "id": "ep1#b", "t": 12.0},
    {"key": "ep1", "id": "ep1#c", "t": 75.5},
]


def reference(edge_id: str, mark_ms: int) -> dict[str, Any]:
    start = mark_ms / 1000
    return {
        "id": edge_id,
        "ok": True,
        "t0": max(start - 60, 0.0),
        "shift": 0,
        "wall": 4.0,
        "words": [[start, start + 0.5, "hello"], [start + 0.5, start + 1.0, "world"]],
    }


def window(mark_ms: int, seconds: float = 3.0) -> dict[str, Any]:
    start = mark_ms / 1000
    return {
        "mark_ms": mark_ms,
        "ok": True,
        "clip_start": round(max(start - 60, 0.0), 3),
        "shift": 0,
        "exit_codes": [0],
        "seconds": seconds,
        "words": [
            {"w": "hello", "s": start, "e": start + 0.5},
            {"w": "world", "s": start + 0.5, "e": start + 1.0},
        ],
    }


@pytest.fixture
def setup(tmp_path, monkeypatch):
    research = tmp_path / "research"
    (research / "out").mkdir(parents=True)
    (research / "cache" / "w120p").mkdir(parents=True)
    model = tmp_path / "model.bin"
    model.write_bytes(b"synthetic turbo model")
    monkeypatch.setattr(
        compare, "WINDOW_MODEL_SHA256", hashlib.sha256(model.read_bytes()).hexdigest()
    )
    monkeypatch.setattr(compare, "resolve_window_runtime", lambda: ("whisper-cli", model))
    monkeypatch.setattr(compare, "resolve_ffprobe_binary", lambda: "ffprobe")
    monkeypatch.setattr(compare, "media_duration_ms", lambda audio, ffprobe: 600_000)
    calls: list[list[int]] = []
    state: dict[str, Any] = {"windows": lambda marks: [window(mark) for mark in marks]}

    def run_chapter_windows(audio, marks, *, executable, model_path, duration_ms):
        calls.append(list(marks))
        return ChapterWindows(
            identity={"rule": "stub"}, duration_ms=duration_ms, windows=state["windows"](marks)
        )

    monkeypatch.setattr(compare, "run_chapter_windows", run_chapter_windows)

    def run(edges=EDGES, manifest=None, check=True, skip_cache=frozenset()):
        (research / "out" / "edges.json").write_text(json.dumps(edges))
        for edge in edges:
            if edge["id"] in skip_cache:
                continue
            cache = research / "cache" / "w120p" / (edge["id"].replace("#", "_") + ".json")
            cache.write_text(json.dumps(reference(edge["id"], round(edge["t"] * 1000))))
        manifest_path = tmp_path / "manifest.json"
        manifest_path.write_text(
            json.dumps(
                {"ep1": {"path": str(tmp_path / "ep1.mp3")}} if manifest is None else manifest
            )
        )
        out = tmp_path / "out" / "compare.json"
        out.parent.mkdir(exist_ok=True)
        argv = ["--manifest", str(manifest_path), "--research", str(research), "--out", str(out)]
        code = compare.main([*argv, "--check"] if check else argv)
        return code, json.loads(out.read_text(encoding="utf-8"))

    return run, state, calls


def test_full_match_passes_with_shared_marks_counted_separately(setup):
    run, _, calls = setup
    code, report = run()
    summary = report["summary"]
    assert code == 0
    assert calls == [[12000, 75500]]
    assert summary["passed"] is True
    assert summary["failures"] == []
    assert (summary["marks"], summary["windows_returned"]) == (2, 2)
    assert (summary["references"], summary["edges"], summary["edges_identical"]) == (3, 3, 3)
    assert summary["seconds_per_window_median"] == 3.0
    assert summary["identity"] == {"rule": "stub"}
    assert report["episodes"][0]["identical"] is True


def test_no_episode_selected_fails_without_median(setup):
    run, _, calls = setup
    code, report = run(manifest={})
    summary = report["summary"]
    assert code == 1
    assert calls == []
    assert summary["episodes"] == 0
    assert summary["seconds_per_window_median"] is None
    assert summary["identity"] is None
    assert summary["failures"] == ["no episode selected"]


def test_episode_without_edges_is_empty_evidence(setup):
    run, _, calls = setup
    code, report = run(edges=[])
    summary = report["summary"]
    assert code == 1
    assert calls == []
    assert summary["episodes"] == 1
    assert summary["seconds_per_window_median"] is None
    assert "no research edge to compare" in summary["failures"]
    assert "ep1: no research edges" in summary["failures"]
    assert report["episodes"][0]["identical"] is False


def test_missing_window_fails(setup):
    run, state, _ = setup
    state["windows"] = lambda marks: [window(mark) for mark in marks if mark != 75500]
    code, report = run()
    summary = report["summary"]
    assert code == 1
    assert summary["missing_windows"] == 1
    assert report["episodes"][0]["missing_marks"] == [75500]
    assert "ep1: no window for marks [75500]" in summary["failures"]
    assert "ep1: 2 windows compared for 3 edges" in summary["failures"]


def test_extra_and_duplicate_windows_fail(setup):
    run, state, _ = setup
    state["windows"] = lambda marks: [window(mark) for mark in [*marks, 75500, 99000]]
    code, report = run()
    episode = report["episodes"][0]
    assert code == 1
    assert episode["extra_marks"] == [99000]
    assert episode["duplicate_marks"] == [75500]
    assert report["summary"]["extra_windows"] == 1
    assert "ep1: windows for marks without an edge [99000]" in report["summary"]["failures"]
    assert "ep1: more than one window for marks [75500]" in report["summary"]["failures"]


def test_different_word_fails(setup):
    run, state, _ = setup

    def windows(marks):
        result = [window(mark) for mark in marks]
        result[1]["words"][1]["w"] = "word"
        return result

    state["windows"] = windows
    code, report = run()
    summary = report["summary"]
    assert code == 1
    assert summary["edges_identical"] == 2
    row = report["episodes"][0]["windows"][2]
    assert (row["id"], row["words_identical"], row["first_difference"]) == ("ep1#c", False, 1)
    assert summary["failures"] == ["ep1: ep1#c at 75500 ms differs in words"]


def test_without_check_a_difference_is_reported_but_exits_zero(setup):
    run, state, _ = setup
    state["windows"] = lambda marks: [window(mark) for mark in marks[:1]]
    code, report = run(check=False)
    assert code == 0
    assert report["summary"]["passed"] is False
    assert report["summary"]["failures"]


def test_unknown_key_is_an_argument_error(setup, tmp_path):
    _, _, calls = setup
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"ep1": {"path": "x"}}))
    (tmp_path / "research" / "out" / "edges.json").write_text("[]")
    with pytest.raises(SystemExit) as raised:
        compare.main(
            [
                "--manifest",
                str(manifest),
                "--research",
                str(tmp_path / "research"),
                "--out",
                str(tmp_path / "o.json"),
                "--keys",
                "nope",
            ]
        )
    assert raised.value.code == 2
    assert calls == []
    assert not (tmp_path / "o.json").exists()


def test_unpinned_model_fails(setup, monkeypatch):
    run, _, _ = setup
    monkeypatch.setattr(compare, "WINDOW_MODEL_SHA256", "0" * 64)
    code, report = run()
    assert code == 1
    assert report["summary"]["failures"] == ["model is not the pinned turbo model"]


def test_missing_research_window_is_missing_evidence(setup):
    run, _, calls = setup
    edges = [{"key": "ep1", "id": "ep1#gone", "t": 30.0}]
    code, report = run(edges=edges, skip_cache={"ep1#gone"})
    summary = report["summary"]
    assert code == 1
    assert calls == [[30000]]
    assert report["episodes"][0]["missing_references"] == ["ep1#gone"]
    assert "ep1: no research window for edges ['ep1#gone']" in summary["failures"]
    assert "no research edge to compare" in summary["failures"]


def test_window_run_error_is_recorded_and_the_report_written(setup):
    run, state, _ = setup

    def fail(marks):
        raise RuntimeError("whisper.cpp timed out")

    state["windows"] = fail
    code, report = run()
    summary = report["summary"]
    assert code == 1
    assert summary["episodes_failed"] == 1
    assert report["episodes"][0]["error"] == "RuntimeError: whisper.cpp timed out"
    assert "ep1: window run failed: RuntimeError: whisper.cpp timed out" in summary["failures"]


def test_unavailable_runtime_writes_a_failed_report(setup, monkeypatch):
    run, _, calls = setup

    def unavailable():
        raise compare.BackendUnavailableError("Window model has the wrong SHA-256.")

    monkeypatch.setattr(compare, "resolve_window_runtime", unavailable)
    code, report = run(check=False)
    assert code == 1
    assert calls == []
    assert report == {
        "summary": {
            "passed": False,
            "failures": ["window runtime unavailable: Window model has the wrong SHA-256."],
        },
        "episodes": [],
    }


def test_out_inside_the_research_directory_is_refused(setup, tmp_path):
    _, _, calls = setup
    research = tmp_path / "research"
    edges = research / "out" / "edges.json"
    edges.write_text("[]")
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"ep1": {"path": "x"}}))
    with pytest.raises(SystemExit) as raised:
        compare.main(
            ["--manifest", str(manifest), "--research", str(research), "--out", str(edges)]
        )
    assert raised.value.code == 2
    assert calls == []
    assert edges.read_text() == "[]"


def test_report_replaces_a_hard_linked_out_instead_of_writing_through_it(setup, tmp_path):
    run, _, _ = setup
    run()
    cache = tmp_path / "research" / "cache" / "w120p" / "ep1_a.json"
    before = cache.read_bytes()
    out = tmp_path / "out" / "compare.json"
    out.unlink()
    out.hardlink_to(cache)
    code, report = run()
    assert code == 0
    assert report["summary"]["passed"] is True
    assert cache.read_bytes() == before
    assert not out.samefile(cache)
    assert sorted(p.name for p in out.parent.iterdir()) == ["compare.json"]


def test_missing_ffprobe_writes_a_failed_report(setup, monkeypatch):
    run, _, calls = setup

    def unavailable():
        raise compare.BackendUnavailableError("ffprobe binary 'ffprobe' was not found in PATH.")

    monkeypatch.setattr(compare, "resolve_ffprobe_binary", unavailable)
    code, report = run()
    assert code == 1
    assert calls == []
    assert report["summary"]["failures"] == [
        "window runtime unavailable: ffprobe binary 'ffprobe' was not found in PATH."
    ]


def test_out_symlink_inside_the_research_directory_is_refused(setup, tmp_path):
    _, _, calls = setup
    research = tmp_path / "research"
    (research / "out" / "edges.json").write_text("[]")
    link = research / "out" / "report.json"
    link.symlink_to(tmp_path / "elsewhere.json")
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"ep1": {"path": "x"}}))
    with pytest.raises(SystemExit) as raised:
        compare.main(["--manifest", str(manifest), "--research", str(research), "--out", str(link)])
    assert raised.value.code == 2
    assert calls == []
    assert link.is_symlink()
