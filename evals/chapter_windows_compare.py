"""Compare the chapter windows with the research turbo windows (D-29 acceptance).

Offline validation tooling for ``specs/2026-10-17_chapter_windows.md``, not part of the
service. For every episode of Delve's gate G6 run (the scratch manifest written by
``apps/delve-backend/scripts/g6-chapters.sh``: the episodes with a sponsor-block edge in
the holdout and never-seen sets and of listening kit 2) it takes the edges the research
transcribed (``round2-chapter-textcheck/out/edges.json``), sends their marks in whole
milliseconds (sorted, each once: what Delve sends) through the shipped
``run_chapter_windows`` on the same source file, and compares every window with the
research's ``cache/w120p/<id>.json`` (written by ``asrwin120.py``): ``ok``, clip start,
shift and the words (text, start, end), bit for bit. It also checks that the profile's
pinned model is the research file (same SHA-256), that no temporary directory is left,
that no database query ran, and that the research directory is not written.

The marks of an episode are compared with the windows the run returned: a mark without
a window, a window for a mark no edge has and a second window for one mark are listed
per episode. Several edges may share one millisecond mark, so the number of windows
(one per mark) and the number of references (one per edge) are counted separately.
``summary.failures`` lists every D-29 criterion that does not hold, including empty
evidence (no episode selected, an episode without research edges, no reference
compared). With ``--check`` the tool exits 1 when that list is not empty; the JSON is
written either way.

Usage (from the voxhelm checkout):

    VOXHELM_WINDOW_MODEL=/path/to/ggml-large-v3-turbo.bin \\
        uv run python evals/chapter_windows_compare.py \\
        --manifest /path/to/g6run/manifest.json --out /tmp/chapter-windows-compare.json \\
        --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import django

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
os.environ.setdefault("DJANGO_DEBUG", "true")
django.setup()

from django.db import connection  # noqa: E402
from django.test.utils import CaptureQueriesContext  # noqa: E402

from transcriptions.chapter_windows import (  # noqa: E402
    media_duration_ms,
    resolve_ffprobe_binary,
    run_chapter_windows,
)
from transcriptions.service import BackendUnavailableError  # noqa: E402
from transcriptions.windows import WINDOW_MODEL_SHA256, resolve_window_runtime  # noqa: E402

WORKSPACE = Path("/Users/jochen/workspaces/ws-podcast-ad-reassess-20261012")
RESEARCH = WORKSPACE / "work" / "night-2026-10-14" / "round2-chapter-textcheck"


def temp_dirs() -> set[str]:
    return {p.name for p in Path(tempfile.gettempdir()).glob("voxhelm-chapter-windows-*")}


def newest_mtime(root: Path) -> float:
    return max((p.stat().st_mtime for p in root.rglob("*")), default=0.0)


def compare_window(reference: dict[str, Any], window: dict[str, Any]) -> dict[str, Any]:
    expected = [{"w": w[2], "s": float(w[0]), "e": float(w[1])} for w in reference["words"]]
    got = window["words"]
    first = next(
        (i for i, (a, b) in enumerate(zip(got, expected, strict=False)) if a != b),
        None if len(got) == len(expected) else min(len(got), len(expected)),
    )
    row = {
        "id": reference["id"],
        "mark_ms": window["mark_ms"],
        "ok_same": window["ok"] == reference["ok"],
        "clip_start_same": window["clip_start"] == round(reference["t0"], 3),
        "shift_same": window["shift"] == reference["shift"],
        "words_identical": got == expected,
        "words": len(got),
        "reference_words": len(expected),
        "first_difference": first,
        "seconds": window["seconds"],
        "reference_seconds": reference["wall"],
        "exit_codes": window["exit_codes"],
    }
    row["identical"] = (
        row["ok_same"] and row["clip_start_same"] and row["shift_same"] and row["words_identical"]
    )
    return row


def compare_episode(
    key: str,
    references: dict[int, list[dict[str, Any]]],
    windows: list[dict[str, Any]],
    *,
    missing_references: list[str],
    error: str | None,
) -> dict[str, Any]:
    """Compare one episode's windows with its references, keyed by millisecond mark.

    Every mark must have exactly one window and every window a mark; each reference of
    a mark (several edges may share one) is compared with that mark's window. Edges
    whose cached research window is absent are listed in ``missing_references``; a
    window run that raised leaves its ``error`` and no windows.
    """
    counts = Counter(window["mark_ms"] for window in windows)
    duplicate = sorted(mark for mark, count in counts.items() if count > 1)
    rows = [
        compare_window(reference, window)
        for window in windows
        for reference in references.get(window["mark_ms"], [])
    ]
    reference_count = sum(len(group) for group in references.values())
    missing = sorted(set(references) - set(counts))
    extra = sorted(set(counts) - set(references))
    return {
        "key": key,
        "marks": len(references),
        "windows_returned": len(windows),
        "references": reference_count,
        "edges": len(rows),
        "missing_marks": missing,
        "extra_marks": extra,
        "duplicate_marks": duplicate,
        "missing_references": missing_references,
        "error": error,
        "identical": bool(rows)
        and error is None
        and not (missing or extra or duplicate or missing_references)
        and len(rows) == reference_count
        and all(row["identical"] for row in rows),
        "words": sum(row["words"] for row in rows),
        "windows": rows,
    }


def episode_failures(episode: dict[str, Any]) -> list[str]:
    key = episode["key"]
    failures = []
    if not episode["marks"]:
        failures.append(f"{key}: no research edges")
    if episode["missing_references"]:
        failures.append(f"{key}: no research window for edges {episode['missing_references']}")
    if episode["error"]:
        failures.append(f"{key}: window run failed: {episode['error']}")
    if episode["missing_marks"]:
        failures.append(f"{key}: no window for marks {episode['missing_marks']}")
    if episode["extra_marks"]:
        failures.append(f"{key}: windows for marks without an edge {episode['extra_marks']}")
    if episode["duplicate_marks"]:
        failures.append(f"{key}: more than one window for marks {episode['duplicate_marks']}")
    if episode["edges"] != episode["references"]:
        failures.append(
            f"{key}: {episode['edges']} windows compared for {episode['references']} edges"
        )
    for row in episode["windows"]:
        if not row["identical"]:
            differs = [
                name
                for name, same in (
                    ("ok", row["ok_same"]),
                    ("clip start", row["clip_start_same"]),
                    ("shift", row["shift_same"]),
                    ("words", row["words_identical"]),
                )
                if not same
            ]
            failures.append(
                f"{key}: {row['id']} at {row['mark_ms']} ms differs in {', '.join(differs)}"
            )
    return failures


def summary_failures(summary: dict[str, Any], episodes: list[dict[str, Any]]) -> list[str]:
    """Every D-29 criterion that does not hold; empty when the comparison passes."""
    failures = []
    if not episodes:
        failures.append("no episode selected")
    elif not summary["edges"]:
        failures.append("no research edge to compare")
    for episode in episodes:
        failures.extend(episode_failures(episode))
    if not summary["model_is_pinned"]:
        failures.append("model is not the pinned turbo model")
    if summary["database_queries"]:
        failures.append(f"{summary['database_queries']} database queries ran")
    if summary["temp_dirs_left"]:
        failures.append(f"temporary directories left: {summary['temp_dirs_left']}")
    if summary["research_written"]:
        failures.append("research directory was written")
    return failures


def publish(
    out: Path, summary: dict[str, Any], episodes: list[dict[str, Any]], *, check: bool
) -> int:
    """Write the report and return the exit status (1 under ``check`` with failures).

    The report replaces the ``out`` entry atomically instead of writing through it, so an
    ``out`` linked to another file (a research window, say) never changes that file.
    """
    handle, temporary = tempfile.mkstemp(prefix=".chapter-windows-compare-", dir=out.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump({"summary": summary, "episodes": episodes}, stream, indent=1)
        os.replace(temporary, out)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    print(json.dumps(summary, indent=1))
    if check and summary["failures"]:
        print(f"check failed: {len(summary['failures'])} criteria not met", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--research", type=Path, default=RESEARCH)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--keys", nargs="*", default=None)
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit 1 unless every D-29 criterion holds (summary.failures is empty)",
    )
    args = parser.parse_args(argv)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    edges = json.loads((args.research / "out" / "edges.json").read_text(encoding="utf-8"))
    keys = sorted(manifest) if not args.keys else sorted(args.keys)
    unknown = [key for key in keys if key not in manifest]
    if unknown:
        parser.error(f"keys not in the manifest: {', '.join(unknown)}")
    research = args.research.resolve()
    # Both the entry the report replaces and the file a link there points to.
    entry = args.out.parent.resolve() / args.out.name
    if entry.is_relative_to(research) or args.out.resolve().is_relative_to(research):
        parser.error("--out must not be inside the research directory")
    try:
        executable, model_path = resolve_window_runtime()
        ffprobe = resolve_ffprobe_binary()
    except BackendUnavailableError as exc:
        failures = [f"window runtime unavailable: {exc}"]
        return publish(args.out, {"passed": False, "failures": failures}, [], check=True)
    digest = hashlib.sha256()
    with model_path.open("rb") as handle:
        while chunk := handle.read(8 << 20):
            digest.update(chunk)
    model_sha256 = digest.hexdigest()
    before_dirs = temp_dirs()
    research_mtime = newest_mtime(args.research)

    episodes: list[dict[str, Any]] = []
    window_seconds: list[float] = []
    identity = None
    started_all = time.monotonic()
    with CaptureQueriesContext(connection) as queries:
        for key in keys:
            audio = Path(manifest[key]["path"])
            references: dict[int, list[dict[str, Any]]] = {}
            missing_references: list[str] = []
            for edge in edges:
                if edge["key"] != key:
                    continue
                mark_ms = round(edge["t"] * 1000)
                assert abs(mark_ms - edge["t"] * 1000) < 1e-6, edge["id"]
                group = references.setdefault(mark_ms, [])
                cache = args.research / "cache" / "w120p" / (edge["id"].replace("#", "_") + ".json")
                if not cache.is_file():
                    missing_references.append(edge["id"])
                    continue
                group.append(json.loads(cache.read_text(encoding="utf-8")))
            marks = sorted(references)
            duration_ms = None
            error = None
            windows: list[dict[str, Any]] = []
            started = time.monotonic()
            if marks:
                try:
                    duration_ms = media_duration_ms(audio, ffprobe=ffprobe)
                    result = run_chapter_windows(
                        audio,
                        marks,
                        executable=executable,
                        model_path=model_path,
                        duration_ms=duration_ms,
                    )
                except Exception as exc:  # recorded as a failed episode, the run goes on
                    error = f"{type(exc).__name__}: {exc}"
                else:
                    windows = result.windows
                    identity = result.identity
            elapsed = time.monotonic() - started
            window_seconds.extend(window["seconds"] for window in windows)
            episode = compare_episode(
                key, references, windows, missing_references=missing_references, error=error
            )
            episode["duration_ms"] = duration_ms
            episode["seconds"] = round(elapsed, 3)
            episodes.append(episode)
            print(
                f"{key}: {episode['edges']} edges, {episode['words']} words, "
                f"identical={episode['identical']}, {elapsed:.1f} s",
                flush=True,
            )
    summary = {
        "model_path": str(model_path),
        "model_sha256": model_sha256,
        "model_is_pinned": model_sha256 == WINDOW_MODEL_SHA256,
        "identity": identity,
        "episodes": len(episodes),
        "episodes_identical": sum(e["identical"] for e in episodes),
        "episodes_failed": sum(e["error"] is not None for e in episodes),
        "marks": sum(e["marks"] for e in episodes),
        "windows_returned": sum(e["windows_returned"] for e in episodes),
        "references": sum(e["references"] for e in episodes),
        "edges": sum(e["edges"] for e in episodes),
        "edges_identical": sum(r["identical"] for e in episodes for r in e["windows"]),
        "missing_windows": sum(len(e["missing_marks"]) for e in episodes),
        "extra_windows": sum(len(e["extra_marks"]) for e in episodes),
        "missing_references": sum(len(e["missing_references"]) for e in episodes),
        "words": sum(e["words"] for e in episodes),
        "reference_words": sum(r["reference_words"] for e in episodes for r in e["windows"]),
        "windows_not_ok": sum(not r["ok_same"] for e in episodes for r in e["windows"]),
        "retried_clips": sum(len(r["exit_codes"]) > 1 for e in episodes for r in e["windows"]),
        "seconds_total": round(time.monotonic() - started_all, 1),
        "seconds_per_window_median": statistics.median(window_seconds) if window_seconds else None,
        "database_queries": len(queries.captured_queries),
        "temp_dirs_left": sorted(temp_dirs() - before_dirs),
        "research_written": newest_mtime(args.research) > research_mtime,
    }
    failures = summary_failures(summary, episodes)
    summary["passed"] = not failures
    summary["failures"] = failures
    return publish(args.out, summary, episodes, check=args.check)


if __name__ == "__main__":
    raise SystemExit(main())
