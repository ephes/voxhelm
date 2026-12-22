"""Named transcription profiles: fixed engine settings a producer selects by name.

A profile pins everything that changes its output, so a producer can cache results per
profile name. Any change to a profile's settings is a new profile name. A profile never
falls back to another engine: when its engine is unavailable the job waits (remote
workers that cannot run it do not claim it) or fails, it never runs something else.

``ad-analysis-v1`` (podcast server-side ad analysis) runs Parakeet TDT through the
``parakeet-mlx`` CLI with 30 s chunks, 5 s overlap, full attention and no
``--max-duration``: the settings of the research runs whose words the ad detector was
tuned on. For a German job it then runs the drift check (``transcriptions.drift``): 30 s
windows with English drift are re-transcribed with the pinned whisper large-v3-turbo
model (``transcriptions.windows``) and their words spliced in. Besides the usual
transcript artifacts it writes a ``words`` artifact with per-word start, end and mean
token confidence and the drift check's per-window records, and records the engine
identity (model commit, CLI and MLX versions, profile settings, the drift rule and the
retry engine with its model hash) in the job result and in that artifact. The profile
needs both runtimes on every host, whatever the job's language. A job may carry chapter
marks (``chapter_marks_ms``, D-29): the profile then checks them against the media's
duration (ffprobe) before Parakeet runs and, after the drift check, transcribes the
``turbo-window-v1`` word window of each mark with the same turbo model
(``transcriptions.chapter_windows``) into a ``chapter_windows`` artifact; ffprobe is part
of the profile's runtime too. Its artifacts and job row are removed by the producer
(``DELETE /v1/jobs/{id}``) or, at the latest, by ``prune_job_artifacts`` seven days after
the job finished.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import subprocess
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from time import monotonic
from typing import Any

from django.conf import settings

from transcriptions.backends.parakeet import (
    PARAKEET_BACKEND_NAME,
    ParakeetBackend,
    normalize_parakeet_payload,
    parakeet_child_env,
    resolve_parakeet_runtime,
)
from transcriptions.chapter_windows import (
    ChapterWindows,
    check_marks_within,
    ffprobe_runtime_available,
    media_duration_ms,
    resolve_ffprobe_binary,
    run_chapter_windows,
)
from transcriptions.drift import DRIFT_RULE, DriftRule, run_drift_check
from transcriptions.languages import normalize_language_code, parakeet_supports_language
from transcriptions.owned_process import (
    NativeOutputLimitError,
    process_ownership_uncertain,
    run_native_process,
)
from transcriptions.types import BackendUnavailableError, TranscribeParams, TranscriptionResult
from transcriptions.windows import (
    model_generation,
    open_window_model,
    raise_if_cancelled,
    resolve_window_runtime,
    verify_model_generation,
    window_identity,
    window_runtime_available,
)

LOGGER = logging.getLogger(__name__)

AD_ANALYSIS_V1 = "ad-analysis-v1"
WORDS_ARTIFACT_NAME = "words.json"
WORDS_ARTIFACT_FORMAT = "words"
WORDS_CONTENT_TYPE = "application/json"
WORDS_SCHEMA_VERSION = 1
MODEL_REVISION_FILE = "VOXHELM_MODEL_REVISION"
SEVEN_DAYS_SECONDS = 7 * 24 * 60 * 60
_HEX_COMMIT = re.compile(r"[0-9a-f]{40}")
_VERSION_SCRIPT = (
    "import importlib.metadata as m, json\n"
    "out = {}\n"
    "for name in ('parakeet-mlx', 'mlx'):\n"
    "    try:\n"
    "        out[name] = m.version(name)\n"
    "    except m.PackageNotFoundError:\n"
    "        pass\n"
    "print(json.dumps(out))\n"
)


@dataclass(frozen=True)
class TranscriptionProfile:
    name: str
    backend: str
    chunk_seconds: int
    overlap_seconds: int
    local_attention: bool
    max_sentence_seconds: float | None
    # The drift check (function-word rule, turbo retry, acceptance, splice).
    drift: DriftRule
    # Every artifact and the job row of a terminal job are deleted this long after the
    # job finished, whether or not the producer deleted the job itself.
    artifact_retention_seconds: int

    def settings_record(self) -> dict[str, Any]:
        return {
            "chunk_seconds": self.chunk_seconds,
            "overlap_seconds": self.overlap_seconds,
            "local_attention": self.local_attention,
            "max_sentence_seconds": self.max_sentence_seconds,
            "decoding": "greedy",
            "precision": "bf16",
        }


PROFILES: dict[str, TranscriptionProfile] = {
    AD_ANALYSIS_V1: TranscriptionProfile(
        name=AD_ANALYSIS_V1,
        backend=PARAKEET_BACKEND_NAME,
        chunk_seconds=30,
        overlap_seconds=5,
        local_attention=False,
        max_sentence_seconds=None,
        drift=DRIFT_RULE,
        artifact_retention_seconds=SEVEN_DAYS_SECONDS,
    ),
}


class ProfileError(ValueError):
    """A request names an unknown profile or combines it with an unsupported option."""


def get_transcription_profile(name: str) -> TranscriptionProfile:
    try:
        return PROFILES[name]
    except KeyError as exc:
        accepted = ", ".join(sorted(PROFILES))
        raise ProfileError(f"Unsupported profile '{name}'. Accepted values: {accepted}.") from exc


def normalize_language_hint(language_hint: str | None) -> str | None:
    """The hint as a bare language code; raises ``ProfileError`` outside Parakeet's languages."""
    normalized = normalize_language_code(language_hint)
    if not normalized:
        return None
    if not parakeet_supports_language(normalized):
        raise ProfileError(f"language_hint '{language_hint}' is not supported by the profile.")
    return normalized


@dataclass(frozen=True)
class ProfileTranscription:
    result: TranscriptionResult
    # The profile's words: Parakeet's, with the drift check's accepted retries spliced in.
    words: list[dict[str, Any]]
    identity: dict[str, Any]
    # The drift check's outcome: rule, whether it ran, summary and per-window records.
    drift: dict[str, Any]
    # The chapter windows of a job with chapter marks (D-29); None without marks.
    chapter_windows: ChapterWindows | None = None

    def words_document(self) -> dict[str, Any]:
        return {
            "schema_version": WORDS_SCHEMA_VERSION,
            "profile": self.identity["profile"],
            "identity": self.identity,
            "words": self.words,
            "drift": self.drift,
        }

    def chapter_windows_document(self) -> dict[str, Any] | None:
        if self.chapter_windows is None:
            return None
        return self.chapter_windows.document(profile=self.identity["profile"])


def profile_runtime_available(profile: TranscriptionProfile) -> bool:
    """True when this host can run the profile: its Parakeet CLI and model directory, the
    window runtime of the drift check and the chapter windows (``whisper-cli`` and the
    pinned turbo model) and ffprobe for the chapter marks' duration check."""
    try:
        resolve_parakeet_runtime(
            binary_path=settings.VOXHELM_PARAKEET_BIN,
            model_dir=settings.VOXHELM_PARAKEET_MODEL_DIR,
        )
    except BackendUnavailableError:
        return False
    return (
        profile.backend == PARAKEET_BACKEND_NAME
        and window_runtime_available()
        and ffprobe_runtime_available()
    )


def available_profile_names() -> list[str]:
    return sorted(name for name, profile in PROFILES.items() if profile_runtime_available(profile))


def run_profile_transcription(
    profile: TranscriptionProfile,
    audio_path: Path,
    *,
    language_hint: str | None,
    chapter_marks_ms: list[int] | None = None,
    cancel_event: threading.Event | None = None,
) -> ProfileTranscription:
    """Transcribe with exactly the profile's engine and settings; never another engine.

    Then runs the profile's drift check on the words and, for a job with chapter marks,
    the chapter windows (D-29). Raises ``BackendUnavailableError`` when the Parakeet CLI
    or model, ``whisper-cli``, the pinned turbo model or ffprobe is missing on this host;
    all are resolved before Parakeet runs, so a job never runs without the check, and a
    mark after the media's end raises ``ChapterMarkError`` before Parakeet runs too. The
    caller admits the run through the lane scheduler. The transcript is not sanitized, and
    the transcript artifacts are Parakeet's sentences as they are; only the words carry the
    drift check's splice.
    """
    raise_if_cancelled(cancel_event)
    window_executable, window_model = resolve_window_runtime()
    ffprobe = resolve_ffprobe_binary()
    duration_ms = 0
    if chapter_marks_ms:
        duration_ms = media_duration_ms(audio_path, ffprobe=ffprobe, cancel_event=cancel_event)
        check_marks_within(chapter_marks_ms, duration_ms)
        raise_if_cancelled(cancel_event)
    model_name = settings.VOXHELM_PARAKEET_MODEL_NAME
    executable, model_dir = resolve_parakeet_runtime(
        binary_path=settings.VOXHELM_PARAKEET_BIN,
        model_dir=settings.VOXHELM_PARAKEET_MODEL_DIR,
    )
    backend = ParakeetBackend(
        binary_path=executable,
        model_dir=str(model_dir),
        model_name=model_name,
        chunk_seconds=profile.chunk_seconds,
        overlap_seconds=profile.overlap_seconds,
        max_sentence_seconds=profile.max_sentence_seconds,
        timeout_seconds=settings.VOXHELM_PARAKEET_TIMEOUT_SECONDS,
        local_attention=profile.local_attention,
    )
    generation_paths = [
        Path(executable),
        model_dir,
        Path(settings.VOXHELM_PARAKEET_MODEL_DIR).expanduser(),
        model_dir / MODEL_REVISION_FILE,
        model_dir / "config.json",
        model_dir / "model.safetensors",
        Path(window_executable),
        window_model,
    ]
    generations = _profile_generations(generation_paths)
    identity = profile_identity(
        profile,
        executable=executable,
        model_dir=model_dir,
        model_name=model_name,
        language_hint=language_hint,
        window_executable=window_executable,
        cancel_event=cancel_event,
    )
    if generations != _profile_generations(generation_paths):
        raise RuntimeError("Profile engine generation changed; retry with stable runtimes.")
    payload = backend.run(
        audio_path,
        TranscribeParams(
            request_model=model_name,
            prompt=None,
            language=language_hint,
            word_timestamps=True,
            cancel_event=cancel_event,
        ),
    )
    result = normalize_parakeet_payload(payload, model_name=model_name)
    drift = run_drift_check(
        audio_path,
        parakeet_payload_words(payload),
        language=language_hint,
        rule=profile.drift,
        cancel_event=cancel_event,
    )
    chapter_windows: ChapterWindows | None = None
    if chapter_marks_ms:
        chapter_windows = run_chapter_windows(
            audio_path,
            chapter_marks_ms,
            executable=window_executable,
            model_path=window_model,
            duration_ms=duration_ms,
            cancel_event=cancel_event,
        )
    if generations != _profile_generations(generation_paths):
        raise RuntimeError("Profile engine generation changed; retry with stable runtimes.")
    raise_if_cancelled(cancel_event)
    return ProfileTranscription(
        result=result,
        words=drift.words,
        identity=identity,
        drift=drift.record,
        chapter_windows=chapter_windows,
    )


def _profile_generations(paths: list[Path]) -> list[tuple[int, ...] | None]:
    generations: list[tuple[int, ...] | None] = []
    for path in paths:
        try:
            generations.append(model_generation(path.stat()))
        except FileNotFoundError:
            generations.append(None)
    return generations


def parakeet_payload_words(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Words ``{w, s, e, c}`` from all tokens of the CLI output, in order.

    Same rule as the research runner: a token whose text starts with a space starts a
    new word, any other token is appended to the current word and moves its end; ``c``
    is the mean confidence of the word's tokens, times and confidence rounded to 3
    decimals. Tokens are taken across sentence boundaries, as from the result's token
    list, so a sentence split never splits a word. A token whose start or end lies
    before the previous token's is clamped onto it (and logged), so word times stay
    nondecreasing; parakeet-mlx emits such tokens where it merges overlapping chunks.
    Malformed output fails the run.
    """
    raw_sentences = payload.get("sentences")
    if not isinstance(raw_sentences, list):
        raise RuntimeError("Parakeet output has no sentence list.")
    words: list[dict[str, Any]] = []
    fragments: list[str] = []
    total = 0.0
    count = 0
    previous = (0.0, 0.0)
    regressed = 0
    largest = 0.0

    def finish() -> None:
        if fragments:
            words[-1]["w"] = "".join(fragments)
            words[-1]["s"] = round(words[-1]["s"], 3)
            words[-1]["e"] = round(words[-1]["e"], 3)
            words[-1]["c"] = round(total / count, 3)

    for sentence in raw_sentences:
        tokens = sentence.get("tokens") if isinstance(sentence, dict) else None
        if not isinstance(tokens, list):
            raise RuntimeError("Parakeet output has a sentence without tokens.")
        for token in tokens:
            text, start, end, confidence = _token_fields(token)
            if start < previous[0] or end < previous[1]:
                # parakeet-mlx merges overlapping chunks; tokens at a chunk seam
                # can step back in time. Clamp them onto the previous token so
                # words stay nondecreasing instead of failing the whole job.
                regressed += 1
                largest = max(largest, previous[0] - start, previous[1] - end)
                start = max(start, previous[0])
                end = max(end, previous[1], start)
            previous = (start, end)
            if not words or text.startswith(" "):
                finish()
                words.append({"s": start, "e": end})
                fragments = [text.strip()]
                total, count = confidence, 1
            else:
                fragments.append(text)
                words[-1]["e"] = end
                total += confidence
                count += 1
    finish()
    if regressed:
        LOGGER.warning(
            "parakeet token times regressed; clamped tokens=%d max_seconds=%.3f",
            regressed,
            largest,
        )
    return words


def _token_fields(token: object) -> tuple[str, float, float, float]:
    if not isinstance(token, dict):
        raise RuntimeError("Parakeet output has a malformed token.")
    text = token.get("text")
    if not isinstance(text, str):
        raise RuntimeError("Parakeet output has a token without text.")
    numbers: list[float] = []
    for key in ("start", "end", "confidence"):
        value = token.get(key)
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise RuntimeError(f"Parakeet output has a token without {key}.")
        try:
            number = float(value)
        except OverflowError as exc:
            raise RuntimeError("Parakeet output has an invalid token number.") from exc
        if not math.isfinite(number):
            raise RuntimeError("Parakeet output has an invalid token number.")
        numbers.append(number)
    if not 0 <= numbers[0] <= numbers[1] or not 0 <= numbers[2] <= 1:
        raise RuntimeError("Parakeet output has a token outside its numeric domain.")
    return text, numbers[0], numbers[1], numbers[2]


def profile_identity(
    profile: TranscriptionProfile,
    *,
    executable: str,
    model_dir: Path,
    model_name: str,
    language_hint: str | None,
    window_executable: str,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    versions = cli_versions(executable, cancel_event=cancel_event)
    return {
        "profile": profile.name,
        "backend": profile.backend,
        "model": model_name,
        **model_revision(model_dir),
        "cli": "parakeet-mlx",
        "cli_version": versions.get("parakeet-mlx", ""),
        "mlx_version": versions.get("mlx", ""),
        "settings": profile.settings_record(),
        "drift": {**profile.drift.record(), "retry": window_identity(window_executable)},
        "language_hint": language_hint,
    }


def model_revision(model_dir: Path) -> dict[str, str]:
    """The pinned model's repo, commit and weights checksum.

    Read from the ``VOXHELM_MODEL_REVISION`` marker the deployment writes next to the
    weights (``repo=``, ``revision=``, ``model.safetensors sha256=`` lines); for a
    Hugging Face cache snapshot directory the commit is its directory name. Unknown
    fields are empty.
    """
    record = {"model_repo": "", "model_revision": "", "model_sha256": ""}
    marker_path = model_dir / MODEL_REVISION_FILE
    try:
        handle = open_window_model(marker_path)
    except BackendUnavailableError as exc:
        if isinstance(exc.__cause__, FileNotFoundError):
            handle = None
        else:
            raise RuntimeError("Profile model metadata is not a regular file.") from exc
    marker = ""
    if handle is not None:
        try:
            with handle:
                generation = model_generation(os.fstat(handle.fileno()))
                if generation[2] > 16 * 1024:
                    raise RuntimeError("Profile model metadata exceeds its byte limit.")
                raw = handle.read(16 * 1024 + 1)
                verify_model_generation(marker_path, handle, generation)
                if len(raw) > 16 * 1024:
                    raise RuntimeError("Profile model metadata exceeds its byte limit.")
                marker = raw.decode("utf-8")
        except (OSError, UnicodeError, BackendUnavailableError) as exc:
            raise RuntimeError("Profile model metadata is not a stable UTF-8 snapshot.") from exc
    for line in marker.splitlines():
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if key == "repo":
            record["model_repo"] = value
        elif key == "revision":
            record["model_revision"] = value
        elif key == "model.safetensors sha256":
            record["model_sha256"] = value
    if not record["model_revision"] and model_dir.parent.name == "snapshots":
        if _HEX_COMMIT.fullmatch(model_dir.name):
            record["model_revision"] = model_dir.name
            repo_dir = model_dir.parent.parent.name
            if repo_dir.startswith("models--"):
                record["model_repo"] = repo_dir.removeprefix("models--").replace("--", "/")
    return record


def cli_versions(executable: str, *, cancel_event: threading.Event | None = None) -> dict[str, str]:
    raise_if_cancelled(cancel_event)
    if cancel_event is not None:
        return dict(_probe_cli_versions(executable, cancel_event=cancel_event))
    path = Path(executable)
    try:
        generation = model_generation(path.stat())
    except OSError:
        generation = ()
    return dict(_cli_versions(str(path), generation, int(monotonic() // 60)))


@lru_cache(maxsize=8)
def _cli_versions(
    executable: str, generation: tuple[int, ...], refresh: int
) -> tuple[tuple[str, str], ...]:
    """``parakeet-mlx`` and ``mlx`` versions of the CLI's own environment, cached per file.

    The CLI is a script whose interpreter lives in its tool environment, so that
    interpreter reports both package versions; ``--version`` is the fallback for the CLI.
    """
    del generation, refresh
    return _probe_cli_versions(executable)


def _probe_cli_versions(
    executable: str, *, cancel_event: threading.Event | None = None
) -> tuple[tuple[str, str], ...]:
    versions: dict[str, str] = {}
    interpreter = _script_interpreter(Path(executable))
    if interpreter is not None:
        output = _run_quietly([interpreter, "-I", "-c", _VERSION_SCRIPT], cancel_event=cancel_event)
        try:
            parsed = json.loads(output) if output else {}
        except ValueError, RecursionError:
            parsed = {}
        if isinstance(parsed, dict):
            versions.update(
                {str(key): str(value) for key, value in parsed.items() if isinstance(value, str)}
            )
    if "parakeet-mlx" not in versions:
        match = re.search(
            r"parakeet-mlx\s+(\S+)",
            _run_quietly([executable, "--version"], cancel_event=cancel_event),
        )
        if match:
            versions["parakeet-mlx"] = match.group(1)
    LOGGER.info("parakeet cli versions=%s executable=%s", versions, executable)
    return tuple(sorted(versions.items()))


def _script_interpreter(executable: Path) -> str | None:
    try:
        path = executable.resolve(strict=True)
        with open_window_model(path) as handle:
            generation = model_generation(os.fstat(handle.fileno()))
            first_line = handle.readline(4096)
            verify_model_generation(path, handle, generation)
    except OSError, RuntimeError:
        return None
    if not first_line.startswith(b"#!"):
        return None
    parts = first_line[2:].decode("utf-8", errors="replace").split()
    if len(parts) != 1 or "python" not in Path(parts[0]).name:
        return None
    return parts[0] if Path(parts[0]).is_file() else None


def _run_quietly(args: list[str], *, cancel_event: threading.Event | None = None) -> str:
    try:
        completed = run_native_process(
            args,
            check_cancelled=lambda: raise_if_cancelled(cancel_event),
            timeout=60,
            poll_seconds=0.1,
            terminate_grace_seconds=0,
            env=parakeet_child_env(),
            pass_fds=(),
            output_limit=4096,
        )
    except (OSError, subprocess.TimeoutExpired, NativeOutputLimitError) as exc:
        if process_ownership_uncertain(exc):
            raise
        return ""
    return completed.stdout.strip() if completed.returncode == 0 else ""
