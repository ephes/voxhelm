# Voxhelm Interface Map

**Date:** 2026-03-11
**Status:** Active architecture doc; M1-M3 core runtime slices, the operator
transcript UI, the shared transcript-output follow-on, the first C21
speaker-output slice, and the server-side remote-pull worker control-plane
slice are implemented as of 2026-05-30

This document is the active source of truth for Voxhelm's architecture boundaries, interface contracts, artifact access model, and auth domains.

---

## Topology and Responsibility Split

Current implemented topology:

- One Django + `uvicorn` HTTP process on `studio`
- One Django Tasks worker process on `studio`
- One Wyoming STT/TTS sidecar process on `studio`
- Private HTTPS ingress on `macmini` via Traefik at `https://voxhelm.home.xn--wersdrfer-47a.de`
- S3-backed artifact handling for batch work (RustFS since the 2026-11-13 cutover; MinIO before), with artifacts served back through Voxhelm HTTP endpoints

Remaining planned topology work:

- Add a session-authenticated operator transcript UI inside the existing Django app on the same private ingress
- Finish the shared transcript-output boundary by adding server-owned DOTe/Podlove batch artifacts
- Add future OpenClaw-facing consumers without changing the core service boundaries

```
Archive / podcast-transcript / python-podcast / OpenClaw (future)
                        |
                        v
             Traefik on macmini
                        |
                        v
              Django HTTP API on studio
      (sync STT, auth, validation, health endpoint)

Home Assistant now reaches a separate Wyoming listener on `studio`.
```

| Component | Responsibilities |
|-----------|------------------|
| Django HTTP process (implemented in M1a) | Authenticate producers, validate requests, fetch allowed URL inputs, invoke the configured sync STT backend, render OpenAI-compatible responses, expose health, accept batch jobs, proxy artifact downloads |
| Django Tasks workers (implemented in M1b) | Execute queued transcription work, fetch media, extract audio from video, invoke STT backends, upload artifacts, and report status/results back into the control plane |
| Consumers | Submit sync or batch requests, poll for status where needed, consume returned text or artifact references, and apply consumer-local persistence or presentation only. Shared transcript conversions now ship from Voxhelm's published batch artifacts, so consumers such as `django-cast` no longer duplicate DOTe/Podlove rendering. |
| Artifact store (implemented in M1b) | Hold source inputs, intermediates, and final artifacts; never exposed directly to consumers |

---

## 1. Interface Inventory

Voxhelm exposes five producer/operator-facing interface surfaces:

| # | Interface | Protocol | Direction | v1 | Consumers |
|---|-----------|----------|-----------|-----|-----------|
| 1 | OpenAI-compatible STT API | HTTP | inbound | yes | Archive, podcast-transcript |
| 2 | Batch job API | HTTP | inbound + poll | yes | python-podcast |
| 3 | Wyoming STT/TTS | TCP (Wyoming) | inbound | yes | Home Assistant |
| 4 | Artifact storage API | S3 (RustFS) | bidirectional | yes | Voxhelm workers and control plane only (consumers access artifacts via Voxhelm HTTP proxy) |
| 5 | Health / operator HTTP surface | HTTP | inbound | yes | ops tooling, monitoring, operator UI |

The worker execution path is intentionally not part of the producer-facing contract. In the current production deployment, the HTTP process and the Django Tasks worker run as separate launchd services on `studio`.

OpenClaw is an architectural placeholder for v1. It will consume interface 1 and/or 2 when it integrates (Milestone 4).

---

## 2. Interface Details

### 2.1 OpenAI-Compatible Synchronous STT API

**Purpose:** Drop-in replacement for the hosted OpenAI Audio Transcriptions endpoint so that Archive (and later other consumers) can point their existing `API_BASE` at Voxhelm with no code changes.

**Implemented in M1a:** yes

**Model discovery:** `GET /v1/models` uses the same producer bearer token and
returns an OpenAI list such as `{"object":"list","data":[{"id":"cohere","object":"model","created":0,"owned_by":"voxhelm"}]}`.
It lists only `cohere`, `parakeet` and `whisper-1` (automatic Whisper chain)
when their primary backends pass local checks for automatic language detection.
Fallback availability does not count. The POST still accepts aliases. Its
name precedence (Whisper, then Parakeet, then Cohere) also governs discovery,
which omits a short ID if it selects a different backend.
The external WhisperKit sidecar cannot be verified locally and is omitted.

**Transcription protocol:** HTTP/1.1, POST

**Endpoint:** `POST /v1/audio/transcriptions`

**Auth:** Bearer token in `Authorization` header.

**Request format:** either `multipart/form-data` with an uploaded file or JSON with a source URL.

| Field | Type | Required | Notes |
|-------|------|----------|-------|
| `file` | binary | yes if using multipart upload | Audio file. Field name must be `file`; filename is informational. |
| `url` | string | yes if using URL mode | Remote media URL for Voxhelm to fetch directly. |
| `model` | string | yes | Model identifier. Voxhelm maps this to a backend+model pair internally. `gpt-4o-mini-transcribe` must be accepted for Archive compatibility; `whisper-1` is also accepted as an OpenAI-style alias. `parakeet` and `VOXHELM_PARAKEET_MODEL_NAME` (`parakeet-tdt-0.6b-v3`) select NVIDIA Parakeet TDT with the default Whisper chain as fallback (sync endpoint only; either name keeps its existing meaning when it already names something else, WhisperKit's names even while WhisperKit is disabled). Unknown names return 400. |
| `prompt` | string | no | Transcription guidance/context string. |
| `language` | string | no | ISO 639-1 hint (e.g. `de`, `en`). |
| `response_format` | string | no | `json` (default), `verbose_json`, `text`, `vtt`. DOTe and Podlove are not part of the sync contract; if exposed by Voxhelm they remain batch/UI-layer derivatives of the canonical transcript JSON. |

**Response format:**

Default (`json`):
```json
{"text": "transcribed content..."}
```

`verbose_json` (used by podcast-transcript's Groq backend today):
```json
{
  "text": "full transcript...",
  "segments": [
    {
      "id": 0,
      "seek": 0,
      "start": 0.0,
      "end": 5.12,
      "text": "segment text..."
    }
  ]
}
```

**Size limit:** 25 MiB when using direct file upload. URL mode avoids that upload cap but still follows service-side processing limits.

**Supported M1a suffixes:**
`.flac`, `.m4a`, `.mp3`, `.mpeg`, `.mpga`, `.oga`, `.ogg`, `.wav`

Larger URL-driven inputs can be handled through this interface or through the batch API in interface 2.2, depending on latency and timeout needs. For zero-code-change Archive compatibility, M1a targets inputs that can complete within Archive's existing 300-second timeout budget. Video containers still belong to the batch preprocessing path.

**Primary consumers:** Archive, podcast-transcript-style backends, and future OpenClaw integrations.

**Contract constraints:**
- `response_format=json` returns `Content-Type: application/json` with `{"text": "..."}`.
- `response_format=verbose_json` returns Whisper-style segments with `id`, `seek`, `start`, `end`, and `text`.
- Successful responses carry `X-Voxhelm-Backend` (`parakeet`, `whisper.cpp`, `mlx-whisper`, `whisperkit`) and `X-Voxhelm-Model` headers naming what produced the transcript (each only when the backend reports a value); the body keeps the OpenAI shape.
- A Parakeet request is answered by the default Whisper chain when Parakeet is unavailable on the host (CLI or model missing) or the request's `language` is one Parakeet does not support; the fallback is logged as a warning and visible in `X-Voxhelm-Backend`. Without `language`, Parakeet detects the language itself and reports none, so audio in an unsupported language gets no fallback.
- Clients may provide either an uploaded file or a source URL; the producer-facing contract stays the same regardless of how Voxhelm fetches media.
- URL fetch policy for v1: allow `https://` by default; allow `http://` only for explicitly configured trusted internal hosts; reject URLs outside the configured host allowlist. The same policy applies to every redirect hop (at most 5), and resolved IPs must be public unless the host is listed in `VOXHELM_PRIVATE_URL_HOSTS` or `VOXHELM_TRUSTED_HTTP_HOSTS`; link-local/metadata, multicast and reserved addresses are always refused.
- This is a synchronous HTTP transcription contract for blocking clients; it is not the Wyoming interactive voice path.

**Workload lane:** Synchronous (bounded-size, blocking request/response). This is not the interactive voice lane — it serves Archive and similar consumers that make blocking HTTP calls.

---

### 2.2 Batch Job API

**Implemented in M1b:** yes

**Purpose:** Asynchronous job execution for long-running transcription, TTS, and media processing through one common producer-facing API.

**Protocol:** HTTP/1.1, JSON

**Endpoints:**

| Method | Path | Auth | Purpose |
|--------|------|------|---------|
| POST | `/v1/jobs` | Producer token | Submit a new job |
| GET | `/v1/jobs/<job_id>` | Producer token | Poll job status |
| DELETE | `/v1/jobs/<job_id>` | Producer token (the job's producer) | Delete a finished profile job: artifacts, objects and row (D-26) |
| GET | `/v1/jobs/<job_id>/artifacts/<name>` | Producer token | Download an exposed artifact |

#### 2.2.1 Job Submission (Producer Side)

**Request:** `POST /v1/jobs`

After authentication, submission and worker-control JSON use the same envelope:
object root, at most 2 MiB encoded bytes and 128 object/array nesting levels,
unique members at every level, finite numbers, and Unicode scalar values in all
keys and strings. Invalid JSON, including lone surrogate escapes, duplicate keys
and decoder resource failures, returns a fixed HTTP 400 before fingerprinting or
state changes. Oversized bodies return 413. Unexpected submission/upload backend RuntimeError
returns HTTP 500 `Batch processing failed.` with fixed diagnostic categories;
staging compensation and its retained retry records remain in effect.

```json
{
  "job_type": "transcribe",
  "priority": "normal",
  "lane": "batch",
  "backend": "auto",
  "model": "auto",
  "language": "de",
  "input": {
    "kind": "url",
    "url": "https://example.com/episode.mp3"
  },
  "output": {
    "formats": ["text", "json"]
  },
  "diarization": {
    "enabled": false
  },
  "context": {
    "producer": "archive",
    "item_id": 123
  },
  "task_ref": "archive-item-123-transcript-v1"
}
```

**Job types (current v1):** `transcribe`, `synthesize`
**Job types (later):** `extract_audio`, `analyze_media`; a separate `diarize` job type remains deferred unless a later lifecycle needs it.

For `job_type=transcribe`, `diarization` is optional. Omitted `diarization` is treated as `{"enabled": false}` and stored in normalized job output metadata. `{"enabled": true}` runs speaker diarization after STT and before artifact rendering. Enabled diarization may include pyannote speaker-count hints: either an exact `num_speakers` or `min_speakers` / `max_speakers` bounds. Malformed values, unknown diarization keys, disabled diarization with speaker hints, and exact-plus-bound combinations are rejected with `invalid_request_error`. If diarization is requested but the configured backend is unavailable, misconfigured, returns no usable turns, or returns turns that cannot align with transcript segments, the job fails clearly instead of emitting unlabeled speaker artifacts. Jobs with the same `task_ref` are deduplicated only when the normalized result-affecting transcription request fields match, including input, model, language, output formats, and diarization payload; output-format order is not significant. Deduplication reuses a matching non-failed job even if `VOXHELM_TRANSCRIPTION_EXECUTION_MODE` changed since submission, so producer retries do not duplicate work during mode switches. Synthesis jobs currently retain the original looser `task_ref` idempotency behavior for same-type non-failed jobs. Deduplication is enforced by the database, not only by the pre-insert lookup: each `task_ref` job stores a `request_fingerprint` (SHA-256 over exactly the fields the dedup comparison uses; for synthesis only the job type), and a partial unique constraint allows at most one non-failed job per `(producer, task_ref, request_fingerprint)`. When concurrent identical submissions race past the lookup, the losing insert (or the losing claim on the same staged upload) rolls back without enqueueing work and the API returns the winning job with `200`. Failed jobs are excluded from the constraint, so a resubmission after failure still creates a fresh job. On SQLite the create transaction takes the write lock up front (a zero-row write), so concurrent submitters queue on the busy timeout instead of failing a deferred-transaction lock upgrade with `database is locked`.

**Input kinds (current M1b):** `url`
**Input kinds (planned follow-ons):** `upload`, `minio_ref`

The shipped operator UI intentionally stays within this current boundary: batch transcription remains URL-driven in the first slice, so uploaded-video async and other large-upload batch flows stay deferred until `input.kind=upload` exists in the job contract. The next large-media follow-on is expected to add an explicit batch large-input path so private/local oversized media can be handed to Voxhelm without pushing chunking/transcoding into each consumer.

**Output formats for `transcribe`:**

| Format | Shape | Consumer | Status |
|--------|-------|----------|--------|
| `text` | Plain text string | Archive (via sync endpoint), podcast-pipeline (indirect) | implemented |
| `json` | Whisper-style `{"segments": [{"id", "start", "end", "text", ...}]}`; diarized jobs add `speaker` only on labeled segments | podcast-transcript, python-podcast | implemented |
| `vtt` / `webvtt` | WebVTT text | subtitle and transcript consumers | implemented |
| `dote` | DOTe JSON | django-cast, operator UI exports | implemented |
| `podlove` | Podlove transcript JSON | django-cast, operator UI exports | implemented |

Voxhelm uses Whisper-native JSON as its internal canonical structured transcript representation. The current implementation stores `text`, `json`, `vtt`, `dote`, and `podlove` artifacts. `django-cast` and the operator UI now consume those shared server-owned outputs instead of duplicating conversion logic.

The ordinary transcription sanitizer runs before rendering and before local
speaker diarization, but also preserves labels already supplied by a typed STT
backend. Repetition runs require exactly equal speaker identities: a label
change, including `None` to/from a label, splits the run. Consecutive `None`
labels may collapse as before. Collapsed cues retain the common label and the
run's time span. JSON, DOTe and Podlove retain these speaker turns; WebVTT
retains the cue boundaries while continuing to omit labels.

Amara credit removal recognizes only a whole-cue `Untertitel von Amara.org`,
`Untertitelung von Amara.org` or standalone `Amara.org`, after case folding,
whitespace normalization and surrounding-punctuation stripping. A sentence
merely starting with `Untertitel` and ending in the domain is insufficient;
genuine predicates and unknown attribution grammar survive every renderer.
The existing whole-attribution ZDF/funk rules are unchanged.

When diarization is enabled, backend-native speaker identifiers are normalized to stable generic labels such as `Speaker 1` and `Speaker 2`. DOTe renders those labels in `speakerDesignation`; Podlove renders them in both `speaker` and `voice`. WebVTT intentionally remains unchanged in the first diarization slice. Result metadata echoes the normalized diarization payload, including any accepted speaker-count hints.

**Response:** `201 Created`

```json
{
  "id": "uuid",
  "state": "queued",
  "created_at": "2026-03-11T10:00:00Z",
  "task_ref": "archive-item-123-transcript-v1"
}
```

The producer-facing `id` is Voxhelm's stable job identifier. Voxhelm also stores the internal Django Tasks result/task identifier for execution tracking, but that internal identifier is not part of the producer contract.

#### 2.2.2 Job Status (Producer Polling)

**Request:** `GET /v1/jobs/<job_id>`

Missing/foreign jobs and jobs deleted during reconciliation/serialization share
HTTP 404 `Job not found.` without recreation or retries. Other storage failures
remain server errors.

**Response:**

```json
{
  "id": "uuid",
  "state": "succeeded",
  "job_type": "transcribe",
  "created_at": "...",
  "started_at": "...",
  "finished_at": "...",
  "result": {
    "text": "full transcript...",
    "artifacts": {
      "text": "/v1/jobs/<id>/artifacts/transcript.txt",
      "json": "/v1/jobs/<id>/artifacts/transcript.json"
    },
    "metadata": {
      "backend": "whisperkit",
      "model": "large-v3",
      "language": "de",
      "duration_seconds": 3612.5,
      "processing_seconds": 45.2
    }
  }
}
```

**States:** `queued` -> `running` -> `succeeded` | `failed` | `canceled` | `expired`

#### 2.2.3 Artifact Download

**Request:** `GET /v1/jobs/<job_id>/artifacts/<name>`

Returns the named exposed artifact for the caller's job. Consumers do not need direct S3 access.

#### 2.2.4 Transcription Profiles (D-26)

A `transcribe` job may name `"profile": "ad-analysis-v1"` with an optional `"language_hint"` instead of `backend`/`model`/`language`. The profile fixes engine and settings (Parakeet TDT through `parakeet-mlx`, 30 s chunks, 5 s overlap, full attention, no `--max-duration`, no sanitizer), never falls back to another engine, and is part of the `task_ref` identity. For a German job (`language_hint` `de`) the profile runs the German drift check (D-28): 30 s grid windows of the Parakeet words flagged by English function words (>= 4 and >= 10 % of English + German) are re-transcribed with the pinned whisper large-v3-turbo model and replaced when whisper detects German with p >= 0.9. The job additionally writes `words.json` (`result.artifacts.words`: `{"schema_version": 1, "profile", "identity", "words": [{"w", "s", "e", "c"}], "drift": {"rule", "checked", "language", "reason", "summary", "windows": [{"t", "en", "de", "flagged", "words_before", "words_after", "language"?, "p"?, "accepted"?, "retry_words"?, "retry_seconds"?}]}}`; retry words have `c: null`) and records the engine identity (model commit and checksum, `parakeet-mlx` and `mlx` versions, settings, the drift rule and the retry engine with whisper.cpp version and turbo model SHA-256, language hint) in `result.metadata.profile`; the job payload carries `"profile"`. A profile job may carry `"chapter_marks_ms"` (D-29: 1-256 strictly increasing whole milliseconds in `[0, 24 h]`, part of the `task_ref` identity; a mark after the media's end, measured by ffprobe, fails the job before Parakeet runs): the job then also writes `chapter_windows.json` (`result.artifacts.chapter_windows`: `{"schema_version": 1, "profile", "rule": "turbo-window-v1", "identity", "duration_ms", "summary": {"windows", "ok", "seconds"}, "windows": [{"mark_ms", "ok", "clip_start", "shift", "exit_codes", "seconds", "words": [{"w", "s", "e"}]}]}`, the research's 120 s whisper large-v3-turbo DTW window around each mark) and `result.metadata.chapter_windows` (identity and summary). Remote workers advertise `capabilities.profiles` only while Parakeet, the turbo window runtime and ffprobe resolve; only such a worker claims a profile job, the claim carries `profile` (and `chapter_marks_ms` when set) without `fallbacks`, and a completion whose drift or chapter windows identity is not the control plane's own, or whose `chapter_windows.json` is missing for a job with marks (or present for one without), is refused. The producer deletes a finished profile job with `DELETE /v1/jobs/<job_id>` (204; 404 for unknown or foreign jobs; 409 for non-profile, unfinished or non-allowlisted jobs; 503 to retry after a store error), including objects of attempts no completion registered, a staged upload it still holds and its task result; `prune_job_artifacts` removes the same 7 days after the job finished otherwise. Details: `2026-10-16_ad_analysis_profile.md`.

Window transcription (D-27) is not a producer interface: the profile's German drift check (D-28) re-transcribes a window in-process with `transcriptions.windows.transcribe_window(audio_path, t)` (whisper large-v3-turbo through `whisper-cli`, the ggml file pinned by SHA-256, language detected on the clip; returns words `[{w, s, e}]` in file time, the detected language and its probability, and the engine identity). It runs on the host that holds the job's source (Django Tasks worker or remote worker), writes no job, artifact or task row and leaves no file. Details: `2026-10-16_window_transcription.md`; the drift check: `2026-10-16_drift_check.md`; the chapter windows (`transcriptions.chapter_windows`, the same turbo file with the research's 120 s DTW recipe): `2026-10-17_chapter_windows.md`.

#### 2.2.3 Internal Execution Model

The batch API is the stable producer contract. How jobs move from `queued` to `running` is an internal implementation choice.

**Current default:** the control plane enqueues work through Django Tasks, and worker processes on `studio` execute queued tasks.

**Concrete current runtime choice:** use `django_tasks_db.backend.DatabaseBackend` with the same local SQLite database as the control plane.

The current implementation also persists the linked Django task/result identifier in the producer-facing job record and reconciles terminal state from the Django Tasks result backend when jobs are queried.

**Accepted remote-worker follow-on:** add an internal HTTP pull-worker API for trusted remote transcription workers, starting with `atlas.local`. In `remote_pull` mode, `job_type=transcribe` jobs are persisted as normal Voxhelm jobs but are not enqueued into Django Tasks. Remote workers authenticate with worker tokens, claim leased jobs from `studio`, execute STT and advertised diarization/known-speaker capabilities, upload artifacts, and report completion/failure. `job_type=synthesize` stays on Django Tasks in the first slice. Goal completion for the first production worker requires a real python-podcast `pyannote_known_speaker` transcript to run on `atlas.local` and populate the private `speakers` sidecar without changing producer APIs.

Internal worker endpoints for the accepted slice:

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/v1/internal/workers/heartbeat` | Record worker liveness and capabilities |
| POST | `/v1/internal/work/claim` | Claim one eligible leased transcription job |
| POST | `/v1/internal/work/{job_id}/heartbeat` | Extend a running job lease |
| POST | `/v1/internal/work/{job_id}/complete` | Persist result metadata/artifact manifest and mark succeeded |
| POST | `/v1/internal/work/{job_id}/fail` | Mark failed or requeue when attempts remain |

Remote worker leases are controlled by `studio` server time. Claiming must be SQLite-safe: use short conditional updates with affected-row checks, not row-level locks. A worker that already has active leases at its recorded/requested capacity receives no new claim. Producer retries of the same `task_ref` reconcile stale remote leases before returning an existing job: attempts that remain are requeued with the stale lease cleared, while exhausted attempts fail. Lease tokens are internal and must never be exposed through producer job APIs. Worker-uploaded artifacts use attempt-scoped prefixes such as `jobs/<job_id>/attempt-<n>/...`; the prefix and non-secret artifact-store identity returned at claim time are snapshotted on the job and used for completion validation, and the database manifest selects the winning attempt so a zombie worker cannot overwrite producer-visible objects after lease reclaim. Known-speaker jobs may be claimed only by workers or hybrid paths that advertise the required pyannote/wespeaker/reference-fetch capability; they must not silently downgrade to plain transcription. Uploaded known-speaker reference clips are rejected before remote claim until the worker contract includes private reference delivery metadata; remote jobs should use URL reference audio.

**Reviewed C13 runtime rule:** Any task step that enters local STT/TTS inference on `studio` must participate in the same host-wide lane scheduler as the HTTP API and Wyoming sidecar. Remote `atlas.local` inference is outside the `studio` host-local scheduler. Exception (D-25, 2026-10-16): the `voxhelm-remote-worker` pull worker that runs on `studio` stays unscheduled (its env leaves the scheduler disabled), so a studio-claimed batch job overlaps the scheduled inference without taking a slot.

**Primary direct consumers:** python-podcast / django-cast and future integrations that need long-running processing, including the current URL-based batch path and the planned large-input follow-on.

**Indirect or non-batch consumers:** Archive uses the synchronous STT endpoint; podcast-pipeline reaches Voxhelm indirectly through podcast-transcript.

---

### 2.3 Wyoming STT/TTS Interface

**Purpose:** Home Assistant local voice pipeline integration.

**Protocol:** Wyoming (TCP, event-driven, asyncio-based).

**Direction:** Home Assistant -> Voxhelm.

**Wyoming STT service:**
- Accepts chunked audio stream (typically 16kHz, 16-bit, mono PCM).
- Returns `Transcript` event with text.
- Must respond within interactive latency budget (< 2-3 seconds for short utterances).

**Wyoming TTS service:**
- Accepts `Synthesize` event with text and optional voice ID.
- Returns chunked audio stream.

**Auth:** None at protocol level. Security via network binding (Tailscale, local interface only).

**Workload lane:** Interactive. Must not be blocked by batch jobs.

**Reviewed C13 lane definition:**

| Lane | Traffic in scope now | Notes |
|------|----------------------|-------|
| `interactive` | Wyoming STT and Wyoming TTS only | Internal runtime classification; not exposed through `POST /v1/jobs` |
| `non-interactive` | `POST /v1/audio/transcriptions`, `POST /v1/audio/speech`, batch `transcribe`, batch `synthesize` | Internal scheduler lane. This intentionally includes sync HTTP inference even though the producer-facing job model still only exposes `lane=batch` |

**Reviewed C13 mechanism (updated by D-24, 2026-09-06):** Host-wide admission control with a small bounded slot set. All local inference on `studio` shares one scheduler gate, except the remote-pull worker process on `studio`, which stays unscheduled (D-25); the gate has one slot reserved for the interactive lane plus one non-interactive slot (both configurable, pinned `1 + 1` in production). A waiting Wyoming request jumps ahead of queued non-interactive work, but Voxhelm does not interrupt work that already holds a slot. Only separate-process backends (`whisper-cli`, WhisperKit sidecar) overlap; in-process backends keep a per-backend lock inside their process.

**Feasible guarantee on one host:** A Wyoming request is admitted immediately whenever total capacity is not exhausted, which with `1 + 1` slots means at most one non-interactive inference is running and no other interactive request holds the reserved slot. Its latency is then bounded by GPU sharing with the running non-interactive job, not by that job's remaining runtime.

**Consumers:**
- Home Assistant Assist pipeline.

---

### 2.4 Artifact Storage Interface (S3)

**Purpose:** Durable storage for transcripts, generated audio, intermediate files.

**Protocol:** S3-compatible API (RustFS in production; MinIO until the 2026-11-13 cutover).

**Direction:** Bidirectional -- Voxhelm workers write artifacts; the control plane reads them to serve to consumers. Consumers do not access artifact storage directly.

**Bucket structure (current):**

```
voxhelm/
  jobs/<job_id>/
    sample.wav
    extracted.wav
    transcript.json
    transcript.txt
    transcript.vtt
```

**Auth:** S3-compatible credentials. Used only by the Voxhelm control plane and trusted Voxhelm worker processes — never exposed to producers/consumers.

**Consumers:** Consumers retrieve artifacts through the Voxhelm HTTP API (`GET /v1/jobs/{id}/artifacts/{name}`), which proxies the download from S3. This keeps the producer/consumer security boundary narrow: producers and consumers never receive S3 credentials. Django Tasks workers on `studio` read/write directly using S3 credentials. The accepted remote-worker slice extends the same internal credential domain to trusted remote worker hosts such as `atlas.local`, which upload job-owned artifacts and report manifests back to `studio`.

`VOXHELM_TRANSCRIPTION_EXECUTION_MODE=remote_pull` requires at least one `VOXHELM_WORKER_TOKENS` entry, `VOXHELM_ARTIFACT_BACKEND=s3`, and complete S3 endpoint, credential, and bucket settings at startup. The execution mode value must be either `django_tasks` or `remote_pull`. The filesystem artifact backend is allowed for local `django_tasks` execution only; it is not a cross-host remote-worker transport.

---

### 2.5 Health / Operator API

**Purpose:** Liveness checks, basic observability, administrative controls.

**Protocol:** HTTP/1.1, JSON

**Endpoints:**

| Method | Path | Auth | Purpose |
|--------|------|------|---------|
| GET | `/v1/health` | None | Liveness probe and whether queued jobs move |
| GET/POST | `/` | Django session | Planned login page and authenticated operator transcript home |
| GET | `/v1/status` | Operator session or admin token | Deferred. Queue depth, active jobs, worker liveness remain a later operator surface |

**Response (`/v1/health`):**
```json
{
  "status": "ok",
  "queue": {"waiting": 0, "oldest_waiting_seconds": 0, "stalled_seconds": 0}
}
```

**Current scope note:** `GET /v1/health` is live. The shipped first operator UI is intentionally small: the root route is a session-authenticated login/submit/results surface with a recent-transcripts list for the authenticated operator. `GET /v1/status` remains explicitly deferred so this follow-on does not broaden into a general operator dashboard.

**Consumers:** Monitoring (nyxmon), operator tooling, operators using the transcript UI.

---

## 3. Producer/Consumer Matrix

| Consumer | Sync STT (2.1) | Batch Jobs (2.2) | Wyoming (2.3) | Artifacts (via HTTP proxy) | Health (2.5) |
|----------|:-:|:-:|:-:|:-:|:-:|
| **Archive** | yes (primary) | -- | -- | -- | -- |
| **python-podcast / django-cast** | -- | yes (primary) | -- | read (via HTTP) | -- |
| **podcast-transcript** | yes (as backend) | fallback (long files) | -- | -- | -- |
| **podcast-pipeline** | -- (indirect via podcast-transcript) | -- | -- | -- | -- |
| **Home Assistant** | -- | -- | yes (M2) | -- | -- |
| **Operator transcript UI** | yes (audio URL/upload) | yes (video URL) | -- | read (via HTTP) | yes |
| **OpenClaw** | future (M4) | future (M4) | -- | -- | -- |
| **ops tooling / nyxmon** | -- | -- | -- | -- | yes |

---

## 4. Auth Boundary Map

Voxhelm maintains producer, worker, operator/admin, and artifact credential domains. Producer and operator credentials are never valid for internal worker endpoints.

### 4.1 Producer Tokens (Job Submission)

Each producer system gets its own bearer token for submitting jobs and polling status.
Producer requests use one `Authorization` field carrying a single bearer credential.
Repeated fields and comma-joined values are refused by producer authentication and
receive the default request-body ceiling at the ASGI upload boundary.

| Producer | Example label in `VOXHELM_BEARER_TOKENS` | Scope |
|----------|--------------------------|-------|
| Archive | `archive` | Call sync STT; future batch access for its own jobs |
| python-podcast | `podcast` | Submit `transcribe` jobs; poll own job status |
| podcast-pipeline | (no direct token -- accesses Voxhelm indirectly via podcast-transcript) | N/A |
| OpenClaw | `openclaw` | Future; submit jobs, call sync API |
| Operator | (no token: signs in to the operator UI) | Submit transcriptions; see own jobs |

All tokens live in one setting, `VOXHELM_BEARER_TOKENS="archive=...,podcast=..."`. The label is the producer identity; a producer sees only its own jobs.

Archive's existing settings would be reconfigured:
- `ARCHIVE_TRANSCRIPTION_API_KEY` -> set to the token with the label `archive`
- `ARCHIVE_TRANSCRIPTION_API_BASE` -> set to `https://voxhelm.home.xn--wersdrfer-47a.de/v1` for the current private edge URL, or the direct `studio` URL when debugging

### 4.2 Internal Worker Runtime

Queued task execution is internal to the service. Producer auth and operator auth remain separate external boundaries; worker runtime credentials are implementation credentials for Voxhelm-controlled worker processes.

**Current local backend:** `django_tasks_db.backend.DatabaseBackend`

**Current settings shape:**
- `TASKS["default"]["BACKEND"] = "django_tasks_db.backend.DatabaseBackend"`

**Accepted remote transcription backend:** internal HTTP pull workers for batch transcription, configured separately from producer tokens. A setting such as `VOXHELM_TRANSCRIPTION_EXECUTION_MODE=django_tasks|remote_pull` selects whether transcription jobs are enqueued to Django Tasks or left for remote pull workers. Worker capabilities include STT backend/model support, transcript output-format support, and, for the production goal, pyannote/wespeaker known-speaker support or an explicitly documented hybrid postprocessor path. Claim responses provide the server-resolved concrete STT backend/model plus the producer-submitted requested aliases for auditability.

**Worker auth shape:** a protected worker token map such as `VOXHELM_WORKER_TOKENS="atlas=..."`. Worker tokens authorize only internal worker endpoints and are not accepted on producer APIs. The configured raw token values must not overlap with producer bearer tokens; Voxhelm rejects overlapping values at startup. `remote_pull` startup also requires at least one configured worker token so jobs cannot be accepted into an unclaimable queue.

**Worker packaging shape:** remote workers should run from the Voxhelm package as a worker-only command such as `voxhelm-remote-worker`. Adding a new machine should require only `uv tool install` or `uvx`, a Voxhelm base URL, worker id/token, artifact credentials, model/cache settings, and optional Hugging Face token; it must not require Django server setup or database credentials on the worker host.

**Model boundary:** Voxhelm keeps a producer-facing job record keyed by its own UUID. For Django Tasks jobs it stores the linked task/result id internally. For remote-pull jobs it stores internal worker assignment, lease, attempt, and heartbeat state. Consumers only see the Voxhelm job UUID and normal queued/running/succeeded/failed states.

**Remote-worker complexity trigger:** D-10 deferred custom worker registry, launch-token/worker-token handshakes, and heartbeat tables while work ran only on `studio`. Adding `atlas.local` as a trusted remote worker is the accepted trigger for introducing that internal coordination.

### 4.3 Operator / Admin Session

The operator web UI should use Django's normal session authentication on the existing private ingress, not producer bearer tokens and not a separate bespoke login subsystem.

First-slice auth model:

- standard Django login + session + CSRF
- access restricted to staff/superuser operator accounts
- deployment provisions one initial operator account for `jochen`
- no public signup, no multi-tenant account model, no browser use of producer bearer tokens
- the same operator session can gate future Django-admin-backed maintenance surfaces if needed

### 4.4 S3 Credentials

S3-compatible credentials for artifact storage. Used only by Voxhelm internally (workers and the control plane).

| Setting | Current env var |
|---------|------------------|
| Artifact backend | `VOXHELM_ARTIFACT_BACKEND` |
| Artifact root (filesystem backend only) | `VOXHELM_ARTIFACT_ROOT` |
| S3 endpoint URL | `VOXHELM_ARTIFACT_S3_ENDPOINT_URL` |
| S3 region | `VOXHELM_ARTIFACT_S3_REGION` |
| S3 access key ID | `VOXHELM_ARTIFACT_S3_ACCESS_KEY_ID` |
| S3 secret access key | `VOXHELM_ARTIFACT_S3_SECRET_ACCESS_KEY` |
| S3 bucket | `VOXHELM_ARTIFACT_BUCKET` |
| Object prefix | `VOXHELM_ARTIFACT_PREFIX` |
| Force path-style addressing | `VOXHELM_ARTIFACT_S3_FORCE_PATH_STYLE` |

Consumers do not access artifact storage directly. They retrieve artifacts through the Voxhelm HTTP API (`GET /v1/jobs/{id}/artifacts/{name}`), which proxies the download from S3. The sync endpoint returns results inline in the HTTP response body.

Producer and operator downloads compare the recorded size with size metadata from
the opened file descriptor or S3 GET. The S3 response must include a matching
nonnegative integer `ContentLength`. Missing, invalid or mismatched size metadata
closes the reader and returns HTTP 503 before any artifact bytes are sent.

### 4.5 Network Boundary

All interfaces assume Tailscale or local-network-only access:
- Bind to Tailscale IP or `127.0.0.1` by default.
- Optionally enforce allowed CIDRs (same pattern as OpsGate's `OPSGATE_ALLOWED_CIDRS`).
- Wyoming binds to a separate port, also on Tailscale/local interface only.
- `/v1/internal/*` worker endpoints must be blocked at the public Traefik/macmini edge unless explicitly exposed through a private worker-only route; worker-token auth is defense-in-depth, not the only boundary.

### 4.6 Credential Domain Isolation

```
                  +-----------------------+
                  |     Voxhelm Service    |
                  |   (Django on studio)   |
                  +-----------+-----------+
                              |
         +--------------------+------------------+
         |                    |                  |
   Producer Tokens      Operator Session   S3 credentials
   (per-consumer)       (web UI / admin)   (internal only)
         |                    |                  |
   Archive token        Django session      used by Django +
   Podcast token        + CSRF              trusted workers only
   OpenClaw token
```

---
