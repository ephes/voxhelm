# Remote Transcription Workers

**Date:** 2026-05-30  
**Status:** Accepted implementation concept. Server-side worker auth, heartbeat,
lease claim, completion/failure endpoints, and `remote_pull` dispatch mode are
implemented as of 2026-05-30. The checkout-runnable `voxhelm-remote-worker`
command is implemented as of 2026-05-31. Public PyPI publication, deployment
(LaunchDaemon workers on `atlas` and `studio`) and edge protection are done;
the production `atlas.local` proof remains pending (see `BACKLOG.md`).
**Chosen architecture:** Option B -- internal HTTP pull-worker API.  
**First worker target:** `atlas.local`.  
**Goal-complete validation:** real production python-podcast known-speaker diarized transcript executed on `atlas.local`.

## Goal

Let additional machines take long-running Voxhelm batch transcription work while `studio` remains the stable control plane and public/private HTTP entrypoint.

The first target is a two-machine setup:

- `studio`: Voxhelm API, operator UI, producer auth, job metadata, MinIO/S3 artifact storage, existing local worker fallback, Wyoming sidecar.
- `atlas.local`: remote batch transcription worker that connects outbound to Voxhelm on `studio`, claims eligible work, runs local STT plus the required diarization/known-speaker path, writes artifacts, and reports results.

Producer-facing APIs must not change. Consumers continue using:

- `POST /v1/jobs`
- `GET /v1/jobs/{id}`
- `GET /v1/jobs/{id}/artifacts/{name}`

## Non-goals for the first slice

- No remote Wyoming/interactive voice work.
- No remote synchronous `/v1/audio/transcriptions` execution.
- No generic remote shell/job runner.
- No public worker registration by untrusted machines.
- No automatic cross-host preemption of work already running.
- No mandatory remote synthesis support in the first slice.
- No broad scheduler dashboard requirement.
- No PostgreSQL migration requirement for the first slice.
- No producer-facing API changes in python-podcast/django-cast/Voxhelm.

## Accepted first-slice decisions

### Architecture

Use an internal HTTP pull-worker API:

- `studio` owns the database, producer API, job state, and authorization decisions.
- Remote workers authenticate to `studio`, heartbeat capabilities, claim leased jobs, execute work locally, and report completion/failure.
- Remote workers do not receive database credentials.
- Producer-facing job IDs, polling, and artifact download URLs remain unchanged.
- Worker token values must be distinct from producer bearer token values; startup configuration rejects overlaps so a producer credential cannot authorize worker endpoints.

### Dispatch mode

Use a remote-only queue for batch transcription when remote workers are enabled:

- `job_type=transcribe` jobs are created in Voxhelm as normal producer-visible jobs.
- When configured for remote execution, those jobs are **not** enqueued into Django Tasks.
- Remote workers claim jobs directly from the Voxhelm job table through the worker API.
- `job_type=synthesize` continues using the existing Django Tasks path.
- Existing local transcription execution can be restored by configuration, without a migration, by switching transcription dispatch back to Django Tasks.

Suggested setting shape:

```bash
VOXHELM_TRANSCRIPTION_EXECUTION_MODE="django_tasks"   # current/default safe mode
VOXHELM_TRANSCRIPTION_EXECUTION_MODE="remote_pull"   # remote-worker mode
```

`remote_pull` is valid only with worker credentials and a shared artifact
backend in the first slice. Voxhelm rejects `remote_pull` at startup unless
`VOXHELM_WORKER_TOKENS` has at least one worker token,
`VOXHELM_ARTIFACT_BACKEND="s3"`, and the S3 endpoint, credential, and bucket
settings are complete; the filesystem backend is local-only and cannot move
staged inputs or result artifacts across hosts. `VOXHELM_TRANSCRIPTION_EXECUTION_MODE`
must be either `django_tasks` or `remote_pull`. Remote worker lease, poll, and
max-attempt settings must be positive integers. URL inputs and known-speaker
reference URLs are checked against `VOXHELM_ALLOWED_URL_HOSTS` during job
submission so invalid remote jobs do not remain queued waiting for a worker to
discover them. Remote claims revalidate both URL categories before handing a
payload to a worker so stale jobs follow the current allowlist. A worker
fetches both with the batch limits (`VOXHELM_BATCH_MAX_DOWNLOAD_BYTES`,
`VOXHELM_BATCH_URL_FETCH_TIMEOUT_SECONDS` per try) and retries a transient
fetch failure inside the claimed attempt, up to
`VOXHELM_BATCH_URL_FETCH_ATTEMPTS` tries (D-30), before it fails the attempt.

Avoid mixing Django Tasks transcription and remote-pull transcription for the same job pool in the first slice. The goal is to prevent double execution, not to build a multi-scheduler fallback system immediately.

### Artifact handoff

Use B1 for the first remote-worker implementation: trusted remote workers receive MinIO/S3 credentials and post artifact manifests back to Voxhelm.

This deliberately widens the current artifact credential boundary from "only the local Voxhelm deployment on `studio`" to "Voxhelm control plane plus trusted Voxhelm worker hosts". It is acceptable for the first `atlas.local` slice because it minimizes new media proxy/upload code and lets the remote worker reuse the existing artifact-store abstraction.

Implications:

- `interface-map.md` must describe trusted remote workers as part of the internal artifact credential domain.
- MinIO credentials must be stored in protected worker environment files, not command lines or logs.
- Remote workers must only write under attempt-scoped job prefixes such as `jobs/<job_id>/attempt-<attempt>/...` or the configured `VOXHELM_ARTIFACT_PREFIX` equivalent. Do **not** write final artifacts directly to stable names like `jobs/<job_id>/transcript.json` from the worker.
- Attempt-scoped prefixes prevent a zombie worker from overwriting the winning worker's S3 objects after a lease reclaim. The database manifest chooses which attempt is producer-visible.
- Completion must validate artifact names/kinds/content types before exposing them through producer artifact URLs.

B2/B3 remain later alternatives if the credential boundary should be tightened after the first worker proves useful.

### C13 lane scheduling

The existing C13 host-wide lane scheduler is local to `studio`:

- `atlas.local` inference is outside the `studio` scheduler and does not need to acquire the `studio` lane gate.
- The `voxhelm-remote-worker` that runs on `studio` itself stays unscheduled too (D-25, 2026-10-16): its env leaves `VOXHELM_LANE_SCHEDULER_ENABLED` at `false`, so its admission calls are no-ops. Sharing the single non-interactive slot would make sync requests wait behind whole podcast jobs.
- Local Django Tasks inference on `studio` (batch `synthesize`, and batch `transcribe` when not in `remote_pull` mode) still goes through the C13 admission path.

### Diarization and known-speaker work

The implementation goal is broader than a plain-transcription worker: goal completion requires a production python-podcast known-speaker diarization job to run on `atlas.local` and produce the same private `speakers` sidecar quality expected from the existing `studio` path.

Implementation may be sliced so early infrastructure initially claims only `diarization.enabled=false` jobs, but the remote-worker effort is **not complete** until `pyannote_known_speaker` jobs are eligible and validated end-to-end.

Before implementing the known-speaker slice, choose and document one execution placement:

1. **Atlas-runs-known-speaker (preferred default).** `atlas.local` receives the Hugging Face/pyannote/wespeaker configuration and fetches contributor references, computes centroids, runs pyannote + known-speaker classification locally, uploads `transcript.speakers.json`, and posts a completion manifest. This keeps `studio` as the control plane and avoids a second hybrid job phase.
2. **Hybrid classification.** `atlas.local` runs STT and uploads canonical transcript/audio artifacts; `studio` runs the known-speaker postprocessor against the uploaded job audio and private references before final completion. This is **design-on-selection, not first-slice ready**: choosing it requires adding an explicit awaiting-postprocess state/trigger before implementation. Choose this only if private-reference access or model deployment makes Atlas-runs-known-speaker impractical.

Either approach must preserve the producer-facing `POST /v1/jobs` contract and must populate the django-cast `Transcript.speakers` sidecar through the normal production python-podcast flow.

Known-speaker remote execution widens a privacy boundary: the normalized claim payload sends contributor names/ids plus private reference descriptors from `studio` to the trusted worker. Worker logs, progress messages, and result metadata must not expose private reference URLs, ranges, candidate details beyond the intended speakers sidecar, tokens, or credentials.

Known-speaker remote eligibility requires worker capabilities for:

- `diarization.strategy=pyannote_known_speaker`;
- pyannote diarization backend and Hugging Face token access;
- `pyannote/wespeaker-voxceleb-resnet34-LM` or the requested embedding model;
- fetching source-range reference audio from hosts allowed by `VOXHELM_ALLOWED_URL_HOSTS`;
- producing the `transcript_speakers` artifact kind.

## Current constraints

Voxhelm already has a clean producer-facing batch API and a separated worker execution path, but the current runtime is local:

- `create_job_from_payload(...)` enqueues Django Tasks work immediately today.
- `django_tasks_db.backend.DatabaseBackend` currently uses the Django database as the task queue.
- The production service historically assumes the HTTP process and Django Tasks worker are on `studio`.
- SQLite is acceptable for local low-concurrency coordination, but should not become a remotely shared worker database.
- SQLite has no row-level `select_for_update()` semantics, so remote claiming must use short atomic updates and affected-row checks rather than long row locks.
- Concurrent same-`task_ref` submissions are deduplicated at the database level (partial unique constraint on `(producer, task_ref, request_fingerprint)` for non-failed jobs). Remote worker claiming must not introduce an equivalent double-claim race.

## Worker packaging and onboarding

Adding another worker machine should not require cloning private deployment logic or configuring database access. The worker should be installable and runnable as a normal Python command with only Voxhelm URL, worker credentials, artifact credentials, backend/model settings, and optional diarization secrets.

Preferred operator experience after the first implementation is a manual command
that keeps macOS awake only while the worker is running:

```bash
/usr/bin/caffeinate -i -m -s -- uvx \
  --from "voxhelm[diarization] @ git+ssh://git.example/voxhelm.git" \
  voxhelm-remote-worker \
  --env-file "$HOME/Library/Application Support/voxhelm-remote-worker/worker.env" \
  --once
```

Repository-checkout mode remains acceptable for development and is wrapped by
`just worker-once`:

```bash
/usr/bin/caffeinate -i -m -s -- uvx --from ".[diarization]" voxhelm-remote-worker \
  --env-file "$HOME/Library/Application Support/voxhelm-remote-worker/worker.env" \
  --once \
  --base-url https://voxhelm.home.xn--wersdrfer-47a.de \
  --worker-id atlas
```

The worker may still run without `--once` when an operator wants to poll until
`Ctrl-C`, but the default documented workflow should be explicit, manually
started work:

```bash
just worker-once
VOXHELM_WORKER_ENV_FILE=/path/to/worker.env just worker-once
VOXHELM_WORKER_UVX_SOURCE='voxhelm[diarization] @ git+ssh://git.example/voxhelm.git' just worker-once
```

The worker command should not require Django server setup, database settings, migrations, or access to `studio`'s SQLite database. It imports Voxhelm's shared transcription, diarization, artifact-store, and format-rendering code plus Django settings for local configuration, but runs as a worker-only process.

Minimum worker environment:

```bash
VOXHELM_WORKER_ID="atlas"
VOXHELM_WORKER_TOKEN="replace-worker-token"  # the value for this ID in VOXHELM_WORKER_TOKENS
VOXHELM_BASE_URL="https://voxhelm.home.xn--wersdrfer-47a.de"
VOXHELM_ARTIFACT_BACKEND="s3"
VOXHELM_ARTIFACT_S3_ENDPOINT_URL="https://minio.example"
VOXHELM_ARTIFACT_S3_ACCESS_KEY_ID="replace-me"
VOXHELM_ARTIFACT_S3_SECRET_ACCESS_KEY="replace-me"
VOXHELM_ARTIFACT_BUCKET="voxhelm"
VOXHELM_MODEL_CACHE_DIR="/var/lib/voxhelm-worker/models"
VOXHELM_STT_BACKEND="whispercpp"
VOXHELM_WHISPERCPP_MODEL="ggml-large-v3.bin"
VOXHELM_ALLOWED_URL_HOSTS="media.example.com"  # empty refuses every URL input
VOXHELM_DIARIZATION_BACKEND="pyannote"  # default "none": the worker claims no speaker jobs
VOXHELM_HUGGINGFACE_TOKEN="replace-me"  # required for pyannote/wespeaker jobs
```

Adding a future worker should be a repeatable ops task:

1. Install `ffmpeg` and the chosen STT backend/model.
2. Install the Voxhelm worker package with `uv tool install` or run it with `uvx`.
3. Create a protected worker env file with the settings of the minimum worker environment above. Leave out the diarization backend and Hugging Face token if the worker takes no speaker jobs.
4. Start `/usr/bin/caffeinate -i -m -s -- uvx --from ... voxhelm-remote-worker --env-file ... --once` when work should run.
5. Confirm the worker appears through heartbeat and can claim only jobs matching its advertised capabilities.

## Worker auth

Add a separate worker credential domain. Producer bearer tokens must not authorize worker endpoints.

Suggested environment shape:

```bash
VOXHELM_WORKER_TOKENS="atlas=replace-worker-token"
```

Token behavior:

- Worker requests use `Authorization: Bearer <token>`.
- After authentication, all worker-control JSON bodies share the batch submission
  envelope: at most 2 MiB encoded bytes, 128 nesting levels, an object root,
  unique member names at every level and finite numbers. Invalid/duplicate/resource
  failures return fixed HTTP 400 invalid-JSON errors before worker/lease writes;
  oversized bodies return 413. Field-specific limits below still apply.
- A token maps to exactly one configured `worker_id`, for example `atlas`.
- The request body may include `worker_id`, but the authenticated token identity wins.
- Unknown or mismatched worker IDs return `401` or `403`.
- Disabled workers cannot register heartbeat state or claim new jobs, but a
  worker that already owns an active lease may still heartbeat, complete, or
  fail that job so disabling does not strand in-flight work.
- Tokens are never returned by the API and must not appear in logs.

## Worker API

All worker endpoints are internal and should be exposed only on the private Voxhelm network/ingress. The public/private edge on `macmini`/Traefik must not route `/v1/internal/*` to Voxhelm unless it is a deliberately private worker route; block those paths at the edge in addition to requiring worker-token auth.

### `POST /v1/internal/workers/heartbeat`

Purpose: register liveness and current capabilities.

Heartbeat storage contract: `hostname` is optional and trimmed, with at most
255 Unicode characters. `concurrency` is an integer from 1 through 2147483647
(booleans are rejected); omitted or null values default to 1. `capabilities` is
an object containing finite JSON values with at most 100 nested object/array
levels (the outer object counts as level 1); `running_job_ids` is a list of strings
whose entries are trimmed and empty entries omitted. Omitted or null objects
and lists default to empty. Hostnames, JSON string values and object keys, and
running-job IDs must be valid Unicode without NUL or unpaired surrogates.
Invalid reports return HTTP 400 (`invalid_request_error`) before creating or
updating a worker, leaving liveness, capabilities and all other stored fields
unchanged. Valid multilingual text and emoji are preserved.

Request:

```json
{
  "worker_id": "atlas",
  "hostname": "atlas.local",
  "version": "0.1.0",
  "concurrency": 1,
  "capabilities": {
    "job_types": ["transcribe"],
    "backends": ["whispercpp", "mlx"],
    "models": ["ggml-large-v3.bin", "mlx-community/whisper-large-v3-mlx"],
    "output_formats": ["text", "json", "vtt", "dote", "podlove", "speakers"],
    "diarization": {
      "anonymous": true,
      "known_speaker": true,
      "embedding_models": ["pyannote/wespeaker-voxceleb-resnet34-LM"]
    }
  },
  "running_job_ids": []
}
```

Response:

```json
{
  "worker_id": "atlas",
  "enabled": true,
  "server_time": "2026-05-30T12:00:00Z",
  "poll_after_seconds": 5
}
```

### `POST /v1/internal/work/claim`

Purpose: claim one eligible job and create/extend the execution lease.

Request:

```json
{
  "worker_id": "atlas",
  "max_jobs": 1,
  "capabilities": {
    "job_types": ["transcribe"],
    "backends": ["whispercpp", "mlx"],
    "models": ["ggml-large-v3.bin", "mlx-community/whisper-large-v3-mlx"],
    "output_formats": ["text", "json", "vtt", "dote", "podlove", "speakers"],
    "diarization": {
      "anonymous": true,
      "known_speaker": true,
      "embedding_models": ["pyannote/wespeaker-voxceleb-resnet34-LM"]
    }
  }
}
```

No work response: `204 No Content`.

Claim response:

```json
{
  "job": {
    "id": "7d9b9f0b-4c0d-4d0d-9e1a-4c3f4d2f3f1a",
    "job_type": "transcribe",
    "attempt": 1,
    "lease_token": "opaque-random-token",
    "lease_expires_at": "2026-05-30T12:30:00Z",
    "backend": "whispercpp",
    "model": "ggml-large-v3.bin",
    "requested_backend": "auto",
    "requested_model": "auto",
    "language": "de",
    "input": {
      "kind": "url",
      "url": "https://media.example.com/episode.mp3"
    },
    "output": {
      "formats": ["text", "json", "vtt", "dote", "podlove"],
      "diarization": {"enabled": false}
    },
    "artifact_prefix": "jobs/7d9b9f0b-4c0d-4d0d-9e1a-4c3f4d2f3f1a/attempt-1/"
  }
}
```

For staged uploads, the claim response should include enough object-store metadata for the worker to copy the staged object into the job-owned source artifact before inference:

```json
{
  "input": {
    "kind": "upload",
    "filename": "episode.mp3",
    "content_type": "audio/mpeg",
    "size_bytes": 123456789,
    "staged_artifact": {
      "storage_backend": "s3",
      "storage_key": "staged/<upload-id>/episode.mp3"
    }
  }
}
```

Job submission must reject an `upload_id` whose stored artifact backend or non-secret store identity no longer matches the active artifact store, and producers must stage the media again after a filesystem/S3 backend, root, endpoint, or bucket rollout. Accepted upload jobs snapshot the staged object backend/key/identity into job input data so remote claims do not depend on later staged-row backend changes.

For known-speaker jobs, the claim response includes the normalized `diarization` payload from the producer request, including `enabled`, `strategy`, speaker-count hints, `known_speakers`, reference descriptors, and `known_speaker` thresholds. The worker must consume the normalized object; it must not re-derive `strategy` from `enabled`. Worker logs must not print private reference URLs or ranges. If the chosen placement is Atlas-runs-known-speaker, the worker fetches reference audio with the same allow-list and private-media rules as the current `studio` path. If the chosen placement is hybrid, the claim/complete contract must first define an awaiting-postprocess state and studio-side trigger rather than marking the job succeeded at Atlas completion.

The worker should not need database access to resolve staged uploads or known-speaker references. Uploaded known-speaker reference clips are rejected at submission in every execution mode because neither local execution nor the worker receives signed private delivery metadata for those `upload_id` references; the pre-claim check still fails jobs stored before that rejection. Known-speaker jobs use URL reference audio, usually source-range descriptors, until private reference delivery is implemented.

### `POST /v1/internal/work/{job_id}/heartbeat`

Purpose: extend a running job lease while the worker is still making progress.

Request:

```json
{
  "worker_id": "atlas",
  "lease_token": "opaque-random-token",
  "progress": {
    "phase": "transcribing",
    "message": "running whisper.cpp"
  }
}
```

Response:

```json
{
  "job_id": "7d9b9f0b-4c0d-4d0d-9e1a-4c3f4d2f3f1a",
  "lease_expires_at": "2026-05-30T12:35:00Z",
  "server_time": "2026-05-30T12:05:00Z"
}
```

### `POST /v1/internal/work/{job_id}/complete`

Purpose: atomically mark a leased job as succeeded and persist the worker-produced artifact records.

Request:

```json
{
  "worker_id": "atlas",
  "lease_token": "opaque-random-token",
  "result_text": "Plain transcript text...",
  "result_metadata": {
    "backend": "whisper.cpp",
    "model": "ggml-large-v3.bin",
    "language": "de",
    "processing_seconds": 1234.5,
    "media_duration_seconds": 11343.0,
    "covered_seconds": 11290.4
  },
  "artifacts": [
    {
      "name": "source.mp3",
      "kind": "source",
      "format": "mp3",
      "storage_backend": "s3",
      "storage_key": "jobs/7d9b9f0b-4c0d-4d0d-9e1a-4c3f4d2f3f1a/attempt-1/source.mp3",
      "content_type": "audio/mpeg",
      "size_bytes": 123456789,
      "exposed": false
    },
    {
      "name": "transcript.txt",
      "kind": "transcript_text",
      "format": "text",
      "storage_backend": "s3",
      "storage_key": "jobs/7d9b9f0b-4c0d-4d0d-9e1a-4c3f4d2f3f1a/attempt-1/transcript.txt",
      "content_type": "text/plain; charset=utf-8",
      "size_bytes": 12345,
      "exposed": true
    }
  ]
}
```

Completion rules:

- The server accepts completion only from the currently assigned worker with the current lease token.
- Completion is idempotent for the same `(job_id, lease_token)` after a successful commit: if a worker retries the same completion because the HTTP response was lost, return the already-succeeded job/manifest. The response is the job as `GET /v1/jobs/{id}` shows it, but without `result.text`: workers read at most 1 MiB. If the retry supplies a different manifest or the token no longer matches the recorded successful attempt, return a conflict.
- Completion must include a non-exposed job-owned `source` artifact under the claimed attempt prefix before `studio` accepts the result or deletes any staged upload.
- Artifact `storage_key` values must be under the claimed attempt-scoped artifact prefix.
- Each manifest object must already exist in the configured artifact store and its stored byte size must match `size_bytes`; missing or mismatched objects are rejected before `studio` marks the job succeeded.
- Artifact names must match existing Voxhelm artifact naming rules and be unique per job.
- A manifest lists at most 32 artifacts, checked before any store access. The
  per-object existence and size checks share a 30-second cumulative budget.
  The server checks the deadline before each stat and after every successful
  stat, including the final one. Individual requests use the store client's
  own timeouts. Exhausting the budget, an unreachable store or a locked database
  returns HTTP 503 without settling the job or inserting artifacts. A worker with an
  active lease retries the completion.
- Artifact names, storage keys and content types must fit their columns without
  NUL characters. The `size_bytes` value must fit a signed 64-bit integer, and
  storage keys must be unique per job after collapsing `//` and `.` path segments.
- Transcript output formats must match the job's requested `output.formats`.
- Known-speaker jobs must include the `transcript_speakers` artifact (`transcript.speakers.json`) and `result_metadata.diarization.known_speaker_summary` when the request strategy is `pyannote_known_speaker`.
- `result_metadata.diarization.exclusive_turns` and `.quality` are optional for every diarized job (README, "Diarization metadata"). A malformed field is dropped, never a reason to refuse the completion.
- `transcript_speakers` artifacts are rejected for jobs that did not request `pyannote_known_speaker`.
- The `speakers` sidecar remains private/reviewable consumer state; public DOTe/Podlove/VTT labeling behavior must stay consistent with `specs/known-speaker-diarization.md` and django-cast's review/apply policy.
- Voxhelm allowlists and type-checks worker-supplied `result_metadata` before exposing it to the producer.
  It omits empty or URL-like backend, model, language, and source-name strings.
  URL-input jobs use the server-owned job input URL as `source_url`.
  Optional timings and floating-point summary metrics accept nonnegative integers
  and floats up to the largest finite double-precision value. Voxhelm omits
  out-of-range diagnostics and can still complete the job. Server-derived source
  kind, worker, attempt, execution mode, requested model, and normalized
  diarization metadata override worker values.
- On success, the server sets `state=succeeded`, `finished_at`, `result_text`, `result_metadata`, and creates `JobArtifact` rows.
- For staged uploads, after a successful source artifact copy is recorded, `studio` deletes the staged object/row as part of completion cleanup.
- Losing attempts may leave orphaned attempt-scoped objects; `prune_job_artifacts` deletes those of a job without a profile 24 hours after it failed for good (attempts leased since 2026-12-22 UTC, D-09); if such a job succeeds in a later attempt, they stay. Profile jobs lose all their objects with their 7-day backstop.

### `POST /v1/internal/work/{job_id}/fail`

Purpose: report a worker failure before the lease expires.

Request:

```json
{
  "worker_id": "atlas",
  "lease_token": "opaque-random-token",
  "retryable": true,
  "error_detail": "whisper.cpp exited with status 1"
}
```

Failure rules:

- The server accepts heartbeat/fail only from the currently assigned worker with the current lease token hash, same as completion. A stale worker must not be able to extend or fail a reassigned job.
- If `retryable=true` and attempts remain, reset the job to `queued`, clear assignment, and store a safe server-owned retryable failure summary rather than exposing the worker's raw detail.
- The worker reports `retryable=false` for failures that every attempt repeats: HTTP 401, 403, 404, 409 and 413 from the control plane, a completion above the 2 MiB request limit (the worker writes UTF-8 and checks the size before it sends), chapter marks after the media's end, known-speaker references that contain no audio at all, an anonymous diarization that finds no speaker for the transcript (a recording without speech), and a recording longer than anonymous diarization accepts (four hours).
- If `retryable=false` or attempts are exhausted, mark the job `failed`, set a safe server-owned terminal failure summary, and release any staged upload claim so the producer can retry the same staged object until it expires.
- A locked database returns HTTP 503. The worker repeats the report after a connection failure, a timeout, HTTP 429 or 5xx, with the pauses of the completion. HTTP 409 for a repeated report means that an earlier one arrived or the lease has ended.
- The first slice can use a conservative positive maximum such as `VOXHELM_REMOTE_WORKER_MAX_ATTEMPTS=3`.

## Data model additions

Names are implementation guidance, not final migration names.

### `Worker`

A small runtime/liveness model:

- `id` / `worker_id` string, for example `atlas`
- `hostname`
- `enabled`
- `capabilities` JSON
- `concurrency` integer
- `last_seen_at`
- `running_job_ids` JSON/list
- `created_at`, `updated_at`

Token storage can remain environment-backed for the first slice; no token needs to be stored in this model.

### `Job` additions

- `execution_mode`: `django_tasks` or `remote_pull`
- `assigned_worker_id`: nullable string or FK to `Worker`
- `lease_token_hash`: nullable string
- `lease_expires_at`: nullable datetime
- `attempt_count`: integer default `0`
- `max_attempts`: integer default from settings
- `leased_artifact_prefix`: string snapshot of the attempt prefix returned in the active claim
- `leased_artifact_store`: non-secret artifact-store identity snapshot for the active claim
- `last_worker_heartbeat_at`: nullable datetime
- optional `worker_progress`: JSON for last phase/message

Indexes to consider:

- `(execution_mode, state, priority, created_at)` for queued claim scans
- `(assigned_worker_id, state)` for worker visibility
- `(lease_expires_at)` for stale lease cleanup/reclaim

## Claim semantics

Claiming must be SQLite-safe and short-lived.

Server-side algorithm shape:

1. Find an ordered candidate set with `execution_mode=remote_pull`, eligible type/capabilities, and either:
   - `state=queued`, or
   - `state=running` with `lease_expires_at <= now` and `attempt_count < max_attempts`.
   The candidate scan is bounded (see "Bounded remote claim scans" below). URL revalidation, stale pre-claim failure, and capability filtering happen before taking the worker write lock; the write transaction samples the admission clock after acquiring the worker write lock, rechecks capacity and claimability at that instant, and issues a full lease from that instant. Fair sharing only yields to fresh peers whose advertised capabilities can execute at least one current candidate, using the same capability checks as claim selection.
   If the authenticated worker already has active leased jobs at the lower of
   its recorded concurrency and requested `max_jobs`, return no claim instead
   of handing out another lease.
2. For each candidate, attempt a single conditional `UPDATE` that sets:
   - `state=running`
   - `assigned_worker_id=<authenticated worker>`
   - `lease_token_hash=hash(new_token)`
   - `lease_expires_at=now + lease_seconds`
   - `attempt_count=attempt_count + 1`
   - `leased_artifact_prefix` set to the attempt-scoped artifact prefix returned in the claim
   - `leased_artifact_store` set to the current non-secret artifact-store identity
   - `started_at=COALESCE(started_at, now)`
   - `last_worker_heartbeat_at=now`
3. The `WHERE` clause must restate the claim conditions so a concurrent claimant loses cleanly.
4. Treat affected row count `0` as a lost race and try the next candidate. When every candidate is lost, rescan once more at most (two scans per poll), then return no claim.
5. Return the new opaque lease token only once, in the successful claim response.

All lease and heartbeat comparisons use `studio` server time. Worker-supplied
timestamps are informational only. Heartbeats and new settlements require
`lease_expires_at > now`. Reclaim and expiry reconciliation are eligible at
`lease_expires_at <= now`.

Producer retries with the same `task_ref` also reconcile stale remote leases before returning an existing job. An expired lease with attempts remaining moves back to `queued` with the stale worker assignment and lease token cleared, so the next worker poll can reclaim it. An expired final attempt is marked `failed` and releases any staged upload
claim in the same write transaction. A failure during the transition leaves
the expired attempt and its claim available for reconciliation on a later
request.

Completion validates artifact manifests against the leased prefix and artifact-store snapshots, not the process's current artifact settings, so an in-flight worker can finish after an artifact prefix, filesystem-root, endpoint, or bucket rollout when the old store remains reachable. Object-store existence and size checks run before the short settlement transaction; the transaction rechecks the lease and manifest shape without waiting on MinIO/S3.
Committed `JobArtifact` rows also persist the winning non-secret store identity so producer artifact downloads keep reading from the store that accepted the completion manifest.

## Worker execution loop

Worker-control JSON parsing treats integer digit limits and excessive nesting as
invalid JSON, raising the same fixed WorkerError as malformed syntax. No response
body is included in the diagnostic; response byte and elapsed budgets still apply.

The first worker command should be a simple long-running loop:

1. Send worker heartbeat.
2. Claim at most one job.
3. If no job is available, sleep `poll_after_seconds` and repeat.
4. Materialize input:
   - URL input: `studio` validates allowed hosts at submission/claim time, fails stale expired claims that no longer pass revalidation, and the worker re-validates the claim-provided URL against the same allow-list before downloading. A worker must reject URLs that fail its local allow-list rather than trusting arbitrary claim payloads.
   - Upload input: download/copy the staged object from MinIO using claim-provided storage metadata.
5. Store the job-owned source artifact under the attempt-scoped job artifact prefix.
6. If source is video, extract audio locally and store an `extracted_audio` artifact.
7. Run STT locally using the configured backend/model.
8. If the job requests anonymous diarization or `pyannote_known_speaker`, run the chosen diarization/known-speaker placement:
  - Atlas-runs-known-speaker: run pyannote, fetch URL reference audio, compute embeddings/centroids, classify segments, and build the `speakers` sidecar locally.
   - Hybrid: upload required transcript/audio artifacts and let `studio` run the known-speaker postprocessor before producer-visible completion.
9. Render requested transcript artifacts locally using the same Voxhelm format functions.
10. Upload artifacts to MinIO/S3 under the attempt-scoped prefix returned by the claim response.
11. POST completion manifest.
12. Clean local temporary files.
13. Repeat.

The worker should heartbeat the leased job periodically while downloading, extracting, transcribing, rendering, and uploading. A reasonable first default is every 60 seconds with a lease duration of 30 minutes; long jobs rely on heartbeat extension rather than an enormous static lease.

## Capability matching

First-slice claim eligibility:

- `job_type` must be `transcribe`.
- `execution_mode` must be `remote_pull`.
- `state` must be `queued` or stale `running` with attempts remaining.
- requested transcript output formats must be included in the worker's advertised `output_formats` capability.
- requested `model`/`backend` must be compatible with worker capabilities:
  - `auto`, `whisper-1`, and `gpt-4o-mini-transcribe` match workers advertising the configured default backend/model;
  - explicit concrete models require exact advertised support or a server-owned alias map;
  - `whisperkit` should not match unless the worker explicitly advertises it.
- successful claims return the server-resolved concrete `backend` and `model`; the producer-submitted aliases remain available as `requested_backend` and `requested_model`.
- `diarization.enabled=false` or omitted can match a plain transcription-capable worker.
- `diarization.strategy=pyannote` requires anonymous diarization capability.
- `diarization.strategy=pyannote_known_speaker` requires known-speaker capability, the requested embedding model, reference-fetch support, and `transcript_speakers` artifact support.
- If no worker advertises the required diarization/known-speaker capability, the job must remain queued or fail clearly according to the chosen operator policy; it must not silently run as plain transcription.

Priority order should follow current job priority semantics: high before normal before low, then oldest first inside each priority.

## Status and serialization

Producer-visible `GET /v1/jobs/{id}` should not expose lease tokens or worker credentials.

It may include minimal worker metadata in `result.metadata` after completion, for example:

```json
{
  "worker_id": "atlas",
  "attempt": 1,
  "execution_mode": "remote_pull"
}
```

Queued/running/succeeded/failed semantics should remain compatible with existing consumers.

## Operational starter plan for `atlas.local`

Before implementation/deployment, validate manually:

- `atlas.local` can install/run the worker through the documented `uv tool install`, `uvx`, or checkout-based `uv run` path.
- `atlas.local` can reach Voxhelm on `studio` over the private network.
- `atlas.local` can reach MinIO/S3.
- `ffmpeg` is installed and matches Voxhelm expectations.
- at least one STT backend works locally on `atlas.local`:
  - `whisper.cpp` with the configured model, or
  - `mlx-whisper` with the configured model.
- pyannote and `pyannote/wespeaker-voxceleb-resnet34-LM` work locally on `atlas.local`, or the hybrid postprocessor path is explicitly chosen and implemented.
- `VOXHELM_ALLOWED_URL_HOSTS` / worker equivalent includes the CloudFront media host used for production source-range references.
- model cache paths are explicit and not assumed to match `studio`.
- protected worker env file contains worker token, MinIO credentials, and any required Hugging Face token/model-cache settings.
- manual worker start/stop flow is clear, including when to use `--once` versus manual polling.
- logs are local to `atlas.local` but contain Voxhelm job IDs and worker ID for correlation.

## Backlog chunks

### RW-1: Spec normalization and migration plan

- Update `interface-map.md` and `decision-log.md` with Option B as accepted.
- Document trusted remote workers as part of the internal MinIO credential domain.
- Add implementation ticket boundaries for model migrations, API endpoints, worker command, and deployment.

### RW-2: `atlas.local` capability smoke test

- Verify network reachability to `studio` and MinIO.
- Verify local STT backend and model availability.
- Record speed/quality baseline on one representative short and one representative long file.

### RW-3: Worker auth, heartbeat, and claim contract

- Add worker token parsing/auth.
- Add `Worker` persistence/liveness.
- Add claim, lease heartbeat, complete, and fail endpoints.
- Add SQLite-safe atomic job claim with lease and retry semantics.
- Keep endpoints private and non-producer-facing.

### RW-4: Remote transcription worker command and packaging

- Implemented for repository checkouts: `voxhelm-remote-worker` heartbeats, claims one job at a time, materializes URL/staged-upload input, runs STT plus anonymous or Atlas-runs-known-speaker diarization, uploads source/transcript/sidecar artifacts, and reports completion/failure.
- Packaging done: `voxhelm` is published to public PyPI, and the ops-deploy `voxhelm_remote_worker` service installs a pinned Git commit with `uv tool install` on `atlas` and `studio`. The README documents the manual `uvx`/`caffeinate` run, from a checkout or from the published package, with an owner-only (`chmod 600`) env file.
- Worker startup configuration stays in env file / CLI options for Voxhelm base URL, worker id/token, artifact credentials, model cache, backend/model, and optional Hugging Face token.
- Default to one concurrent job per worker.
- Include structured logs with worker ID and Voxhelm job ID.

### RW-5: Remote known-speaker diarization

- Choose Atlas-runs-known-speaker or hybrid classification and document the choice.
- Support `pyannote_known_speaker` job payloads from django-cast/python-podcast without producer API changes.
- Ensure reference audio fetching, pyannote/wespeaker model access, `transcript.speakers.json`, and `result_metadata.diarization` match the existing `studio` behavior.
- Validate quality against `python-podcast/docs/known-speaker-runbook.rst` and `evals/known_speaker_results.md`.

### RW-6: Remote dispatch mode

- Add `VOXHELM_TRANSCRIPTION_EXECUTION_MODE` or equivalent.
- In `remote_pull` mode, create transcribe jobs without enqueuing Django Tasks.
- Keep synthesis and local fallback behavior unchanged.
- Ensure `serialize_job`/state reconciliation does not require `django_task_id` for remote-pull jobs.

### RW-7: Deployment and operations

- Add deployment variables for worker token, Voxhelm base URL, artifact access, model cache, backend selection, lease durations, max attempts, concurrency, Hugging Face token, and allowed reference URL hosts.
- Add a repeatable new-worker onboarding recipe using `uv tool install`/`uvx`, a protected env file, and `caffeinate` on macOS.
- Add a documented manual `atlas.local` worker command that an operator can start and stop directly.
- Add minimal operator/log visibility for queued/running/worker-stale states if logs are not sufficient.

## Acceptance criteria for the first deployed goal

- A production python-podcast episode transcript is generated through the normal Wagtail/django-cast "Generate transcript" flow, which submits to Voxhelm on `studio` using the unchanged producer-facing `POST /v1/jobs` API.
- The Voxhelm job is claimed and executed by `atlas.local` (`worker_id=atlas` in job metadata/log evidence), not by the local `studio` Django Tasks transcription worker.
- The job requests `pyannote_known_speaker` and produces proper known-speaker diarization:
  - private `transcript.speakers.json` / django-cast `Transcript.speakers` sidecar populated;
  - known Johannes passage attributed;
  - quality meets `python-podcast/docs/known-speaker-runbook.rst` bar (`>=90%` segment top-1 on the gold-set passages, with uncertain segments treated according to the runbook policy).
- Result artifacts remain available through Voxhelm's existing `GET /v1/jobs/{id}/artifacts/{name}` endpoint.
- Evidence is captured: Voxhelm job id, worker log/metadata proving Atlas execution, diarized result/quality score, and proof the submission came through python-podcast production rather than a hand-crafted job or dev harness.
- Remote-pull transcription jobs are not also executed by the Django Tasks transcription worker.
- If `atlas.local` dies mid-job, the job becomes claimable again after the lease expires or fails clearly after bounded attempts.
- `studio` and `atlas.local` do not execute the same job concurrently.
- The worker never needs database credentials.
- Adding another machine is documented and repeatable with `uv tool install`/`uvx` plus Voxhelm URL and credentials; no Django server/database setup is required on the worker host.
- Existing local `studio` transcription operation can be restored by configuration if the remote worker is disabled.

Fair-share admission groups active and recent load counts for compatible fresh
peers in one Job query, preserving strict active-lease expiry and inclusive
freshness/recent-load window boundaries.

### Process-level ownership regression contracts

`uv run pytest tests/test_remote_process_contracts.py` uses spawned processes,
independent connections to an isolated file-backed SQLite database, and synthetic
filesystem artifacts. It verifies same-worker concurrency=1 admission, durable
attempt prefixes, progress after settlement, and full lease issuance after a real
writer wait exceeding the configured lease. Completion versus retryable/terminal
failure is exercised in both lock-acquisition orders: the winner owns the complete
result and manifest, replaced-object cleanup follows only committed completion,
and the losing old lease cannot change a subsequent attempt. Child database
errors fail the oracle as well as excess leases; no model download or inference
runtime is involved. These are coverage contracts for the existing locks.

Counterfactual lock-removal cases run with these tests as sensitivity checks.
Both participants must reach the ownership oracle before the expected failure;
setup errors or timeouts do not count as detecting the missing lock.

### Cleanup recovery regression contracts

`uv run pytest tests/test_remote_recovery_contracts.py` kills a spawned cleanup
process after confirmed object deletion and before database commit, for both an
attempt prefix and a claimed staged input. Reopening and pruning must converge,
including healthy independent candidates, without deleting a referenced canary.
A separate complete/cleanup-failure/reopen/identical-retry journey preserves one
committed result, manifest identities, input metadata and finish time, refuses
changed metadata, and eventually removes only the owned staged input. Sensitivity
checks remove reference protection, skip missing-object ownership cleanup, or
bypass the idempotent-completion branch; each must fail its named oracle.

### Bounded remote claim scans

Each claim request first reconciles up to 16 expired final attempts, ordered by
lease expiry and job ID. It then scans for runnable work even if expired final
attempts remain. Later polls continue to drain the backlog. A second scan after
a lost claim race uses the same request's reconciliation window.

`Worker.claim_scan_cursor` stores the worker's current sweep: the
(priority rank, `created_at`, job ID) of the last job the sweep rejected before
its first eligible candidate, the time the sweep started (minus a 60-second
grace for writers that stamp `updated_at` before waiting for the SQLite write
lock; a slower writer is found when the sweep wraps), and a fingerprint of the worker's advertised
capabilities. Each scan hydrates at most 100 claimable jobs after the cursor (or
from the top), collects at most ten eligible candidates, and never advances the
cursor past an eligible job, including on capacity or fairness refusal.

Priority correctness: before resuming, one existence query looks for claimable
jobs at or before the cursor with `updated_at` or `lease_expires_at` at or after
the sweep start (creation, requeue and every other state write stamp
`updated_at`; an expired lease turns claimable at `lease_expires_at` without a
write). Any hit restarts the sweep from the top, so a new or returning
higher-priority job is never hidden behind the cursor (the trade-off the parked
`r81-v2-bounded-claims` head/continuation design left open). The sweep also
restarts on a capabilities change, when the continuation is empty (wrapping
within the same poll), and when a scan reaches the end without an eligible job.
There is no age limit, so a quiet queue of any size is swept to its end; changes
no row timestamp records (such as server configuration) are seen after one full
sweep. A malformed cursor, or one whose sweep start lies in the future, is
ignored. Cost per poll: one cursor read, one existence query, at most 100
hydrated jobs per scan and at most two scans, and a cursor write outside the
claim transaction only when the cursor changed. Only hydration and validation are
bounded; the database still evaluates and orders the claimable set. While
claimable-job changes at or before the cursor keep arriving faster than a sweep
takes, scans favour the head of the queue (priority first) and reach the tail
once changes pause.
