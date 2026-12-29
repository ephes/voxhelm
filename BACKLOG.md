# Voxhelm Backlog

## Batch and maintenance boundaries (2026-11-14)

- [x] Bound and strictly decode batch/worker JSON before state changes, keep
  backend failures private, and provision operator credentials atomically.
- [x] Fence shared retention continuation by generation, bind window model
  identity to a checked opened generation, and handle concurrent poll deletion.
- Regression coverage uses synthetic HTTP requests, model bytes and independent
  SQLite processes; no model download, inference or production media is needed.

## Remote transcription workers / `atlas.local`

Concept added on 2026-05-30: [`specs/remote-transcription-workers.md`](specs/remote-transcription-workers.md).
Option B is deployed: `studio` remains the Voxhelm control plane, and `atlas.local` connects
outbound over an internal HTTP pull-worker API to claim leased batch transcription jobs, run local STT, upload
artifacts, and report results without changing producer-facing APIs. The implementation uses a remote-only
transcription queue and accepts manifests for artifacts uploaded by trusted workers to RustFS (S3). Goal completion requires a real
production python-podcast known-speaker diarized transcript to execute on `atlas.local`.
Server-side control-plane endpoints and remote dispatch mode are implemented as
of 2026-05-30, and the checkout-runnable `voxhelm-remote-worker` command is
implemented as of 2026-05-31. Public PyPI publication, deployment (LaunchDaemon
workers on `atlas` and `studio`) and edge protection are done; the production
proof below remains open.

### Implementation backlog

- [x] Normalize the accepted Option B design into `specs/interface-map.md` and keep D-23 in sync.
- [x] Add worker auth and liveness:
  - worker token map, e.g. `VOXHELM_WORKER_TOKENS="atlas=..."`;
  - `Worker` runtime/liveness model;
  - `POST /v1/internal/workers/heartbeat`.
- [x] Add remote-pull job state:
  - `execution_mode`, `assigned_worker_id`, `lease_token_hash`, `lease_expires_at`, `attempt_count`,
    `max_attempts`, `last_worker_heartbeat_at`;
  - SQLite-safe conditional claim update with affected-row check;
  - attempt-scoped artifact prefixes such as `jobs/<job_id>/attempt-<n>/` to prevent zombie-worker S3 overwrites;
  - all lease decisions use `studio` server time.
- [x] Add worker endpoints:
  - `POST /v1/internal/work/claim`;
  - `POST /v1/internal/work/{job_id}/heartbeat`;
  - `POST /v1/internal/work/{job_id}/complete` with same-token idempotent retry after successful completion;
  - `POST /v1/internal/work/{job_id}/fail`;
  - heartbeat/fail/complete all verify assigned worker plus lease token hash.
- [x] Add `VOXHELM_TRANSCRIPTION_EXECUTION_MODE=django_tasks|remote_pull`; in `remote_pull` mode, transcribe jobs
  are not enqueued to Django Tasks, startup requires complete shared S3 artifact settings, URL jobs are
  allowlist-checked before queueing, and remote lease/poll/attempt settings must be positive.
- [x] Add deployment/edge protection: block `/v1/internal/*` on public Traefik/macmini routes unless explicitly exposed on a private worker route.
  Done in ops-library `10a448ed` (`voxhelm_ingress_deploy` router `voxhelm-internal-api` blocks the path unless
  `voxhelm_ingress_internal_api_enabled`) and ops-control `12197e52` (`playbooks/deploy-voxhelm.yml` keeps it `false`).
- [x] Add easy worker packaging/onboarding:
  - [x] expose a checkout-runnable `voxhelm-remote-worker` command;
  - [x] support checkout-based `uv run`;
  - [x] require only Voxhelm base URL, worker id/token, artifact credentials, model/cache settings, and optional HF token;
  - [x] publish/install/run paths with `uv tool install` or `uvx` from public PyPI; `voxhelm` is on PyPI (`868e7ee`),
    and the ops-library `voxhelm_remote_worker_deploy` role (`10a448ed`) installs a pinned release with
    `uv tool install` from `https://pypi.org/simple`;
  - [x] document a repeatable new-machine setup with local protected env file and manual `uvx`/`caffeinate` execution
    (README "Run a manual worker": `0198329` for the checkout command, plus the PyPI-source command and the
    `chmod 600` env file step added with this backlog sync).
- [x] Add the `atlas.local` worker command/process:
  - [x] claim one job at a time;
  - [x] materialize URL or staged-upload input;
  - [x] store source/extracted artifacts in S3 storage under attempt-scoped prefixes;
  - [x] run local STT;
  - [x] render requested transcript formats;
  - [x] upload artifacts and post completion manifest;
  - [x] install and supervise the process on `atlas.local`: LaunchDaemon `de.wersdoerfer.voxhelm-remote-worker` from
    ops-library `voxhelm_remote_worker_deploy` (`10a448ed`), deployed by ops-control
    `playbooks/deploy-voxhelm-remote-worker.yml` (`12197e52`, default target `atlas`).
- [ ] Add remote known-speaker diarization support:
  - [x] choose Atlas-runs-known-speaker and document the choice;
  - [x] support `pyannote_known_speaker` payloads from django-cast/python-podcast;
  - [x] treat private known-speaker reference descriptors as trusted worker-only data and keep them out of logs;
  - [x] ensure `transcript.speakers.json` and `result_metadata.diarization` match existing studio behavior in the worker contract;
  - [ ] validate against `python-podcast/docs/known-speaker-runbook.rst` and `evals/known_speaker_results.md`.
- [x] Give batch and remote URL fetches their own elapsed budget and retry transient fetch failures inside one
  attempt (D-30, 2026-10-17): `VOXHELM_BATCH_URL_FETCH_TIMEOUT_SECONDS` (600 s per try) and
  `VOXHELM_BATCH_URL_FETCH_ATTEMPTS` (3 tries); sync URL inputs keep the 60 s budget and one try.
- [ ] Decide whether a fetch failure that survives the in-attempt retries should still count against
  `max_attempts` (needs a failure category in `POST /v1/internal/work/{job_id}/fail`; D-30 option B).
- [x] Keep claim eligibility bounded by advertised capabilities: `job_type=transcribe`, batch only, and
  known-speaker jobs only when the worker/hybrid path advertises the required pyannote/wespeaker/reference support.
- [x] Lane scheduler and pull workers: decided in D-25 that the remote-pull workers (`atlas` and the one on
  `studio`) stay unscheduled; their admission calls are no-ops because the worker env leaves the scheduler
  disabled. A future local Django Tasks STT path on `studio` would still go through the scheduler.
- [ ] Prove the goal with a real production python-podcast Generate Transcript run that is claimed by `atlas.local`,
  populates the django-cast `Transcript.speakers` sidecar, clears the known-speaker quality bar, and leaves artifacts
  retrievable through normal Voxhelm job artifact URLs.

### Atlas worker qualification

Atlas completed pyinfra worker qualification on 2026-11-08. The original RW-2
checklist in [the worker design](specs/remote-transcription-workers.md) predates
the deployed worker API. The supervised LaunchDaemon and log locations are
documented in [ops-control’s worker runbook](https://github.com/ephes/ops-control/blob/main/docs/VOXHELM.md#remote-worker-operations).
The python-podcast known-speaker validation remains open above.

## C13 follow-up: bounded inference slots (D-24)

Spec: `specs/2026-09-06_bounded_inference_slots.md`.

- [x] Design note and D-24 reviewed (three Codex GPT-6 Astra planning rounds).
- [x] Scheduler slots, per-holder recovery, legacy `holder.json` accounting, per-backend locks, `whisper-cli`
  termination on client disconnect, config knobs, tests.
- [x] ops-library `voxhelm_deploy` vars and ops-control pins (`1 + 1`).
- [x] Deploy to `studio` and record the live measurement (interactive latency with and without a concurrent
  long job, peak memory, long job completion, disconnect check) in the spec (2026-09-06).
- [x] Follow-up: should the `voxhelm-remote-worker` process on `studio` take a non-interactive slot? No (D-25):
  sharing the single slot would make Daybook voice memos wait behind whole podcast jobs during a bulk run.

## Wyoming input limits

- [x] B07: bind chunks to supported AudioStart geometry (8–192 kHz, 1/2/4-byte samples, mono/stereo)
  and whole frames, preflight the cumulative converted frame budget, and reset resampler history
  at Transcribe/AudioStart.
- [x] B08–B10: clean up synthesis output that finishes after cancellation, abort non-reading clients after a
  30-second write deadline, cap open connections and pre-thread inference admission
  (`VOXHELM_WYOMING_MAX_CONNECTIONS`, `VOXHELM_WYOMING_MAX_INFERENCE_THREADS`), redact failure diagnostics, and
  cancel/close all handlers on server stop or cancellation.
- [x] Expose `VOXHELM_WYOMING_MAX_CONNECTIONS` / `VOXHELM_WYOMING_MAX_INFERENCE_THREADS` in the
  deploy role: ops-deploy `bc43a1f` (successor of the archived ops-library role) renders
  `voxhelm_wyoming_max_connections` / `voxhelm_wyoming_max_inference_threads` when set; unset keeps the app
  default. Settable from the `macstudio` host vars since ops-control `8c39266`.
- [x] Validate consumed typed event fields before state changes/inference and close malformed clients.
- [x] Bound complete event reads (header and both bodies) by one 30-second elapsed deadline.
- [x] Cap buffered Wyoming STT audio with `VOXHELM_WYOMING_STT_MAX_AUDIO_SECONDS` (default 120 s, checked on the
  converted 16 kHz mono buffer) and answer `audio_too_long`, then close the connection.
- [x] Apply `VOXHELM_TTS_MAX_INPUT_CHARS` to Wyoming `Synthesize` and answer `text_too_long`, then close the
  connection.
- [x] Document that the unauthenticated Wyoming port is for the LAN / Home Assistant only.
- [x] Optionally make the ops-library `voxhelm_deploy` Wyoming bind host configurable (still `0.0.0.0`), and expose
  `VOXHELM_WYOMING_STT_MAX_AUDIO_SECONDS` there if a non-default cap is needed. The bind host is the role variable
  `voxhelm_wyoming_stt_host` (default `0.0.0.0`, since ops-library `d7b45a39`); the cap is
  `voxhelm_wyoming_stt_max_audio_seconds` (ops-library `7f100c93`).
- [x] Bound the size of a single Wyoming event: the sidecar reads events through its own reader, refuses a declared
  `data_length` / `payload_length` over `VOXHELM_WYOMING_MAX_EVENT_DATA_BYTES` /
  `VOXHELM_WYOMING_MAX_EVENT_PAYLOAD_BYTES` (`event_too_large`) or a malformed one (`invalid_event`) before reading
  the body, then closes the connection. The requirement is narrowed to `wyoming>=1.8.0,<1.9` and a test asserts 1.8.0, because the reader replaces library
  internals.
- [x] Expose `VOXHELM_WYOMING_MAX_EVENT_DATA_BYTES` and `VOXHELM_WYOMING_MAX_EVENT_PAYLOAD_BYTES` in the deploy
  role: ops-deploy `bc43a1f` renders `voxhelm_wyoming_max_event_data_bytes` /
  `voxhelm_wyoming_max_event_payload_bytes` when set; an unset payload limit stays derived from the audio cap.

## Operator UI hardening

- [x] Closed 2026-10-06: send `X-Frame-Options: DENY` (`XFrameOptionsMiddleware`); mark session and CSRF cookies
  `Secure` unless `DJANGO_DEBUG` (override `VOXHELM_SECURE_COOKIES`); throttle failed operator logins per client
  address and per username (`VOXHELM_LOGIN_MAX_FAILURES`, `VOXHELM_LOGIN_LOCKOUT_SECONDS`, HTTP 429); fail startup
  with `ImproperlyConfigured` when `DJANGO_SECRET_KEY` is missing outside `DJANGO_DEBUG`. Tests and mypy use
  `tests/settings.py` with a test-only key; the remote worker defaults the key to a fixed local value.
- [x] Deploy follow-up: redeploy voxhelm on studio. Closed 2026-12-09: Studio's control plane runs `f7832b5`
  (contains the hardening) since 2026-12-09 18:23 UTC, deployed with ops-control `8376c333`; the operator page renders
  its login form through the macmini HTTPS ingress (record: ops-meta `f51fec2`,
  `reviews/ops-control-history/deployments/2026-12-09-voxhelm-django-5.2.20.md`). The ops-deploy role (`bc43a1f`)
  renders none of `VOXHELM_SECURE_COOKIES` and the login throttle settings, so Studio runs the app defaults; no role
  option is needed for them.

## Speaker diarization deployment and consumer follow-through

Status as of 2026-05-27: first Voxhelm diarization output slice is implemented and locally smoke-tested. A
3-minute clip from `pp_67` completed successfully with generic `Speaker 1` / `Speaker 2` labels in verbose JSON,
DOTe, and Podlove. Full-episode research on representative Python Podcast audio showed that anonymous pyannote
diarization with speaker-count hints can still merge a real speaker into another cluster, so generic diarization
should be treated as a fallback/debug signal for known-speaker podcasts. Known-speaker voiceprint experiments with
clean contributor reference material are the preferred follow-up direction.

### Voxhelm repo

- [x] Bound German numeric normalization per token: at most 64 integer/fractional
  digits; preserve longer numbers literally, with synthetic Kokoro regression coverage.
- [x] Remove the German cardinal-label sentinel collision: render dots directly
  and preserve literal marker text alongside ordinary cardinal/ordinal fixtures.
- [x] Preserve backend-provided speaker turns through sanitization: speaker
  identity changes split repeat runs; mocked backend-to-format regressions cover
  labeled and unlabeled boundaries, same-speaker loops and timed output.
- [x] Narrow Amara credit detection to whole observed attributions; preserve
  predicates and unknown phrasing through the public sanitizer and all formats.
- [x] Clean up and commit the diarization implementation, including pyannote 4 `DiarizeOutput` unwrapping
  (`58f8154`: `transcriptions/diarization.extract_pyannote_annotation`, tests in `tests/test_diarization.py`).
- [x] Resolve the pending `jobs` migration check:
  - `uv run python manage.py makemigrations --check --dry-run` reports "No changes detected" (verified 2026-10-06).
- [x] Gate migration drift locally instead of checking it by hand. Closed 2026-11-17: `just check` runs `just check-migrations` (`makemigrations --check --dry-run` under `tests.settings`); `tests/test_migration_gate.py` asserts no pending migrations and keeps the recipe wired into `just check`. Verified red with a temporary model field, green after reverting it.
- [x] Close the pre-existing batch job idempotency race: concurrent submissions with the same `task_ref` and normalized payload can both miss the dedup query and create duplicate jobs. Closed 2026-10-06 with a `Job.request_fingerprint` (SHA-256 of the normalized result-affecting request fields) and a partial unique constraint on `(producer, task_ref, request_fingerprint)` for non-failed jobs; a losing concurrent insert rolls back and returns the winning job. Migration `jobs.0008` backfills fingerprints and leaves any legacy duplicates unfingerprinted.
- [x] Stop URL fetches from following redirects past the host allowlist (SSRF). Closed 2026-10-06: `jobs.media.fetch_allowed_url_to_tempfile` is the one fetcher for sync, batch, operator UI and remote workers; it re-validates every redirect hop (scheme + allowlist, max 5 hops), pins each connection to a validated resolved IP (link-local/metadata/multicast/reserved always refused; other non-public IPs only for `VOXHELM_PRIVATE_URL_HOSTS` or trusted HTTP hosts) and ignores proxy env vars.
- [x] Stop TTS temp files leaking when synthesis fails. Closed 2026-10-06: the Piper backend (`PiperBackend.synthesize`) and the Kokoro WAV writer (`synthesis.kokoro._write_wav`) now delete their `NamedTemporaryFile(delete=False)` WAV before re-raising when synthesis, writing or the read-back fails, and `export_audio` deletes its conversion target when ffmpeg cannot be started (e.g. a missing binary). On success the WAV is still handed to the caller (`SynthesisResult.audio_path`), which removes it as before.
- [x] Deploy follow-up for the SSRF fix: add `VOXHELM_PRIVATE_URL_HOSTS` to the ops-library `voxhelm_deploy` and `voxhelm_remote_worker_deploy` env templates and list the tailnet-resolving allowlisted hosts (`s3.home.xn--wersdrfer-47a.de`, `macmini.tailde2ec.ts.net`) before deploying, otherwise those fetches are refused as non-public.
  Done in ops-library `7f100c93` (`voxhelm_private_url_hosts`) and `ea7dff75` (`voxhelm_remote_worker_private_url_hosts`);
  ops-control `39e035c0` and `a5f350c7` list `s3.home.xn--wersdrfer-47a.de` for both. On the control plane
  `macmini.tailde2ec.ts.net` is in `voxhelm_trusted_http_hosts`, which also admits non-public addresses.
- [ ] Check whether remote workers need `macmini.tailde2ec.ts.net` as a private URL host. Still open on
  ops-control `34cb5a62` (origin/main, 2026-12-09): `files/mac-apps/playbook-literals.json` lists the host in
  `voxhelm_remote_worker_allowed_url_hosts` but only `s3.home…` and `rustfs.home…` in
  `voxhelm_remote_worker_private_url_hosts`, and the ops-deploy worker env renders no `VOXHELM_TRUSTED_HTTP_HOSTS`.
  The worker fetches claim URLs itself (`jobs/worker_claim.py`, `download_allowed_media`), so a plain-HTTP
  macmini URL (trusted on the control plane) fails its scheme check and an HTTPS one that resolves to a tailnet
  address fails the private-address check. Decide in ops-control: drop the host from the worker allowlist, or add it
  to the worker's private (HTTPS) or trusted HTTP hosts.
- [ ] Keep `pyannote.audio` behind the optional `diarization` extra and verify fresh install with:
  - `uv sync --extra diarization`
- [ ] Decide whether the current pyannote/torchcodec warning is acceptable in production logs. Voxhelm avoids torchcodec decoding by passing ffmpeg-decoded waveform data to pyannote, but pyannote still emits the import-time warning.
- [x] Apply the D-09 retention policy to job intermediates. Closed 2026-10-06: `manage.py prune_job_artifacts [--dry-run]` deletes non-exposed `source` artifacts of terminal jobs older than `VOXHELM_SOURCE_ARTIFACT_RETENTION_SECONDS` (default 24 h) and `extracted_audio` of terminal jobs (object first, then row; missing objects tolerated; failures keep the row and exit non-zero). Remote completions queue replaced `source`/`extracted_audio` objects (`PendingArtifactDeletion`, migration `jobs.0009`) and delete them instead of orphaning them; failed deletions are retried by the command. Transcript, speaker and speech artifacts are never pruned.
- [x] Apply the D-09 90-day job metadata retention. Closed 2026-10-06: after pruning artifacts, `manage.py prune_job_artifacts [--dry-run]` deletes `Job` rows of terminal jobs that finished more than `VOXHELM_JOB_METADATA_RETENTION_SECONDS` ago (default 90 days, `0` disables) and own no artifact row, queued `PendingArtifactDeletion` or claimed staged upload; eligibility is re-checked per batch under the write lock. No migration needed.
- [ ] Decide on archiving or deleting job metadata of jobs that still own indefinite transcript/speech artifacts (D-09 keeps those artifacts indefinitely and serves them through their job, so these job rows are currently never pruned).
- [x] Deploy follow-up for D-09 retention: add an hourly systemd timer (or cron) for `manage.py prune_job_artifacts` to the ops-library `voxhelm_deploy` role, and optionally `VOXHELM_SOURCE_ARTIFACT_RETENTION_SECONDS` and `VOXHELM_JOB_METADATA_RETENTION_SECONDS` to the env template.
  Done as a launchd job (`studio` is macOS) in ops-library `7f100c93` (`voxhelm_prune_*`, retention variables) and
  `00bdabb9` (optional daily time); ops-control `playbooks/deploy-voxhelm.yml` enables the real run (`875b31da`,
  hourly since `e22736da`).
- [x] Add diarization quality metadata and warnings for pathological label distributions, including tiny clusters and
  distributions that contradict the requested speaker count. Done as `result_metadata.diarization.quality`
  (`transcriptions/diarization_report.py`, README "Diarization metadata").
- [ ] Prefer `exclusive_speaker_diarization` for transcript alignment when pyannote returns it. The turns are published as
  `result_metadata.diarization.exclusive_turns`; the alignment itself still needs the measurement of slice 6 in
  `docs/design/diarization-quality.md`.
- [x] Add a non-default known-speaker postprocessor behind an explicit request flag. It should classify mastered
  transcript segment windows against contributor reference embeddings, preserve anonymous pyannote labels as
  fallback/debug metadata, and emit candidates, margins, confidence, and uncertainty flags. Done in `d6429fb`
  (`transcriptions/known_speakers/`, `diarization.strategy=pyannote_known_speaker`, see
  `specs/known-speaker-diarization.md`).
- [x] Keep `pyannote/wespeaker-voxceleb-resnet34-LM` as the first known-speaker embedding model candidate based on
  the 2026-05-27 research spike; keep `pyannote/embedding` as a possible high-precision/lower-coverage alternative.
  It is `DEFAULT_KNOWN_SPEAKER_EMBEDDING_MODEL` in `transcriptions/known_speakers/config.py` (`d6429fb`).
- [x] Document required Hugging Face access for the configured pyannote model and gated dependencies (README
  "Speaker diarization"):
  - `pyannote/speaker-diarization-3.1`
  - `pyannote/speaker-diarization-community-1`
  - `pyannote/wespeaker-voxceleb-resnet34-LM`
  - any additional gated repo pyannote reports at model load time.

### ops-library

- [x] Extend `roles/voxhelm_deploy` defaults with diarization settings (ops-library `5251abb3`):
  - `voxhelm_diarization_backend: "none"`
  - `voxhelm_pyannote_model: "pyannote/speaker-diarization-3.1"`
  - `voxhelm_huggingface_token: ""`
- [x] Render these into `/etc/voxhelm/voxhelm.env` (ops-library `5251abb3`, `templates/voxhelm.env.j2`):
  - `VOXHELM_DIARIZATION_BACKEND`
  - `VOXHELM_PYANNOTE_MODEL`
  - `VOXHELM_HUGGINGFACE_TOKEN`
  - optionally `HF_TOKEN` with the same value for library compatibility.
- [x] Make the role install optional dependencies when pyannote is enabled (ops-library `5251abb3`, `61f717f8`:
  `tasks/uv_sync_args.yml` adds `--extra diarization` when `voxhelm_diarization_backend` is `pyannote`):
  - current: `uv sync --frozen --no-dev`
  - needed: `uv sync --frozen --no-dev --extra diarization`
- [x] Ensure the token is only present in the protected env file, not inline in command lines, plists, or task logs.
  Only `templates/voxhelm.env.j2` renders it; `tasks/config.yml` writes the file `0640` with `no_log: true`.
- [x] Ensure app and worker restart when the env file or dependency set changes: `tasks/launchd.yml` forces a
  restart of every service on `voxhelm_env_template` or `voxhelm_uv_sync` changes.

### ops-control

- [x] Add `huggingface_token` to `secrets/prod/voxhelm.yml.example` (ops-control `69a0fcc5`).
- [x] Store the real token only in SOPS-encrypted `secrets/prod/voxhelm.yml` (ops-control `dabccecb`).
- [x] Pass the secret to `local.ops_library.voxhelm_deploy` in `playbooks/deploy-voxhelm.yml` (ops-control `69a0fcc5`):
  - `voxhelm_diarization_backend: "pyannote"`
  - `voxhelm_pyannote_model: "pyannote/speaker-diarization-3.1"`
  - `voxhelm_huggingface_token: "{{ service_secrets.huggingface_token | default('') }}"`
- [x] Add deploy validation: if pyannote is enabled, fail clearly when the token is missing or still `CHANGEME`
  (ops-control `69a0fcc5` in `playbooks/deploy-voxhelm.yml`; ops-library `5251abb3` in `tasks/validate.yml`).
- [x] Add/keep a short diarization smoke-test command in docs or runbook (ops-control `docs/VOXHELM.md`, `69a0fcc5`).

### django-cast

- [ ] Add private contributor voice references for reviewed clips or source ranges. These are private admin/editor
  data, not public contributor profile metadata.
- [ ] Once Voxhelm has a known-speaker contract, send approved references for expected episode contributors using
  private job artifacts, signed private URLs, or source ranges. Do not send public profile URLs.
- [ ] Store returned candidates, margins, confidence, raw diarization labels, and uncertainty flags as reviewable
  transcript speaker state.
- [ ] Keep generic labels as fallback/debug metadata; do not auto-map `Speaker 1` to the first contributor.
- [ ] Decide how the current destructive contributor mapping workflow should evolve into non-destructive mapping or
  reviewed suggestion state.

### python-podcast

- [ ] Bump/update the `django-cast` dependency after django-cast diarization support lands.
- [ ] Refresh `uv.lock` and apply django-cast migrations.
- [ ] Enable diarization through django-cast site settings or environment.
- [ ] Confirm the `cast_transcripts` worker remains the path for completion; full diarization must not block admin HTTP requests.
- [ ] Update deployment docs with expected long-running CPU-heavy diarization behavior.

### podcast-transcript CLI

- [ ] Optional: add a Voxhelm batch mode if CLI-generated transcripts should include speaker labels.
- [ ] Current `podcast-transcript` Voxhelm backend calls sync `/audio/transcriptions` and performs local DOTe/Podlove conversion, so it drops speaker labels.
