# Restructuring the job and transcription code (December 2026)

Status: done (steps 1 to 8). Behavior, HTTP API, worker protocol, file formats, database
schema, retention rules and console scripts stay as they are.

## What was in the way

About 27,000 lines without tests, five modules of 1,700 to 2,000 lines each. Size
is not the problem by itself; these are:

- **Two executors, two copies.** A transcription job runs either in the control
  plane (`jobs/services.py`, `execute_transcription_job`) or on a remote worker
  (`jobs/remote_worker_cli.py`, `process_claim`). Loading known-speaker references,
  running both diarization strategies, choosing word timestamps, rendering the
  transcripts and building the result metadata existed once per executor. Most
  changes to speaker labels since October had to touch both files.
- **Three artifact tables.** Names, formats and content types of the published
  files were listed by the local executor, by the worker and again by the control
  plane that checks the worker's manifest.
- **Modules with several jobs.** `jobs/remote_workers.py` holds worker
  authentication, claim selection, lease transitions and the validation of
  completions; `jobs/services.py` holds request parsing, execution, publication and
  state changes, and needs function-level imports to break cycles with
  `jobs.retention`, `jobs.staging` and `jobs.tasks`; `transcriptions/service.py`
  holds the shared types, six backends and the routing between them;
  `transcriptions/known_speaker.py` mixes a pure classification with ffmpeg
  processes and torch model management.
- **Small duplicates and dead code** in all of them.

## Order

Each step can be released on its own. A deployed control plane has to work with
older and newer workers, so no step changes a claim, a manifest or a status code.

| # | Step | Why here |
|---|------|----------|
| 1 | One way to run the `diarization` option: `jobs/diarization_run.py` | the most frequent double change |
| 2 | One artifact contract with rendering and metadata: `jobs/transcript_outputs.py` | same reason; the server validates against the table the executors publish from |
| 3 | Split `jobs/remote_workers.py` by responsibility: choice of the next claim, lease state, validation of completions, worker endpoints | needs the table of step 2 |
| 4 | Split `jobs/services.py` into request parsing, submission, local execution, stored artifacts and job state; remove the import cycles | needs 1 and 2, which removed the execution duplicates |
| 5 | `transcriptions/service.py`: shared types, backends and routing apart; one implementation each for resident models and fallback chains | independent of the job code |
| 6 | `transcriptions/known_speaker.py`: classification apart from audio decoding and embedding models | independent |
| 7 | `jobs/remote_worker_cli.py`: HTTP client and heartbeat, capabilities, claim execution, command line | smaller after 1 and 2, so last |
| 8 | `transcriptions/wyoming.py`: reading of events, settings, recordings, text and loudness apart from the listener | the largest module left; added after step 7 |

`tests/test_executor_contract.py` was written first, against the old code: it runs
the same job through the local executor and through the real worker code against the
real worker API, and compares every published file and the metadata.

## The job code after steps 1 to 4 and 7

| Module in `jobs/` | Responsibility |
|---|---|
| `requests` | parse and check a submission; nothing is stored |
| `submission` | store it as a job, or find the job an earlier try created |
| `job_state` | transitions of local jobs, reconciliation, what clients see |
| `local_execution`, `local_artifacts` | run a job in the control plane; store what it produces |
| `diarization_run`, `transcript_outputs` | what both executors share: speaker labels, published files, metadata |
| `remote_workers` | token and registration of a worker |
| `remote_claims` | which job a polling worker gets |
| `remote_leases` | ownership and expiry of a claimed job |
| `remote_settlement` | job heartbeat, completion, failure |
| `remote_results` | checks of a completion's manifest and metadata |
| `payloads` | field checks shared by both APIs |

The worker process has its own modules; `remote_*` above is the control plane's side of
the same API (step 7):

| Module in `jobs/` | Responsibility |
|---|---|
| `remote_worker_cli` | the command: configuration, poll loop, backoff |
| `worker_client` | requests to the worker API, their errors, the lease heartbeat |
| `worker_capabilities` | what this worker can run right now |
| `worker_claim` | one claimed job from input to manifest |

One function-level import remains on purpose: `jobs.staging` calls the expiry cleanup of
`jobs.retention`, which in turn needs the staged-upload claims through `job_state`.

## The transcription code after step 5

| Module in `transcriptions/` | Responsibility |
|---|---|
| `types` | what every backend takes and returns |
| `backends/` | one module per engine; `whisper_json` is the payload mlx-whisper and WhisperKit share |
| `routing` | which backends a request runs on, in order, and with which model |
| `service` | `transcribe_audio`: admission, fallback, sanitizing |
| `mlx_memory` | the cap on the memory MLX keeps for reuse, set before a model loads |
| `resident_models` | models kept loaded, reloaded when their files change; helps a failed call let go of them |
| `cancellation` | interrupts a child process or an HTTP exchange when the caller goes away; also used by the worker's API client |
| `languages` | which languages Parakeet and Cohere support |

The Wyoming listener after step 8:

| Module | Responsibility |
|---|---|
| `transcriptions/wyoming` | connections, sessions, inference, warm-up, shutdown |
| `transcriptions/wyoming_config`, `transcriptions/wyoming_events` | settings and limits; reading events within them |
| `transcriptions/voice_turns` | optional recordings of voice turns and their pruning |
| `transcriptions/interactive_text` | leading filler words, language check of a short transcript |
| `synthesis/loudness` | speech at a target loudness |

## The known-speaker code after step 6

`transcriptions/known_speakers/`, in the order a job runs through it:

| Module | Responsibility |
|---|---|
| `config` | strategies, thresholds and their checks, errors |
| `samples` | ffmpeg to mono samples, and slices of them |
| `embedding_backend` | the pyannote model: loading and releasing |
| `voiceprints` | embeddings and centroids: whose voice is closest |
| `speaker_track`, `recut` | who speaks when, and segments cut where that changes |
| `diarization_labels` | which known speaker an anonymous label stands for |
| `classification` | the speaker of each segment, or uncertain |
| `episode_voiceprints` | second pass over uncertain short cues |
| `segments`, `postprocess` | the sidecar's records; the whole pass and its summary |

`samples` keeps its own decoder process instead of `audio_decode.run_audio_decode`: it
decodes job audio without a diagnostic limit and drains both pipes, which was kept on
purpose when the other decoder was written.

## Rules for the code

- Modules imported by the remote worker before `django.setup()` must not import
  Django models. That is why the artifact table names kinds as strings.
- The wheel contains the packages `config`, `jobs`, `operators`, `synthesis` and
  `transcriptions`; new modules belong into one of them.
- Moved names get no re-exporting alias. Callers import from the new place.

## Left as it is

- `jobs/retention.py` holds the deletion rules. They are one subject and were out of
  scope.
- `config/settings.py`, `synthesis/service.py` and `synthesis/kokoro.py` are long, but each
  does one thing; splitting them would only move lines.
- The three "was this cancelled" checks (backends, window transcription, known speakers)
  differ in their messages.
- `jobs.fingerprints.stored_job_request_fingerprint` is only called by tests, which use it to
  pin the fingerprints of stored jobs.
