# Parakeet ASR backend for known-speaker jobs

Status: 2026-10-15, implemented (Voxhelm 0.1.9, ops-library 2.38.0) and
verified locally (see "Local verification"); deployed and switched on the
same day; all verification steps done, and all 196 Django Chat episodes
re-transcribed on staging on 2026-10-16 (see "Verification"). Evidence:
`2026-10-12_mixed_speaker_segments.md`, "Speaker count and ASR pilot".
Follow-on (2026-10-16): the `ad-analysis-v1` profile runs the same backend
with its own fixed settings and no fallback
(`2026-10-16_ad_analysis_profile.md`); the backend gained `run()` and a
`local_attention` option for it, the invocation below is unchanged.
German production run (2026-10-19/20): all 68 published python-podcast
episodes re-transcribed on production (see "German: python-podcast").

## Why

Known-speaker transcripts are only as good as their segment boundaries and
word times. With whisper.cpp large-v3 (`-ojf -p 1`, `--max-context 0`):

- segments are cut by time, so a segment often spans a speaker change, and
  the first lines of an episode (the part every reader sees) carry the wrong
  name: on episode 219 "hello will and we're very pleased to have ..." is
  Carlton then Will, named Will;
- word times are often 0.3-0.5 s early, so even the re-cut puts the boundary
  one word off;
- after a 30 s window boundary the text flips to lowercase without
  punctuation (58 % of segments on a German episode, the median Django Chat
  transcript has 71 % of lines starting lowercase); no decoder setting fixed
  it (step 3 of the mixed-speaker spec);
- `-p 1` makes long episodes slow (525 s for 2:16 h).

NVIDIA Parakeet TDT 0.6B v3 through `parakeet-mlx` measured on the same
episodes: sentence-shaped segments that end at speaker changes, punctuation
and casing throughout, word times close to the pyannote turns, about 8x
faster, and against the maintainer's gold labels (157 sentences) wrong names
1.1 % instead of 2.5 % of words and right names 96.1 % instead of 95.4 %
(both without a pinned speaker count). It is not better at everything: names
and rare terms are still misheard, German has occasional meaning-changing
word errors, and word error rate was not measured.

## Scope

In scope: an opt-in `parakeet` STT backend in Voxhelm, routed only for
known-speaker transcription jobs (the jobs that need word timings), on the
control plane and on remote workers, with whisper.cpp as the fallback.

Out of scope: the sync OpenAI-compatible endpoint, the Wyoming/Home
Assistant path and anonymous diarization jobs (they keep their backends);
glossary correction; short-segment embedding changes; making Parakeet the
default for everything. Each can follow once this is measured in production.

## Design

### Runtime isolation

Voxhelm requires Python 3.14; `parakeet-mlx` 0.5.3 and its MLX stack are
installed and measured on Python 3.13. Voxhelm therefore does not import it.
The backend runs the `parakeet-mlx` command line from its own environment as
a child process, the same way the whisper.cpp backend runs `whisper-cli`:

- `uv tool install --python 3.13 parakeet-mlx==<pinned>` on each host that
  runs the backend (ops-library roles `voxhelm_deploy` and
  `voxhelm_remote_worker_deploy`).
- The model is pinned by deployment, not by the CLI: `parakeet-mlx` 0.5.3
  calls `hf_hub_download` without a revision and has no revision option. The
  role downloads `config.json` and `model.safetensors` of a fixed commit of
  `mlx-community/parakeet-tdt-0.6b-v3` into a local directory
  (`hf download --revision <sha> --local-dir ...`) and records the commit
  next to it. Voxhelm passes that directory as `--model`; `from_pretrained`
  loads a local directory when the name is not a Hub id. The child runs with
  `HF_HUB_OFFLINE=1`, so it can never fetch other weights.
- The child runs through `run_cancellable_process`, so cancellation and
  cleanup behave as for whisper.cpp.
- Audio is first normalized to 16 kHz mono WAV with the existing ffmpeg
  helper (`normalize_audio_to_wav_16k_mono`, formerly
  `_normalize_audio_for_whispercpp`), so
  both backends decode identically.

### Invocation

```
parakeet-mlx --model <VOXHELM_PARAKEET_MODEL_DIR> --output-format json \
  --output-dir <tmp> --output-template transcript \
  --chunk-duration 600 --overlap-duration 30 --local-attention \
  [--max-duration <VOXHELM_PARAKEET_MAX_SENTENCE_SECONDS>] <tmp>/input.wav
```

- 600 s chunks with 30 s overlap and local attention: 11.5 GB peak memory
  footprint for a 2:16 h episode. Without chunking the peak was 40-51 GB
  (too much next to pyannote on `atlas`, 64 GB); with the default 120 s
  chunks punctuation is lost near chunk seams.
- `--max-duration` caps run-on sentences for readability. Voxhelm leaves it
  unset by default; the deployment sets 30 s (see "Local verification").
- Decoding stays greedy (the default); beam search was not measured.

### Settings

All new, all with safe defaults (nothing changes until configured):

| Setting | Default | Meaning |
| --- | --- | --- |
| `VOXHELM_PARAKEET_BIN` | `parakeet-mlx` | CLI path or name in `PATH` |
| `VOXHELM_PARAKEET_MODEL_DIR` | empty | local model directory deployed as above; empty means the backend is unavailable |
| `VOXHELM_PARAKEET_MODEL_NAME` | `parakeet-tdt-0.6b-v3` | model name used in claims, capabilities and job metadata |
| `VOXHELM_PARAKEET_CHUNK_SECONDS` | `600` | `--chunk-duration` |
| `VOXHELM_PARAKEET_OVERLAP_SECONDS` | `30` | `--overlap-duration` |
| `VOXHELM_PARAKEET_MAX_SENTENCE_SECONDS` | unset | `--max-duration` |
| `VOXHELM_PARAKEET_TIMEOUT_SECONDS` | `1800` | hard limit for one run |
| `VOXHELM_KNOWN_SPEAKER_STT_BACKEND` | empty | `parakeet` routes known-speaker jobs to it |

### Output adapter

`normalize_parakeet_payload` turns the CLI JSON into a
`TranscriptionResult`:

- one `TranscriptionSegment` per `sentences[]` entry, with its start, end and
  stripped text;
- `words` built from the sentence's `tokens[]`: a token whose text starts
  with a space starts a new word; any other token (subword pieces,
  punctuation) is appended to the current word, extending its end. Words
  keep their punctuation ("Will.") because `split_segment_at_turns` rebuilds
  piece text from words; empty words are dropped;
- `text` is the payload's `text`, `language` is left `None` (the CLI reports
  none), `backend_name="parakeet"`, `model_name` the configured model name.

Word timings are returned whether or not `word_timestamps` was requested;
they are working data and are not rendered. The adapter must not go through
`normalize_transcription_payload`, which drops words. The existing
transcript sanitizer runs afterwards as for every backend.

### Language

Parakeet v3 detects the language itself and takes no language argument. It
supports 25 European languages (bg, cs, da, de, el, en, es, et, fi, fr, hr,
hu, it, lt, lv, mt, nl, pl, pt, ro, ru, sk, sl, sv, uk). When a job names a
language outside that list, the backend raises `BackendUnavailableError`, so
the local path falls back to whisper.cpp and the remote target resolution
does not pick Parakeet. A job without a language is passed through.

### Routing

Only known-speaker jobs with the re-cut enabled (`job_wants_word_timestamps`
/ `claim_wants_word_timestamps`) and an automatic model (`auto`,
`whisper-1`, `gpt-4o-mini-transcribe`) are routed, and only when
`VOXHELM_KNOWN_SPEAKER_STT_BACKEND=parakeet`:

- The fallback is always whisper.cpp with `VOXHELM_WHISPERCPP_MODEL`, not
  the configured `VOXHELM_STT_BACKEND` chain: it is the only other backend
  that returns word timings, so the re-cut keeps working after a fallback.
  Only when whisper.cpp is unavailable too does the job continue down the
  existing chain (`VOXHELM_STT_BACKEND`, then `VOXHELM_STT_FALLBACK_BACKEND`),
  without words and therefore without the re-cut, exactly as such a job
  behaves today.
- Local jobs: `transcribe_audio` builds that list (Parakeet, whisper.cpp,
  then the existing chain without duplicates) for such jobs; a
  `BackendUnavailableError` (CLI or model directory missing, unsupported
  language) moves to the next entry as today. A Parakeet run that fails for
  another reason fails the job, as whisper.cpp failures do.
- Remote jobs: the target is chosen per claiming worker, not per job.
  Today `resolve_remote_stt_target` picks one target per job and
  `worker_supports_requested_stt` rejects workers that do not offer it, so
  a job whose only capable worker lost Parakeet would wait forever. For a
  routed job the control plane instead takes the first entry of the same
  ordered list (Parakeet, whisper.cpp, then the existing chain) that the
  claiming worker advertises; the job is eligible for any worker that
  advertises at least one entry. A worker without Parakeet therefore still
  takes the job with whisper.cpp, with words.
- Claim-time fallback: a claim has exactly one backend today and
  `transcribe_claim_audio` calls it directly, so a `BackendUnavailableError`
  on the worker would only be retried against the same target. The claim
  therefore gains an optional `fallbacks` field: the remaining entries of
  the ordered list that the same worker advertises, in order, as
  `[{"backend": ..., "model": ...}, ...]` (normally whisper.cpp, then the
  rest of the existing chain). `transcribe_claim_audio` tries the claimed
  backend and, on `BackendUnavailableError` only, each fallback in turn;
  another error fails the attempt. The result metadata records the backend
  that actually ran. Older workers ignore the new field.
- Capability advertising: a worker advertises `parakeet` and the model name
  only when the CLI resolves and the model directory contains
  `config.json` and `model.safetensors`. The check runs at startup and on
  every heartbeat, so a worker whose model directory disappears stops
  advertising it and gets whisper.cpp claims from then on; the claim-time
  fallback covers the window in between. The control plane routes to
  Parakeet only when its own setting is on, turned on after the workers are
  deployed.
- A job that names a backend or a concrete model explicitly is never
  rerouted.

### Concurrency and memory

Local jobs: the child process is bounded by the cross-process lane
scheduler like whisper.cpp (`transcribe_audio` admits it).

Remote workers: `transcribe_claim_audio` calls the backend directly, without
lane admission; the worker runs one job at a time (`concurrency=1`), which
does not coordinate with other inference on the same host (on `studio` the
control plane, the Wyoming sidecar and the local jobs share the GPU). The
worker therefore admits the STT call through `admit_local_inference` on the
non-interactive lane, as the embedding step already does
(`embed_under_inference_lane`). On hosts that share the scheduler directory
with the control plane this serializes against it; on `atlas` it is the
only user.

Memory: the Parakeet child peaks at about 11.5 GB for a 2:16 h episode with
the settings above. At the time of this spec the pyannote pipeline and the
embedding model were cached in the worker process (`lru_cache`) and stayed
resident between jobs, so from the second job on their memory overlapped the
Parakeet child; the budget was the Parakeet peak plus the warmed worker's
resident size, verified by two consecutive long jobs on a warmed `atlas`
worker (64 GB) before rollout, and compared with whisper.cpp's 5.8 GB. Since
2026-12-15 the worker releases the speaker models and torch's MPS cache after
each job's diarization (README, "Pyannote diarization"). Measured on the
Studio (2026-12-15, pyannote alone on three Python Podcast episodes of 118-191
min in one process), the process then held 0.5-2.8 GB between jobs instead of
7.6-10.2 GB; this is an observation, not a bound for `atlas`.

### Observability

The job's `result.metadata` already records the backend and model; the
sidecar summary is unchanged. Log the CLI version once at worker startup
and the run time per job.

## Tests

- Adapter: a recorded `parakeet-mlx` JSON fixture (short, with subword and
  punctuation tokens, a sentence that starts mid-chunk) -> segments, words,
  text; empty and malformed payloads.
- Backend: a fake CLI script that writes the fixture, to cover argument
  construction, timeout, non-zero exit, missing output, cancellation, and
  `BackendUnavailableError` for a missing CLI, a missing model and an
  unsupported language.
- Routing: known-speaker job with the setting on/off; explicit model;
  configurations whose `VOXHELM_STT_BACKEND` is `mlx` or `whisperkit`
  (fallback still whisper.cpp with words); remote target resolution and
  worker capability advertising and per-worker target choice, including a
  model directory removed before a claim (the job goes to whisper.cpp on a
  worker that still offers it, it does not wait) and after a claim (the
  claim-time fallback runs).
- Remote fallback: a claim with `fallbacks` where Parakeet raises
  `BackendUnavailableError` runs whisper.cpp and records it; when
  whisper.cpp is unavailable too, the next advertised entry (for example
  MLX) runs without words; when every entry is unavailable the attempt fails
  with all reasons; any other error fails the attempt at once; a claim
  without `fallbacks` behaves as today.
- Lanes: a remote Parakeet run waits while the non-interactive lane is
  occupied.
- End to end with the stub embedding backend: a Parakeet result goes
  through `run_known_speaker_postprocess` and the re-cut uses its words.

## Verification

1. Local, before deploying: the pilot episodes with the implementation
   (not the measurement scripts) reproduce the pilot numbers within noise;
   two consecutive 2-3 h episodes run within the memory budget on a warmed
   `atlas` worker.
2. Deploy with `VOXHELM_KNOWN_SPEAKER_STT_BACKEND` empty (no behaviour
   change), install the CLI and model on both workers, check the advertised
   capabilities.
3. Turn the setting on, re-run episode 219 on staging (with the
   maintainer's approval): the opening reads "Hello, Will." /
   "Welcome, John." / "Yeah, thanks very much, guys." as separate,
   punctuated lines, none of them under a wrong name.
4. Re-run the pilot episodes and compare blank share and agreement with the
   whisper.cpp results from 2026-10-15; listen to two openings.

Steps 2 and the switch in step 3 are done (2026-10-15): both workers run
0.1.9 with `parakeet-mlx` 0.5.3 and the pinned model and advertise
`["mlx","parakeet","whispercpp"]`; ops-control `8df1b9d` sets
`VOXHELM_KNOWN_SPEAKER_STT_BACKEND=parakeet` on the control plane.

Steps 3 and 4 on Django Chat staging (2026-10-15/16, measured per second of
speech against the approved mappings of 2026-10-14):

- Episode 219: 104 of 3280 s (3.2 %) unnamed, under 1 % under another name.
- The other 11 pilot episodes: agreement 95.1-98.5 %, better than the
  whisper.cpp pilot in 8 of 10 comparable episodes; unnamed 0.5-3.1 %. The
  repeated "Hello, Will." in two openings is in the audio (whisper.cpp hears
  it too), not a pipeline artifact.
- Bulk run, all 196 episodes (2026-10-16, `atlas` 106 jobs, `studio` 90):
  every job on `parakeet` / `parakeet-tdt-0.6b-v3`, no whisper.cpp fallback;
  two URL-fetch failures at the start were transient and re-ran cleanly.
  (Most likely the 60 s fetch budget on large sources; D-30 gives batch
  fetches their own budget and in-attempt retries.)
  Agreement median 97.3 %, minimum 94.0 %; other name median 2.6 %, maximum
  5.8 %; unnamed median 1.5 %. The one outlier (68 % unnamed) was a guest
  reference auto-seeded from a swapped old mapping, not an ASR problem; with
  a listened-to reference it is 3.3 %, and a blind listening check of the five
  episodes whose two guests had only same-episode auto-seeded references
  found no swap.

## German: python-podcast (2026-10-19/20)

All 68 published python-podcast episodes (German, 2018–2026, about 106 h of
audio without the pilot) are re-transcribed on production with known-speaker
jobs on `parakeet` / `parakeet-tdt-0.6b-v3`, and the public names are applied
with `smooth=False` (only confident segments are named, uncertain ones stay
empty). Worker versions: 0.1.10 (only D-30 on top of 0.1.9) and then 0.1.11.
Every job succeeded on the first attempt with no whisper.cpp fallback. That
includes the 160 MB pp05, which the 60 s fetch budget before D-30 would have
cost attempts on. Speed: 10–15× real time per worker, `studio` and `atlas` in
parallel.

Measured per 100 ms of speech against ground truth from per-speaker stems
(the loudest stem at least 15 dB above its floor and 8 dB above the second
one). Only episodes whose master is exactly as long as the stems count, so 28
episodes. The old public transcripts (MacWhisper/Groq whisper-v3 and
whisper.cpp, smoothed names) are the comparison:

| median over 28 episodes | right | wrong at a change (≤ 1 s) | wrong passage | unnamed | no segment |
| --- | --- | --- | --- | --- | --- |
| old public | 88.0 % | 4.9 % | 0.8 % (max 5.3) | 0 % | 6.9 % |
| Parakeet, `smooth=False` | **92.2 %** | 1.9 % | 0.0 % (max 0.3) | 1.6 % (max 11.4) | 4.2 % |

- 27 of 28 episodes got better, one is marginally worse (pp_50: 92.8 → 91.9
  %). The lowest is an in-room episode where Johannes's mic picks up
  crosstalk and the stem truth is weaker (pp_27: 75.0 → 77.4 %).
- Pilot on the three multitrack gold episodes and five stem episodes
  (2026-10-17): 91.3 % right with `smooth=False` against 89.6 % for the old
  public version. Imported unchanged, the public names match the prediction
  segment for segment.
- Unnamed share across all new jobs: median 2.3 %, at most 13.8 %. The
  higher shares come in episodes with several guests or crosstalk.
- Readability: in the pilot, lines starting lowercase dropped from 57 % to
  3 % and lines without final punctuation from 66 % to 3 %. Segments are
  about twice as long.
- Missing guest references can be found from the transcript itself: on pp04
  two guests were 71 % unnamed. Their self-introductions settled who was who
  ("Ich bin der Dodo …", "Ich bin ja Niklas"), and with references from
  those labels the unnamed share is 10.5 %.
- German word errors remain and were not measured as WER: "PiPe" for PyPy,
  "Python Fu Light" for "Python Foo Light", "Nick" for Niklas. Short
  interjections in crosstalk are dropped.

Run record and per-episode numbers: `var/handoff/2026-10-19_python_podcast_parakeet_bulk/BULK_PLAN.md`
(gitignored); in python-podcast `docs/known-speaker-runbook.rst`.

## Local verification (2026-10-15)

Run on `atlas` through the worker code path (`transcribe_claim_audio` with
the claimed backend `parakeet` and a whisper.cpp fallback), parakeet-mlx
0.5.3 (mlx 0.32.4), model commit `ed2b7e8c15f9aaa0b5772e2efb986255eaef7e15`,
600 s chunks, 30 s overlap, local attention, then the checkout's
known-speaker postprocess with the pilot's references and pyannote turns
(no speaker count), scored against the maintainer's 157 gold sentences:

| ASR | right | wrong | blank |
| --- | --- | --- | --- |
| whisper.cpp (pilot) | 95.4 % | 2.5 % | 2.0 % |
| Parakeet, pilot files | 96.1 % | 1.1 % | 2.9 % |
| Parakeet, implementation | 96.4 % | 1.0 % | 2.7 % |
| Parakeet, implementation, `--max-duration 30` | 96.4 % | 1.0 % | 2.7 % |

The ep219 opening comes out as specified: "Hello, Will." and "Welcome,
John." are separate punctuated lines left unnamed, "Yeah, thanks very much,
guys." is Jon's. ASR takes 11-30 s per episode (25-70 min), the child's peak
memory footprint is 10.0-12.4 GB.

**Correction to the pilot record.** The Parakeet pilot files were unchunked
(ep206 reproduces exactly only with `--chunk-duration 0`), not 600 s chunks.
With the deployed settings the model drops punctuation for stretches inside
some chunks: on ep219, 14 "sentences" over 30 s (up to 208 s) cover 27 % of
the episode; ep206, guest2 and ep205 have 5 each, eric and guest1 none. It
also happens without chunking (ep219: 4 sentences, 158 s), and no tried
setting removes it within the memory budget: 300 s or 1200 s chunks, a 512
local-attention context or fp32 keep it on ep219; full attention with 600 s
chunks needs 27-41 GB. Naming is unaffected (the table above), only the
readability of long monologues. `--max-duration 30` caps every line at about
30 s (cut at the first token past 30 s, without sentence end) and leaves the
gold scores unchanged, so the deployment sets it.

Memory budget: two consecutive 2:17 h episodes (python-podcast pp_55 and
pp_56, German) as known-speaker jobs in one warmed process. The process holds
9.0 GB before the second job's ASR (cached pyannote and embedding models) and
peaks at 13.8 GB during diarization; the Parakeet child peaks at 11.7 and
11.5 GB (62 s and 66 s). About 20.5 GB are in use during the second ASR, at
most 25.5 GB, within `atlas`'s 64 GB (whisper.cpp: 5.8 GB, about 525 s).

## Risks

- Misheard names stay ("John Gould" for "Jon Gould"); glossary correction is
  a separate step.
- German word errors remain (no WER measured); naming quality on German is
  measured (see "German: python-podcast"), other languages are not.
- Backchannels and very short interjections may be dropped by the ASR.
- Punctuation drops out for stretches of some episodes (see "Local
  verification"); `--max-duration` only bounds the line length.
- `parakeet-mlx` is a community port; its version and the model commit are
  pinned by deployment, and whisper.cpp stays the fallback.
- A second toolchain on every host (uv tool, Hugging Face cache) to deploy
  and keep updated.
