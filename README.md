# Voxhelm

Voxhelm is the shared local media-processing service for homelab consumers.

Milestone 1a provides a synchronous, OpenAI-compatible transcription API for
Archive:

- `GET /v1/health` (also says whether queued jobs move, see [Queue health](#queue-health))
- `GET /v1/models`
- `POST /v1/audio/transcriptions`
- `POST /v1/audio/text-scores`

The current slice also adds the first Voxhelm-owned operator UI:

- `/` browser login and operator transcript console
- sync routing for audio URLs and uploaded audio
- batch routing for video URLs
- transcript downloads for `text`, `json`, `vtt`, `dote`, and `podlove`
- staged batch uploads for oversized/private/local audio via `POST /v1/uploads`

The operator form requires one audio URL, video URL, or audio file. It counts
nonblank URL fields and any selected file as submitted inputs, including inputs
that fail validation. A single invalid input shows its field error. Multiple
inputs show the one-input message alongside any field errors. The file
widget's clear checkbox alone does not count as an uploaded file.

With JavaScript, the submit button stays disabled while a submission runs, until an input
changes, and a file above `VOXHELM_MAX_UPLOAD_BYTES` is refused before it is sent.
Without JavaScript, a request above the body limit gets the JSON 413 answer.

The operator console lists the signed-in operator’s transcription jobs ten per
page, newest first, breaking creation-time ties by descending job ID. Use the
state filter or search filenames and URLs by substring (up to 128 characters).
SQLite ignores case for ASCII letters in searches. Opening a job keeps the filters and page. A direct job link works across pages. It selects the
first listed job when no valid job is specified.
Successful submissions redirect to the submitted job without loading the prior
selection. A synchronous transcription uses its persisted success transition
to redirect to the job and its downloads without reading the job back.
If the form or submission returns an error, the console keeps a valid
selection, including jobs outside the current page. The console uses one
database snapshot for job state and the selected job's exposed transcript
downloads.

The selected job shows its creation, start and finish times and one message
per state. A failed job shows its recorded error, shortened to 500
characters; for local jobs that is the exception text, so it may name hosts,
URLs or paths. Operators only ever see their own jobs. Canceled and expired
jobs say so. While the selected job is queued or running, a plain `GET` of the
page reloads that job about every 15 seconds; the reload waits while the
submission form has focus or input, and a re-rendered form after a rejected
`POST` never reloads. The reload keeps the scroll position. Without JavaScript the page offers a reload link
instead, so a half-filled form is never lost. Remote jobs also show the
worker's last reported phase and message. The recent list shows each job's creation time and marks the
selected job.

The synchronous API, operator uploads and batch staging take ownership of their
temporary copy after every write reports its full byte count and the file
closes successfully. A failed copy attempts to remove the incomplete file.
Secondary close or removal failures add fixed diagnostics to the original error.
If the server cannot save an operator upload, the form asks the operator to
select the file again and retry. The failed upload creates no job.

After synchronous transcription of an audio URL or upload in the operator UI,
a temporary audio removal failure preserves the job redirect or the original
transcription error. Voxhelm attempts one fixed warning without the file path
or exception details. The temporary audio may require operator cleanup.

`whisper.cpp` inputs are normalized through `ffmpeg` to 16 kHz mono PCM WAV before
inference so AAC/M4A and other container/codec quirks do not leak into the backend.
The normalizer runs ffmpeg at error log level in its own process group: a 2 KiB
stderr prefix is logged on failure (never part of the error), all further output is
drained and discarded so noisy but decodable media still succeeds. Every exit
attempts group retirement under the bounded cleanup policy below, so descendants
holding pipes cannot extend the decode wait indefinitely.

Native inference drains both output pipes and retains at most 64 KiB across both:
stderr keeps its first 52 KiB and last 8 KiB (parsed evidence such as whisper-cli's
detected-language line follows its model-load log; errors come last), stdout its
first and last 2 KiB, with a marker for an omitted middle. Output
beyond that is discarded, not refused, because whisper-cli prints every transcript
segment to stdout and long episodes exceed any small cap; the transcript itself is
read from the JSON file. Once the child exits, pipes still held by its descendants
are drained for at most 2 s before the owned process group is retired, so a leftover
descendant cannot stall the job. Cancellation and deadlines also retire the owned
process group and its descendants. Cleanup attempts the group signal, each owned
pipe closure and child reaping independently. A cleanup failure cannot replace
an existing read, timeout or cancellation error; fixed stage warnings report
secondary failures without exception text. Cleanup failure after an otherwise
successful run fails the operation. Child reaping has a separate two-second
cleanup deadline after signaling (inference cancellation may first use its
configured SIGTERM grace). A denied kill is considered harmless only after
reaping and a signal-0 probe confirms the process group is gone; otherwise
retirement is uncertain and the operation fails, even if the leader exited.
Uncertain retirement adds a fixed exception note and retains writable scratch
and partial exports, without accepting their output or retrying in that scratch.
When retirement is confirmed, a scratch removal failure adds a fixed note to an
existing native error. A scratch removal failure after a successful run fails
the operation.
Operators must stop/verify the remaining process group before removing retained
`voxhelm-whispercpp-*`, `voxhelm-parakeet-*`, `voxhelm-window-*`,
`voxhelm-chapter-windows-*` scratch or partial `voxhelm-speech-export-*` speech
exports from the system temp directory. Restart the affected worker after recovery; never delete these while
a native child may still be writing.
Standalone WhisperCpp transcript output must be a regular file opened without
following links, at most 64 MiB, and strict UTF-8 object JSON (128 nesting levels,
unique members, finite numbers). Invalid output fails before normalization or
artifact publication. No models are needed for the synthetic admission tests.
All shared native JSON reads (standalone, window and chapter-window inference,
including remote workers) require unchanged descriptor identity, size, nanosecond
mtime and ctime across the bounded read, with exactly the initially admitted byte
length. After reading, a lookup without following symlinks must still identify
the opened generation at the output pathname. Rewrites, truncation, growth
and pathname replacement or removal fail through the native output error
boundary before parsing or transcript publication. A same-size
rewrite is detected through the mtime and ctime change, so it can go
unnoticed only when it lands within one tick of the filesystem's timestamp
resolution.

## Transcript Sanitization

Whisper occasionally emits artifacts that the decode-level guards
(`condition_on_previous_text=False`, `--max-context 0`, `--suppress-nst`) reduce
but cannot fully eliminate. Voxhelm applies a deterministic post-decode
sanitizer to every produced `TranscriptionResult` once at the segment level —
before any format is rendered — so `text`, `json`, `vtt`, `dote`, and `podlove`
all stay consistent regardless of which backend ran. It applies on both the
local transcription path and the `remote_pull` worker path, ahead of speaker
diarization in each. It removes two artifact classes:

- **Repeated-sentence loops** — a run of consecutive segments whose text is
  identical after light normalization (casefold, collapsed whitespace, stripped
  surrounding punctuation) is collapsed to a single segment. The first segment's
  start is kept and its end extended to the run's last end. The run must reach
  `VOXHELM_SANITIZE_REPEAT_THRESHOLD` (default `4`) consecutive repeats, with
  at most **one second** between the previous cue end and the next cue start.
  Longer gaps and backward-moving starts or ends split runs. Overlapping cues
  are eligible only when neither boundary moves backward. A speaker-label change
  also splits a run, including a change between a label and an absent label
  (`None`). Consecutive unlabeled cues may still collapse together. When a run
  collapses, its shared speaker label is retained. The repeat threshold
  catches the observed loops (9–84×) while leaving natural backchannels and
  rhetorical repetition inside a single cue untouched.
- **Non-speech / credit hallucinations** — subtitle-credit cues
  (`Untertitelung des ZDF, 2020`, `Untertitel im Auftrag des ZDF für funk, 2017`,
  `Untertitel von Amara.org`, `Untertitelung von Amara.org`, or standalone
  `Amara.org`, ignoring case, whitespace and surrounding punctuation)
  and punctuation-only noise such as long dot-runs are dropped. A long dot-run
  embedded in an otherwise-real segment is stripped while the real text and
  adjacent genuine segments survive.

Amara credits must match those complete attribution forms. Topic sentences such
as `Untertitel diskutieren wir heute auf Amara.org` and unknown attribution
phrasing remain intact, even when they end in that domain.

The sanitizer is conservative by design: it biases toward false negatives over
removing genuine speech, only ever removes or collapses artifact segments, and
returns clean transcripts unchanged. Disable it with
`VOXHELM_SANITIZE_TRANSCRIPT=false` only to inspect raw decoder output.

## Incomplete whisper.cpp transcripts

whisper.cpp 1.9.5 with `-p N` (`VOXHELM_WHISPERCPP_PROCESSORS` above 1) runs
parts 2..N of the audio in worker threads and ignores their return codes. A part
that fails mid-way (for example `failed to encode` or `failed to decode`) keeps
the segments it had, is merged silently, and `whisper-cli` still exits 0.
Archive item 408 (2026-11-05, a 3 h episode with `-p 4`) came back as succeeded
with more than half of the audio missing. The remote workers on `atlas` and
`studio` therefore run with one processor (ops-control host config); with `-p 1`
such an error reaches whisper-cli's non-zero exit.

Audio shorter than two minutes always runs on one processor, whatever
`VOXHELM_WHISPERCPP_PROCESSORS` says: each part gets at least 60 s. `-p N`
cuts the audio into N equal parts and decodes them without context across
the cuts, so a 10 s dictation with `-p 4` was decoded as four 2.5 s pieces with
words split at every cut (on 60 real dictations 61 % instead of 86 % of the
technical terms right).

As a backstop, every whisper.cpp run checks its raw segments against the real
duration of the normalized WAV (frames / rate) before the temporary WAV is
removed (`transcriptions/coverage.py`). Segment records require string text.
Blank text is skipped. Nonblank text requires both `timestamps.from` and
`timestamps.to` as timestamp strings that parse to finite, millisecond-representable
times. A malformed record raises `TranscriptionError` before the coverage check
or transcript publication. The largest stretch without text, at the
start, between segments or at the end, must not exceed
`VOXHELM_WHISPERCPP_MAX_GAP_SECONDS` (default `600`; `0` disables the rejection,
a gap exactly at the threshold passes). Coverage is the sorted union of the
segment intervals clamped to the media, so overlapping segments count once. An
unreadable normalized WAV fails the run. Gap policies, including backend constructor
overrides, must be finite and nonnegative; invalid overrides raise `ValueError`
before native work. Measured media durations must also be finite and nonnegative,
even with rejection disabled. Invalid durations fail rather than becoming zero;
an actual zero-duration recording remains valid.

- A longer gap raises `IncompleteTranscriptError` with the gap and the covered
  seconds. It is not a backend-unavailable error, so no fallback backend runs:
  a remote worker fails the attempt as retryable (the job is requeued until
  `max_attempts`, then fails), a local job fails, and the synchronous
  `/v1/audio/transcriptions` endpoint answers HTTP 500. No transcript artifact is
  published.
- whisper.cpp runs without `-np`, which would silence its library log including
  these errors. Up to 20 error-looking stderr lines (`fail`, `error`, `abort`,
  `out of memory`) are logged: as a warning when the run exits 0 anyway, and
  with the rejection. A failed run's error carries those lines, or the last five
  stderr lines, but never stdout (the transcript).
- Successful whisper.cpp results record `media_duration_seconds` and
  `covered_seconds` (raw segments, before sanitizing) in the job's
  `result_metadata`, next to `duration_seconds` (the last segment's end, as
  before). The control plane accepts both numbers from remote workers.

A run that hangs is stopped after twice the audio's duration, but never before
`VOXHELM_WHISPERCPP_MIN_TIMEOUT_SECONDS` (default `1800`, positive integer). Of 576
jobs up to December 2026 the slowest long one took 0.74 times its audio's duration,
download and speaker detection included, and most took less than 0.1. The error
is handled like an incomplete transcript: no fallback backend, and a remote
worker reports it as retryable. Raise the minimum on a host without a usable GPU.

The check is a heuristic for spoken-word media: a stretch of music or silence
longer than the threshold also fails it, and losses shorter than the threshold
stay undetected. It covers whisper.cpp only; MLX, WhisperKit, Parakeet and the
transcription profiles are not measured.

## Transcript numeric validation

Every cue must have finite start and end timestamps whose multiplication by
1000 remains finite, including empty-text cues.
NaN, positive/negative infinity and values too large to scale to milliseconds raise a controlled `TranscriptionError`
before sanitization (even when disabled), rendering or transcript artifact
publication. Local jobs and remote workers validate the entire cue list before
writing the first transcript artifact; source audio intermediates may already
exist. The same rejection policy applies to text, verbose JSON, VTT, DOTE and
Podlove. Finite negative/reversed timestamps retain the existing policy:
verbose JSON preserves raw boundaries. Timed formats quantize each endpoint once
to integer milliseconds, clamp negative times to zero and extend zero, reversed
or rounding-collapsed spans to a minimum of 1 ms. Text-only fallback cues follow
the same rule. This preserves nonblank content in playable cues, including
overlapping and adjacent cues. VTT, DOTe and Podlove validate all timestamps
before rendering and normalize each nonblank cue as they render it.

Known-speaker reference and segment embeddings must be nonempty and contain
only finite coordinates. Invalid evidence raises `KnownSpeakerError`, aborting
classification before a speaker sidecar can be published. Scaled averaging and
normalization keep very large or very small finite embeddings usable without
avoidable overflow/underflow. Zero vectors remain valid: their cosine score is
zero and they cannot clear the default auto-accept similarity threshold.

Known-speaker jobs re-cut transcript segments at speaker changes by default:
whisper.cpp then runs with per-word timings on one processor (slower than the
configured `VOXHELM_WHISPERCPP_PROCESSORS`), and the transcript artifacts and
the speaker sidecar carry the re-cut segments. `resegment_hop: 0` in
`diarization.known_speaker` turns this off. A second episode-voiceprint pass
names remaining uncertain cues of 0.3–2.5 s from confidently labeled long cues
in the same episode, repeating short audio without silence. The request option
`diarization.known_speaker.short_segment_margin` defaults to `0.15` (finite,
non-negative); `0` disables this second pass. Already confident names and cue
boundaries stay unchanged. Guests without reference clips compete through
profiles of their untied pyannote labels; consumers retain the existing guest
naming rule. The sidecar preserves the original overlap label on relabelled cues.
See `specs/known-speaker-diarization.md`.

With `VOXHELM_KNOWN_SPEAKER_STT_BACKEND=parakeet`, those jobs (when their model
is `auto`, `whisper-1` or `gpt-4o-mini-transcribe`) are transcribed by Parakeet
TDT instead: sentence-shaped, punctuated segments with word timings that end at
speaker changes, and several times faster than whisper.cpp with one processor.
When Parakeet is unavailable (CLI or model missing, or the job names a language
Parakeet does not support) the job falls back to whisper.cpp, which also
returns word timings, and only then to the configured
`VOXHELM_STT_BACKEND`/`VOXHELM_STT_FALLBACK_BACKEND` chain, without the re-cut.
A Parakeet run that fails for any other reason fails the job. Other jobs, and
jobs naming a concrete model, are never rerouted. See
`specs/2026-10-15_parakeet_asr_backend.md`.

Pyannote diarization accepts at most four decoded hours of 16 kHz, 16-bit mono
PCM (two hours before 2026-12-15, which refused 18 of the 68 Python Podcast
episodes; the longest, PP05, runs 191 min). Measured on the Studio
(2026-12-15, `speaker-diarization-3.1` on MPS): PP05 took 225 s with a 7.9 GB
peak process footprint; clustering its 12,334 embeddings took 5 s. Clustering
memory grows quadratically with length, so raise the bound only with a
measurement. A longer recording fails an anonymous job for good after one
transcription; split it or submit it without diarization. A known-speaker job
continues without the anonymous labels. Decode stops after one extra sample to detect
oversized compressed inputs; WAV geometry, frame count and complete PCM bytes are checked before waveform
allocation. Decoder stdout is discarded; stderr has a 64 KiB allowance and at most
a 2 KiB prefix is logged on nonzero exit. The configured decode deadline applies;
public failures expose only safe categories.
The decoder owns its process group and retires descendants even after leader success.
Retirement has a separate two-second reap allowance; cleanup failures preserve the
initiating timeout/diagnostic failure. Uncertain retirement retains the
`voxhelm-pyannote-*` scratch for operator recovery under the native cleanup policy.
Otherwise temporary decoded audio is removed on every exit. Pipeline initialization is
cached only after successful device placement, so failed placement can be retried.

Job workers (the remote worker and the local job worker) do not keep the
speaker models between jobs: when a job's diarization ends (also after a
failure) they drop the cached pyannote pipelines and embedding models and
empty torch's MPS (or CUDA) cache. Kept, torch's cached MPS buffers grew with
every job, because each episode length leaves differently sized buffers behind:
measured on the Studio for three episodes in one process (191, 153 and 118 min),
the process held 7.6, 8.6 and 10.2 GB after each job and peaked at 11.2 GB.
With the release it holds 0.5-2.8 GB between jobs and peaks at 7.3-7.9 GB per
job; reloading the models from the local cache costs no measurable time.

## WebVTT Output

The `vtt` format (sync `response_format=vtt` and the batch `vtt` artifact)
writes one cue per segment, each with a single payload line. Like `dote` and
`podlove`, it skips segments with empty text and uses quantized integer
millisecond endpoints with a minimum 1 ms duration. Cue text is escaped for WebVTT: `&`,
`<`, and `>` become `&amp;`, `&lt;`, and `&gt;`, `-->` becomes `->`, and line
breaks inside a segment collapse to one space, so transcript text can neither
inject markup nor end or split a cue. Players decode the character references;
consumers that parse the raw file must decode them too. Speaker labels stay out
of WebVTT. Artifacts stored before this change are not rewritten.
WebVTT cues are ordered by their normalized start in milliseconds, with source
order preserved when starts tie. JSON, DOTe and Podlove retain source order.
Whitespace normalization scans each cue once, including long space runs without
line breaks. Ordinary interior whitespace is preserved; a whitespace run containing
CR or LF becomes one space, and surrounding whitespace is trimmed.

The German drift check validates custom rules before grouping words or invoking
a retry. The window width must be finite and positive, and the minimum English
share and retry acceptance probability must be in `[0, 1]`. Invalid settings
raise `ValueError`.

The German drift check requires the retry's `t` to equal the requested grid
start. A mismatch records `rejection_reason: window_start_mismatch` and retains
the original window words. Nonblank, finite, positive-duration retry words
must start inside the window, and ends are clipped at its boundary. Empty or
fully filtered retries record `rejection_reason: empty_retry` and also retain
the original words. Both outcomes count as rejected. Accepted replacements
carry `c: null`, preserving the absence of Parakeet confidence evidence.

## Kokoro inference and installed style validation

German preprocessing reads `z. B.`, `z.B.` and `zB` as `zum Beispiel`
when the `B` ends the abbreviation. Text such as `z. Bausch` keeps the
following word intact. When input arrives in separate fragments, a trailing
`z.` expands and the next fragment's leading `B.` is skipped before a word.

German preprocessing expands numeric units, EUR amounts and temperatures only
when the complete numeric token has at most 64 digits (integer and fractional
parts combined; sign and separator excluded). Longer numbers keep their literal
spelling, including leading zeros, without integer conversion or fractional
digit expansion. The independent `EUR` abbreviation still expands to `Euro`.
This limit is independent of request text length and Python's global digit limit.
For EUR amounts, units and degrees, a leading group of one to three digits
without a leading zero, followed by dot-separated groups of three, uses German
thousands grouping. For example, `1.234,56 EUR` reads as 1,234 euros and 56 cents,
and `1.000 °C` reads as 1,000 degrees Celsius. Ungrouped quantities still
accept comma or unambiguous dot decimals, such as `1.5 kg` or `0.125 kg`.
Malformed grouping keeps the numeric spelling.
ASCII hyphen-minus (`-`) and Unicode minus (`−`) both read as `minus`
at the start of an admitted quantity. Elsewhere the original sign is retained.
Singular unit forms apply only to a quantity of exactly one in magnitude,
including signed one and one written with decimal zeros. `1 Mio.` and `1 Mrd.`
read as `eine Million` and `eine Milliarde`; with decimals (`1,0 Mio.`) they
stay plural.
Units are matched in their proper case where another case means something else:
`5G`, `100M`, `50 MA` and `500 v. Chr.` are not grams, meters, milliamperes or
volts. Other units also accept sloppy spellings such as `5 KG`. A slash and a
second unit after a numbered unit read as `pro`: `10 m/s` is `zehn Meter pro
Sekunde`, likewise `km/h`, `m/s²`, `kWh/a`, `kWh/(m²a)`, `g/km`, `m³/h` or
`kWh/Jahr` (table `PER_UNITS`), also after an amount in EUR (`0,30 EUR/kWh`),
after `°C` (`30 °C/min`) and with `CO2` in between (`120 g CO2/km`). A slash
with spaces is `pro` only before `s`, `sec`, `s²`, `min`, `h` and `kWh`
(`10 m / s`). Any other slash stays (`230 V/50 Hz`, `80 kg / m`), and so does a
unit whose first part is not a known unit (`5 Gbit/s`). Ambiguous spellings stay
literal: `2 KW` (calendar weeks), `5 L` (a size) and `0,5 ct` (carats; `ct` is
`Cent` only in `ct/kWh`). `S.` reads as `Seite` only as a capital before a number.
In `am 5. und 6. Mai`, `vom 30. Mai bis 2. Juni`, `im 19. und 20. Jahrhundert` or
`im 1., 2. und 3. Quartal` the later ordinals are inflected like the first. `des`,
`einer`, `zur`, `beim` and a preposition with `der` (`in der 2. Hälfte`) give the
ending `-en`, but not `seit der` and `während der`, which can also start a clause.
Possessives work like articles (`zu seinem 50. Geburtstag`, `seine 2. Frau`). Without
an ending they do so only before a noun in `-tag` (`sein 50. Geburtstag`); `mein 1.
Auto` stays a cardinal, because the ending depends on the gender of the noun. `ab`,
`bis` and `seit` before a named date give `-en` (`ab 1. Januar`), and `vor 1 Std.` is
`vor einer Stunde`.
Numbers without a known unit lose their separators, because the phonemizer cuts the
text there: `1.500` becomes `1500`, `1,5 %` becomes `1 Komma 5 %` and `3.14` becomes
`3 Punkt 14`. `€` and `Euro` work like `EUR`. Two decimals before or
after `$`, `£`, `CHF`, `Dollar`, `Franken`, `Pfund` or `Kronen`, versions such as `3.14.2`, addresses and dates such as `24.12.1999`
stay as they are. English voices get the same for `1,250` and `72.5` (`72 point 5`).
A hyphen or dash without spaces between two numbers is `bis` when a unit, `%`, `€`,
`Uhr` or a word such as `Minuten` follows (`5-10 °C`) or both are clock times;
`2020-2024` and `0221-123456` stay. Clock times are `18:00`, `(14:30 Uhr)`,
`18:30 h` and, only with `Uhr` after the last one, `9.30 bis 14.30 Uhr`; `(14:12)` can
be a score and stays. `50 000 Euro` is one number, because a unit follows. Units, `usw.`, `etc.`, `Hbf.` and dates without a year keep
their full stop before a word that starts a sentence (`5 Min. Danach`).
Cardinal labels such as `Kapitel 2.` become `Kapitel zwei.` and keep their
sentence punctuation without reserving internal marker text; literal input such
as `__GODE_CARDINAL_DOT__` and its surrounding whitespace survives unchanged.

German date expansion checks the Gregorian calendar for both numeric and
named-month dates. A following standalone four-digit year (whatever
punctuation comes after it, but not `2023er`) determines whether February 29 is
valid; without a year, February 29 is accepted. A named-month date ends at any
non-word character after the month or year, so `31. April;` is checked like
`31. April.`. Only years from 2000 to 2099 are spoken as part of the date: any
other four-digit year still takes part in the check but is left to the
remaining rules, as before. Invalid date candidates stay literal through date
and ordinal normalization.

German clock expansion accepts hours 0–23 and two-digit minutes 00–59.
Midnight `00:00` becomes `null Uhr`. Out-of-range values and longer colon
sequences such as `1:02:03` stay literal through clock and ordinal normalization.

Kokoro accepts nonempty finite mono inference arrays, either a sample vector or
a single mono batch `(1, samples)`. Invalid output fails synthesis before WAV
publication. Valid samples keep the existing clipping and 16-bit PCM conversion.
Installed voicepacks must contain real numeric, finite float32-compatible styles
shaped `(rows, 1, 256)`, with 1–512 rows. Before NumPy allocation, the selected
NPY v1–v3 member must have a bounded header (10,000 bytes), a matching complete
payload and at most 2 MiB of expanded numeric data (up to 16 bytes per value). Token counts still clamp to the
last row. Invalid packs raise a controlled backend-unavailable error and are
never cached; replacing the file allows a subsequent load to recover. ONNX,
voicepack and Piper model/config loaders recheck all their artifact identities
after loading. A changed generation fails with a retryable backend-unavailable
error before cache publication; a mixed Piper model/config pair is discarded.

espeak-ng's language marks around foreign words (`(en)…(de)`) are removed before
synthesis, and its short German ü (`ʏ`), which the Kokoro vocabulary lacks, is
spoken as `y`. `sechste`, `sechsten` and `sechster` get a short ending instead of
espeak-ng's long one, which sounds like `sechzehnten`.

Kokoro refuses requests that yield no supported phoneme tokens with a client
error (HTTP 400 on the sync speech API). A sentence containing a letter or digit
that yields no speech tokens (none at all, or only the punctuation and space
pause tokens the phonemizer keeps, as in `雪.`) fails the entire request before
model loading. In a multi-sentence request the error identifies the sentence by
its one-based position after text preprocessing and splitting. Whitespace and punctuation-only
segments that yield no tokens can still be skipped. Supported one-character
utterances and punctuation tokens retain ordinary inference behavior. Audio chunks
are validated and written incrementally to an owned WAV, retaining at most one
inference chunk and its PCM conversion at a time. Total output is capped at 30
minutes (43,200,000 frames, 86,400,000 PCM bytes at 24 kHz mono). Duration comes
from written frames. Late inference errors, cancellation and cap overflow remove
the partial WAV before any artifact is published.

Piper consumes the supported audio-chunk API into an owned WAV. It accepts
16-bit PCM with one or two channels and a fixed positive sample rate up to
192 kHz. Chunks must be nonempty, frame-aligned and retain the first chunk's
geometry. Before each write, cumulative frames and bytes must fit both 30 minutes
at that rate and 128 MiB of PCM. Speed still sets Piper's length scale. A complete,
nonempty PCM WAV is required before returning a result: RIFF size, geometry,
written frame count and readable payload are checked with reads of at most
64 KiB. Empty, truncated, inconsistent or oversized output fails synthesis and
removes the owned partial WAV; duration comes from verified written frames.

Synthesis voice keys resolve exactly first. Case-insensitive aliases must match
only one configured voice across the registry and in each backend; ambiguous
aliases return a bounded input error (HTTP 400). Use the exact spelling to select
between colliding keys. Defaults retain their exact configured identity; an
ambiguous language-routing mapping keeps the pinned voice.

If synthesis, cancellation or conversion fails and removing an owned temporary
WAV/export also fails, the original failure propagates. Each cleanup is attempted,
and a fixed warning reports recovery is needed without paths, text or filesystem
diagnostics. The orphan remains for operator recovery and no successful result
is returned. The sync endpoint's cleanup after successful response setup follows
the speech API policy below.

## Historical fingerprint upgrades

Migration 0008 backfills only the database selected by `migrate --database`.
It reads at most 100 jobs per keyset page, closes reads before SQLite writes,
and uses a temporary indexed lookup instead of retaining all duplicate keys.
The newest active matching job keeps its frozen fingerprint; failed jobs also
receive fingerprints. The entire upgrade rolls back on failure.

## Download and publication failure ownership

ASGI artifact downloads read at most 64 KiB at a time. The first traversal owns
the reader. A concurrent traversal of the reader stream raises `RuntimeError`
before reading or taking over cleanup. On disconnect, cancellation
propagates immediately, while the active worker retains the reader until its read
settles and closes it exactly once. Response closure also handles streams that
never started. Reader ownership starts before response/header construction: a
construction failure closes it once and preserves the original error. During
streaming, a read error or cancellation remains authoritative if closing also
fails; a fixed warning reports the secondary cleanup failure without reader
diagnostics. A close failure at otherwise normal EOF still fails the stream. S3 reads use the transport's 60-second socket read timeout; local
regular-file reads settle through the filesystem. Closing never races a read.
Job artifact downloads send the admitted byte count as `Content-Length` under
WSGI and ASGI, including empty artifacts and nonseekable S3/MinIO streams.
Other file downloads keep Django's inferred length and disposition headers.

If filesystem publication and temporary cleanup both fail, the original storage
error propagates and a fixed cleanup warning is logged without paths or payloads.
The previous destination and unrelated objects remain intact; the owned temporary
file may need repair. A cleanup failure on its own still propagates normally.

## Queue health

`GET /v1/health` needs no token and returns counts and ages of the batch queue, nothing about
the jobs themselves:

```json
{
  "status": "ok",
  "queue": {"waiting": 3, "oldest_waiting_seconds": 5400, "stalled_seconds": 420}
}
```

- `waiting`: queued jobs, and remote jobs whose worker let the lease expire.
- `oldest_waiting_seconds`: how long the oldest of them has waited since it was queued (again).
  A large backlog makes this grow without any fault.
- `stalled_seconds`: how long nothing has moved although a job is open: the time since the last
  job started or finished or a remote worker last reported on its job, at most the age of the
  oldest open job. Synchronous jobs do not count. Local and remote jobs have
  separate workers and are judged separately; the larger value is reported. A hanging local job
  counts, a remote job with a valid lease does not. This is the value to alert on. Among all jobs
  until 2026-12-28 (backlogs of several hundred included) it never exceeded 36 minutes. A remote
  worker that hangs but keeps reporting only shows in `oldest_waiting_seconds`, and only when
  another job waits behind it.

If the database cannot be read, the request fails with HTTP 500.

## Local Development

```bash
uv sync
just test
DJANGO_DEBUG=true uv run python manage.py migrate
DJANGO_DEBUG=true uv run uvicorn config.asgi:application
```

Run `migrate` again after pulling new migrations. Without the tables the server
starts, but `/v1/health` and everything else that reads the database answers HTTP 500.

Batch jobs in the default `django_tasks` mode need a second process with the same
environment: `DJANGO_DEBUG=true uv run python manage.py db_worker`.

Each `uv sync` installs only the extras it names and removes the others. Name all
the extras you need in one call, for example `uv sync --extra kokoro --extra routing`.

Outside `DJANGO_DEBUG=true` the app refuses to start without `DJANGO_SECRET_KEY`
(see "Operator UI security" below). The test suite and mypy use
`tests/settings.py`, which supplies a fixed test-only key.

Install `ffmpeg` on PATH before `just check`; the synthetic WAV/MP3/AAC regressions
exercise real codec boundaries without downloading media or models. CI ensures it is
installed before running tests.

Remote ownership regressions use spawned processes with scratch SQLite databases
and synthetic filesystem artifacts (`tests/test_remote_process_contracts.py`),
including capacity, lock-wait lease timing, and completion/failure races.

`just check` runs Ruff lint, a Ruff format check (`just format-check`; fix with
`uv run ruff format .`), mypy, the migration drift gate and pytest. The drift gate
(`just check-migrations`) runs `makemigrations --check --dry-run` under
`tests.settings` and fails when a model change has no committed migration; it never
writes migration files. Create a missing migration with
`DJANGO_SETTINGS_MODULE=tests.settings uv run python manage.py makemigrations`, review
it and commit it with the model change. GitHub Actions
(`.github/workflows/ci.yml`) runs the same steps on macOS arm64 when dispatched
manually; tests that need the real Kokoro models are skipped there, and no
secrets or services are needed. A separate CI job runs `pip-audit` over the locked
dependencies, including all optional extras, and fails on any known vulnerability. It runs on macOS arm64 because
pip-audit skips requirements whose environment markers do not match the machine it runs
on, and the Darwin/arm64-only dependencies (mlx-whisper, piper-tts, torch and what they
pull in) would otherwise go unaudited. Run the same audit locally on a Mac with:

```bash
uv export --locked --all-extras --no-hashes --no-emit-project -o /tmp/voxhelm-requirements.txt
uvx pip-audit==2.10.1 -r /tmp/voxhelm-requirements.txt --disable-pip --no-deps
```

## Required Environment

```bash
export DJANGO_SECRET_KEY="replace-me"
export VOXHELM_BEARER_TOKENS="archive=replace-me"
```

`DJANGO_SECRET_KEY` is mandatory unless `DJANGO_DEBUG=true`: a missing or blank
value raises `ImproperlyConfigured` at startup instead of falling back to a
public default. Only `DJANGO_DEBUG=true` uses a fixed development key.

The server and remote worker check these values when loading settings.
`VOXHELM_MAX_UPLOAD_BYTES` (default 25 MiB), `VOXHELM_TTS_MAX_INPUT_CHARS`
(default 5000) and `VOXHELM_WYOMING_SAMPLES_PER_CHUNK` must be positive integers.

| Setting | Default | Purpose |
| --- | --- | --- |
| `VOXHELM_TTS_BACKEND` | `piper` | Default speech backend. Also accepts `kokoro`. |
| `VOXHELM_PIPER_VOICE_DIR` | `var/piper` under the project root | Directory of Piper voice models. |
| `VOXHELM_PIPER_VOICES` | Empty | Comma-separated voice keys. Empty enables discovery. |
| `VOXHELM_PIPER_DEFAULT_VOICE` | Empty | Preferred installed Piper voice. |
| `VOXHELM_PIPER_LANGUAGE_VOICES` | Empty | Comma-separated mappings such as `de=voice_key`. |
| `VOXHELM_WYOMING_SAMPLES_PER_CHUNK` | `1024` | Audio frames per Wyoming speech output chunk. |
| `VOXHELM_WYOMING_STT_NORMALIZE_TRANSCRIPT` | `true` | Normalize Wyoming transcription output. |
| `VOXHELM_TASK_QUEUE` | `default` | Task queue name. |
| `VOXHELM_TASKS_BACKEND` | `django_tasks_db.backend.DatabaseBackend` | Django Tasks backend class. |
| `VOXHELM_FFMPEG_BIN` | `ffmpeg` | Media converter executable. |
| `VOXHELM_ARTIFACT_ROOT` | `var/artifacts` under the project root | Filesystem artifact directory. |
| `VOXHELM_ARTIFACT_S3_REGION` | `us-east-1` | S3 region. |
| `VOXHELM_ARTIFACT_S3_FORCE_PATH_STYLE` | `true` | Use path-style S3 addressing. |

Optional settings:

```bash
export VOXHELM_ALLOWED_HOSTS="localhost,127.0.0.1"
export VOXHELM_CSRF_TRUSTED_ORIGINS="https://voxhelm.example.com"
# Operator UI hardening (defaults shown; see "Operator UI security").
# VOXHELM_SECURE_COOKIES defaults to true unless DJANGO_DEBUG=true.
export VOXHELM_SECURE_COOKIES="true"
export VOXHELM_LOGIN_MAX_FAILURES="5"
export VOXHELM_LOGIN_LOCKOUT_SECONDS="900"
export VOXHELM_STT_BACKEND="whispercpp"
export VOXHELM_STT_FALLBACK_BACKEND="mlx"
export VOXHELM_MLX_MODEL="mlx-community/whisper-large-v3-mlx"
# Anti-hallucination decoding (defaults shown). Conditioning the Whisper decoder on
# previously generated text is the main cause of runaway repetition loops on long
# audio, so it is disabled by default. To restore upstream Whisper behaviour set the
# mlx flag to "true" and whisper.cpp max-context to "-1".
export VOXHELM_MLX_CONDITION_ON_PREVIOUS_TEXT="false"
export VOXHELM_WHISPERCPP_MODEL="ggml-large-v3.bin"
export VOXHELM_WHISPERCPP_BIN="/opt/homebrew/bin/whisper-cli"
export VOXHELM_WHISPERCPP_PROCESSORS="4"
# max-context 0 disables conditioning on previous text (the loop trigger); -1 = upstream
# default. suppress-nst drops non-speech tokens to curb hallucinations over music/silence.
export VOXHELM_WHISPERCPP_MAX_CONTEXT="0"
export VOXHELM_WHISPERCPP_SUPPRESS_NST="true"
# Largest stretch of the media a whisper.cpp transcript may leave without text
# before the run fails as incomplete (see "Incomplete whisper.cpp transcripts");
# 0 disables the rejection.
export VOXHELM_WHISPERCPP_MAX_GAP_SECONDS="600"
# A whisper.cpp run is stopped as hung after twice the audio's duration, but never
# before this many seconds.
export VOXHELM_WHISPERCPP_MIN_TIMEOUT_SECONDS="1800"
# Parakeet TDT through the parakeet-mlx CLI (defaults shown). The CLI runs as a
# child process, offline, from wherever VOXHELM_PARAKEET_BIN points: the remote
# workers use their own Python 3.13 uv tool environment, the control service
# the CLI that the `parakeet` extra installs into the app venv. It reads a
# model directory deployed at a pinned commit (config.json + model.safetensors);
# an empty model directory leaves the backend unavailable. Supported languages:
# bg cs da de el en es et fi fr hr hu it lt lv mt nl pl pt ro ru sk sl sv uk.
# Used by known-speaker jobs and by sync requests with model=parakeet; a
# service whose PATH lacks the CLI needs the absolute path here.
export VOXHELM_PARAKEET_BIN="parakeet-mlx"
export VOXHELM_PARAKEET_MODEL_DIR=""
export VOXHELM_PARAKEET_MODEL_NAME="parakeet-tdt-0.6b-v3"
export VOXHELM_PARAKEET_CHUNK_SECONDS="600"
export VOXHELM_PARAKEET_OVERLAP_SECONDS="30"
export VOXHELM_PARAKEET_MAX_SENTENCE_SECONDS=""  # unset: no --max-duration
export VOXHELM_PARAKEET_TIMEOUT_SECONDS="1800"
# Cohere Transcribe 2 for sync requests and batch jobs with model=cohere (see
# "Cohere Transcribe 2 for dictation" and "Cohere Transcribe 2 for batch
# jobs"): the `cohere` extra and a local model directory at a pinned revision;
# empty leaves the backend unavailable (a remote worker then does not
# advertise it). "clean" drops fillers and repetitions.
export VOXHELM_COHERE_MODEL_DIR=""
export VOXHELM_COHERE_MODEL_NAME="cohere-transcribe-2.0"
export VOXHELM_COHERE_TRANSCRIPT_MODE="verbatim"
# Dictation replacements (see "Dictation replacements"): the rules file (empty
# switches them off) and which sync requests get them: dictation | all | off.
export VOXHELM_DICTATION_REPLACEMENTS_FILE=""
export VOXHELM_DICTATION_REPLACEMENTS_SCOPE="dictation"
# Window transcription for the ad-analysis drift check (D-27): whisper
# large-v3-turbo through VOXHELM_WHISPERCPP_BIN. A file name in
# VOXHELM_MODEL_CACHE_DIR or a path; the file must have the pinned SHA-256
# (transcriptions/windows.py), any other file leaves window transcription, and so
# the ad-analysis-v1 profile, unavailable.
export VOXHELM_WINDOW_MODEL="ggml-large-v3-turbo.bin"
export VOXHELM_WINDOW_TIMEOUT_SECONDS="120"
# ffprobe measures the media duration the ad-analysis-v1 profile checks a job's
# chapter marks against (D-29); without it the profile is unavailable.
export VOXHELM_FFPROBE_BIN="ffprobe"
# "parakeet" routes known-speaker jobs with the re-cut to Parakeet first (see
# the known-speaker section); empty keeps them on the configured chain.
export VOXHELM_KNOWN_SPEAKER_STT_BACKEND=""
# Post-decode transcript sanitizer (defaults shown). Deterministic backstop that
# collapses repeated-sentence loops and drops subtitle-credit / punctuation-only
# hallucinations from every produced transcript. Disable only to inspect raw
# decoder output.
export VOXHELM_SANITIZE_TRANSCRIPT="true"
export VOXHELM_SANITIZE_REPEAT_THRESHOLD="4"
export VOXHELM_WHISPERKIT_ENABLED="false"
export VOXHELM_WHISPERKIT_HOST="127.0.0.1"
export VOXHELM_WHISPERKIT_PORT="50060"
export VOXHELM_WHISPERKIT_BASE_URL="http://127.0.0.1:50060/v1"
export VOXHELM_WHISPERKIT_MODEL="large-v3-v20240930"
export VOXHELM_WHISPERKIT_AUDIO_ENCODER_COMPUTE_UNITS="cpuAndGPU"
export VOXHELM_WHISPERKIT_TEXT_DECODER_COMPUTE_UNITS="cpuAndGPU"
export VOXHELM_WHISPERKIT_CONCURRENT_WORKER_COUNT="8"
export VOXHELM_WHISPERKIT_CHUNKING_STRATEGY="vad"
export VOXHELM_WHISPERKIT_TIMEOUT_SECONDS="900"
export VOXHELM_STT_DEBUG_LOGGING="false"
export VOXHELM_DIARIZATION_BACKEND="none"
export VOXHELM_PYANNOTE_MODEL="pyannote/speaker-diarization-3.1"
# Needed for diarization. Leave it unset to use HF_TOKEN; an empty value disables that fallback.
# export VOXHELM_HUGGINGFACE_TOKEN="replace-me"
export VOXHELM_MODEL_CACHE_DIR="$PWD/var/models"
export VOXHELM_WYOMING_STT_HOST="0.0.0.0"
export VOXHELM_WYOMING_STT_PORT="10300"
# "parakeet-mlx" runs Parakeet resident in the sidecar (needs `uv sync --extra parakeet`
# and VOXHELM_PARAKEET_MODEL_DIR); it falls back to mlx-whisper when unavailable.
# Unset, the sidecar uses VOXHELM_STT_BACKEND.
export VOXHELM_WYOMING_STT_BACKEND="mlx"
export VOXHELM_WYOMING_STT_MODEL=""
export VOXHELM_WYOMING_STT_LANGUAGE=""
# Languages offered to Home Assistant. Unset: VOXHELM_WYOMING_STT_LANGUAGE, else only "en".
export VOXHELM_WYOMING_STT_LANGUAGES="de,en"
export VOXHELM_WYOMING_STT_PROMPT=""
export VOXHELM_WYOMING_STT_MAX_AUDIO_SECONDS="120"
export VOXHELM_WYOMING_MAX_EVENT_DATA_BYTES="262144"
export VOXHELM_WYOMING_MAX_EVENT_PAYLOAD_BYTES=""
export VOXHELM_WYOMING_MAX_CONNECTIONS="16"
export VOXHELM_WYOMING_MAX_INFERENCE_THREADS="4"
# Load the Wyoming STT model with one second of silence right after the listener
# starts, so the first voice command after a restart skips the model load.
export VOXHELM_WYOMING_STT_WARMUP="true"
# RMS target for Wyoming TTS (-96 to 0 dBFS, inclusive); empty disables it.
export VOXHELM_WYOMING_TTS_TARGET_DBFS="-19"
# Voice for Wyoming TTS requests that name none; a language-only request uses
# its VOXHELM_TTS_LANGUAGE_VOICES entry first. Empty keeps the backend default.
export VOXHELM_WYOMING_TTS_DEFAULT_VOICE=""
# Temporary STT comparison: keep the newest N voice turns (WAV + transcript).
export VOXHELM_WYOMING_STT_RECORD_DIR=""
export VOXHELM_WYOMING_STT_RECORD_MAX="40"
export VOXHELM_WYOMING_STT_RECORD_MAX_BYTES="167772160"
# Host-wide lane scheduler for local inference (see "Lane Scheduler" below).
export VOXHELM_LANE_SCHEDULER_ENABLED="false"
export VOXHELM_LANE_SCHEDULER_DIR="$PWD/var/lane-scheduler"
export VOXHELM_LANE_SCHEDULER_STALE_SECONDS="1800"
export VOXHELM_LANE_SCHEDULER_INTERACTIVE_SLOTS="1"
export VOXHELM_LANE_SCHEDULER_NON_INTERACTIVE_SLOTS="1"
# Text-to-speech. Piper is the default backend. The optional Kokoro ONNX backend
# (English "af_heart" + the German "Martin" fine-tune) needs the `kokoro` extra
# (`uv sync --extra kokoro`) plus espeak-ng (`brew install espeak-ng`). Each
# VOXHELM_KOKORO_MODELS entry is voice_key=model:voicepack:voicepack_key:language;
# relative paths resolve against VOXHELM_KOKORO_MODEL_DIR. With no models
# configured the voice registry exposes no Kokoro voices and Piper is untouched.
# VOXHELM_KOKORO_DEFAULT_VOICE names the voice used when a request reaches the
# Kokoro backend without an explicit voice; unset falls back to the first
# VOXHELM_KOKORO_MODELS entry in sorted-key order.
# VOXHELM_ESPEAK_LIBRARY overrides the libespeak-ng shared library when set.
export VOXHELM_KOKORO_MODEL_DIR="$PWD/var/kokoro"
export VOXHELM_KOKORO_MODELS="kokoro-af_heart=kokoro-v1.0.onnx:voices-v1.0.bin:af_heart:en-us,kokoro-martin=kokoro-martin.onnx:voices-martin.npz:martin:de"
export VOXHELM_KOKORO_DEFAULT_VOICE=""
export VOXHELM_ESPEAK_LIBRARY=""
# Automatic language routing detects the language of outgoing TTS text and, when
# the detection clears the routing floor (>=20 chars, >=0.90 confidence, a mapped
# and registered voice), swaps the pinned voice for the language's mapped voice
# and makes the detected language effective end-to-end (backend, SynthesisResult,
# and the X-Voxhelm-Backend/Voice/Language response headers on /v1/audio/speech).
# Needs the `routing` extra (`uv sync --extra routing`); enabling it without the
# extra fails fast at startup. Default off (behavior byte-for-byte unchanged).
# VOXHELM_TTS_LANGUAGE_VOICES maps a language code to a registry voice key across
# all backends. Per HTTP request, `routing: false` bypasses routing (the Wyoming
# path always routes).
export VOXHELM_TTS_LANGUAGE_ROUTING="false"
export VOXHELM_TTS_LANGUAGE_VOICES="de=kokoro-martin,en=kokoro-af_heart"
# Hosts that media URLs may name: comma-separated, lowercase, exact (no subdomains).
# Empty, the default, refuses every URL input.
export VOXHELM_ALLOWED_URL_HOSTS="media.example.com"
export VOXHELM_TRUSTED_HTTP_HOSTS="internal.example.lan"
export VOXHELM_PRIVATE_URL_HOSTS="s3.internal.example.lan"
export VOXHELM_BATCH_MAX_STAGED_UPLOAD_BYTES="17179869184"  # 16 GiB
export VOXHELM_STAGED_INPUT_RETENTION_SECONDS="86400"
export VOXHELM_SOURCE_ARTIFACT_RETENTION_SECONDS="86400"
export VOXHELM_JOB_METADATA_RETENTION_SECONDS="7776000"
export VOXHELM_TRANSCRIPTION_EXECUTION_MODE="django_tasks"
export VOXHELM_WORKER_TOKENS="atlas=replace-worker-token"
export VOXHELM_REMOTE_WORKER_LEASE_SECONDS="1800"
export VOXHELM_REMOTE_WORKER_POLL_SECONDS="5"  # integer 1..3600; server polling hint
export VOXHELM_REMOTE_WORKER_MAX_ATTEMPTS="3"
export VOXHELM_BOOTSTRAP_OPERATOR_USERNAME="jochen"
export VOXHELM_BOOTSTRAP_OPERATOR_EMAIL=""
export VOXHELM_BOOTSTRAP_OPERATOR_PASSWORD="replace-me"
```

The Wyoming `parakeet-mlx` backend keeps the installed model resident across
turns. Replacing `config.json` or `model.safetensors` triggers a reload under
the model lock. A generation that changes during loading is refused. If the
language retry is necessary and mlx-whisper is unavailable, Wyoming serves the
first Parakeet result. Logs identify the pass selected after a retry attempt.
Startup warm-up attempts Parakeet and its mlx-whisper fallback independently,
once each, and logs the outcome for each backend. Warm-up transcripts are discarded.
On shutdown the listener closes connections, signals warm-up cancellation and
waits up to two seconds for the worker to finish. An unfinished native load is
logged as detached and can finish in the background while the process is alive.

Wyoming TTS measures RMS and peak in bounded blocks on a worker thread, then
rewinds the same open WAV for streaming. If the client disconnects during
measurement, the worker closes its reader when measurement ends. One gain
applies across the streamed reply, limited to ±8 dB with peak protection near
−1 dBFS. An empty target skips measurement and streams the original PCM.
Wyoming TTS sends `audio-stop` only after streaming the WAV's declared number of
complete frames. A valid zero-frame WAV completes with no audio chunks. Premature
EOF or a partial frame ends the reply with `synthesis_failed`.

Wyoming STT comparison recordings are opt-in. One background writer processes
captures, with up to four additional turns queued. Further captures are dropped
when the queue is full. Listener shutdown allows up to two seconds to drain the
queue after closing connections. At the deadline, queued captures are discarded
and a write already running can finish in its thread.

Each turn lives in a timestamped
directory under `VOXHELM_WYOMING_STT_RECORD_DIR/voxhelm-turns/`, with owner-only
`audio.wav` and `metadata.json` files. Count retention applies to complete pairs
in this namespace. A turn becomes visible by directory rename after both files
are flushed, synced and closed and the staging directory is synced. Before
retiring older turns the worker syncs the recording namespace to persist the
rename. A sync failure skips that pruning pass and logs a recorder warning.
The writer retires interrupted staging directories on its next write.
Retention scans newest first and keeps complete turns that fit both the count
and aggregate WAV-plus-JSON budget (positive integer bytes, default 160 MiB).
The writer assigns a name that sorts after existing complete turns even if the
system clock moves backward.
A turn larger than the entire budget is skipped before staging. Allow disk space
for one staged turn during publication. Recorder failure warnings omit audio,
transcripts, file paths and exception details. Metadata version 2 preserves
`text`, `backend` and requested `language`, and adds the pre-normalization
`raw_text` and the recognizer’s `result_language` (null when unavailable). Legacy flat recordings and other files in the configured
directory stay available for manual migration or removal.


Bootstrap the initial operator account after migrations. Use `--password-stdin`
to read a password from a secret file or a secret provider's output:

```bash
uv run python manage.py bootstrap_operator --username operator --password-stdin < /path/to/operator-password
```

For interactive entry in Bash, use a silent read and pipe the password to the command:

```bash
if IFS= read -r -s -p "Operator password: " operator_password; then
  printf '\n'
  printf '%s\n' "$operator_password" |
    uv run python manage.py bootstrap_operator --username operator --password-stdin
fi
unset operator_password
```

Stdin mode reads the first line, removes its LF or CRLF terminator if present,
and preserves all other whitespace. EOF before any value or an empty first
line fails. Use either `--password-stdin` or `--password`. When neither flag is
present, bootstrap uses `VOXHELM_BOOTSTRAP_OPERATOR_PASSWORD`. Passwords supplied
through the argument or environment variable are preserved exactly. An empty
password is rejected in every mode. Whitespace-only passwords are preserved.

Bootstrap trims surrounding whitespace from usernames and email addresses.
It validates the username against the user model and the login form's
150-character limit, and validates any nonblank email against the user model,
before hashing the password or looking up the account.

Bootstrap hashes before publishing any fields, then locks/reloads and saves the
complete credential set in one transaction. Hash/save failures leave both new and
existing accounts unchanged. Concurrent updates commit in lock order; a blank
email preserves the latest stored email. If a concurrent first creation conflicts
on the username, the command refuses with a retry instruction; rerun it explicitly.

The operator login form also preserves password whitespace. Earlier versions
trimmed bootstrap passwords: rerunning bootstrap now replaces that trimmed
credential with the exact supplied value. `--password-stdin` already removes the
single LF or CRLF line terminator. For `--password` or the environment variable,
and for any whitespace beyond that terminator, remove unintended whitespace (such
as a trailing newline from a secret file) before bootstrapping. For browser sign-in,
avoid passwords containing line breaks, which password inputs remove.

Deploy-time note: the deployment layer should call the same in-app command with the real secret rather than creating the operator directly in a separate repo.

### Operator UI security

The operator UI at `/` is meant to be reached through the private Traefik HTTPS
ingress, which forwards `X-Forwarded-Proto: https`.

- **Secret key:** `DJANGO_SECRET_KEY` must be set unless `DJANGO_DEBUG=true`;
  startup fails closed otherwise. The ops-deploy `voxhelm` service writes it
  to `voxhelm.env`. The remote worker defaults it to a fixed local value because
  it serves no sessions.
- **Secure cookies:** the session and CSRF cookies carry `Secure` (and the
  session cookie `HttpOnly`) unless `DJANGO_DEBUG=true`. Browsers do not store
  `Secure` cookies from a plain-HTTP origin other than `localhost`, so signing in
  directly at `http://<host>:8787` stops working. Use the HTTPS ingress, or set
  `VOXHELM_SECURE_COOKIES=false` deliberately if plain-HTTP LAN login is needed.
- **Framing:** every response sends `X-Frame-Options: DENY`, including on the
  direct backend port. On macmini, the `voxhelm-headers` middleware in the ops-deploy
  Voxhelm ingress sets `customFrameOptionsValue: DENY`.
- **Login throttle:** `VOXHELM_LOGIN_MAX_FAILURES` (default 5) bounds completed
  failures plus in-flight password checks for each client address and username.
  Admission reserves both budgets before authentication; exhausted budgets return
  HTTP 429 without checking a password. Failures expire after
  `VOXHELM_LOGIN_LOCKOUT_SECONDS` (default 900, starting at the first completed
  failure). Pending checks keep their slots until they finish, across both
  expiry and cache eviction.
  Success clears username failures, preserves other pending checks and leaves
  address failures intact. Denials for inactive or non-staff accounts (including
  correct passwords) and authentication exceptions settle as failures too.
  The client address is `REMOTE_ADDR`, so behind Traefik all browsers share the
  proxy's address bucket; `X-Forwarded-For` is deliberately not trusted because
  the backend port is also reachable directly. Reservations live in the single
  uvicorn process, and completed failure counts live in the default Django
  cache. A restart clears reservations and, with the default local-memory
  cache, failure counts; cache eviction can also clear completed failure
  counts. The admission guarantee applies within one server process.
- **Private responses:** producer job submission/status/results, staging and
  artifact responses send `Cache-Control: private, no-store` (plus Django's
  never-cache directives) and `Vary: Authorization`, including errors. Operator
  pages and transcript downloads use the same privacy policy with `Vary: Cookie`,
  including access denials and login redirects. Downloads remain subject to
  producer ownership, staff/operator ownership and artifact exposure checks;
  these are private authenticated resources, not public media URLs. Cache
  middleware must wrap the application in Django's documented order (update
  first, fetch last). Previously cached copies should be purged when adopting
  this policy if caching was enabled; headers cannot erase existing copies.

## OpenAI-Compatible API

The synchronous speech and transcription JSON endpoints require UTF-8 JSON.
Invalid UTF-8 returns HTTP 400 with the same `invalid_request_error` envelope
as malformed JSON, before any download or inference. Authentication runs first.

Multipart upload:

```bash
curl -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -H "Authorization: Bearer replace-me" \
  -F "file=@sample.mp3" \
  -F "model=gpt-4o-mini-transcribe"
```

Synchronous transcription JSON uses the same strict object admission as native
responses: at most 2 MiB (413 above it), 128 nesting levels, unique members at every
level and finite numbers. Malformed UTF-8, parser resource failures and invalid JSON
return a fixed 400 before media fetching. URL media suffixes come from the path, so
signed query strings and fragments neither remove nor confer an audio suffix;
uploaded filenames keep their existing behavior. The same holds for batch job and
reference URLs. Non-ASCII characters and spaces in a URL's path and query are percent-encoded before the
download.

JSON URL input:

```bash
curl -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -H "Authorization: Bearer replace-me" \
  -H "Content-Type: application/json" \
  -d '{"url":"https://media.example.com/sample.mp3","model":"whisper-1"}'
```

### Model names (`model` field)

`GET /v1/models` takes the same bearer token as the transcription POST. It returns
an OpenAI list such as `{"object":"list","data":[{"id":"cohere","object":"model","created":0,"owned_by":"voxhelm"}]}`.
`created` is zero (unknown). The picker offers up to three IDs, `cohere`,
`parakeet` and `whisper-1`. The last represents the automatic Whisper chain
when its primary backend (whisper.cpp or mlx-whisper) is ready. A working
fallback alone never qualifies a model. The other names in the table below
remain valid for the POST even though discovery omits them.

Discovery follows the POST's existing name precedence. Whisper names take
priority over Parakeet names, which take priority over Cohere names. If a
short ID no longer selects its intended backend, it is omitted. For example,
`VOXHELM_PARAKEET_MODEL_NAME=cohere` keeps `cohere` routed to Parakeet and
leaves it out of discovery. Use `parakeet` for that backend.

This is a local readiness check for automatic language detection. It checks
executables, imports and deployed files (including local or cached MLX Whisper
weights) without downloading or loading models. The experimental WhisperKit
sidecar has no local readiness check and stays off the list, as do TTS and
batch-only models. A language hint can still cause fallback, and discovery
cannot verify weight contents or guarantee inference succeeds.

| `model` | Backend |
| --- | --- |
| `whisper-1`, `gpt-4o-mini-transcribe` | The configured default chain: `VOXHELM_STT_BACKEND` (whisper.cpp large-v3 in production), then `VOXHELM_STT_FALLBACK_BACKEND` (mlx-whisper) |
| `parakeet`, `parakeet-tdt-0.6b-v3` (the value of `VOXHELM_PARAKEET_MODEL_NAME`) | NVIDIA Parakeet TDT 0.6B v3 through the `parakeet-mlx` CLI, then the default Whisper chain |
| `cohere`, `cohere-transcribe-2.0` (the value of `VOXHELM_COHERE_MODEL_NAME`) | Cohere Transcribe 2 (2B) resident in the process that runs it through mlx-audio, then the default Whisper chain; the recommended model for dictation, also accepted by `/v1/jobs` |
| `VOXHELM_WHISPERCPP_MODEL` (e.g. `ggml-large-v3.bin`) | whisper.cpp only |
| `VOXHELM_MLX_MODEL` (e.g. `mlx-community/whisper-large-v3-mlx`) | mlx-whisper only |
| `whisperkit`, `VOXHELM_WHISPERKIT_MODEL` | WhisperKit only, and only with `VOXHELM_WHISPERKIT_ENABLED=true` |

Any other name returns HTTP 400 `Unsupported model '<name>'. Accepted values: …`.
Only this synchronous endpoint selects Parakeet by name: `/v1/jobs` rejects
the Parakeet names, and Wyoming clients cannot select Parakeet by name. The
Cohere names select Cohere for `/v1/jobs` too (see "Cohere Transcribe 2 for
batch jobs"); Wyoming cannot select it. Either
Parakeet name that equals a name which already means something else (`auto`,
`whisper-1`, a Whisper model, or `whisperkit` and `VOXHELM_WHISPERKIT_MODEL`
even while WhisperKit is disabled) keeps that meaning everywhere, batch jobs
included; for example `VOXHELM_PARAKEET_MODEL_NAME=whisper-1` leaves
`whisper-1` on Whisper and only `parakeet` selecting Parakeet.

A Parakeet request falls back to the default Whisper chain when Parakeet is
unavailable on the host (`VOXHELM_PARAKEET_BIN` not found,
`VOXHELM_PARAKEET_MODEL_DIR` empty or without `config.json` and
`model.safetensors`) or when the request names a `language` Parakeet does not
support (it supports bg cs da de el en es et fi fr hr hu it lt lv mt nl pl pt
ro ru sk sl sv uk). Without `language`, Parakeet detects the language itself and
does not report it, so there is no fallback for audio in an unsupported
language; send `language` when that matters. A Parakeet run that fails for
another reason returns HTTP 500 like any other backend failure. Every fallback
is logged as a warning, `stt backend unavailable backend=parakeet
request_model=parakeet, falling back to whispercpp: <reason>`.

Every transcription response names the backend and model that produced it
(when the backend reports them) in the `X-Voxhelm-Backend` (`parakeet`, `whisper.cpp`, `mlx-whisper`,
`whisperkit`) and `X-Voxhelm-Model` headers; the response body keeps the
OpenAI shape. A Parakeet request answered by whisper.cpp therefore shows
`X-Voxhelm-Backend: whisper.cpp`:

```bash
curl -sS -D - -o transcript.json -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -H "Authorization: Bearer replace-me" \
  -F "file=@dictation.m4a" \
  -F "model=parakeet" \
  -F "language=de"
```

The `parakeet` backend runs the CLI once per request and loads the model each
time, unlike the resident `parakeet-mlx` backend of the Wyoming sidecar. On the
Studio a 15 s German dictation took 0.6-1.7 s end to end with Parakeet and
2.9-3.0 s with `whisper-1` (whisper.cpp large-v3), measured 2026-12-10.

### Cohere Transcribe 2 for dictation

`model=cohere` (or `cohere-transcribe-2.0`, the value of
`VOXHELM_COHERE_MODEL_NAME`) runs Cohere Transcribe 2 (2B, Apache-2.0) through
mlx-audio inside the control process. The model is loaded on the first such
request (about 3 s) and stays resident (about 4.3 GB), so a 10 s dictation takes
about 0.2 s of inference. It needs the `cohere` extra (`uv sync --extra cohere`,
Apple Silicon only) and `VOXHELM_COHERE_MODEL_DIR`, a local copy of
`mlx-community/cohere-transcribe-2.0-bf16` at a pinned revision (all files of
the snapshot; Voxhelm checks for `config.json`, `model.safetensors`,
`processor_config.json` and `tokenizer.json` and treats a directory without
one of them as unavailable); the model is only
ever loaded from that path, never from the Hugging Face Hub. Replacing the
files at that path makes the next request load them again. One MLX model runs
at a time in the control process: Cohere and the mlx-whisper fallback share a
lock.

MLX keeps freed buffers for reuse, by default up to nearly the whole memory.
With Cohere a long recording leaves buffers of another size with almost every
decode window, so the cache grew with the length of the recording. Before a model
loads, Voxhelm therefore caps this cache at 1 GiB for the whole process
(`transcriptions/mlx_memory.py`). That covers every model Voxhelm runs through
MLX in its own process: Cohere and mlx-whisper in the control process, the
Wyoming sidecar (Parakeet included) and the remote workers. The model itself is
in use, not cached, and comes on top. Measured 2026-12-31 on the Studio with a
101 min episode and word timings: without the cap the process reached 12 GB
after 36 s and was stopped there; with it the whole episode took 104 s, the
process stayed below 6.7 GB, and the text was the same as from an uncapped run.
A 10 s dictation keeps 0.07 GB in the cache, so the cap does not touch it.
mlx-whisper pads every window to 30 s and levelled off at about 2.2 GB of cache
without the cap.

Cohere knows 14 languages (ar de el en es fr it ja ko nl pl pt vi zh). A
request for another `language`, a missing extra or an empty or incomplete model
directory falls back to the default Whisper chain, logged like the Parakeet
fallback. Without `language` Cohere picks the language itself; Cohere
recommends sending it for clips under 4 s. `prompt` is ignored: the model takes
no prompt, vocabulary or hotwords. `VOXHELM_COHERE_TRANSCRIPT_MODE=clean`
drops fillers and repetitions; the default `verbatim` keeps them. Cohere
decodes windows of up to 35 s, cut at quiet points. For `verbose_json` and
`vtt` (and for batch jobs) it also times every word with the alignment heads of
the checkpoint, which costs about 30 ms on a 10 s dictation, and the segments
are sentences built from those words; `json` and `text` skip that and keep one
segment per window. A segment ends after a word with `.`, `!`, `?` or `…` (closing quotes or
brackets may follow) or before it would grow past 30 s, and a sentence may run
on into the next window. The segment text is cut from the decoded text, so
punctuation that is not a word of its own (a dash, Chinese `。`) stays. When mlx-audio cannot align the words of a window it
fails the whole run; Voxhelm then decodes the audio again without word timings
and returns one segment per window, logged as `cohere word timestamps
unavailable`.

Why it is the dictation model, and why `whisper-1` stays on Whisper: on 58 real
German and English dictations of the owner (ops-meta
`reviews/asr-recherche-20261210.md`) Cohere got 90.5 % of the technical terms
right against 86.5 % for whisper.cpp large-v3 on one processor and 82.5 % for
Parakeet, with fewer than half the word errors and no hallucinated text on
unintelligible audio. The other sync clients (podcast archive, voice memos,
OpenClaw voice notes) send `whisper-1` and rely on Whisper's long-form
behaviour, and the model was three days old when it was added, so dictation
clients choose it by name instead of it replacing the default.

### Cohere Transcribe 2 for batch jobs

A transcription job (`POST /v1/jobs`) with `"model": "cohere"` (or
`cohere-transcribe-2.0`) runs Cohere instead of the default chain; `auto` and
the Whisper names are unchanged. The job gets the sentence segments described
above, so `vtt`, `json`, `dote` and `podlove` carry sentence cues, diarization
labels them by overlap like Whisper segments, and known-speaker jobs with the
re-cut split them at speaker changes with Cohere's word timings. Dictation
replacements never apply to jobs.

- Local execution: Cohere in the control process, then the default Whisper
  chain when Cohere is unavailable there or does not know the job's `language`.
- `remote_pull`: a worker that advertises `cohere` claims the job with Cohere
  and the configured default target as `fallbacks`; a worker without Cohere
  claims it with the default target alone, so the job never waits for a Cohere
  worker. A job whose `language` Cohere does not know goes to the default
  target directly. The result metadata names the backend that ran. A worker advertises
  `cohere` (and the model `VOXHELM_COHERE_MODEL_NAME`) while mlx-audio is
  installed (the `cohere` extra) and `VOXHELM_COHERE_MODEL_DIR` is complete,
  checked on every heartbeat. The worker loads the model for each Cohere job
  and releases it when the transcription ends (also after a failure), before
  diarization: during the job it holds about 4.3 GB of MLX memory, between
  jobs nothing, so on a host whose control service keeps Cohere for dictation
  there is no second resident copy. The reload costs about 1-2 s per job
  (the 4 GB model from the page cache on the Studio). Measured 2026-12-15 on
  the Studio: a worker-like process with the model loaded 5.3 GB footprint,
  after the release 0.11-0.17 GB.

mlx-audio decodes a long recording in windows of at most 35 s without overlap,
cut at a quiet point. Next to a cut a word has context on one side only, and
there words are doubled, lost or misheard several times as often as elsewhere.
So every cut is decoded once more with 12 s of audio on each side, and the words
within about 2 s of the cut are taken from that second hearing
(`transcriptions/backends/cohere_seams.py`). The text changes over at two
neighbouring words that both hearings have alike; without such a place the first
hearing stays. Farther from a cut the two hearings differ only by chance, so a
second pass over the whole recording gained nothing. On eight German episodes
the second hearing took away 8 % of all wrong words. The price is about 70 % more
time: 87 s instead of 50 s for a 74 minute episode on an M4 Max (2026-12-31).

Remote workers read their own `VOXHELM_COHERE_TRANSCRIPT_MODE`; `clean` suits
published transcripts (it drops fillers and repetitions much as Whisper does),
while the control process keeps `verbatim` for dictation.

Measured on the Studio (M4 Max, 2026-12-14; ops-meta
`reviews/cohere-batch-20261214.md`) on three episodes (Django Chat, English,
56 min; two Python Podcast episodes, German, 70 and 43 min), before the second
hearing at the cuts existed: Cohere with word
timings took 42-73 s per episode against 194-307 s for whisper.cpp large-v3 on
one processor (what the workers run for `auto` jobs) and 127-213 s for
mlx-whisper large-v3. Its word starts lie within 0.07-0.08 s (median) and
0.17-0.20 s (p90) of Parakeet's; its sentence segments start within 0.29-0.38 s
(p90) of Parakeet's word starts, whisper.cpp's segments within 0.44-0.60 s. A
sample of the differences to Whisper showed mostly kept repetitions and
fillers (verbatim) and, in German, clearly better technical terms (PyPy,
mypy, Pyrefly, "Bill of Materials" where Whisper wrote "pipi", "mypi", "pi
refly", "bildung mit t reels"); Cohere hyphenates German compounds less
("Frozen Dict").

### Checking a correction at the sound

A correction made from the text alone, by a person or a language model, may be
plausible and still not what was said. `POST /v1/audio/text-scores` asks
Cohere's decoder how well given texts fit a short clip:

```bash
curl -X POST http://127.0.0.1:8000/v1/audio/text-scores \
  -H "Authorization: Bearer $VOXHELM_TOKEN" \
  -F file=@clip.wav -F language=de \
  -F 'texts=["Das ist ein Symphony Projekt.", "Das ist ein Symfony Projekt."]'
```

The answer is `{"scores": [...]}`, one log-probability per text in the order of
the request. A score alone says little; compare texts that differ only in the
word in question, with about ten seconds of the transcript on each side of it,
cut where the clip is cut. A difference near zero or above means that the sound
supports the new text as well as the old one. Measured on German podcasts
(ops-meta `reviews/transkript-qualitaet-20261231.md`): of a language model's
proposals for misheard words, two judging language models called 191 of 215
better when the new text scored at most 6 below the old one (20 for words from
the show notes), and 11 no better.

- `file`: at most 35 seconds, the model's window. The whole request may be 3 MiB,
  so send 16 kHz mono (35 s are 1.1 MB as WAV). `texts`: a JSON list of 1 to
  32 strings of at most 2,000 characters. `language`: required, one that Cohere
  knows.
- The service process answers with its resident Cohere model. Without one
  (`VOXHELM_COHERE_MODEL_DIR` empty, or not installed) the answer is HTTP 503;
  there is no fallback, because the Whisper backends cannot do this.
- One request with two texts takes about 0.15 s on an M4 Max.

### Dictation replacements

With `VOXHELM_DICTATION_REPLACEMENTS_FILE` set, sync responses for the
dictation models (the Cohere and Parakeet names) go through a list of word
replacements after transcription: fixed spellings for names and terms that the
models mishear the same way again and again ("Merch Request" to "Merge
Request", "Cloud Code" to "Claude Code", "GPT-6 Soul" to "GPT-6 Sol"). The
file holds one rule per line; see
[`config/dictation_replacements.example.txt`](config/dictation_replacements.example.txt):

```text
Merch Request, Merch-Request, MerchRequest => Merge Request
```

Matching is literal and case-insensitive and only takes whole words: a rule
never fires inside a longer word ("Soul" leaves "Soulmusik" alone), a hyphen
counts as a word boundary ("Soul-Review" becomes "Sol-Review"), a space matches
any whitespace, and the longest spelling wins. A rule written in lowercase on
both sides is an ordinary word and keeps a capital at the start of a sentence
("Merchen" becomes "Mergen"); any other replacement is used as written. A
spelling ending in a period ("Voice Inc.") keeps the period when it ends the
sentence. The replacements change `text` and, each on its own, every
segment's text, so all response formats carry them; a spelling split across
two segments (a sentence boundary inside "Merch Request") is replaced in
`text` only. The `X-Voxhelm-Replacements` header says how many were made in
`text` (`0` when none matched, absent when the rules did not run). Batch jobs and
Wyoming never use them.

A deployment keeps its own rules, made from its own recurring mistakes; the
production rules are deployment configuration (ops-control), not part of this
repository, because they contain private names. Their starting set, 16 rules
counted in the owner's VoiceInk dictations outside the test set of the ASR
research, lifts Cohere from 90.5 % to 96.8 % of the terms on the 58-clip test
set and Parakeet from 82.5 % to 88.1 %, without a wrong replacement; across
all 6955 dictations 143 of the 144 matches were the intended term and one was
unclear. Add a rule only for a recurring mishearing whose spelling means
nothing else in dictation (a bare "Cloud" is sometimes really the cloud, so it
has no rule). The file is read again when it changes, without a restart; a
file that does not parse or cannot be read fails sync requests in scope with
HTTP 500 naming the problem, rather than silently skipping the rules. Empty
`VOXHELM_DICTATION_REPLACEMENTS_FILE` (the default) switches the rules off;
`VOXHELM_DICTATION_REPLACEMENTS_SCOPE` is `dictation` (default), `all` (every
sync request, `whisper-1` included) or `off`. To use the same
rules in VoiceInk, see [docs/voiceink-dictionary.md](docs/voiceink-dictionary.md);
when VoiceInk transcribes through Voxhelm, keep both lists the same.

`evals/dictation_endpoint_bench.py` sends a set of clips to a running sync
endpoint and records text, latency and the `X-Voxhelm-*` headers per clip, in
the shape the research's `score.py` reads.

## Batch Large-Input Contract

Stage oversized/private/local audio into Voxhelm first:

```bash
curl -X POST http://127.0.0.1:8000/v1/uploads \
  -H "Authorization: Bearer replace-me" \
  -F "file=@large-private-episode.mp3"
```

Then submit the existing batch job with `input.kind=upload`:

```bash
curl -X POST http://127.0.0.1:8000/v1/jobs \
  -H "Authorization: Bearer replace-me" \
  -H "Content-Type: application/json" \
  -d '{
    "job_type": "transcribe",
    "priority": "normal",
    "lane": "batch",
    "backend": "auto",
    "model": "auto",
    "input": {"kind": "upload", "upload_id": "replace-me"},
    "output": {"formats": ["text", "json"]},
    "task_ref": "archive-item-123"
  }'
```

Staged uploads are stored in Voxhelm's configured artifact backend before
execution. Local Django Tasks jobs check the stored object's size when opening it
and the completed temporary copy's size against the recorded upload size. A
mismatch fails the job before transcription and removes the temporary copy.
Django Tasks jobs delete the temporary staged object immediately after
materialization; remote worker jobs delete it after a successful completion
records the worker-copied job-owned source artifact. Terminal remote failures
release the staged upload claim so the same `upload_id` can be retried until the
staged object expires. Unclaimed staged uploads expire after
`VOXHELM_STAGED_INPUT_RETENTION_SECONDS` and are opportunistically cleaned on
later staging/submission requests.
An upload that is interrupted or fails while Voxhelm copies it to local disk
(client disconnect, disk write error) removes its partial temporary file, so a
failed staging request leaves no local audio behind.
Staging registers the upload in the database before it writes the object to the
artifact backend. The registration carries a 24-hour in-progress lease.
Completion must still own that lease, and
`VOXHELM_STAGED_INPUT_RETENTION_SECONDS` counts from successful completion.
If the lease expires or cleanup removes the registration before completion,
`POST /v1/uploads` returns HTTP 400 asking the producer to stage the media again.
Voxhelm deletes the late object through the same cleanup used for failed uploads
and database updates. If deletion fails, Voxhelm keeps or recreates the row as
already expired so the next cleanup can retry. Failed cleanup diagnostics cannot
prevent recording that expiry or replace the original staging error.
Before completion, the artifact store's reported byte count must match the
nonempty temporary copy. A mismatch returns HTTP 500 and triggers the same
cleanup using the backend and key registered for the upload.
The staging byte ceiling is checked against both the declared size and the
actual chunks before they are written to the temporary file. An over-limit
stream removes its partial file and publishes no object or staging row. An
exact-limit stream is accepted; staging and job metadata use the copied size.
If the local copy contains zero bytes, `POST /v1/uploads` returns HTTP 400
and removes the temporary file. The refusal creates neither a staging row nor an object.
Expiry cleanup re-fetches each candidate and rechecks expiry and its job claim
inside the same database write/row lock used by submission, holding it through
object deletion and row removal. A claim committed after candidate enumeration
keeps the input while its job is active. Expired unclaimed inputs and inputs
whose owning job has finished can be removed. During admission, a failed
deletion keeps the row expired for retry and attempts to move it behind other
expired candidates before logging a warning. A warning handler failure does not
interrupt the remaining cleanup attempts or the new upload. Admission examines
at most four cleanup candidates per request.
If the artifact backend, filesystem root, S3 endpoint, or bucket changes after
staging, submitters must stage the media again; Voxhelm rejects `upload_id`
values whose store identity no longer matches the active artifact store.

Job numeric fields reject booleans and numbers that cannot be represented as
finite floats with field-specific HTTP 400 errors before any job is saved.
Ordinary finite numbers and existing synthesis speed bounds remain supported.

Producer and operator artifact downloads stream bounded reads from the artifact's
recorded filesystem/S3 store, including asynchronous reads under ASGI. Before
sending download headers, Voxhelm compares the recorded artifact size with the
open file descriptor's size or the S3 GET response's reported `ContentLength`.
S3 must report a matching nonnegative integer `ContentLength`. Missing, invalid
or mismatched size metadata closes the reader and returns HTTP 503 before any
artifact bytes are sent. When either store refuses a reader, it attempts to
close it once. A close failure attempts a fixed warning, and failure of that
warning leaves the original refusal intact. Closing or cancelling a streaming
response closes its reader once the active read settles. Authorization, private
cache headers and recorded content types still apply. A missing stored object
returns HTTP 404.
S3 missing-object codes are recognized only as strings in a valid error mapping.
Malformed S3 error envelopes and other supported storage and configuration failures
before response headers return HTTP 503 with a bounded JSON error and no storage
details. If closing the filesystem parent directory fails after opening the
reader, Voxhelm closes the reader and reports the directory error through the
same storage error boundary.
Rows are kept for diagnosis and retry. A read failure after headers have been
sent terminates the stream with the status already sent.

The operator console lists each exposed artifact in the supported transcript
formats for a completed job. Links use the exact artifact name and include that
name in the label when several artifacts share a format. Downloads require a
staff session that owns the transcript job and an exposed artifact. Older
format-only links work when exactly one exposed artifact matches the format.
Missing or ambiguous matches return HTTP 404.

Local Django Tasks execution atomically claims a queued job for its expected
task ID. Replayed, already running, terminal, or stale-task invocations return
`execution: not_claimed` without consuming input or starting inference. The
executor alone sets running/success states; backend polling can resolve failed
unfinished tasks, but cannot revive terminal jobs or take the execution claim.
Success, failure and artifact publication check the same task ownership.
If the final success update no longer owns the row, local batch transcription
and synthesis tasks return `execution: not_claimed` with the job ID.
On exit, a local transcription task independently tries to remove its
temporary input and extracted audio and to retire any remaining staged upload.
Cleanup errors preserve the task outcome. Warnings identify only the failed
cleanup stage.

A local worker or server that is killed (a crash, power loss, a kill during a
deploy) leaves no outcome behind. The next one settles that work when it starts:

- `manage.py db_worker` puts the job of each running task of its queues back into
  the queue, once: the job keeps its ID, goes back to `queued` and starts over.
  It marks a job failed that was put back before, or whose staged upload is
  already gone. Voxhelm extends the command of `django_tasks_db`; its options
  are unchanged.
- The ASGI server marks direct transcriptions of the operator console failed
  before it serves requests. `runserver` and WSGI servers do not.

Such a failed job says "The job was interrupted because its process stopped.
Submit it again."; a resubmission with the same `task_ref` creates a new job. A
job that used a staged upload needs a new upload and its `upload_id`, as after
any other local failure.

Each process holds a shared lock on `<database file>-db_worker.lock` or
`<database file>-server.lock` until it ends. A starting process recovers only when
no other process holds the lock, so a second worker or server never touches work
that is still running; it logs that it skipped the recovery. Remote jobs are not
affected: they recover through their lease.

Local artifacts use fresh `jobs/<job-id>/allocation-<uuidhex>/<filename>` keys.
The artifact row switches references in a database transaction, preserving the
previous bytes on metadata failure. Previous objects are queued for deletion
only after commit; failed allocations are compensated through the same recorded
store identity and reference checks. Deletion failures stay queued for the
existing prune command to retry. Other references preserve shared objects.
Retention accepts these allocation keys alongside existing local and remote
attempt keys; download URLs and artifact names stay stable. Empty allocation
directories may remain after object cleanup; retention removes stored objects.

### Private filesystem artifacts

Filesystem keys must be nonempty relative paths without empty, `.` or `..`
segments. All I/O rejects symlinks in keys (including aliases inside the root),
using directory descriptors and no-follow opens. A configured root symlink is
resolved once when the store is created. The configured root and its
ancestors must be trusted administrator-owned paths; untrusted users must not
be able to rename these directories. Retention still lists symlink entries so
its existing ownership checks can refuse unsafe deletion.
During traversal, the store takes ownership of each child descriptor before
closing its parent. If the parent close fails, traversal stops before accessing
the artifact, attempts to close the child once and propagates the parent error.

New artifact directories use mode 0700 and published objects use mode 0600.
Writes use private sibling temporary files and check each write count. After
flushing, Voxhelm checks the file size against the transferred bytes before
atomically replacing the final object. Readers see the previous complete object
until replacement; failed writes preserve old bytes and attempt temporary cleanup.
If cleanup also fails, a fixed warning is logged and the original write error survives.
Existing directory modes are not changed. These guarantees apply to the
filesystem store; S3 behavior is unchanged. Adoption requires an application or
worker update; no deployment is performed by the change itself.

### Bounded cleanup progress

Upload admission and upload-backed job submission try at most four expired staged
uploads. Each candidate uses the maintenance deletion policy in its own locked
transaction, with an expiry/claim recheck, a key ownership check and protection
for objects still referenced by another row. On the filesystem backend that
reference check resolves every artifact and staged-upload row, so each admission
candidate costs time proportional to the stored rows (the filesystem backend is
meant for small installations). The separate profile backstop runs during
maintenance.
A refusal or deletion failure retains the candidate for retry, and the bounded
pass continues so a healthy new upload can proceed. Warnings log only the upload
ID, without storage keys or raw exception details. Expiry removal
is eventual; maintenance retries failures. A failed candidate's `expires_at` moves to
the time of the failure: it stays expired, but later passes reach older healthy
uploads first, so repeatedly failing rows cannot starve the bounded pass.
The maintenance command below also drains expired unclaimed/finished-job uploads.

`prune_job_artifacts --batch-size 100` examines at most 100 rows in each of five
phases (artifacts, pending deletions, attempt prefixes, staged uploads, job metadata),
plus one lookahead row per phase. Results are bounded to this batch. The command saves the cursor in the database automatically, including on reported
storage failures, so existing scheduled invocations resume without new arguments.
An exhausted sweep resets to `{}` to retry failures/refusals and pick up rows inserted
behind the cursor. `--cursor '<json>'` accepts a JSON object that overrides the
saved starting point. Use `{}` to restart a sweep. The command validates the
cursor override and positive integer batch size before creating or updating
shared progress. Cursor publication uses a generation compare-and-swap:
overlapping runs may repeat deletion checks, but a stale run cannot overwrite a
newer continuation.
It reports that its continuation was not saved; retry without `--cursor` to use the
current saved progress. No cursor lock spans storage calls.
A dry run starts at `{}`, uses the same limits and never updates saved progress; its cursor is for preview only. Do not pass a dry-run
cursor to a deleting run. Each prefix still lists its own objects for the existing
all-objects allowlist check. A sweep can leave newly eligible job rows for the next sweep.

Use `--format json` for one compact batch receipt on stdout. In `mode: dry-run`,
the deletion counts and artifact bytes are projections. Each phase reports its
own counts. Refused objects stay in place. Storage failures count toward
`failed` and give a nonzero exit status after the receipt is written.

To preview the next batch, pass the nonempty `next_cursor` to another dry run:

```bash
uv run python manage.py prune_job_artifacts --dry-run --format json > preview.json
cursor=$(jq -ce '.next_cursor | select(length > 0)' preview.json) &&
  uv run python manage.py prune_job_artifacts --dry-run --format json --cursor "$cursor"
```

An empty cursor ends this sweep. The receipt's `cursor_status` is `preview` for
a dry run, `saved` when this batch published its cursor, or `superseded` when
another run advanced shared progress first. To continue a deleting run, omit
`--cursor` so the command uses the latest saved progress.

### Job artifact retention (D-09)

Every batch transcription job keeps a job-owned copy of its input (`source`
artifact, non-exposed) and, for video, the extracted WAV (`extracted_audio`).
Remote workers upload the same two kinds. These are intermediates, so they are
pruned by a periodic management command:

```bash
uv run python manage.py prune_job_artifacts --dry-run   # list only
uv run python manage.py prune_job_artifacts
```

- `extracted_audio` is deleted once the job is terminal (succeeded, failed,
  canceled or expired);
- `source` is deleted when the job finished more than
  `VOXHELM_SOURCE_ARTIFACT_RETENTION_SECONDS` ago (default `86400`, 24 h;
  `0` deletes it on the next run after the job finished);
- transcript, speaker-sidecar and speech artifacts, and anything marked exposed,
  are never touched, except for jobs of a transcription profile with a backstop
  (below); queued and running jobs are never touched.
- every artifact of an `ad-analysis-v1` job (any kind, exposed or not) is deleted
  once the job finished more than 7 days ago, and its job row with it (the row
  holds the transcript text), whether or not the producer deleted the job itself
  (see [Transcription Profiles](#transcription-profiles)). The same run deletes
  what the job's remote attempts stored below their artifact prefix without a
  completion registering it (a rejected, failed, retried or abandoned attempt;
  the prefix of every profile attempt is recorded at claim time), a staged
  upload the job still holds (a completion whose staged-object deletion failed),
  and the job's Django task result. This backstop is owned by the profile and
  applies even with `VOXHELM_JOB_METADATA_RETENTION_SECONDS=0`.
- files that remote attempts of any other job stored are deleted once the job has
  failed for good and finished at least 24 hours ago. Queued, running and succeeded
  jobs keep theirs: if a later attempt succeeds, the files of the earlier, failed
  attempts stay too. The rule covers attempts leased since 2026-12-22 (UTC); older
  versions did not record the prefixes of these jobs, and their files stay in place.
  On S3 the control plane lists the recorded prefixes, so its credentials need
  `s3:ListBucket` for them, as they already did for profile jobs.

Deletion is allowlist-based: only an object voxhelm generated for that job is
ever deleted, i.e. a key ending in exactly `jobs/<job_id>/<artifact name>` or
`jobs/<job_id>/attempt-<n>/<artifact name>` or
`jobs/<job_id>/allocation-<uuidhex>/<artifact name>` below the artifact prefix it was
written under (so a later `VOXHELM_ARTIFACT_PREFIX` change does not block
retention), with no empty, `.` or `..` segments; a staged upload's key must end in exactly
`staged-inputs/<upload_id>/<filename>`. On the filesystem backend the resolved real path
must also equal the literal path under the root (no symlinks) and the file must
not be hard-linked. Anything else is refused: the row and object stay, and the
command (and `--dry-run`) lists it as refused; refused queued deletions stay
queued. A default drain takes at most 100 entries, ordered by the fewest prior
default-drain attempts and then by ID. Refused and failed entries stay queued
and move behind entries with fewer attempts. Diagnostic logging is best effort.
A logging failure leaves the deletion outcome intact and the drain proceeds
to the next entry. The maintenance command uses its saved per-phase cursor.
An allowed object that another artifact row or
staged upload still references after resolution (store identity, real path
and inode, canonical S3 endpoint and exact key) is also kept; only its row
goes. S3 endpoints with an explicit default port compare equal to those without
it. IPv6 hosts retain their brackets when compared, so the port and the last
address group stay distinct.

For filesystem cleanup, each deletion resolves the recorded root afresh. The
allowlist, shared-reference check and deletion use that same resolved root even
if a configured root alias changes during the operation.

The command deletes the stored object (filesystem or S3/MinIO) first and then
the row; an already-missing object counts as deleted. If an object cannot be
deleted the row is kept for the next run and the command exits non-zero. When a
remote completion replaces a job's artifact rows, the replaced non-exposed
`source` / `extracted_audio` objects that pass the allowlist and that no kept
or final artifact shares are queued (`PendingArtifactDeletion`, in the same
transaction) and deleted right after the commit; a failed deletion stays queued
and the next `prune_job_artifacts` run retries it. On the filesystem, the swap
checks exact locations and builds one device-and-inode index for existing
protected objects so it can recognize aliases during queueing. A completion
retry from the same worker and lease still matches after pruning removed those
intermediates.
Each deletion re-checks its candidate, the allowlist and the references under
the database write lock, so overlapping runs are safe. If the cleanup process dies
after object deletion but before commit, the ownership row rolls back; the next
prune treats the missing object as deleted and removes that row. Independently
referenced objects remain protected across this retry.
S3 deletions use one try with a 2-second connect and a 2.5-second read timeout, because
they hold that lock; other database writers wait up to 30 seconds for it. Once a store
cannot be reached, a run counts its remaining objects of that phase as failed without
trying them, and the next run retries them. Attempt prefixes are listed before the lock
is taken.

Remote success is committed before staged-input cleanup. A store that confirms
the object is already absent, for example with S3 `NoSuchKey`, lets cleanup remove
the staged row. For transport or ambiguous deletion errors, Voxhelm logs the
staged upload ID and keeps the row for retry. An identical completion request
from the same worker and lease retries cleanup and preserves the committed
manifest and finish time. Changed result metadata is refused with a conflict.

After a connection failure, request timeout or HTTP 503, the remote worker sends
the same completion again, up to five times after pauses of 1, 5, 15, 30 and 60 seconds
(each at most the HTTP timeout), including the original processing time and artifact
manifest. It repeats the upload of a finished result after the same pauses, whatever
the HTTP timeout, when the store cannot be reached or answers HTTP 429 or 5xx. A failure
report is repeated like the completion, also after HTTP 429 and any 5xx, because a lost
report leaves the job leased until the lease expires. Local background jobs repeat their
uploads after the same pauses. Workers up to 0.1.18 send the
completion once more and repeat neither the upload nor the failure report. The server answers 503 when the
artifact store cannot be reached or returns HTTP 429 or 5xx, when the verification
budget runs out, and when the database stays locked. Each send has the configured HTTP timeout. Inference runs
once. Heartbeats continue during uploads and completion. A heartbeat conflict can arrive
after the server has committed, so the completion response decides the outcome.
If the last replay is unconfirmed or the lease is refused, the worker reports an
error locally. The server keeps any committed success and recovers an outstanding
lease through normal expiry. Other HTTP 5xx statuses and unreadable success
responses also leave settlement to the server, without a replay. Until expiry,
an outstanding lease occupies the worker’s claim slot.

`tests/test_remote_recovery_contracts.py` covers these boundaries with process
death, reopened connections and a portable synthetic object store.

After the artifacts (and the queued deletions), the same command deletes old
job metadata: the `Job` row of a terminal job that finished more than
`VOXHELM_JOB_METADATA_RETENTION_SECONDS` ago (default `7776000`, 90 days; the
job's `finished_at`, else its last update; `0` disables job metadata pruning).
A job is only deleted once it owns nothing anymore: no artifact row of any kind
(so intermediates must have been pruned first, and a job whose intermediate was
refused, failed to delete or is not yet past source retention keeps its row),
no queued `PendingArtifactDeletion`, no recorded remote attempt prefix and no
staged upload still claimed by it. Transcript, speaker-sidecar and speech artifacts are kept indefinitely and are
served through their job, so a job that still has them keeps its row. A
profile job past its backstop loses those artifacts in the same run and its row
then goes regardless of the metadata retention. Queued and running jobs are
never deleted. Each batch re-checks these conditions under
the database write lock. Metadata pruning and explicit job deletion look up
queued deletions through a `job_id` index. The general retry drain uses its
separate retry-order index. Deleting a job also frees its `task_ref`, so a later
submission with the same `task_ref` creates a new job. `--dry-run` lists the
job rows a real run would delete, counting the artifacts and queued deletions
that run would remove first as already gone.

Voxhelm does not schedule the command itself. In production the ops-deploy `voxhelm`
service runs it every hour through launchd. Elsewhere, run it from cron or a systemd
timer (hourly is enough) on the control plane, with the same environment as the service.

Current scope note: batch staged uploads are audio-only in this slice. URL
audio and URL video keep working on the existing path. Uploaded video and true
service-owned chunk splitting/stitching are still explicitly deferred.

## Transcription Profiles

A batch transcription job can name a profile instead of a backend and model. A
profile pins every setting that changes its output, never falls back to another
engine, and is versioned: any change to its settings is a new profile name.
`ad-analysis-v1` (the podcast server-side ad analysis) runs Parakeet TDT through
`parakeet-mlx` with 30 s chunks, 5 s overlap, full attention and no
`--max-duration`, whatever the deployment's `VOXHELM_PARAKEET_CHUNK_SECONDS`,
`VOXHELM_PARAKEET_OVERLAP_SECONDS` and `VOXHELM_PARAKEET_MAX_SENTENCE_SECONDS`
say (it uses `VOXHELM_PARAKEET_BIN`, `VOXHELM_PARAKEET_MODEL_DIR`,
`VOXHELM_PARAKEET_MODEL_NAME` and `VOXHELM_PARAKEET_TIMEOUT_SECONDS`). The
transcript is not sanitized. For a German job (`language_hint` `de`) the
profile then runs the German drift check (D-28): it counts English and German
function words in every 30 s grid window `[30k, 30k + 30)` of the Parakeet
word starts, flags a window with at least 4 English ones that are at least
10 % of both, re-transcribes each flagged window with whisper large-v3-turbo
(window transcription, below), and keeps the retry only if it reports the
requested window start, detects German with probability in `[0.9, 1]`, and
supplies usable in-window words. It then replaces every Parakeet word starting
in the window with the admitted retry words. A job may also carry the edges of
the episode's sponsor chapters (`chapter_marks_ms`, D-29). The profile then
transcribes the `turbo-window-v1` word window around each mark with the same
turbo model (chapter windows, below). The profile needs its runtimes on every host
(Parakeet, `whisper-cli` with the pinned turbo model, and ffprobe), whatever the
job's language.

```bash
curl -X POST http://127.0.0.1:8000/v1/jobs \
  -H "Authorization: Bearer replace-me" \
  -H "Content-Type: application/json" \
  -d '{
    "job_type": "transcribe",
    "profile": "ad-analysis-v1",
    "language_hint": "de",
    "input": {"kind": "upload", "upload_id": "replace-me"},
    "output": {"formats": ["json"]},
    "chapter_marks_ms": [1591000, 1701741],
    "task_ref": "smart-skip-<sha256>"
  }'
```

- `language_hint` is the feed language. Parakeet takes no language argument;
  the hint is normalized (`de-DE` -> `de`), recorded with the job, and a hint
  outside Parakeet's 25 languages is rejected with 400. A profile job takes no
  `language`, no `model` other than `auto`, and no diarization.
- Besides the requested transcript formats the job always writes
  `words.json` (`result.artifacts.words`):
  `{"schema_version": 1, "profile": ..., "identity": {...}, "words": [{"w", "s", "e", "c"}, ...], "drift": {...}}`
  with one entry per word (a token starting with a space starts a word; other
  tokens join it), start and end in seconds and `c` the mean token confidence,
  all rounded to 3 decimals. Words of an accepted turbo retry have `c: null`.
  The words carry the drift check's splice; the transcript formats stay
  Parakeet's sentences.
- `words.json` also holds the drift check's records, `"drift"`:
  `{"rule": "fw-en4-share10-v1", "checked": true, "language": "de", "reason": null,
  "summary": {"windows", "flagged", "accepted", "rejected", "retry_seconds"},
  "windows": [{"t", "en", "de", "flagged", "words_before", "words_after"}, ...]}`,
  where a flagged window adds `language`, `p`, `accepted`, `retry_words` and
  `retry_seconds`. For other languages `checked` is `false`, `reason` says why
  and `windows` is empty. They are part of the words artifact, so `DELETE` and
  the backstop remove them with it.
- `chapter_marks_ms` (optional, only with a profile): whole milliseconds of file
  time, 1 to 256 of them, each in `[0, 24 h]`, strictly increasing; anything
  else is rejected with 400, and the marks are part of the `task_ref` identity.
  A mark after the media's end (ffprobe's duration, rounded to milliseconds)
  fails the job before Parakeet runs. The job then also writes
  `chapter_windows.json` (`result.artifacts.chapter_windows`):
  `{"schema_version": 1, "profile", "rule": "turbo-window-v1", "identity": {...}, "duration_ms",
  "summary": {"windows", "ok", "seconds"}, "windows": [{"mark_ms", "ok", "clip_start", "shift",
  "exit_codes", "seconds", "words": [{"w", "s", "e"}, ...]}, ...]}`, one window
  per mark in order, words in file seconds; `ok: false` (no words) when
  whisper.cpp failed on all five clips. `result.metadata.chapter_windows` holds
  its identity and summary. Without marks nothing changes. A remote worker gets
  the marks with the claim, and its completion must include an exposed
  `chapter_windows.json` and the pinned chapter windows identity (only its
  whisper.cpp version is taken), or it is refused.
- `result.metadata.profile` and the artifact's `identity` record the engine:
  profile name, model name, the model's repo, commit and weights checksum (from
  the deployment's `VOXHELM_MODEL_REVISION` marker in the model directory, or a
  Hugging Face snapshot directory name), the `parakeet-mlx` and `mlx` versions
  of the CLI's environment, the profile settings, the drift check (`drift`:
  rule, thresholds, function-word list hash, acceptance, and `retry` with the
  whisper.cpp version, the turbo model name, its SHA-256 and the decoding
  settings) and the language hint.
- No fallback and no silent skip: a local job without the Parakeet CLI or
  model, or without `whisper-cli` or the pinned turbo model, fails before
  Parakeet runs, and a window retry that fails fails the job; in `remote_pull`
  mode a profile job is only claimed by a worker that advertises the profile
  (`capabilities.profiles`), so it waits until one does. A worker that loses
  either model after claiming fails the attempt as retryable and the job goes
  back to the queue.
- `DELETE /v1/jobs/{id}` (producer token): removes a finished profile job's
  artifacts, their stored objects, queued object deletions, every object its
  remote attempts stored below their artifact prefix (also those no completion
  registered), a staged upload it still holds, its Django task result, and
  finally the job row, through the same allowlist, reference checks and write
  lock as `prune_job_artifacts`. `204` when everything is gone; `404` for an
  unknown job or another producer's job (so also for a repeated delete); `409`
  for a job without a profile, a job that has not finished, or one holding an
  artifact, attempt object or staged upload outside the allowlist (nothing is
  deleted); `503` when a stored object could not be deleted or listed (what was
  deleted stays deleted, retry the request).
- A profile job's task result (`django_tasks_db`) records only
  `{"job_id", "profile"}`, never the transcript.
- Backstop: `prune_job_artifacts` deletes every artifact and the row of an
  `ad-analysis-v1` job 7 days after it finished (see the retention section).

Profile word tokens require finite confidence in [0, 1] and nonnegative ordered
intervals; invalid evidence fails before words publication. A token whose start
or end lies before the previous token's (across sentences) is clamped onto the
previous token and counted in one warning per run instead of failing the job:
parakeet-mlx emits such tokens where it merges overlapping chunks, so word
starts and ends stay nondecreasing. Word fragments are joined once per word; confidence
uses a running sum/count with the existing three-decimal rounding.

Profiles capture engine provenance before inference and recheck CLI, model directory,
config, weights, revision marker and turbo runtime generations before returning any
result. The configured model name is checked too, and inference uses the admitted
resolved directory and CLI path. Replacements fail the attempt; existing complete artifacts stay intact.
CLI environment versions refresh at least every 60 seconds even with an unchanged
entrypoint; one job keeps its captured version record. Stop workers for environment
upgrades: package changes during inference have no reliable filesystem generation.

Profile model revision markers are optional only when missing. Present markers must
be regular, no-follow UTF-8 files of at most 16 KiB from one stable opened generation;
invalid, oversized or changing metadata fails before inference/publication. Parakeet
version probes read shebangs from bounded regular snapshots, own their process
group, accept at most 4 KiB across both pipes and obey
cancellation and a 60-second deadline. Missing/nonzero/oversized version responses
leave optional versions empty; uncertain retirement fails the job. Cancellable jobs
probe fresh versions rather than sharing cached results.

See `specs/2026-10-16_ad_analysis_profile.md`.

### Chapter windows (whisper turbo, `turbo-window-v1`)

For a profile job with `chapter_marks_ms`,
`transcriptions.chapter_windows.run_chapter_windows` transcribes, after the drift
check and inside the same admission, the 120 s clip
`[max(0, t - 60 + shift), +120 s)` around each mark `t` exactly as the ad
research's `asrwin120.py` did: ffmpeg to 16 kHz mono WAV, `whisper-cli` with the
pinned turbo model (`VOXHELM_WINDOW_MODEL`, the drift check's file), English,
DTW token timestamps (`-dtw large.v3.turbo`), one word per segment
(`-ml 1 -sow`), the prompt `Hello, and welcome back. Thanks!`, plain JSON, and
whisper.cpp's default decoding passed explicitly (`-t 4 -p 1 -bs 5 -bo 5
-tp 0.00 -tpi 0.20`). When whisper.cpp exits with an error (a DTW abort) the
clip is shifted by 0.7, -0.7, 1.9 and -1.9 s in turn; the pinned model is
held open and checked before and after every inference, so a changed model fails
the job even after a successful clip. Words are every non-blank segment's
stripped text with the clip start plus its offsets, rounded to 3 decimals.
Offsets of kept words must be integers with `0 <= from <= to <= 121 s`: the
120 s clip plus a 1 s tolerance, because whisper.cpp's DTW timestamps can end
slightly past the last decoded sample (the G6 research windows end at most
100 ms past the clip). Impossible offsets, like other malformed output, fail
the run, as do whisper.cpp JSON files over 8 MiB. The JSON is opened without
following a symlink or blocking and must be a regular file; missing or nonregular
output after exit status 0 fails immediately. On
the 26 episodes of the podcast gate G6 the 102 windows are identical, word for
word and to the millisecond, to the research's. See
`specs/2026-10-17_chapter_windows.md`.

Chapter inference holds the checked turbo model descriptor through each window and
inherits it via `/dev/fd/<n>`, checking both opened and named generations before
launch and after every completion. A changed model discards successful output too.
A zero exit requires a regular, bounded JSON artifact; missing output fails after
one attempt. Only nonzero DTW exits use the five clip attempts and `ok: false`.

### Window transcription (whisper turbo)

`transcriptions.windows.transcribe_window(audio_path, t)` re-transcribes the
30 s window `[t, t + 30)` of a local source file with whisper large-v3-turbo,
for the profile's German drift check (not an HTTP route, D-27; called by
`ad-analysis-v1`, D-28). It decodes the clip
`[max(0, t - 1), +32 s)` with ffmpeg to 16 kHz mono, runs `whisper-cli` with
the language detected on the clip (`-l auto`, greedy best-of 2, temperature 0
with 0.2 increments, 4 threads) and returns the words starting in the window
(`[{"w", "s", "e"}]`, file time, 3 decimals), the detected language and its
probability, and the identity (whisper.cpp version, model name and SHA-256,
settings). The model is `VOXHELM_WINDOW_MODEL`; a file whose SHA-256 is not
the pinned `1fc70f77...bc69` is refused (`BackendUnavailableError`), and no
other model is ever used. The clip lives in a temporary directory of the call;
nothing is stored. `evals/window_retry_compare.py` compares it with the
research retries (identical on 40 windows, see
`specs/2026-10-16_window_transcription.md`); `evals/drift_check_g2.py` runs
gate G2 of the whole drift check on the 22 German research episodes
(`specs/2026-10-16_drift_check.md`).

## Batch Speaker Diarization

See [offline speaker CLI contracts](evals/README.md) for evaluation admission,
coverage and output policies.

Batch `job_type=transcribe` requests can opt into speaker labels:

```bash
curl -X POST http://127.0.0.1:8000/v1/jobs \
  -H "Authorization: Bearer replace-me" \
  -H "Content-Type: application/json" \
  -d '{
    "job_type": "transcribe",
    "lane": "batch",
    "backend": "auto",
    "model": "auto",
    "input": {"kind": "url", "url": "https://media.example.com/episode.mp3"},
    "output": {"formats": ["json", "dote", "podlove", "vtt"]},
    "diarization": {"enabled": true, "num_speakers": 4}
  }'
```

When enabled, Voxhelm runs diarization after STT, aligns speaker turns to
transcript segments by largest timestamp overlap, and emits stable generic
labels such as `Speaker 1` and `Speaker 2`. Turns with non-finite start or end
times are dropped. Alignment uses an interval index, so its work grows with the
number of overlapping turns per segment rather than segments × turns. If the expected speaker count is
known, pass `diarization.num_speakers`; alternatively pass
`diarization.min_speakers` and/or `diarization.max_speakers` as pyannote speaker
hints. Verbose JSON includes `speaker` only on labeled segments. DOTe fills
`speakerDesignation`; Podlove fills both `speaker` and `voice`. WebVTT
intentionally remains unchanged in this first slice.

The default `VOXHELM_DIARIZATION_BACKEND=none` makes requested diarization jobs
fail clearly instead of silently emitting unlabeled output. A guarded pyannote
adapter is available with `VOXHELM_DIARIZATION_BACKEND=pyannote`,
`VOXHELM_PYANNOTE_MODEL`, `VOXHELM_PYANNOTE_DEVICE`, and
`VOXHELM_HUGGINGFACE_TOKEN`. `VOXHELM_PYANNOTE_DEVICE=auto` uses Apple MPS when
available, then CUDA, then CPU. Install the optional model stack with:

```bash
uv sync --extra diarization
```

`VOXHELM_HUGGINGFACE_TOKEN` is required because the default pyannote pretrained
speaker-diarization pipeline is downloaded from Hugging Face and its model terms
must be accepted by the token-owning account before first use. With current
pyannote releases this may require access to the configured pipeline repository
and its gated component repositories, including
`pyannote/speaker-diarization-community-1`. If `VOXHELM_HUGGINGFACE_TOKEN` is
unset, Voxhelm also reads the common `HF_TOKEN` environment variable.

Production diarization requires all of the following:

- install dependencies with `uv sync --extra diarization`
- set `VOXHELM_DIARIZATION_BACKEND=pyannote`
- set `VOXHELM_HUGGINGFACE_TOKEN` or `HF_TOKEN`
- keep `VOXHELM_PYANNOTE_DEVICE=auto` or explicitly set `mps`, `cuda`, or `cpu`
- accept Hugging Face access for `pyannote/speaker-diarization-3.1`,
  `pyannote/speaker-diarization-community-1`, and any gated dependency reported
  by pyannote during model loading
- for known-speaker jobs (`diarization.strategy=pyannote_known_speaker`), also
  make sure the token can download the embedding model, by default
  `pyannote/wespeaker-voxceleb-resnet34-LM`; accept its terms if Hugging Face
  asks. Embedding extraction loads it with the same token and fails when no
  token is set

The first successful run downloads model weights through the Hugging Face /
pyannote cache path and can take time. Long podcast episodes are CPU-heavy;
submit them as async batch jobs and inspect the worker logs rather than holding
an HTTP/admin request open.

Short smoke test:

```bash
curl -X POST http://127.0.0.1:8000/v1/jobs \
  -H "Authorization: Bearer replace-me" \
  -H "Content-Type: application/json" \
  -d '{
    "job_type": "transcribe",
    "lane": "batch",
    "backend": "auto",
    "model": "auto",
    "input": {"kind": "url", "url": "https://media.example.com/short-audio.mp3"},
    "output": {"formats": ["json", "dote", "podlove"]},
    "diarization": {"enabled": true}
  }'
```

After the job succeeds, verify the JSON, DOTe, and Podlove artifacts contain
`Speaker 1` / `Speaker 2` labels.

### Diarization metadata

`result_metadata.diarization` (in the job response `result.metadata.diarization`)
repeats the request's options and adds two optional fields, for anonymous and
known-speaker jobs alike:

```json
{
  "enabled": true,
  "num_speakers": 3,
  "exclusive_turns": [
    {"start": 0.51, "end": 4.2, "speaker": "Speaker 1"},
    {"start": 4.2, "end": 5.03, "speaker": "Speaker 2"}
  ],
  "quality": {
    "speaker_count": 2,
    "speakers": {
      "Speaker 1": {"seconds": 1630.2, "turns": 412},
      "Speaker 2": {"seconds": 11.4, "turns": 9}
    },
    "warnings": ["imbalanced_speaker_clusters", "speaker_count_mismatch"]
  }
}
```

- `exclusive_turns` are pyannote's `exclusive_speaker_diarization`: ordered turns
  that never overlap, in seconds. The labels are those of the transcript (for
  known-speaker jobs those of `raw_diarization_speaker`). They are extra
  information: transcript segments still get their label from the regular turns,
  which may overlap.
- `quality` counts speech and turns per label from the regular turns.
  `imbalanced_speaker_clusters` means that a label has less than 2 % of the
  speech, usually noise or a split-off voice while two people may share another
  label. `speaker_count_mismatch` means that the number of labels contradicts
  `num_speakers`, `min_speakers` or `max_speakers`. Warnings never fail a job, and
  consumers must ignore codes they do not know.

Consumers must expect either field to be missing: jobs from older workers have
neither, `exclusive_turns` is left out when pyannote does not return it, when
there are more than 8000 turns or when transcript text and turns together exceed
900 KiB of JSON with non-ASCII letters escaped (clients read at most 1 MiB of a job
response; the control plane writes it as UTF-8, where such letters take 2 or 3
instead of 6 bytes), and a known-speaker job whose additional anonymous diarization
failed has neither.

## Remote Pull Transcription Workers

Voxhelm can keep the producer-facing batch API unchanged while routing new
batch transcription jobs to trusted HTTP pull workers:

```bash
export VOXHELM_TRANSCRIPTION_EXECUTION_MODE="remote_pull"
export VOXHELM_WORKER_TOKENS="atlas=replace-worker-token"
export VOXHELM_ARTIFACT_BACKEND="s3"
export VOXHELM_ARTIFACT_S3_ENDPOINT_URL="https://minio.example"
export VOXHELM_ARTIFACT_S3_ACCESS_KEY_ID="replace-me"
export VOXHELM_ARTIFACT_S3_SECRET_ACCESS_KEY="replace-me"
export VOXHELM_ARTIFACT_BUCKET="voxhelm"
```

In `remote_pull` mode, `job_type=transcribe` submissions through `POST /v1/jobs`
are persisted as normal queued Voxhelm jobs but are not enqueued into Django
Tasks. `job_type=synthesize` continues to use Django Tasks. Switching
`VOXHELM_TRANSCRIPTION_EXECUTION_MODE` back to `django_tasks` restores the
studio-only local transcription path without a migration.
`remote_pull` requires a valid `VOXHELM_WORKER_TOKENS` entry plus the shared S3
artifact backend and complete S3 endpoint, credential, and bucket settings at
startup; the local filesystem artifact backend is valid for `django_tasks` mode
only. `VOXHELM_TRANSCRIPTION_EXECUTION_MODE` must be either `django_tasks` or
`remote_pull`. The remote lease, poll, and max-attempt settings must be positive
integers. URL inputs are validated against `VOXHELM_ALLOWED_URL_HOSTS` when the
job is submitted, before a remote job can remain queued.

For staged uploads the remote worker compares the downloaded file length with
`input.size_bytes` before uploading artifacts or transcribing. A mismatch fails
the attempt and the worker removes the temporary file. The size must be a
non-negative integer, so zero requires an empty file. Older claims that omit
the size or send JSON `null` continue without a length check.

URL fetches (sync transcription, batch jobs, the operator UI and remote
workers) share one SSRF-guarded fetcher:

- every redirect hop is re-checked against `VOXHELM_ALLOWED_URL_HOSTS` and the
  https-only / `VOXHELM_TRUSTED_HTTP_HOSTS` scheme rule, so an open redirect on
  an allowlisted host cannot reach another host or downgrade to plain HTTP;
  at most 5 redirects are followed;
- every resolved IP is checked before connecting, and the socket connects to
  exactly the checked address (no second DNS lookup, so DNS rebinding cannot
  swap it). Link-local (including cloud metadata `169.254.169.254`), the
  other known metadata endpoints (`fd00:ec2::254`, `100.100.100.200`,
  `192.0.0.192`), multicast, reserved, unspecified and `0.0.0.0/8` addresses are always
  refused. Other non-public addresses (RFC 1918, loopback, CGNAT/Tailscale
  `100.64.0.0/10`, IPv6 ULA) are only accepted for hosts listed in
  `VOXHELM_PRIVATE_URL_HOSTS` or `VOXHELM_TRUSTED_HTTP_HOSTS`. Allowlisted
  hosts that resolve to tailnet or LAN addresses must therefore be added to
  `VOXHELM_PRIVATE_URL_HOSTS` (on the control plane and on remote workers);
- `http_proxy`/`https_proxy` environment variables are ignored for media
  fetches.

When more than one remote worker is active, the control plane balances claims
fairly instead of letting the lowest-latency poller win every race: at claim
time a worker that is "ahead" on recent claims defers to a fresh, idle, enabled
peer that can run a current candidate and has handled strictly fewer recent claims,
so two compatible workers converge on a
roughly even split. With no eligible peer (the other worker is offline, busy,
incompatible, or disabled) a worker never defers, so a lone worker still claims everything and the
fleet self-heals. A worker does not defer either when one of its candidates already
has an attempt behind it: the peer may be the one that failed it. Tunable via `VOXHELM_REMOTE_WORKER_BALANCE_ENABLED` (default
`true`), `VOXHELM_REMOTE_WORKER_BALANCE_WINDOW_SECONDS` (recent-claim comparison
window, default `3600`), and `VOXHELM_REMOTE_WORKER_BALANCE_PEER_FRESH_SECONDS`
(how recently a peer must have heartbeated to count, default `30`). This is
control-plane-only behavior; workers need no changes. Compatible fresh peers
share one grouped active/recent Job count query instead of per-peer counts. Capacity checks and new
lease expiry use the admission time sampled after acquiring the worker write lock,
so lock contention does not consume the issued lease.

At the lease expiry timestamp, the previous worker loses heartbeat and
settlement rights. Producer reconciliation can requeue the job if attempts
remain or fail it if the attempt limit is exhausted. A worker poll can reclaim
an expired job with attempts remaining at that same timestamp.

Before scanning, each worker poll reconciles up to 16 expired final attempts in
lease-expiry and job-ID order. The poll can lease runnable work while later polls
drain the remaining expired attempts.

Claim scans are bounded and priority-correct. Each scan hydrates and validates at
most 100 queued/expired jobs in priority/creation-time/job-ID order; a poll runs
a second scan only after losing a conditional-claim race. A worker-owned cursor
(`Worker.claim_scan_cursor`) lets a sweep continue across polls and API processes
past a large backlog the worker cannot run; it moves only across jobs the sweep
rejected before its first eligible one, so a job that was found but not leased
(capacity, fairness, a lost race) is found again. Before resuming, one existence
query checks whether any claimable job at or before the cursor was created,
requeued or otherwise updated, or had its lease expire, since the sweep started
(with a 60-second grace for writers that stamp `updated_at` before waiting for
the SQLite write lock, up to 30 seconds, and commit later); if so the scan restarts from the top,
so a new high-priority job is never hidden behind the cursor. A change of the
worker's advertised capabilities or a finished sweep also restarts from the top;
sweeps have no age limit, so a quiet queue of any size is swept to its end, and
changes no row timestamp records (server configuration) are seen after one full
sweep. Each claimable-job change at or before the cursor restarts the sweep, so
while such changes keep arriving faster than a sweep takes, scans favour the head
of the queue (priority first). Only the Python-side hydration and validation is
bounded; the database still evaluates and orders the claimable set (served by the
`(execution_mode, state, priority, created_at)` index). An unchanged cursor requires no write.

Configure `VOXHELM_WORKER_BASE_URL` (or `VOXHELM_BASE_URL`) with the canonical
worker API origin (the final
HTTPS URL when using ingress). Worker control-plane requests refuse all HTTP
redirects, including redirects on the same origin, and report only the status
and a configuration hint. A redirect never forwards the worker bearer token or
prints the redirect target or response body. Media URL redirects still use the
separate allowlisted media fetcher.

Worker control requests use `--http-timeout-seconds` (default `60`) as one
elapsed budget for connection, response headers and streamed body consumption;
slow progress does not reset it. Successful responses are limited to 1 MiB,
independent of Content-Length. HTTP error bodies are never read; their status is
preserved for retry decisions. Responses and clients close
on success, failure or expiry; an OS DNS lookup may finish later without opening
a connection. Workers request identity encoding and read raw bytes, so compressed
responses cannot bypass the byte cap. Error bodies and remote reason phrases are
never echoed in exceptions/logs; HTTP errors report only the status and its
standard description; transport failures include only the exception class name.
TLS verification retains the standard-library default trust context.
Oversized, timed-out or invalid claim responses cannot start inference. The success
cap applies to every control endpoint. The answer to a completion is the finished job
without its transcript text, so a long transcript does not exceed the cap; control
planes up to 0.1.18 echo the text. A completion may already be recorded by the server before
an oversized acknowledgement is rejected; check the server job status before
retrying that job. Update/restart remote workers to adopt these limits.

Worker endpoints are internal and use a separate bearer-token domain from
producer tokens. Startup configuration rejects any raw token value shared
between `VOXHELM_BEARER_TOKENS` and `VOXHELM_WORKER_TOKENS`:

- `POST /v1/internal/workers/heartbeat`
- `POST /v1/internal/work/claim`
- `POST /v1/internal/work/<job_id>/heartbeat`
- `POST /v1/internal/work/<job_id>/complete`
- `POST /v1/internal/work/<job_id>/fail`

Claims use studio server time, a bounded lease, and an atomic conditional
database update so concurrent workers cannot claim the same SQLite-backed job.
Workers at their advertised/requested active-claim capacity receive no new claim.
When a producer retries the same `task_ref`, Voxhelm reconciles any expired
remote lease first: attempts that remain move back to `queued`, while exhausted
attempts fail clearly.

Persisted transcription request fingerprints are SHA-256 of compact JSON with
recursively sorted keys and literal UTF-8 (no ASCII escaping). Identity covers
job type, backend, model, language (empty becomes null), input, sorted output
formats and diarization (absent becomes `{"enabled": false}`). Upload identity
uses only `kind` and `upload_id`; filename, size and staging/storage metadata do
not affect reuse. Priority, context and `task_ref` are outside the digest (reuse
is already scoped to the producer and `task_ref`). Absent/empty `profile` and
`chapter_marks_ms` keys are omitted for compatibility with historical digests;
present profiles and ordered chapter marks are identity. Synthesis retains its
looser rule: only job type enters the digest, so a non-failed job of that type
with the same producer and `task_ref` can be reused despite payload changes.
`uv run pytest tests/test_fingerprints.py` protects these persisted bytes with
handwritten JSON/golden digests and a synthetic matcher-equivalence matrix.

Claim responses snapshot the attempt-scoped artifact prefix and non-secret
artifact-store identity on the job, and completion validates manifests against
that leased snapshot even if `VOXHELM_ARTIFACT_PREFIX`, the filesystem root, or
the S3 endpoint/bucket changes before the worker reports back. Voxhelm checks
artifact object existence and size before the short settlement transaction so a
slow object store does not hold SQLite's write lock. The committed artifact rows
keep the winning store identity so producer downloads continue to read from the
store that accepted the completion manifest.
The remote worker checks lease ownership before rendering each requested
transcript format and again before uploading it. If a heartbeat detects lease
loss during rendering, the worker discards the rendered bytes.

The worker validates all requested transcript formats before materializing
the input. An unsupported format fails the attempt through the normal worker
failure report. A claim that omits formats still produces `text` and `json`.

Workers must advertise supported transcript `output_formats`, concrete STT
backend names, and concrete STT model names when claiming work. `auto`,
`whisper-1`, and `gpt-4o-mini-transcribe` match the configured default backend
and model; claim responses send that resolved concrete backend/model while
preserving the submitted aliases as `requested_backend`/`requested_model`.
Known-speaker jobs routed to Parakeet (`VOXHELM_KNOWN_SPEAKER_STT_BACKEND` on the
control plane) are the exception: the target is chosen per claiming worker as
the first of Parakeet, whisper.cpp and the configured chain that the worker
advertises, so such a job never waits for a Parakeet worker, and the claim adds
`fallbacks` (`[{"backend": ..., "model": ...}]`, the remaining advertised
entries in order) that the worker tries when the claimed backend turns out to
be unavailable. Workers advertise `parakeet` only while `VOXHELM_PARAKEET_BIN`
resolves and `VOXHELM_PARAKEET_MODEL_DIR` holds `config.json` and
`model.safetensors`, re-checked on every heartbeat, and log the CLI version at
startup; they also advertise `whispercpp` whenever its binary and model are
present, even outside their configured chain, so the fallback keeps word
timings. A worker without an executable binary and a readable model file does not
advertise `whispercpp`, not even as its configured backend: it logs
`whisper.cpp capability available=False` with the file concerned, and jobs that need
whisper.cpp stay queued until a worker can run them. This is checked on every
heartbeat too, so no restart is needed once the file is usable again. Routed jobs with a language Parakeet does not support skip it. Jobs
with a Cohere model name follow the same pattern: Cohere first for a worker
that advertises `cohere` (while mlx-audio and `VOXHELM_COHERE_MODEL_DIR`
resolve, re-checked on every heartbeat), then the configured default target,
which a worker without Cohere claims alone. Remote STT runs are admitted through the non-interactive lane of the
lane scheduler, like local ones.
Workers advertise transcription profiles (`"profiles": ["ad-analysis-v1"]`) by
the same per-heartbeat Parakeet check, and only while `whisper-cli` and the
pinned turbo model (`VOXHELM_WINDOW_MODEL`) also resolve; a profile job is claimed only by a worker
that lists its profile, its claim carries `profile` and no `fallbacks`, and the
completion must include `words.json` (kind `words`, exposed, `application/json`)
and `result_metadata.profile` with the engine identity, which the control plane
reduces to the known fields; its `drift` part must equal the control plane's
own drift rule and pinned turbo model (only the worker's whisper.cpp version
is taken from it), otherwise the completion is refused.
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

Disabled workers are rejected before heartbeat state is updated.
Disabling a worker stops new claims but does not block completion, failure, or
lease heartbeat for a job the worker already owns. Worker completion accepts
only the currently assigned worker and lease token.
Completions must include a non-exposed job-owned source artifact plus the
requested transcript artifacts. Artifacts must be reported under the claimed
attempt prefix, for example `voxhelm/jobs/<job_id>/attempt-1/transcript.txt`;
Voxhelm verifies that each reported object exists in the configured artifact
store and that its stored size matches the manifest before marking the job
succeeded. A manifest lists at most 32 artifacts, checked before any store
access. The per-object store checks share a 30-second cumulative budget,
enforced before and after each successful stat, including the final one.
Individual requests use the store client's own timeouts. If verification runs
out of budget or the store cannot be reached, Voxhelm answers HTTP 503 without
settling the job, and the worker sends the completion again. A missing object or
a wrong size is refused with HTTP 400.

Names, storage keys and content types must fit their columns (255, 512 and
255 characters, no NUL), `size_bytes` must fit a signed 64-bit integer, and no
two artifacts may name the same object (keys are compared after collapsing `//`
and `.` segments). The producer still downloads winning artifacts through
`GET /v1/jobs/<job_id>/artifacts/<name>`. Transcript and speaker-sidecar
artifacts must use the exact expected MIME types before Voxhelm exposes them.

Known-speaker jobs are claimable only by workers advertising the required
pyannote/wespeaker speaker-sidecar capability. Known-speaker reference URLs are
checked against `VOXHELM_ALLOWED_URL_HOSTS` at submission and again before a
remote claim is handed out. Uploaded known-speaker reference clips
(`audio.kind=upload`) are rejected with 400 at submission in every execution
mode; use URL reference audio. Jobs stored before that check still fail before
remote claim. Completion metadata stores only type-checked scalar worker fields plus
server-derived source, worker, attempt, and request metadata. URL completions
keep the server-owned job input URL as `source_url` and ignore worker-supplied
redirect URLs. Voxhelm omits optional timings and floating-point summary metrics
that are negative, nonfinite, or above the largest finite double-precision value.
It also omits URL-shaped strings and nested values from scalar fields and keeps
known-speaker reference URLs/ranges private. Speaker sidecars are accepted only
for known-speaker jobs.

Run a manual worker on a trusted macOS host with an env file containing the
worker ID (`VOXHELM_WORKER_ID`, the label in the control plane's `VOXHELM_WORKER_TOKENS`),
its token (`VOXHELM_WORKER_TOKEN`), the Voxhelm URL (`VOXHELM_WORKER_BASE_URL`), the shared
artifact settings, local STT/model cache settings and `VOXHELM_ALLOWED_URL_HOSTS`. For
speaker labels add `VOXHELM_DIARIZATION_BACKEND=pyannote` and the Hugging Face token. See the
[minimum worker environment](specs/remote-transcription-workers.md#worker-packaging-and-onboarding). The
`caffeinate` wrapper keeps the machine awake only while the worker command is
running:

```bash
/usr/bin/caffeinate -i -m -s -- uvx --from ".[diarization]" voxhelm-remote-worker \
  --env-file "$HOME/Library/Application Support/voxhelm-remote-worker/worker.env" \
  --once
```

The env file holds the worker token and the artifact credentials, so keep it
readable only by the account that runs the worker:

```bash
chmod 600 "$HOME/Library/Application Support/voxhelm-remote-worker/worker.env"
```

On a new machine without a checkout, run the published PyPI package instead
of the local source; pin the release the control plane expects:

```bash
/usr/bin/caffeinate -i -m -s -- uvx --from "voxhelm[diarization]==<version>" \
  voxhelm-remote-worker \
  --env-file "$HOME/Library/Application Support/voxhelm-remote-worker/worker.env" \
  --once
```

The legacy `--token` flag still works and takes precedence over the environment,
but is deprecated and prints a warning to stderr because command-line arguments
can expose credentials in process listings. Use `VOXHELM_WORKER_TOKEN` in the
environment or the env file shown above instead.

From this checkout, `just worker-once` runs the same one-job command. Override
`VOXHELM_WORKER_ENV_FILE` for a non-default env-file path. It defaults to
`$HOME/Library/Application Support/voxhelm-remote-worker/worker.env`.
Override `VOXHELM_WORKER_UVX_SOURCE` for a package or git source instead of
the local checkout, and include the `diarization` extra when processing
speaker-label jobs. Use `just worker-loop` only when you want to keep polling
manually until `Ctrl-C`.

The server orders same-lease heartbeat publication by sampled time: delayed or
equal-time beats return the current lease without replacing newer progress, and
extensions never shorten a stored expiry. Rotated or expired leases still fail.

Lease heartbeats own their active HTTP request: leaving a claim cancels the
request, closes its streams and joins the heartbeat thread within five seconds.
Heartbeats are serialized: a phase update waits for an already active beat
(up to the configured HTTP budget). No heartbeat starts after shutdown. A definitive HTTP 401, 403, 404 or 409
revokes local ownership; subsequent phases and publication stop cooperatively,
without completion or failure reporting for that revoked attempt. Transient
errors (including 5xx) leave ownership intact. The revocation also ends the wait
for the lane scheduler, stops a running whisper.cpp, Parakeet, WhisperKit or profile
transcription and starts no fallback backend. A running mlx-whisper, Cohere or
pyannote call cannot be interrupted; ownership is checked again when it returns.

`--once` exits zero for no work or a completed job, nonzero for failed
processing (even when failure reporting succeeds), a failed control request,
or a failed report. Continuous mode keeps polling after reported job failures.
A failed poll waits before the next attempt. The first wait is the poll
interval, each further consecutive failure doubles it up to 60 seconds (or the
poll interval when that is longer), and the first successful poll resets it.
A failed job waits by the same rule before the next claim, so a broken worker or
a short storage outage does not use up every queued job's attempts within
seconds. Only a completed job resets this wait.

An HTTP 403 on the worker heartbeat or claim usually means the worker was
disabled, for example during a deploy drain. It logs
`control plane rejected worker (HTTP 403, worker disabled?); retrying in Ns`
without a traceback. Once the worker is re-enabled, it logs
`control plane accepted worker again`. Every other failure logs its traceback,
as before.

`--poll-seconds`, `--http-timeout-seconds`, and `--heartbeat-interval-seconds`
accept integers from 1 to 3600 seconds and are checked before runtime probes or
client construction. Server `poll_after_seconds` hints use the same integer
range; invalid hints fail the poll before a claim. Direct Python configuration
also permits finite positive fractional seconds up to 3600, excluding booleans.

The worker defaults to one active job, periodically heartbeats the leased job
while local inference runs, uploads the source, optional extracted audio,
requested transcript artifacts, and known-speaker `transcript.speakers.json`
sidecar under the claimed attempt prefix, then posts the completion manifest.

### Operating remote workers

On the control plane, `manage.py remote_workers` shows the workers and switches
one off or on. It never prints a worker token.

```bash
python manage.py remote_workers list [--limit 50] [--after=CURSOR]
python manage.py remote_workers disable atlas
python manage.py remote_workers enable atlas
```

`list` prints one line per worker, for every stored worker row and every
worker ID configured in `VOXHELM_WORKER_TOKENS`, sorted by ID. `--limit`
(1–1000, default 50) bounds each page. When more IDs follow, run the command
printed below the list to continue after the last ID. The cursor is that ID
with special characters percent-encoded. Each call reads the current fleet,
so removing the cursor worker does not interrupt paging. The header counts
distinct workers across the whole fleet. Each worker line shows:

- `status`: `disabled`; `busy` (holds an active lease); `never-seen` (no worker
  heartbeat yet); `stale` (no worker heartbeat for longer than
  `VOXHELM_REMOTE_WORKER_BALANCE_PEER_FRESH_SECONDS`, default 30); or `ok`.
  A worker sends no worker heartbeat while it processes a job, only job
  heartbeats, so a working worker shows as `busy`, not `stale`.
- `enabled`, the reported `host` (non-printable characters escaped, cut at 64
  characters) and the age of the last worker heartbeat (`last_seen`).
- `running=N/C`: active leases and the reported concurrency;
  `expired_leases=N` appears when running jobs hold leases that expired and wait
  for another claim or reconciliation.
- `succeeded_24h` and `failed_24h`: jobs that finished in the last 24 hours with
  this worker holding the last lease. Retried attempts are not counted: a
  retryable failure or an expired lease with attempts left re-queues the job
  and clears its worker.
- `token=configured` or `token=missing` (a stored worker whose token was removed
  can no longer authenticate).

`disable` and `enable` are idempotent and say whether anything changed. A
disabled worker gets HTTP 403 on the worker heartbeat and on claim. Leases it
already holds stay valid, as the [spec](specs/remote-transcription-workers.md)
requires: it may still heartbeat, complete or fail those jobs. `disable` prints
how many running leases the worker keeps, so a deploy drain waits until that
reaches zero (`list` shows `running=0/…`). A worker ID that is configured but
has never sent a heartbeat can be disabled too; its first heartbeat is then
rejected. Unknown IDs are refused. For a stored worker without a token in
`VOXHELM_WORKER_TOKENS` both commands still change the flag, but say instead of
the 403 or claim hint that the worker gets HTTP 401 on every request, whatever
its enabled flag says, and so cannot settle its leases either. Worker IDs are printed in
full; only the host is cut.

Superusers also see a read-only "Workers" panel on the operator page with the
sums only (workers, enabled, disabled, stale or never seen, running, and the
24-hour outcomes). Staff operators without superuser rights do not see it.

Operational note: the application endpoints still require worker auth, and the
macmini/Traefik edge always blocks `/v1/internal/*` on the public routes. The
optional private worker route (`voxhelm_ingress_internal_api_enabled` in the
ops-deploy Voxhelm ingress) forwards these paths only for clients on its own
source allowlist.

Current implementation status: the studio control plane runs in `remote_pull`
mode, and `voxhelm` is published to PyPI and installable as a `uv` tool
(`uv tool install "voxhelm[diarization]"`). Two `voxhelm-remote-worker`
instances, on `atlas` and on `studio`, run a pinned Git commit as the system
LaunchDaemon `de.wersdoerfer.voxhelm-remote-worker` (`RunAtLoad`, `KeepAlive`),
installed by the ops-deploy `voxhelm_remote_worker` service. For worker updates,
follow the drain, install and re-enable procedure in the
[ops-control runbook](https://github.com/ephes/ops-control/blob/main/docs/VOXHELM.md#remote-worker-operations).
The production python-podcast known-speaker proof remains open in the [backlog](BACKLOG.md).

## Wyoming STT

Milestone 2 adds a separate Wyoming STT sidecar process for Home Assistant:

```bash
uv run voxhelm-wyoming-stt
```

The sidecar reuses Voxhelm's existing STT backend layer. If
`VOXHELM_WYOMING_STT_MODEL` is unset, the sidecar uses the default model for
the configured Wyoming backend. The recommended interactive default is
`VOXHELM_WYOMING_STT_BACKEND=mlx`, which avoids the short-command silence
hallucinations seen with the current `whisper.cpp` setup on `studio`.

The Wyoming protocol has no authentication, and the sidecar binds
`0.0.0.0:10300` by default. Expose the port only to the LAN or to Home
Assistant, never to the internet. To bound memory use on the inference host,
the sidecar enforces these input limits per connection:

- A complete event (header, data and payload together) has a fixed 30-second
  elapsed read deadline, including idle waits and trickled input. Expiry returns
  `code="event_timeout"` and closes the connection.
- Consumed synthesis, transcription and audio fields are type-checked before
  state changes or inference. Missing required text/audio fields, malformed voice
  objects and invalid scalar types return one `code="invalid_event"` error and
  close the connection. Optional transcription model/language fields may be omitted.
- Audio must start with `AudioStart`; each chunk must match its rate, sample
  width and channel count and contain whole frames. Supported PCM geometry is
  8000–192000 Hz, 1, 2 or 4 bytes per sample (the bundled
  converter has no 24-bit support), mono or stereo. Unsupported geometry,
  mismatches and chunks before a start return `code="invalid_event"` and close
  the connection before conversion or inference. Each `Transcribe` or
  `AudioStart` discards prior audio and resets resampling history; history is
  preserved between chunks of the same utterance.
- Every event is checked before its body is read. The sidecar reads events
  through its own bounded reader instead of the `wyoming` library's, which
  would buffer whatever `data_length` / `payload_length` a client declares.
  - `VOXHELM_WYOMING_MAX_EVENT_DATA_BYTES` (default `262144`, 256 KiB, must be
    positive) caps the declared `data_length` of one event. The default leaves
    room for a `Synthesize` request at the default `VOXHELM_TTS_MAX_INPUT_CHARS`;
    raise it together with that limit if needed.
  - `VOXHELM_WYOMING_MAX_EVENT_PAYLOAD_BYTES` (must be positive when set) caps
    the declared `payload_length` of one event. Unset or empty, it equals the
    whole STT audio cap in converted bytes
    (`VOXHELM_WYOMING_STT_MAX_AUDIO_SECONDS` × 32000, so 3840000 bytes for
    120 s).
  - An event over either limit, or with a header line over 64 KiB, is answered
    with an `error` event (`code="event_too_large"`). A malformed event (a
    negative or non-integer length, a header that is not a JSON object with a
    `type`, or event data that is not a JSON object) is answered with
    `code="invalid_event"`. In both cases the connection is closed. The length
    and header checks run before any body byte is read; event data is read
    (within the data limit) before it is parsed and checked.

- `VOXHELM_WYOMING_STT_MAX_AUDIO_SECONDS` (default `120`, must be positive) caps
  the audio buffered for one transcription, measured after conversion to
  16 kHz, 16-bit, mono PCM. Before conversion, cumulative whole input frames
  bound the converted output using the sample-rate ratio rounded up to a whole
  output frame. This admits the exact duration limit while conservatively
  rejecting over-budget resampling before allocation. A chunk over the cap is
  answered with a Wyoming `error` event (`code="audio_too_long"`), the buffer is
  discarded, and the connection is closed without transcribing.
- `Synthesize` requests use the same `VOXHELM_TTS_MAX_INPUT_CHARS` cap (default
  `5000`, counted after trimming surrounding whitespace) as
  `POST /v1/audio/speech`. Longer text is answered with an `error` event
  (`code="text_too_long"`) and the connection is closed without synthesizing.
- `VOXHELM_WYOMING_MAX_CONNECTIONS` (default `16`, must be positive) caps open
  client connections. A connection over the cap gets one `error` event
  (`code="server_busy"`) and is closed before any event is read.
- `VOXHELM_WYOMING_MAX_INFERENCE_THREADS` (default `4`, must be positive) caps
  synthesis and transcription worker threads, checked before a thread starts.
  A thread keeps its slot until it actually finishes, even after its client
  disconnected or the request was cancelled, so abandoned inference cannot pile
  up. A request over the cap gets `code="busy"` and the connection is closed.
- Each outbound event must be accepted by the client within 30 seconds; a client
  that stops reading has its connection aborted.
- A synthesis result produced after its request was cancelled (client gone or
  server shutdown) is deleted by the worker thread when it finishes.
- Failure events (`synthesis_failed`, `transcription_failed`) carry a fixed
  public text; exception details (paths, decoder output) are only logged.
- On stop or cancellation the sidecar aborts, cancels and awaits every connection
  handler and stops listening; each handler releases its transport even if
  cleanup fails. Everything after a successful listener start (including the
  startup log line) runs under that shutdown. The sidecar installs SIGINT/SIGTERM
  handlers on its event loop and removes them when it returns (unless a handler
  registered after its own, such as a second sidecar on the same loop, has taken
  over), so an embedding loop can start it again; asyncio keeps one handler per
  signal, so a handler the embedding application registered for those signals
  before is replaced while the sidecar runs and is not restored.
- Inference admission refuses rather than queues: a request over
  `VOXHELM_WYOMING_MAX_INFERENCE_THREADS` (default `4`) fails immediately with
  `code="busy"`. The lane scheduler still serializes admitted backend work.

Set `VOXHELM_STT_DEBUG_LOGGING=true` when tuning the HA path. Voxhelm will emit
one structured `stt_debug` log line per transcription with the input audio
shape, requested and resolved backend/model/language, transcript preview, and
latency. Debug mode intentionally includes content: trimmed prompt previews of at
most 160 characters and transcript previews of at most 300 characters, followed
by `...` when truncated. A nonblank raw transcript is included only when it
differs from the normalized transcript, with the same 300-character preview limit.
The default (`false`) emits no `stt_debug` record and skips HTTP audio metadata
inspection. WAV diagnostics take the byte size and format measurements from the
same open regular file, even if its path is replaced during inspection. For
other formats, diagnostics only record the suffix and file size.
Unreadable, unsupported or truncated WAV metadata is diagnostic-only
and does not discard a completed transcription; temporary input cleanup still runs.
The `stat_error` field reports `io_error` or `not_regular_file`.
The `wav_error` field reports `io_error` or `invalid_wav`.
These categories omit local paths and parser messages.
Synthetic coverage of these boundaries: `uv run pytest tests/test_observability.py`.

## Lane Scheduler

All local STT and TTS inference on one host (sync `POST /v1/audio/transcriptions`,
`POST /v1/audio/speech`, local batch jobs, and the Wyoming sidecar) passes through
one cross-process lane scheduler (`lane_scheduler.py`, state under
`VOXHELM_LANE_SCHEDULER_DIR`). Wyoming requests are the `interactive` lane;
everything else is `non-interactive`; callers cannot choose a lane.

Capacity is a small, bounded set of slots (decision D-24):

- `VOXHELM_LANE_SCHEDULER_INTERACTIVE_SLOTS` (default `1`) are reserved for the
  interactive lane. Non-interactive work never occupies them.
- `VOXHELM_LANE_SCHEDULER_NON_INTERACTIVE_SLOTS` (default `1`) cap how many
  non-interactive inferences run at once. Interactive requests may also use an
  idle non-interactive slot.
- Among waiters that fit the available slots, admission uses lane priority
  (interactive first), creation time, then token for exact ties. When all slots
  are occupied, polling skips reading the wait queue. Running work is never
  preempted. With the defaults, one Wyoming request is admitted immediately
  while one long HTTP transcription is inside `whisper-cli`; both
  then share the GPU, so the interactive request is slower than on an idle host
  but not blocked.
- A waiter receipt participates in admission only when its filename is
  `<token>.json` for the token in its contents. Queue scans remove mismatched
  receipts under the control lock. A failed waiter directory scan refuses
  admission and attempts to remove the current attempt's waiter. The queue scan
  ignores files without a `.json` suffix.
- Holder publication and waiter removal run under the control lock. The
  ticket transfers to the caller after the lock exits successfully and a final
  cancellation check passes. Cancellation at that check, a failed publication,
  or a failed lock exit attempts to remove only the pending holder before
  closing its handle, preserving the original error. Waiter and holder
  receipts must be regular files of at most 64 KiB and are opened without
  following symlinks. Violating those file constraints or encountering a state
  I/O failure refuses admission and preserves the affected holder. Malformed receipts within
  the limit can be reclaimed once the holder inode can be locked. Fix
  filesystem access before retrying an I/O failure.
- The persistent control lock must be a regular file. After acquiring it,
  a contender checks that `control.lock` still names the locked inode before
  accessing the queue. Stop all local inference consumers before replacing
  the scheduler directory or its lock.
- A cancellation event wakes a queued caller during the 50 ms polling interval,
  both between queue scans and while contending for the control lock, including
  initial waiter registration. Cancellation removes only the attempt's waiter
  without waiting for that lock. The cancelled attempt receives no ticket.
- Each new ticket holds an OS file lock on its holder record until release.
  Release checks that the receipt still names the locked inode. If another
  inode has taken its place, release preserves that receipt, closes the
  original handle, and reports an error.
  The admission context attempts release once after inference. If both
  inference and release fail, the inference error or cancellation propagates
  with a fixed release-failure note. A release failure after successful
  inference propagates on its own.
  Process death releases that lock, so a later admission reclaims the abandoned
  holder even if its PID has been reused. Keep the returned ticket alive until
  inference ends and call `release` (normally via `admit_local_inference`).
  Live holders retain capacity regardless of age. `VOXHELM_LANE_SCHEDULER_STALE_SECONDS`
  (default `1800`) is a warning threshold only: each scheduler instance logs an
  old live holder once while its file remains present (normally once per admission
  attempt, since callers create a scheduler for each attempt). A stuck live process
  must be stopped by the operator before its capacity can be reclaimed; deleting its
  holder file while inference runs can exceed the capacity bound.
  Older records without the lock marker, including legacy `holder.json`, still
  use PID liveness to protect in-flight work during upgrades; PID reuse can keep
  those records reserved. A leaked ticket inside a live daemon also retains its
  lock. To recover such an orphan, stop all local inference consumers
  (HTTP, Tasks workers and Wyoming), verify their inference subprocesses have also
  exited, and then remove the orphan holder files from the configured scheduler
  directory before restarting. Do not clear holder files on a running service.
  Restart services/workers when adopting this recovery policy.
- `VOXHELM_LANE_SCHEDULER_ENABLED=false` disables all gating. Setting
  `0` interactive and `1` non-interactive slots restores the original
  single-slot behaviour without a code change.
- Remote pull workers (`voxhelm-remote-worker`, including the one on `studio`)
  run with the scheduler disabled and do not take slots (decision D-25): each
  processes one job at a time, and sharing the single non-interactive slot would
  make sync requests wait behind whole podcast jobs.

Only backends that run outside the calling process may overlap: `whisper-cli`
subprocesses and the WhisperKit sidecar. In-process backends keep a lock per
backend inside their own process (`mlx-whisper` for STT; Piper and Kokoro for
TTS), so two requests that reach the same in-process backend in the same process
still serialize. The Wyoming sidecar is its own process, so its `mlx` backend
overlaps a `whisper-cli` run from the HTTP process without sharing state.

The sync transcription endpoint terminates its `whisper-cli` child when the HTTP
client disconnects (Django's ASGI handler cancels the request), so an abandoned
upload no longer burns a slot and GPU time to completion. In-process backends
cannot be interrupted mid-inference; a disconnect only prevents a backend that
has not started yet from running.

Deploy note: the holder layout changed from one `holder.json` to a `holders/`
directory. New code counts a leftover `holder.json` as a non-interactive holder
until it is released or reclaimed; old code does not see `holders/`, so during
the seconds in which the three launchd services restart one after another the
bound can be exceeded by one holder. Restart all three services in one deploy
run through ops-control (`just deploy-one voxhelm macstudio`).

## Experimental WhisperKit Backend

WhisperKit is now available as an experimental STT backend, but it is still
non-default. Enable it explicitly with `VOXHELM_WHISPERKIT_ENABLED=true`, run a
local `whisperkit-cli serve` instance, and request either the explicit
`whisperkit` model alias or the configured WhisperKit model name. `whisper-1`,
`gpt-4o-mini-transcribe`, `auto`, and the deployed default still resolve to
`whisper.cpp` unless you intentionally reconfigure the backend.

The intended `studio` shape is the local server mode rather than a direct CLI
wrapper. The tuned sidecar settings currently map to:

```bash
whisperkit-cli serve \
  --host 127.0.0.1 \
  --port 50060 \
  --model large-v3-v20240930 \
  --audio-encoder-compute-units cpuAndGPU \
  --text-decoder-compute-units cpuAndGPU \
  --concurrent-worker-count 8 \
  --chunking-strategy vad
```

Operational caveat: keep treating WhisperKit as experimental on `studio`. The
benchmark follow-on kept it competitive, but the tuned long-form run still
logged a Metal GPU recovery error, so the deployed default remains
`whispercpp`.

The sidecar HTTP exchange uses one elapsed budget,
`VOXHELM_WHISPERKIT_TIMEOUT_SECONDS` (default 900 seconds), including connection,
request upload, response headers and the complete response body. Slow progress
does not renew it. Responses are streamed with a 64 MiB transcript limit and a
separate 64 KiB HTTP-error limit; the transport closes on overflow or expiry.
Successful responses must be strict UTF-8 object JSON with at most 128 nesting
levels, unique members and finite numbers. Size, deadline, read and JSON failures
fail the request without silently switching inference backends; only an unreachable
sidecar retains the existing backend-unavailable fallback policy.

Caller cancellation reaches the WhisperKit upload, header wait and response read.
It closes the owned HTTP transport and upload file before releasing inference
ownership, raises `InferenceCancelled`, and discards even a late successful
response without fallback. It stops Voxhelm's wait; it cannot guarantee that the
independent sidecar stops inference after its client disconnects.
Public sidecar failures expose fixed categories or HTTP status only. Logs carry
those same safe categories, never response bodies, prompts, upload paths or URL
credentials/query strings. The transport avoids full-URL HTTP client logging.

Current limitation: the lane scheduler gates Voxhelm's HTTP, batch, and Wyoming
entry points, but it does not reach inside the WhisperKit sidecar itself. Once
Voxhelm has admitted a WhisperKit request, the sidecar's internal inference
concurrency remains outside that scheduler's direct control.

### Media processing budgets

`VOXHELM_URL_FETCH_TIMEOUT_SECONDS` (default `60`, positive integer) is one
elapsed budget for DNS, connection attempts, redirects, response headers and
body download of a sync URL input (`POST /v1/audio/transcriptions` and the
operator UI's sync route). Slow progress does not reset it. Expiry interrupts
network sockets and attempts to remove partial temporary media. An OS DNS
lookup may finish later in a daemon thread, which cannot open a connection or
create a file. Sync URL inputs are limited to `VOXHELM_MAX_URL_DOWNLOAD_BYTES`
(default 128 MiB) and are fetched once. Any URL fetch whose body ends before
its announced `Content-Length` fails instead of passing a truncated file on.
A short local write also fails before media handoff and removes the temporary
file when cleanup succeeds. Voxhelm reports a local storage failure (HTTP 500
for sync callers) and skips further batch fetch tries for that failure.

Both sync and batch URL media require a nonempty HTTP 200 response without a
`Content-Range` header. Unsolicited partial responses (including HTTP 206), other
successful statuses and empty bodies are refused before allocating a temporary
media file or starting inference. A complete nonempty response without
`Content-Length` remains supported; redirects retain the same allowlist and
resolved-address checks.

When an HTTP status raises an error, Voxhelm closes the error response without
reading its body. A close failure logs a fixed warning and preserves the status
and its retry classification.

Fetch cleanup attempts every watchdog socket close, restores the caller's
previous deadline context and attempts to remove temporary media on failure.
Cleanup failures preserve an existing fetch error, its retry classification
or a cancellation. If a socket close fails after a successful transfer, Voxhelm
refuses the media, attempts to remove the temporary file and reports
`URL fetch cleanup failed.` (HTTP 500 for sync callers). A failure caused only
by cleanup is not retried within a batch fetch. Cleanup logs contain fixed
failure categories without file paths or exception details.

Batch media, meaning the URL input of a batch job and known-speaker reference
audio, whether fetched by the Django Tasks worker or by a remote worker,
uses `VOXHELM_BATCH_URL_FETCH_TIMEOUT_SECONDS` (default `3600`, positive
integer) as the same kind of elapsed budget per try, and is limited to
`VOXHELM_BATCH_MAX_DOWNLOAD_BYTES` (default 16 GiB, so multi-hour recordings and
videos fit). One hour per try fetches about 1.7 GiB at 4 Mbit/s and 16 GiB at
40 Mbit/s; raise the budget for larger media from slower sources. The sync size limit does
not apply to it. A try that fails transiently (the elapsed budget, a DNS,
connection or read error, or HTTP 408, 425, 429, 500, 502, 503 or 504) is
retried (as is a body shorter than its `Content-Length`) inside the same
job attempt, up to `VOXHELM_BATCH_URL_FETCH_ATTEMPTS`
tries in total (default `3`, positive integer), after 5 s, then 10 s, doubling
up to 30 s. Each retry is logged at warning level with the host, never the
full URL. Allowlist and resolved-address rejections, too many redirects,
an incomplete response status/range, empty media, an unsupported media type,
the size limit, a certificate verification failure
and other HTTP statuses fail at once. Only a download that fails on every try
fails the job attempt; a remote worker reports it as retryable as before. A
remote worker keeps heartbeating its lease while it fetches and retries, so a
batch fetch can hold a claim for up to about
`attempts × budget` plus the backoff (about three hours with the defaults:
three one-hour tries).

`VOXHELM_AUDIO_DECODE_TIMEOUT_SECONDS` (default `900`, positive integer) bounds
each ffmpeg decode for whisper.cpp normalization, pyannote diarization and
known-speaker reference/segment audio on the server and remote workers. Expiry
kills and reaps ffmpeg and reports a decode-deadline message using the existing
normalization or speaker error type.
Increase this budget for long episodes on slower hosts. These decode calls and speech
export commands use `-nostdin` to avoid interactive input.

`VOXHELM_VIDEO_EXTRACTION_TIMEOUT_SECONDS` (default `900`, positive integer)
bounds ffmpeg video-to-audio processing on the server and remote workers.
Expiry kills and reaps ffmpeg. Every failed extraction removes its reserved WAV;
a successful extraction leaves the WAV for its caller to consume and remove.

Piper models are cached per worker process by resolved model/config paths and
file metadata (device, inode, size, nanosecond modification and change times),
with at most eight least-recently-used entries. Unchanged artifacts reuse the
loaded voice regardless of its registry key; replacing or modifying either file
reloads it on the next request. Publish complete model/config pairs while the
worker is stopped to avoid requests observing a partially updated pair. Restart
workers after changes on filesystems that do not reliably report metadata changes.

Kokoro ONNX sessions and voicepack styles use the same canonical path/file metadata
identity as Piper, with separate caches of at most eight entries each. Replacing a
model or voicepack at the same path reloads it on the next synthesis; unchanged files
reuse the loaded objects. Each request captures both identities before acquiring
either object and checks the pair again under the inference lock. A detected
change fails synthesis with a backend-unavailable error. A retry uses the current
identities. Cache loading/publication is serialized separately from inference,
and NumPy voicepack archives close after loading, including on errors.
Publish complete model/voicepack pairs while workers are stopped; restart workers
when filesystem metadata changes cannot be relied upon.

Known-speaker references share one downloaded source per exact URL within a job
attempt, including the original job URL. Source ranges are decoded by ffmpeg's seek
and duration options before PCM allocation; only interval samples reach reference
window extraction. Output seeking preserves codec priming/resampling and may decode
and discard preceding frames; this bounds PCM memory rather than decode CPU time.
They are loaded before the transcription, so a reference that cannot be downloaded or
decoded fails the attempt at once. If no known speaker has any reference audio, for
example because every source range starts after the end of the recording, the job fails
for good without a transcription. If only some speakers have none, the job runs without
them: it logs a warning with the `speaker_id`, and `known_speaker_summary.known_speakers`
lists only the speakers it could compare against.
See [reference ownership and decoding](specs/known-speaker-diarization.md#reference-source-lifetime-and-interval-decoding).

MP3/OGG speech export runs ffmpeg in its own process group with a positive
integer deadline configured by `VOXHELM_AUDIO_EXPORT_TIMEOUT_SECONDS` (default
`300` seconds). The deadline covers the whole run, including descendants that
keep its output pipes open. stdout is discarded and stderr is drained with a
64 KiB ceiling; overflow fails the export. Every exit attempts process-group
retirement and bounded reaping. Uncertain retirement fails the export and retains
its partial output for operator recovery under the native cleanup policy above.
After successful retirement, the output must be a nonempty regular file at the
reserved path. Timeout, startup, diagnostic-overflow, nonzero-exit and invalid
output failures with confirmed retirement attempt to remove the owned output
and raise a synthesis error with a fixed message (HTTP 500 `server_error` on
the sync API, failed batch job). Up to 2 KiB of converter output goes to the
log. Callers still own and clean up the source WAV. WAV passthrough does not
invoke ffmpeg or use this deadline.

`POST /v1/audio/speech` admission and responses:

- The JSON body is refused as invalid JSON (HTTP 400) for `NaN`/`Infinity`,
  integers beyond Python's digit limit and nesting beyond the parser's limit.
  `speed` must be a finite JSON number; booleans and values that overflow a float
  are refused with the `speed` field error.
- Backend, converter and filesystem failures return HTTP 500 with the fixed
  message `Speech synthesis failed.`; details are logged only. Input errors stay
  client-facing as HTTP 400 `invalid_request_error`: a requested voice that is not
  installed (with the available voices) and Kokoro text or spoken sentences that
  yield no supported tokens.
  The Wyoming sidecar passes the same messages through in `synthesis_failed`.
- Audio is streamed in bounded reads from an open file handle with
  `Content-Length`, using worker-thread reads under ASGI (uvicorn) so Django never
  materializes the file in memory. Before returning, cleanup attempts the temporary
  WAV and export independently (once for WAV passthrough). Removal failures keep
  the successful streaming response or primary error unchanged and log at most
  one fixed warning per file, without paths or exception details. Retained files
  need operator recovery; on platforms that refuse unlinking open files the export
  may remain until removed after the response closes. A returned response owns its
  handle until closure. If response construction or header assignment fails, the
  endpoint closes the reader. A secondary close failure attempts a fixed
  warning. If the logging sink fails, the original response setup, read or
  cancellation error still propagates. A close failure on its own still fails
  ASGI iteration.
- A Piper voice whose `.onnx.json` config cannot be read or parsed is skipped
  with a logged warning; other installed voices stay available.

Known-speaker reference clips and source intervals are limited to ten minutes of
decoded 16 kHz mono audio (9,600,000 frames, 19.2 MB PCM16 / 38.4 MB float32).
Longer references fail before PCM reads or float conversion; ordinary full job
audio has no reference frame ceiling. Decoder diagnostics are discarded in chunks; references
have a combined 64 KiB stdout/stderr budget; overflow kills and reaps ffmpeg just
like a decode timeout, without exposing tool output. Worker-control JSON integer
and nesting limit failures produce the fixed invalid-JSON worker error. Nesting
limits vary between Python builds; regressions inject that parser failure rather
than depending on a particular recursion threshold.

Known-speaker execution validates stored and claimed settings as strictly as API
submission, rejects ambiguous normalized display names, cooperates with remote
lease cancellation between embeddings, and caps the whole-file track at 32,768
frames/model calls; very long audio gets a wider track step (reported as
`speaker_track_hop`) instead of a failed job. See [known-speaker admission and work budgets](specs/known-speaker-diarization.md#configuration-and-display-name-admission).

Automatic voice routing accepts only finite de/en confidence in `[0.90, 1]`;
malformed detector evidence keeps the pinned voice and language. Piper discovery
reads each `.onnx.json` through a nonblocking, no-follow descriptor, requires a
regular file, and limits declared/actual config bytes to 1 MiB. The byte count
must match the admitted size, and both the descriptor and pathname must still
identify the same generation after reading. FIFO, symlink, changing, oversized
and malformed configs are skipped independently, leaving other voices available.
Model paths must resolve to regular files during discovery and again before
Piper loads them. Symlinks to regular models are supported. A model without a
config is skipped quietly. Discovery never loads model data.
If a config changes between discovery and synthesis loading, synthesis fails
with a backend error asking the caller to retry. A new request rediscovers the
voice metadata.

### Batch request and polling boundaries

Batch submission and every worker-control JSON request require an object, at most
2 MiB of encoded bytes and 128 nested object/array levels. Duplicate members at any
level, lone Unicode surrogates in keys or string values, nonfinite numbers, integer
conversion limits and decoder resource failures return a fixed HTTP 400 invalid-JSON
error before job fingerprinting or job, worker or lease writes. Supplementary Unicode
characters are accepted as UTF-8 or paired JSON escapes. Oversized bodies return 413.
Authentication runs before reading/decoding the body.
The endpoint reads at most the byte ceiling plus one. Below that, the ASGI entry
point bounds what the transport may deliver at all (see "Request body ceilings").

### Request body ceilings

Django's ASGI handler copies the whole request body into a temporary file before
routing, CSRF, authentication or any view runs. `config.asgi.application` therefore
wraps Django in `config.body_limit.RequestBodyLimitMiddleware`, which caps each body
by route before Django sees it:

- `POST /v1/uploads` with a valid producer bearer token:
  `VOXHELM_BATCH_MAX_STAGED_UPLOAD_BYTES` (default 16 GiB) plus 1 MiB for
  multipart framing. This is the route for long recordings: 16 GiB hold about
  25 hours of uncompressed 48 kHz 16-bit stereo PCM (in a large-file container
  such as RF64; a classic WAV file ends at 4 GiB, about 6 hours), far more as
  MP3 or AAC. The request must declare its `Content-Length` (Django parses
  multipart only with one). A producer's staged upload that announces a body
  without a usable length gets a JSON 411 before reading the body.
  `Transfer-Encoding` overrides a length. If no body is announced, the guard
  checks for a usable length on the first body bytes. A declared length above
  the ceiling gets a 413 first, with or without `Transfer-Encoding`. While it
  is processed, a staged upload briefly occupies up to three times its size
  in temporary space (Django's body spool,
  the multipart file and the staging copy) before it moves to the artifact
  store, four times with the filesystem artifact backend on the same volume;
  size the limit and `VOXHELM_ASGI_MAX_ACTIVE_UPLOADS` to the free disk space.
- `POST /v1/audio/transcriptions` with a valid producer bearer token, and the
  operator form at `POST /`: `VOXHELM_MAX_UPLOAD_BYTES` plus 1 MiB (never below 3 MiB).
  These routes answer synchronously, so larger media goes through a staged
  upload or a batch URL job instead.
- All other requests use the 3 MiB ceiling, including other methods and requests
  to bearer upload routes without a valid token. JSON endpoints can still
  return their own 2 MiB limit error, and unauthenticated requests within the
  ceiling still get a 401 where authentication is required.

Producer bearer authentication accepts one `Authorization` field with a single
credential. Repeated fields, even identical ones, and comma-joined credentials
stay under the default ASGI ceiling and receive a 401 if they reach the view.

Route matching uses Django's effective ASGI script prefix. A nonempty
`FORCE_SCRIPT_NAME` takes precedence over `root_path`. The prefix is removed
when present, so an already unprefixed path still matches its route. Exact
paths matter. For example, `/v1/uploads/` uses the 3 MiB ceiling, and a path
that becomes empty after prefix removal does not match the operator form at `/`.

The largest valid decimal `Content-Length` is checked against the route ceiling
before integer conversion. Leading zeros do not affect the comparison. An
oversized declaration is refused before reading any body bytes. A chunked or
undeclared body is cut off at the first chunk past the ceiling. The
refusal is a JSON 413 (`invalid_request_error`) with `Connection: close`,
`X-Frame-Options: DENY` and `X-Content-Type-Options: nosniff`. An
unauthenticated client can therefore make the server spool at most 26 MiB per
request (the operator form ceiling), instead of an unbounded body. The ceiling
applies to the ASGI entry point that production runs (`uvicorn
config.asgi:application`); `config.wsgi` is not wrapped.

The ASGI entry point times body receipt with two budgets, both positive
integers read from the environment:

- `VOXHELM_ASGI_BODY_IDLE_TIMEOUT_SECONDS` (default 120): the longest wait for
  the next body chunk. A stalled client is cut off after this, whatever the size.
- A total budget for the whole body: `VOXHELM_ASGI_BODY_TIMEOUT_SECONDS`
  (default 600 seconds), or the expected body size divided by
  `VOXHELM_ASGI_BODY_MIN_BYTES_PER_SECOND` (default 131072, 128 KiB/s, about
  1 Mbit/s) if that is longer. The size is the declared `Content-Length`,
  capped at the route ceiling; a body without one keeps the 600 seconds.

The JSON routes (3 MiB) and the operator form (26 MiB) therefore keep the
600-second total, since their ceilings arrive within it at the minimum rate,
while a producer's staged upload gets time in proportion to its size: a
declared 2 GiB upload may take up to about 4.5 hours, a 16 GiB one about 36
hours, as long as no gap between chunks exceeds the idle timeout. On the LAN
(about 800 Mbit/s between macmini and studio) 2 GiB arrive in about 20 seconds.
The budgets start before the first body event and apply across all chunks,
including the last one. When one expires, the server closes the incomplete
Django spool and returns a fixed JSON 408 with `Connection: close`. Multipart
parsing, inference and response delivery after receipt use their own lifetimes.

Each ASGI server process also bounds concurrent large uploads. Only requests to
a route whose ceiling exceeds the JSON ceiling (POSTs to the operator form at
`/`, or to `/v1/audio/transcriptions` or `/v1/uploads` with a valid producer token)
take a slot when they announce a body (`Content-Length` other than 0, or
`Transfer-Encoding`) or on the first nonempty body event if they did not
announce one. Each of these three routes has its own pool of
`VOXHELM_ASGI_MAX_ACTIVE_UPLOADS` slots (a positive integer, default 4, read at
startup). Anonymous clients can therefore only occupy operator form slots, and
synchronous transcriptions cannot block staged batch uploads. A slot covers body
receipt, parsing, view and response handling through Django's spool cleanup, so
a synchronous transcription keeps its slot while it waits for and runs
inference. When a pool is full, further requests for that route receive a fixed
JSON 503 with `Connection: close`. A body announcement allows this refusal
before a body read or spool allocation. Otherwise Django closes its empty
spool before the 503. A declared oversized body still gets 413 first. Clients
can wait for capacity to free up before retrying a 503. Bodyless requests and
every route with the JSON ceiling (health, job API, the remote worker's
heartbeat, claim, complete and fail calls) are never counted, so busy uploads or
inference cannot refuse them. Their spools stay bounded by the 3 MiB JSON
ceiling. Size the limit for expected upload concurrency and available spool
space; worker processes each have their own pools and capacities add up across
workers.

Unexpected batch upload/submission backend `RuntimeError` returns HTTP 500
`Batch processing failed.` and logs only a fixed operation category, without
exception text or traceback. Existing staging compensation still removes owned
partial objects and rows, retaining its retry record if compensation fails.
A job deleted after its owner-scoped polling lookup returns HTTP 404
`Job not found.` if it disappears during reconciliation/serialization. Other
storage errors retain their server-error outcome.

Window model hashes are cached for at most four regular opened generations by
device, inode, size, nanosecond modification and change times. Hashing verifies the
opened descriptor and current pathname before publishing the digest. Window
transcription inherits the checked descriptor as `/dev/fd/<n>` into whisper-cli,
checks the generation before launch and after completion, and refuses changed
models without returning output. Publish complete model replacements while workers
are stopped; in-place writes during native inference cannot be prevented by the
reader, but detected changes discard the result. Metadata must reliably identify
changes; restart workers on filesystems that do not provide this guarantee.

Window and chapter transcription record the `whisper-cli` version using a
cache keyed by executable path, device, inode, size, and nanosecond modification
and change times. A probe discards its result if the executable changes while
it runs. Failed probes leave the version empty for that call and are retried
on a later call.
