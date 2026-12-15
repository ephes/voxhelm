# VoiceInk: word replacements and vocabulary

[VoiceInk](https://github.com/Beingpax/VoiceInk) (macOS dictation, checked
against 2.30) has its own dictionary with two lists. This page says how to
carry Voxhelm's dictation replacements into it and what the vocabulary list
does. Nothing here changes Voxhelm.

## Word replacements

Settings: **Dictionary → Word Replacements**, one entry per rule. An entry has
the misheard spellings (several, separated by commas) and the replacement.
VoiceInk matches whole words, ignores case and takes no regular expressions
(<https://tryvoiceink.com/docs/word-replacements>); the replacements always
run, after the transcription and before AI Enhancement.

A line of a Voxhelm rules file (see "Dictation replacements" in the README and
[`config/dictation_replacements.example.txt`](../config/dictation_replacements.example.txt))
is exactly one VoiceInk entry:

```text
Merch Request, Merch-Request, MerchRequest => Merge Request
```

- left of `=>` (`Merch Request, Merch-Request, MerchRequest`): the misheard
  spellings, as they are;
- right of `=>` (`Merge Request`): the replacement.

Comment lines (`#`) and empty lines are not entries. Keep the rules file as the
one list you edit and enter new lines in VoiceInk from it, so both stay the
same. Voxhelm's matching follows the same idea; VoiceInk may differ in details
that Voxhelm handles explicitly: a capital at the start of a sentence for a
lowercase rule ("Merchen" becomes "Mergen" in Voxhelm) and the sentence period
after a spelling that ends in one ("Voice Inc.").

When VoiceInk transcribes through Voxhelm (a custom OpenAI-compatible model
pointing at `/v1/audio/transcriptions` with `model=cohere`), Voxhelm already
applies the rules and VoiceInk applies its own entries to the answer again
(VoiceInk has one dictionary for all modes). That does no harm while no
replacement is itself one of the misheard spellings, which is how the rules
are meant to be written; it only matters when the two lists disagree.

## Vocabulary

Settings: **Dictionary → Vocabulary**, one term per entry (product and project
names, technical terms, names of people). What the list does depends on the
model (VoiceInk source and docs, <https://tryvoiceink.com/docs/vocabulary>):

| Model in VoiceInk | Effect of the vocabulary |
| --- | --- |
| local Whisper | sent as Whisper's initial prompt |
| local Parakeet, local Cohere Transcribe 2 | none during recognition |
| custom OpenAI-compatible endpoint (Voxhelm) | not sent |
| AI Enhancement (any model) | given to the LLM as custom vocabulary |

VoiceInk also uses the list for a phonetic correction of the transcript, which
only considers terms of plain letters a-z with at least three letters and the
same first letter, so it rarely helps German dictation. With Parakeet or Cohere
the list therefore matters only for AI Enhancement; entering it costs nothing
and it starts to count as soon as a Whisper model or Enhancement is used.
Recurring mishearings belong in the word replacements, not here.

## Related setting

VoiceInk's filler-word filter (Model settings → Remove Filler Words) removes
"um" in every language, which deletes the German word "um" ("um zu") from every
dictation. Take "um" off that list when dictating German.

## Local Cohere or Voxhelm

VoiceInk 2.30 runs Cohere Transcribe 2 itself (the local model "Cohere
Transcribe 2": a Q4_K_M GGUF file of 1.3 GB run through transcribe.cpp, in
`~/Library/Application Support/com.prakashjoshipax.VoiceInk/TranscribeCpp`).
It can also send its recordings to Voxhelm instead, as a custom
OpenAI-compatible cloud model. Measured on the Studio (M4 Max, 128 GB) on
2026-12-15 with the owner's own recordings; the local column comes from
VoiceInk's log and history, the Voxhelm column from `curl` multipart requests
with the same recordings (VoiceInk itself adds its own client overhead to
those):

| | VoiceInk, local Cohere | Voxhelm, `model=cohere` (HTTP request) |
| --- | --- | --- |
| When the model is loaded | at the start of each recording; unloaded right after it (log lines `loaded with MTL0` and `transcribe.cpp runtime unloaded`) | on the first `cohere` request (0.9 s), then until the service restarts |
| Memory, sampled | VoiceInk's process footprint (`footprint`) 0.24 GB idle, 0.34-0.62 GB while recording (the GGUF file is memory-mapped; its pages count as reclaimable file cache, not as footprint) | the whole control process (`top` MEM) 4.8 GB right after the first request and 5.8 GB after three 41-64 s clips |
| 5 German dictations of 3.8-18 s | 0.22-0.35 s (transcription time in VoiceInk's history; it streams while recording) | 0.14-0.35 s per request, three runs each |
| 3 dictations of 41-64 s | 0.27-0.38 s (history; the log of one of them: `Streaming stop completed elapsed=0.379s`) | 0.56-0.92 s per request (the whole clip is decoded after the upload) |
| Text, 5 German dictations | the same words as the raw Voxhelm response, apart from the two points to the right | the raw response adds the dictation replacements (with `VOXHELM_DICTATION_REPLACEMENTS_FILE`, live on the Studio: "Voice Inc." → "VoiceInk", "Cloud Code" → "Claude Code") and keeps fillers ("äh", "uh", default `VOXHELM_COHERE_TRANSCRIPT_MODE=verbatim`); VoiceInk's own replacements and filler filter would then run on it |
| Voxhelm unreachable (offline, tailnet down, service restarting) | not affected | expected to fail (not tested; VoiceInk 2.30 has no setting for a fallback to a local model), so keep the local model where offline dictation matters |

So the model is not held twice in a way that matters: VoiceInk's copy (the
1.3 GB file) is loaded only while recording, while routing VoiceInk through
Voxhelm would keep the bf16 model resident in the control process from the
first dictation on (the whole process measured 4.8 GB after it). Keep
VoiceInk on its local Cohere model on the Studio and on laptops (Atlas). Use
Voxhelm from VoiceInk only when the central replacement list matters more than
streaming and offline use; then the custom model is:

- API endpoint: `http://studio.tailde2ec.ts.net:8787/v1/audio/transcriptions`
  (the tailnet name also works on the Studio itself);
- model name: `cohere`; multilingual on;
- API key: a Voxhelm producer token (`VOXHELM_BEARER_TOKENS`); VoiceInk keeps
  API keys in the macOS Keychain.

VoiceInk does not stream to a custom endpoint, so long dictations wait for the
full upload and decode.
