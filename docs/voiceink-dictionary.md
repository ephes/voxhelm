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
