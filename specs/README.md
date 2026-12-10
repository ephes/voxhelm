# Voxhelm Specs Map

## Deployment and implementation status (2026-12-10)

- `studio` hosts the Django API, operator UI, Django Tasks worker and Wyoming STT/TTS sidecar. Private HTTPS ingress runs on `macmini`. In production, batch transcription uses `remote_pull`. The workers on `atlas` and `studio` claim jobs from the control plane and upload artifacts to the `voxhelm` bucket on RustFS. See the [worker contract and setup](../README.md#remote-pull-transcription-workers) and the [ops-control runbook](https://github.com/ephes/ops-control/blob/main/docs/VOXHELM.md).
- The API supports synchronous transcription and speech synthesis, staged uploads, batch jobs and transcript downloads. The [application README](../README.md) describes the deployed topology and the API available in this checkout.
- Known-speaker processing is implemented. The end-to-end production proof still requires a python-podcast job claimed by Atlas, a populated django-cast speaker sidecar, reviewed speaker quality and downloadable artifacts. See the [implementation backlog](../BACKLOG.md#implementation-backlog).
- The [diarization research](diarization-quality-research.md) records the original clustering problem. The [short-segment design and qualification results](../docs/design/diarization-quality.md) cover the subsequent implementation and its remaining quality limits.

This directory currently contains both the original PRD and the planning package derived from it. The goal of this file is to make the document stack explicit, so readers know:

- which document answers which class of question
- which document is the source of truth when two documents overlap
- what order to read the package from high level to low level
- where the current package should be tightened to reduce duplication

## Recommended Reading Order

Read the documents in this order:

1. [`2026-03-11_voxhelm_service.md`](./2026-03-11_voxhelm_service.md)
   The product definition: problem, goals, users, use cases, non-goals, milestone intent, and open questions.
2. [`interface-map.md`](./interface-map.md)
   The v1 technical shape: service boundaries, auth boundaries, interface contracts, producer/consumer relationships, and storage/access model.
3. [`decision-log.md`](./decision-log.md)
   The decision register: open or recently resolved choices, available options, recommended default, and blocker status.
4. [`remote-transcription-workers.md`](./remote-transcription-workers.md)
   Accepted Option B design for the deployed HTTP pull-workers and the production known-speaker validation goal.
5. [`diarization-quality-research.md`](./diarization-quality-research.md)
   Current quality research for podcast speaker diarization, including the known four-speaker merge failure, pyannote tuning options, separated-track constraints, and recommended experiments.
6. [`milestones.md`](./milestones.md)
   The delivery slices: what ships in each milestone, what is deferred, milestone dependencies, and milestone success criteria.
7. [`delivery-chunks.md`](./delivery-chunks.md)
   The implementation work packages: chunk scope, exclusions, dependencies, interfaces, and acceptance criteria.
8. [`implementation-sequence.md`](./implementation-sequence.md)
   The execution plan: ordering, parallelism, spikes, gates, and implementation timing.
9. [`archive/spec-review.md`](./archive/spec-review.md)
   The research review against the original PRD and consumer repos.
10. [`archive/planning-review.md`](./archive/planning-review.md)
   The review of the planning package itself.

## Source Of Truth Hierarchy

When documents overlap, use this order of authority:

1. `interface-map.md`
   Source of truth for interface shape, auth boundaries, artifact access model, and producer/consumer mapping.
2. `decision-log.md`
   Source of truth for decisions that are still open, recently resolved, or explicitly conditional.
3. `milestones.md`
   Source of truth for what belongs in each milestone.
4. `delivery-chunks.md`
   Source of truth for chunk boundaries, dependencies, and implementation-ready scope.
5. `implementation-sequence.md`
   Source of truth for ordering, parallelism, and pre-implementation spikes.
6. `archive/spec-review.md`
   Source of truth for evidence-backed review findings against the original PRD and consumer repos.
7. `2026-03-11_voxhelm_service.md`
   Historical product source. If the planning package intentionally narrows or corrects the PRD, the planning package wins.

Rule: if a lower document wants to contradict a higher one, the contradiction should first be resolved in the higher document.

## What Belongs Where

### 1. PRD

File:
- [`2026-03-11_voxhelm_service.md`](./2026-03-11_voxhelm_service.md)

Keep here:
- problem statement
- goals and non-goals
- user and consumer overview
- use cases
- milestone intent
- open questions
- high-level product direction

Do not keep here long-term:
- exact endpoint payloads
- exact auth token layout
- exact job schema details
- implementation ordering

### 2. Architecture / Interface Spec

Current file:
- [`interface-map.md`](./interface-map.md)

Keep here:
- v1 topology
- control-plane vs worker responsibilities
- native vs wrapper boundaries
- interface contracts
- auth domains
- artifact access model
- producer/consumer matrix

Move out over time:
- implementation priority
- repo-specific compatibility research and consumer-code evidence that belong in `archive/spec-review.md`
- milestone sequencing commentary

### 3. Decision Register

Current file:
- [`decision-log.md`](./decision-log.md)

Keep here:
- decisions with options
- recommended defaults
- blocker status
- unresolved questions

Rule:
- once a decision is stable, its outcome should also be reflected in `interface-map.md` or `milestones.md`, and the decision log should become the audit trail rather than the only place the decision exists.

### 4. Milestone Plan

Current file:
- [`milestones.md`](./milestones.md)

Keep here:
- milestone names
- what ships
- what is deferred
- milestone dependencies
- milestone success criteria

Do not keep here:
- chunk-level implementation mechanics
- duplicate API contract detail unless needed to explain milestone boundaries

### 5. Work Package Plan

Current file:
- [`delivery-chunks.md`](./delivery-chunks.md)

Keep here:
- chunk IDs
- chunk scope and exclusions
- chunk dependencies
- acceptance criteria
- risks
- implementation order within a milestone

Do not keep here:
- competing architectural alternatives that belong in `decision-log.md`
- milestone-level narrative that belongs in `milestones.md`

### 6. Execution Plan

Current file:
- [`implementation-sequence.md`](./implementation-sequence.md)

Keep here:
- what starts first
- what can run in parallel
- spikes and gates
- critical path
- deployment/verification order

Move out over time:
- consumer-code walkthroughs and repo findings already captured in `archive/spec-review.md`
- duplicated risk register content already captured in milestone/chunk docs

### 7. Review Artifacts

Files:
- [`archive/spec-review.md`](./archive/spec-review.md)
- [`archive/planning-review.md`](./archive/planning-review.md)
- [`archive/2026-03-11_voxhelm_spec_review_and_chunking.md`](./archive/2026-03-11_voxhelm_spec_review_and_chunking.md)
- [`archive/review-prompt.md`](./archive/review-prompt.md)

Keep here:
- evidence-backed critiques
- repo findings
- ambiguity and contradiction callouts

Rule:
- review docs should not become the canonical architecture spec. Once a review finding is accepted, normalize the resulting decision into the core docs.

Active top-level spec set:
- [WhisperKit benchmark on Studio](./2026-03-13_whisperkit_re_evaluation_studio.md)
- [`2026-03-11_voxhelm_service.md`](./2026-03-11_voxhelm_service.md)
- [`interface-map.md`](./interface-map.md)
- [`decision-log.md`](./decision-log.md)
- [`milestones.md`](./milestones.md)
- [`delivery-chunks.md`](./delivery-chunks.md)
- [`implementation-sequence.md`](./implementation-sequence.md)
- [`diarization-quality-research.md`](./diarization-quality-research.md)
- [`2026-10-12_mixed_speaker_segments.md`](./2026-10-12_mixed_speaker_segments.md)
- [`2026-10-15_parakeet_asr_backend.md`](./2026-10-15_parakeet_asr_backend.md)
- [`2026-10-16_ad_analysis_profile.md`](./2026-10-16_ad_analysis_profile.md)
- [`2026-10-16_window_transcription.md`](./2026-10-16_window_transcription.md)
- [`2026-10-16_drift_check.md`](./2026-10-16_drift_check.md)
- [`2026-10-17_chapter_windows.md`](./2026-10-17_chapter_windows.md)
- [`remote-transcription-workers.md`](./remote-transcription-workers.md)
- [`README.md`](./README.md)

## Current File Mapping

The current planning package maps reasonably well to a high-level-to-low-level stack:

- Product definition:
  [`2026-03-11_voxhelm_service.md`](./2026-03-11_voxhelm_service.md)
- Architecture and contracts:
  [`interface-map.md`](./interface-map.md)
- Decision register:
  [`decision-log.md`](./decision-log.md)
- Delivery slices:
  [`milestones.md`](./milestones.md)
- Work packages:
  [`delivery-chunks.md`](./delivery-chunks.md)
- Execution order:
  [`implementation-sequence.md`](./implementation-sequence.md)
- Diarization quality research:
  [`diarization-quality-research.md`](./diarization-quality-research.md)
- Remote worker implementation concept:
  [`remote-transcription-workers.md`](./remote-transcription-workers.md)
- Review artifacts:
  [`archive/spec-review.md`](./archive/spec-review.md), [`archive/planning-review.md`](./archive/planning-review.md)

The active docs now map cleanly to a high-level-to-low-level chain. The main maintenance rule is to keep repo evidence and review reasoning in `archive/`, not in the active architecture and sequencing docs.

## Recommended Cleanup Pass

To make the stack cleaner without a full rewrite, do one focused cleanup pass in this order:

1. Trim `interface-map.md` so it is only architecture and contract truth.
   Move or delete:
   - implementation priority sections
   - compatibility notes that duplicate `spec-review.md`
   - milestone commentary that belongs in `milestones.md`

2. Trim `implementation-sequence.md` so it is only execution planning.
   Move or delete:
   - consumer code analysis already present in `spec-review.md`
   - duplicated risk discussion already captured elsewhere

3. Normalize milestone vs chunk ownership.
   - `milestones.md` should answer "what ships when"
   - `delivery-chunks.md` should answer "what work package implements that"

4. Keep `decision-log.md` short and active.
   - if a decision is fully settled and no longer controversial, reflect it in the architecture or milestone docs and keep only the decision record summary

## Target End State

At steady state, the stack should look like this:

1. PRD
   Why the project exists and what success looks like.
2. Architecture / Interface Spec
   What the v1 system is.
3. Decision Log
   What is still being chosen or was recently chosen.
4. Milestones
   What ships in each release slice.
5. Delivery Chunks
   What engineers implement as work packages.
6. Implementation Sequence
   In what order the work happens.
7. Reviews / ADRs / Validation Notes
   Evidence, critique, and historical reasoning.

## Practical Rule For Future Updates

Before editing, ask:

- "Am I changing product intent?"
  Edit the PRD.
- "Am I changing the technical contract or system boundary?"
  Edit `interface-map.md`.
- "Am I resolving or reopening a choice?"
  Edit `decision-log.md`.
- "Am I moving scope between releases?"
  Edit `milestones.md`.
- "Am I changing engineer work-package scope?"
  Edit `delivery-chunks.md`.
- "Am I changing execution order or spike sequencing?"
  Edit `implementation-sequence.md`.

If the answer is "more than one", update the highest-level affected document first, then propagate downward.
