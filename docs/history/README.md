# Project history

Each numbered chapter describes one lasting change in classifier design, architecture or experiment practice. Read chapters in landing order. The [open-work index](../plan/README.md) tracks unresolved decisions.

| Landed | Milestone |
| --- | --- |
| 2026-10-03 | [001 · Establishing the first full training baseline](001-full-training-baseline.md) |
| 2026-10-05 | [002 · Comparing serving exports on matched validation images](002-paired-export-evaluation.md) |
| 2026-10-22 and 2026-10-26 | [003 · Moving Imagine to the 27B classifier and its K–6 successor](003-imagine-rollout.md) |
| 2026-12-05 | [004 · Selecting models with partial label supervision](004-lens-aware-classifier.md) |
| 2026-12-11 to 2026-12-13 | [005 · Establishing the K–12 reference on the full validation split](005-full-split-k12.md) |
| 2026-12-28 | [006 · Serving the K–12 classifier head in Imagine](006-imagine-k12.md) |

## Dated evidence

| Historical question | Dated records |
| --- | --- |
| Did the model learn, could training resume, and how well did the selected adapter classify held-out images? | [A40 smoke](artifacts/2026-10-02-runpod-a40-smoke.md) · [L40S hardware and recovery benchmark](artifacts/2026-10-02-runpod-l40s-benchmark.md) · [Full A40 training and final assessment](artifacts/2026-10-03-runpod-a40-training.md) |
| How did model export and the serving request affect predictions on the same 64 images? | [GGUF benchmark and corrected replay](artifacts/2026-10-04-gguf-benchmark.md) · [Merged BF16 benchmark](artifacts/2026-10-05-bf16-benchmark.md) |
| Which model, ontology and application versions served each release? | [October 22 · First 27B defaults](artifacts/2026-10-22-imagine-rollout.md) · [October 26 · K–6 replacement](artifacts/2026-10-26-imagine-k6-rollout.md) |
| Which K–6 run established the lens-aware method? | [December 5 · Corrected fraction annotations and selection results](004-lens-aware-classifier.md#december-5-k6-result) |
| Which model established the full K–12 validation reference? | [December 13 · Adapter and classifier head, measurements and publication receipt](artifacts/2026-12-13-k12-baseline.md) |
| What changed after K–12 GGUF conversion and quantization? | [December 13 · Matched H100 validation and Imagine response check](artifacts/2026-12-13-k12-gguf-validation.md) |
| Which K–12 GGUF was published and how did Imagine handle it? | [December 13 · Publication and local browser and API verification](artifacts/2026-12-13-k12-imagine-local.md) |
| What changed on the production L4 and which versions went live? | [December 28 · K–12 blue-green rollout and rollback targets](artifacts/2026-12-28-imagine-k12-rollout.md) |
| How did filling empty areas and abilities affect Imagine? | [December 31 · Validation replay and L4 production checks](artifacts/2026-12-31-imagine-fallback.md) |

## Archive a completed plan

1. Check what actually landed against Git, code, tests and run receipts. Date the milestone by its implementation or verified result. An old checkbox alone cannot establish completion.
2. Record an enduring change in a short chapter named `NNN-short-milestone-name.md`. Describe the previous state, the resulting state, and the decisions that explain the change. Add concrete follow-ups or lessons where useful. Keep chapters numbered and indexed in chronological order. Group related work into one chapter.
3. Keep dated Markdown records under `docs/history/artifacts/` and machine-readable receipts under `experiments/`. Link each record from the chapter it supports. Include the cohort, measurements, limitations, and pins needed to verify the result. Routine fixes and individual benchmark runs can stay in their commits and run records.
4. Put current procedures in the owning guide. Move outstanding work into the [open-work index](../plan/README.md) with its evidence and owner. Keep a partially completed plan active if the remaining work still needs it.
5. Once the decisions, evidence and follow-ups have homes, retire the completed plan. Update inbound links, section anchors, skill references and script paths. Preserve established paths for externally cited evidence. Check the index and links in the same change.
