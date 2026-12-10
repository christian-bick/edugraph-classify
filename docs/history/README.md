# Project history

Each numbered chapter describes one lasting change in classifier design, architecture or experiment practice. Read chapters in landing order. The [open-work index](../plan/README.md) tracks unresolved decisions.

| Landed | Milestone |
| --- | --- |
| 2026-10-03 | [001 · Establishing the first full training baseline](001-full-training-baseline.md) |

## Dated evidence

The [label audit](../LABEL-CONVENTION-AUDIT-20261003.md), [post-run analysis](../REFINEMENT-PLAN.md), [GGUF benchmark](../RUNPOD-GGUF-BENCHMARK-20261004.md), [BF16 benchmark](../RUNPOD-BF16-BENCHMARK-20261005.md) and [Imagine cutover receipt](../../experiments/imagine-27b-default-cutover-20261022.json) retain the original findings, pins and limitations. Cite a run record for a measurement. Use the [promotion runbook](../MODEL-TO-PRODUCTION.md) for the procedure.

## Archive a completed plan

1. Check what actually landed against Git, code, tests and run receipts. Date the milestone by its implementation or verified result. An old checkbox alone cannot establish completion.
2. Record an enduring change in a short chapter named `NNN-short-milestone-name.md`. Describe the previous state, the resulting state, and the decisions that explain the change. Add concrete follow-ups or lessons where useful. Keep chapters numbered and indexed in chronological order. Group related work into one chapter.
3. Keep run-specific metrics, hashes and artifact locations in dated records and machine-readable receipts. Preserve unique evidence before deleting a draft. Routine fixes and individual benchmark runs can stay in their commits and run records.
4. Put current procedures in the owning guide. Move outstanding work into the [open-work index](../plan/README.md) with its evidence and owner. Keep a partially completed plan active if the remaining work still needs it.
5. Once the decisions, evidence and follow-ups have homes, retire the completed plan. Update inbound links, section anchors, skill references and script paths. Preserve established paths for externally cited evidence. Check the index and links in the same change.
