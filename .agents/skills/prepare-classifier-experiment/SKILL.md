---
name: prepare-classifier-experiment
description: Prepare or review a release-pinned Runpod classifier training recipe and its local manifest before staging data or launching a Pod.
---

# Prepare a classifier experiment

1. Start with the experiment question and the cohort that will answer it. Read the [Runpod training guide](../../../docs/runpod-training.md#local-preparation-and-explicit-launch) and the [dataset contract](../../../docs/upstream-dataset.md). For a new run, start from the linked A40 recipe and assign a fresh run ID. Record the intended change from the baseline.
2. Check the dataset and model revisions, ontology version, label field, prompt and schema paths, seed, selection counts, context limit, GPU, and estimated cost against the intended run. Use `uv run --no-sync edugraph-classify runpod check-config --config <recipe>` for local validation. Its success establishes recipe validity. Runtime GPU fit needs separate evidence.
3. For a preparation request, use the runbook's `runpod prepare` command with the committed recipe in a clean checkout. It downloads public inputs and writes the local run directory. For a recipe-only review, report what the local check established.
4. Read the resulting manifest. Verify the pinned commit and lockfile, file hashes, cohort counts, image overlap checks, conflicts, and cost estimate. Report the limits of the release's task-group identity, along with any unresolved assumptions. For a full-split reference, verify the prepared validation IDs match the official split exactly. If the study also reserves an independent assessment, keep those IDs separate from checkpoint selection. [Evaluation contract](../../../docs/evaluation.md)

Return the recipe path, run ID, validation result, and, when prepared, the manifest path and cohort counts. For a historical run, distinguish the commit recording the recipe from the trainer commit pinned in the manifest if they differ. Staging uploads the bundle to GCS and launch creates a paid Pod. Apply the [authorization rules](../../../AGENTS.md) to each requested external operation.
