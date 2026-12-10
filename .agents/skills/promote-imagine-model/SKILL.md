---
name: promote-imagine-model
description: Prepare a trained classifier or changed serving export for Imagine by verifying the matched benchmark, published GGUF and downstream request contract.
---

# Hand off an Imagine classifier

Start with the selected model bundle, its original training manifest and the proposed serving format. Follow the [classifier handoff runbook](../../../docs/model-to-production.md).

1. Verify the artifact and cohort for each score. Report the paired regressions and recoveries against the training checkpoint. [Evaluation contract](../../../docs/evaluation.md)
2. Follow the [Hub release guide](../../../docs/huggingface-gguf-release.md) to verify the candidate files, upstream weight license, attribution and immutable publication receipt. Apply the [authorization rules](../../../AGENTS.md) before external actions.
3. Return the receipt, runtime and request settings, pinned smoke input and expected labels to the Imagine owners. Identify missing evidence and cite the downstream release receipt when reporting a completed cutover. [Handoff contents and owning runbooks](../../../docs/model-to-production.md#4-hand-off-the-verified-release)
