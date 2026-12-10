---
name: promote-imagine-model
description: Promote an EduGraph classifier checkpoint through paired validation, GGUF publication, and a tagged Imagine blue-green release. Use for a new trained model or material inference change, not routine demo maintenance.
---

# Promote an Imagine classifier

Start with the selected model bundle, its original training manifest, and the proposed serving route. The [model-to-production runbook](../../../docs/MODEL-TO-PRODUCTION.md) owns the release sequence and hands deployment and web cutover to the Imagine repositories.

1. Establish which format and cohort each score describes. Use the [evaluation contract](../../../docs/evaluation.md) and the runbook's paired replay before interpreting differences between NF4, BF16, and GGUF.
2. Follow the [Hub release guide](../../../docs/HUGGINGFACE-GGUF-RELEASE.md) to verify the candidate members, license, attribution, and immutable publication revision. Identify any missing evidence before handing the model to Imagine.
3. For an authorized release, follow the runbook's tagged canary, rollback, and preview-to-live procedure. Record the image digest, validated routes and live Hosting version. Verify consumers before retiring old resources.

Return the receipts for the stages actually completed and identify the rollback point. A local benchmark or publication alone establishes no live cutover. Apply the [authorization rules](../../../AGENTS.md) to each requested external upload, paid run or deployment change.
