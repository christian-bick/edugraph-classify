---
name: review-classifier-evaluation
description: Review saved classifier predictions or compare a selected training checkpoint with BF16 and GGUF reports on a matched validation cohort.
---

# Review a classifier evaluation

Start with the claim to verify, the model format, and the cohort denominator. Use the [evaluation contract](../../../docs/evaluation.md) to identify the applicable rules and the [paired comparison procedure](../../../docs/MODEL-TO-PRODUCTION.md#2-benchmark-material-changes-on-the-same-cohort) for the exact CLI invocation.

- For a single report, match predictions to gold by example ID. Review validity, raw and canonical scores, and the dimensions and views where errors occur. Look for prior inspection of the assessment cohort before interpreting it as fresh evidence.
- For a format comparison, verify the selected model bundle against its training receipt and each benchmark archive against its completion record. Supply corresponding manifest/result pairs in the same order to the offline `inference-benchmark compare` command. It replays local artifacts and checks control files, validation rows, image hashes, and training frequency references.
- Report exact counts and denominators, cases corrected and regressed, and invalid outputs from the paired comparison. Consult the source reports for canonical metrics, macro-F1, frequency slices and latency, and the run receipts for cost. Attribute differences only to stages isolated by the available controls. If required artifacts or pins are missing, specify which conclusions the available evidence supports.

Return the report paths, cohort identity, and findings with the applicable evaluation rule IDs. The [historical A40 and export comparison](../../../docs/MODEL-TO-PRODUCTION.md) is a worked example with separate selection and final-assessment cohorts.
