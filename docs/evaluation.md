# Evaluating classifier predictions

Use this contract to select a checkpoint, compare serving candidates, or interpret a change in score. It describes the explicit-label evaluator on this branch. The dataset release supplies the gold annotations and split, and the pinned ontology supplies the eligible labels and dimensions. [Dataset contract](upstream-dataset.md) · [Ontology contract](upstream-ontology.md)

## Rules

### EVAL-1 — Assign the cohort before selecting a model

Record the hypothesis, official split, example IDs, image hashes, views and intended use of each cohort. For a sampled cohort, also record the selection seed. For a full-split measurement, verify exactly one saved prediction for every official metadata ID. Keep every rendering of the same underlying task in one split. Use the supported task identity where available. If a release supplies only image identities, report the limits on task independence. Equal label sets and filename patterns do not establish group identity.

The first K–12 reference measures the selected checkpoint on the complete official validation split. Report it as a validation score and record the epoch and selection rule. Grade and view breakdowns describe the same scored rows. [K–12 reference and grade-band mapping](history/artifacts/2026-12-13-k12-baseline.md)

For studies that claim an independent final assessment, reserve those examples before selecting or tuning the model. Once their errors influence a decision, reuse measures regression for that decision. The October A40 run scored 181/250 on its original final assessment. Later methods motivated by those 250 images need fresh confirmation. [A40 run record](history/artifacts/2026-10-03-runpod-a40-training.md)

### EVAL-2 — Score explicit, dimension-aware sets

Keep exactly one full prediction per example ID. For lens-aware runs, score each image using its [released active lens IDs](upstream-dataset.md#per-image-lens-supervision). A missing or extra member in an active family is an error. When the family is active and empty, every predicted member is a false positive. Ignore inactive families for the primary metric. Every eligible label outside the lens catalog stays observable. Predictions never activate a family. [Catalog resolution](../src/edugraph_classify/label_lenses.py)

Select by exact match of the valid scored set, breaking ties with scored micro-F1. Compare explicit dimension–label pairs independent of order. Preserve all head probabilities, thresholded raw predictions, raw validity findings and unmasked explicit and canonical metrics alongside the scored results. The October recipes without a catalog retain full explicit-set scoring. The December selection result uses gold-active families. [December checkpoint](history/artifacts/2026-12-05-lens-aware-checkpoint.md)

The evaluator sorts labels and removes duplicates for its canonical result. A duplicate invalidates the raw output. Unknown and misdimensioned labels stay invalid after canonicalization and count as false positives. A response that cannot be parsed into the three dimension arrays supplies an empty prediction and fails exact match. An ancestor, implication, or `integrates` relation adds no credit to the explicit score. A separate evidence audit can distinguish a defensible broader answer from an unsupported prediction. [Evaluator](../src/edugraph_classify/evaluation.py) · [Output structures](../src/edugraph_classify/contracts.py)

### EVAL-3 — Pair comparisons on the same examples and controls

Pin the dataset and ontology revisions, code commit, lockfile, selected model bundle and epoch, prompt, closed schema, processor, chat template, render inputs and generation settings. Record each intentional difference between routes. Verify the input and result hashes against the run receipts before replaying saved predictions with the same evaluator and training-frequency reference.

For the [K–12 GGUF comparison](runpod-inference-benchmark.md#k12-preconverted-gguf-validation), verify each saved score vector against the pinned label order, threshold and decoded text. Pair all three routes by validation ID. Report assessed recoveries and regressions, plus probability shifts and threshold crossings separately for assessed and unassessed labels. Keep the original training split as the frequency reference.

For text generation, use `inference-benchmark compare` with the original prepared manifests and reports. The command checks identities, replays concurrency-one rounds and reports both corrected and newly wrong cases by ID. With both serving routes it also checks that the merged checkpoint hashes agree. In the October comparison the three routes scored 43/64, 40/64 and 37/64 respectively on selection images. The last comparison changes quantization, runtime and constraint handling together. [Paired replay procedure](model-to-production.md#2-benchmark-material-changes-on-the-same-cohort) · [Comparison implementation](../src/edugraph_classify/benchmark_comparison.py)

### EVAL-4 — Report support and operational cost

Report the numerator and denominator for exact match, label micro precision/recall/F1, macro-F1, invalid-output rate, and breakdowns by dimension, question/solution view and training-label frequency. The evaluator's frequency buckets are unseen, 1–4, and 5 or more training occurrences. Its macro-F1 averages over eligible labels that occur in the evaluation gold or predictions. Frequency buckets describe labels and an example can contribute to more than one bucket.

Epoch metrics and `multilabel diagnose` include `lens_diagnostics` overall and per lens. One decision means one image and one family. For `active_empty`, report false-positive label counts and the fraction of decisions with any prediction. For `annotated`, report micro recall over explicit dimension–label pairs. For `inactive`, report unassessed label counts and the fraction of decisions with any prediction. A zero denominator gives null. The offline report identifies inactive emissions by image and label for mixed-domain review. Keep raw validity separate from these canonicalized counts.

For follow-up studies, derive per-label support and label-cardinality slices from the saved rows. Include positive controls as well as regressions. Report latency with its measurement boundary, batch size or concurrency, hardware and runtime. The evaluator records median and p95 latency and token totals. Use the run receipt for measured cost and distinguish it from a budget estimate. [Inference measurements](runpod-inference-benchmark.md) · [Cost records](training-costs.md)

## Audit

- **EVAL-1**. Identify the measured split and its role in checkpoint selection. Verify coverage of that split and identify any separately reserved assessment.
- **EVAL-2**. Replay saved outputs by example ID. Verify released active families, including empty ones, unlensed labels and invalid predictions. Retain scored and full-output results with the catalog and output-policy identities.
- **EVAL-3**. Verify manifest and bundle identities, compare the same validation IDs and list corrections, regressions and changed conditions.
- **EVAL-4**. Include denominators, slices, invalid outputs, latency and cost with their sources. State when small or overlapping cohorts limit an interpretation.
