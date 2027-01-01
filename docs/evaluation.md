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

## Interactive run report

Open `reports/run-report.html` from the extracted training export in a browser. The file contains its charts and the data for filtering. It runs offline. Opening an original image follows a separate link to the pinned public dataset. The report contains example IDs and labels. Keep the saved metrics and raw predictions for replay.

1. **Overview** opens at the selected checkpoint. Switch epochs to compare exact set match and F1. Deltas and recovered or regressed images refer to the preceding saved training epoch on the same IDs. The baseline provides context. A reserved final cohort has its own view and never enters the selection curve.
2. **Lenses** separates exact comparisons with supervised labels from estimates outside supervision. With the [rule audit](#lens-rule-audit), the lowest ratios of rule-linked to unlinked predictions appear first. Select a lens to trace labels, images, epoch trends and the original scored views.
3. **Labels** shows training counts, gold support, predictions, missing labels, extras and unassessed predictions. The assessed share is the fraction of all predictions for a label that entered precision. Filter by dimension, frequency or family. Precision and recall show a dash when undefined.
4. **Examples** distinguishes exact matches, errors and changes across checkpoints. Open an image row for its gold labels, extra and ignored predictions, validity findings and previous errors. CSV export includes all filtered rows across pages.

Use **Run details** for model, dataset, runtime and evaluation input identities. The cost shown is the preparation estimate. Use the billing receipt to report actual spend. Interpret counts as images unless the dataset supplies a supported independent task identity.

To rebuild locally, point the [report command](commands.md#runpod-training) at the preparation and the directory containing `epoch-*-metrics.json`. Choose a new output file outside the preparation.

```powershell
$runId = 'edugraph-20261213-qwen38-27b-ccss-k12-epoch4-v1'
uv run --no-sync edugraph-classify runpod report --prepared-directory "runs/$runId" --reports-directory "reports/$runId/verified/reports" --output "reports/$runId/run-report.html"
```

The command checks example IDs, assessed counts, pinned catalog membership and masks. It checks an adjacent archived manifest, result and report hash receipt when present. Without a result file it selects the best available epoch using EVAL-2 and favors the earlier epoch on an exact tie. Historical schema 1 reports use saved gold-active masks. They cannot establish active-empty performance. The report summarizes saved assessments and never regenerates model outputs. For probability replay or promotion evidence follow EVAL-3.

### Lens rule audit

Under EVAL-4 the audit counts each canonical scope label once per image. The public supervision file supplies active lens IDs. To inspect inactive predictions, run the dataset's dependency evaluator on the original resolved Areas and annotations with only the Area eligibility gate lifted. Preserve exemptions and all other conditions. A prediction never triggers a requirement. The audit leaves the saved scores, checkpoint selection and loss unchanged.

| Report column | Interpretation |
| --- | --- |
| Found | Recall over required labels. A wrong label in an annotated family can cause both a miss and an extra. |
| False Positives | Predicted labels absent from the supervised reference, including predictions for an assessed family with no reference member. The ratio below the count divides expected labels (matches plus misses) by supervised false positives. |
| Predictions outside supervision | All predictions in inactive families. The following two counts partition this total. |
| Rule-linked | A dependency rule would require a member of this family without the domain gate. Set these predictions aside. The rule cannot establish the exact member. |
| Unlinked | No such requirement fired. Exemptions and incomplete annotation can leave legitimate predictions in this group. |
| Linked / unlinked | Divide rule-linked predictions by unlinked predictions within the unscored population. A low ratio with high unlinked volume warrants review. Neither count establishes correctness. Ties show the largest unlinked count first. |
| Δ linked | Change in the rule-linked share of all unscored predictions, in percentage points on shared images only. Requires unscored predictions from both models. |

Bar colors move toward teal as values rise. Only supervised metrics use red. Found shows recall. For the two ratios A / B, the bar length represents A / (A + B), so equal counts fill half the bar. A positive numerator with zero denominator fills the bar and shows “No false positives” or “All linked”. With neither count, the report shows a dash. The CSV leaves quotients with a zero denominator blank and retains the counts and shares separately. Aggregate ratios divide summed counts across lenses.

Small denominators and uneven supervision coverage can magnify the ratio. Check the counts before comparing lenses. The details show how many images emitted a member among all inactive images without a requirement and among all active-empty images. Select a lens to see labels, rule IDs and underlying examples. The CSV includes the counts and rates. **Run details** includes the release and policy hashes.

The public companion omits the rule triggers and original resolved Areas. Generate the supplemental index with Node 24 and a trusted checkout of the exact dataset release commit, including its installed dependencies, built `out/dataset` and matching `out/.shared-evidence`. Run from the classifier root.

```powershell
node scripts/export-lens-audit.mjs $datasetReleaseCheckout data/lens-audit
```

The exporter verifies the source, evidence, catalog, masks, annotations and validation image digests. It writes `data/lens-audit/<supervision-sha256>.json`. Preparation checks the dataset pins and includes only selected validation rows in the hashed `lens-audit.json`. The worker renders the audit offline. Without matching evidence the report shows the audit as unavailable. Never treat missing evidence as zero requirements.

For an existing preparation pass the exported file as `--lens-audit` to the [report command](commands.md#runpod-training). Schema 2 requires exact release pins, image identities, views, active IDs and gold, including reserved validation if present. For schema 1 the separate retrospective audit pairs only unique identical PNG hashes and views in both validation splits. The audit uses the target release's family membership, gold and masks, displays the matched count and marks revised annotations. It excludes unmatched images and never substitutes training records. Interpret it as a diagnostic on overlapping images. It cannot isolate a change in supervision from changes in gold or ontology.

### Comparing a training run with the K–12 checkpoint

Before preparing a full validation run, freeze the selected native K–12 checkpoint's aggregate counts using the exported audit file. Set `$audit` to the file path printed by the exporter.

```powershell
$old = 'edugraph-20261213-qwen38-27b-ccss-k12-epoch4-v1'
uv run --no-sync python -m edugraph_classify.report_comparison "runs/$old" "reports/$old/verified/reports" $audit
```

The command verifies the old report receipt and writes `data/lens-reference/<supervision-sha256>.json` with aggregate counts and hashes of the shared validation views. Preparation includes that file as a hashed report input. Each new validation epoch compares both models using identical target annotations, masks and rules. The summary and the change column use only matched images. The main table and checkpoint selection use the full new validation split. The comparison excludes reserved final images and measures no serving quantization effects.

## Audit

- **EVAL-1**. Identify the measured split and its role in checkpoint selection. Verify coverage of that split and identify any separately reserved assessment.
- **EVAL-2**. Replay saved outputs by example ID. Verify released active families, including empty ones, unlensed labels and invalid predictions. Retain scored and full-output results with the catalog and output-policy identities.
- **EVAL-3**. Verify manifest and bundle identities, compare the same validation IDs and list corrections, regressions and changed conditions.
- **EVAL-4**. Include denominators, slices, invalid outputs, latency and cost with their sources. State when small or overlapping cohorts limit an interpretation.
