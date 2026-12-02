# Lens diagnostics and training comparisons

The offline reporter turns saved multilabel probabilities into repeatable
selection diagnostics. It preserves the original mask, threshold, gold and raw
outputs. It does not load a model, run inference, change checkpoint selection or
interpret unannotated outputs as correct or incorrect.

## Generate a report

```powershell
uv run --no-sync edugraph-classify multilabel diagnose `
  --prepared-directory runs/<run-id> `
  --predictions reports/<model>/reports/epoch-1-predictions.json `
  --output reports/<run-id>/diagnostics/epoch-1.json
```

For a later epoch, add `--previous-predictions <epoch-1-predictions.json>` and
point `--predictions` at the actual epoch-two report. A selected model may retain
epoch-one weights if epoch two is worse, so its selected metrics alone do not
describe the additional epoch.

The command verifies all prepared file hashes, the released lens catalog and
output policy. Each saved probability vector must use the pinned vocabulary,
policy digest and threshold, and must reproduce its saved JSON exactly. It
requires every selection ID once; declared training-diagnostic records in the
same worker file are checked and then excluded. Unexpected IDs, duplicates and
preparations containing final-assessment images are rejected. Current and prior
reports must cover the same selection examples under the same output policy.

The report records source manifest, example and prediction hashes, training code
commit, immutable dataset identity, lens catalog and threshold. The reporting
code can be newer than the trainer. This does not bypass training's clean-source
or checkpoint-compatibility checks. Output and temporary-write destinations
cannot overwrite the supplied source evidence or prepared directory.

## Statistics and their limits

| Report field | Interpretation |
|---|---|
| `overall`, `per_view` | Scored exact sets, TP/FP/FN, precision, recall and F1; question and solution cohorts separately. |
| `per_lens` | Only gold-active images enter each lens denominator; includes view slices and annotated training counts. |
| `range_bounds` | Lower and upper label sets separately. `all_active` includes decisions that a bound is absent; `gold_present` restricts to examples with a supplied bound. Both expose question/solution slices. |
| `per_label` | Positive, supervised-negative and unobserved training counts, plus selection errors and view slices. An absent family never supplies supervised negatives. |
| `frequency_slices` | Labels with 0, 1–4, 5–19 and at least 20 training positives, including view slices. |
| `inactive_predictions` | Unassessed emission counts by family and label. These are not false-positive counts. |
| `examples` | Stable source IDs, missing/extra labels by group, validity findings, range-only failures, unscored outputs and relevant probabilities. |
| `comparison` | Same-image recovered/regressed/both-correct/both-wrong counts and IDs, overall, by view and by lens/view; relevant probability changes. |

Undefined rates are `null`, including exactness for an unobserved lens, rather
than invented successes. This differs from the historical evaluator's zero
convention for some undefined precision/recall/F1 denominators; the original
report remains unchanged. Exactness retains the official requirement for whole
scored-output validity, even in a filtered label slice.

Question and solution flags describe the saved cohort. They do not prove that
two filenames represent the same realized numerical task. Probability changes
are scores, not calibrated confidence or evidence of internal reasoning. The
report cannot infer that an answer changes a range, judge mathematical truth,
or decide which quantities are relevant; those remain image-level review claims.
Store such judgments separately from official gold, using immutable image IDs,
the owning rule and a review verdict, as in the
[epoch-one example review](MULTILABEL-EPOCH1-EXAMPLE-REVIEW-20261202.md).

## Epoch-one baseline

The command reproduces the original **48/128** overall exact sets, TP **1,386**,
FP **45**, FN **111**, and F1 **94.67%**. It finds **25 range-only failures** and
**687 unscored labels**, matching the earlier independent audit.

| Range metric | Question views | Solution views |
|---|---:|---:|
| Annotated images | 57 | 54 |
| Complete range exact | 32/57 (56.14%) | 38/54 (70.37%) |
| Label F1 | 75.19% | 81.94% |
| Label precision | 83.33% | 84.29% |
| Label recall | 68.49% | 79.73% |
| Lower-set exact, including absent-bound decisions | 44/57 (77.19%) | 45/54 (83.33%) |
| Supplied lower-bound recall | 7/16 (43.75%) | 14/20 (70.00%) |
| Upper-set exact | 42/57 (73.68%) | 43/54 (79.63%) |

The visibility gap is actionable evidence that deriving missing values deserves
attention. It is not the whole explanation: the reviewed solution images also
contain visible-value contradictions, omitted bounds and redundant broad labels.
The user chose not to make another controlled visibility experiment a prerequisite
for training optimization.

The generated baseline is under ignored
`reports/edugraph-20261202-qwen38-27b-multilabel-epoch1-v1/diagnostics/epoch-1.json`.
Its source prediction hash is
`912b63c9f323c663325c44efc2ef944fe5d42178cafe642aefeb8b15f58fc47d`.
The [run record](RUNPOD-MULTILABEL-EPOCH1-20261202.md) pins the remaining artifacts.
The [completed second-epoch comparison](RUNPOD-MULTILABEL-EPOCH2-20261202.md)
uses these statistics with unchanged training controls: 83/128 whole sets and
91/111 range sets are exact. It includes 44 whole-set recoveries, nine
regressions, question/solution bound splits and the reviewed-example follow-up.
Supplied lower-bound recall (15/16 questions, 17/20 solutions) is reported
separately from exact lower sets (14/16 and 16/20). Unscored emissions remain
unassessed even though their count increased from 687 to 875.

Validation: **705 tests passed, 96.30% coverage**. New diagnostic core and file
boundary modules have complete statement/branch coverage. Real saved outputs
were replayed locally without new inference or final-assessment access.
