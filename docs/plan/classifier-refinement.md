# Classifier refinement

## Reconcile the corrected release on main

Classifier maintainers need to decide which parts of the existing masked multilabel implementation to bring to `main`. The corrected dataset (`v0.37.0-03`), its lens catalog, and the replacement fourth epoch already exist. Use the existing implementation and run receipts to resolve [classifier issue #7](https://github.com/christian-bick/edugraph-classify/issues/7). The [masked supervision contract](https://github.com/christian-bick/edugraph-classify/blob/9cb122579c9549c11fa5c2f7a823a6fd85be8ffb/docs/OPTIONAL-LABEL-LENSES.md) documents how training and evaluation interpret the catalog.

Close this item when the adoption decision is recorded. If adopted, verify the release and catalog pins and the gold-based lens masking tests on `main`. Keep historical scores attached to their original gold and identify any corrected-gold replay separately.

## Check transfer on independent tasks

The replacement fourth epoch identified 7 of 8 named denominator labels on regenerated selection examples. Across 120 unchanged selection images, both fourth-epoch models found 6 of 9 named denominations. The worked fractional prism still had omissions. The reproducible local record is `git show 8e65858:docs/RUNPOD-FRACTION-EPOCH4-20261205.md`.

Dataset authors and classifier maintainers should select independently grouped fraction tasks, including worked and unworked examples, varied visual layouts, and familiar positive controls. Use development contrasts to isolate denominator recognition from whole-task label errors. Reserve fresh confirmation examples before choosing a change. Record which task families, label combinations, and visual styles were absent from training. The 774 images reserved for the corrected-release assessment stay outside development.

Report named-denominator recall and whole-set exact counts on each cohort, with paired corrections and regressions where the inputs match. This resolves whether the gain extends beyond the examples that motivated the repair. [Evaluation contract](../evaluation.md)

## Optional study of human review

If classifier maintainers use checkpoint disagreement to select cases for human review, test it on an independent labeled cohort. At the same review budget, compare the number of errors found through disagreement with a representative sample, including errors shared by agreeing checkpoints. The original observation came from only 64 checkpoint-selection images. [A40 baseline evidence](../LABEL-CONVENTION-AUDIT-20261003.md#baseline-cohorts-and-errors)
