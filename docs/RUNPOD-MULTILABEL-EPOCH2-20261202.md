# Second masked multilabel epoch, 2026-12-02

**Completed and verified; epoch 2 is selected.** Continuing the same model for
one additional epoch improved selection exact-set match from **48/128 (37.50%)
to 83/128 (64.84%)**, and label F1 from **94.67% to 97.63%**. Range exactness
improved from **70/111 to 91/111**. Every saved metric was reproduced from the
original gold, probabilities and JSON outputs. Both temporary Pods are absent;
no deployment or final-assessment evaluation occurred.

This executes the [continuation plan](MULTILABEL-EPOCH2-PLAN-20261202.md) from
[epoch one](RUNPOD-MULTILABEL-EPOCH1-20261202.md), using dataset **v0.37.0-02**,
ontology **0.37.0**, and the released lens catalog. All 3,982 training images,
128 selection images and 16 training-diagnostic images are unchanged. The
774 reserved final-assessment images remain untouched. The threshold is 0.5;
there was no threshold search, ancestor pruning, gold repair, loss reweighting
or change to the single-pass JSON inference contract.

## What the additional epoch changed

These are **masked selection metrics**. Labels outside the lens catalog are
always scored; an annotated lens supplies its positive and negative decisions.
Predictions in unannotated lenses remain unassessed.

| Measure | Epoch 1 | Epoch 2 |
|---|---:|---:|
| Exact scored sets | 48/128 (37.50%) | 83/128 (64.84%) |
| Micro F1 | 94.67% | 97.63% |
| Precision / recall | 96.86% / 92.59% | 97.47% / 97.80% |
| Missing / extra scored labels | 111 / 45 | 33 / 38 |
| Areas exact | 107/128 | 114/128 |
| Scopes exact | 66/128 | 95/128 |
| Abilities exact | 115/128 | 127/128 |
| Whole set, question view | 21/64 | 42/64 |
| Whole set, solution view | 27/64 | 41/64 |

On identical image IDs, **44 whole sets recovered and nine regressed**; 39
remained correct and 36 remained wrong. Both epochs produced valid JSON.
Training-diagnostic exactness rose from 7/16 to 10/16, with F1 94.86% to 97.75%;
that cohort belongs to training and is not independent validation.

## Range: question and solution views

| Range measure | Epoch 1 | Epoch 2 |
|---|---:|---:|
| Complete range set, all active images | 70/111 (63.06%) | 91/111 (81.98%) |
| Range F1 | 78.70% | 90.91% |
| Complete range set, questions | 32/57 (56.14%) | 44/57 (77.19%) |
| Complete range set, solutions | 38/54 (70.37%) | 47/54 (87.04%) |
| Upper-bound set exact, questions | 42/57 | 48/57 |
| Upper-bound set exact, solutions | 43/54 | 51/54 |
| Lower-bound set exact, all active questions | 44/57 | 53/57 |
| Lower-bound set exact, all active solutions | 45/54 | 49/54 |
| Supplied lower-bound label recall, questions | 7/16 | 15/16 |
| Supplied lower-bound label recall, solutions | 14/20 | 17/20 |

The solution advantage for complete range sets narrowed from **14.23 to 9.84
percentage points**. Question-range omissions fell from 23 to seven, while
extra range labels stayed at ten. Solution-range omissions fell from 15 to five,
and extras from 11 to five. The remaining view gap is concentrated in upper
bounds: question upper-set accuracy is 84.21%, versus 94.44% for solutions.
Question lower-set accuracy is now slightly higher than solution lower-set
accuracy. This is a fixed selection-cohort comparison, not a causal measure of
internal reasoning or a controlled visibility experiment.

Lower-bound denominators matter: only 16 question and 20 solution images have
a gold lower bound. On these images, exact lower sets are **14/16 and 16/20**;
label recall is higher because a correct bound can coexist with an extra bound.
The all-active lower-set rows also include correctly empty lower sets.

Range contributes 27 of the remaining 71 scored-label discrepancies, across 20
images. Its paired changes are **28 recoveries and seven regressions**.
`NumbersLarger20` recall improved from 0/4 to 4/4; `NumbersSmaller100000` from
0/5 to 4/5. These labels had 176 and 63 training positives respectively, so their
first-epoch failures were not explained simply by absent training examples.

## Concrete before/after examples

Case IDs refer to the [earlier image review](MULTILABEL-EPOCH1-EXAMPLE-REVIEW-20261202.md).
The table describes range decisions, not every emitted label.

| Case | Task | Epoch 1 | Epoch 2 |
|---|---|---|---|
| V013 | `8 - 7 = ?` | Extra `NumbersLarger5` | Removed it; range set correct |
| V093 | Visible `23 - 10 = 13` | Upper label `NumbersSmaller20` | Correct `NumbersSmaller100`, retaining the lower bound |
| V022 | `75 + 41 = ?` | Missing `NumbersLarger20` and `NumbersSmaller120` | Both supplied, but extra `NumbersSmaller1000` remains |
| V007 | `3 × 50 = ?` | Wrong `NumbersSmaller100` | Removed the wrong bound, but still omits `NumbersSmaller1000` |
| V085 | `7 lb × 16 = ?` | `NumbersSmaller100` instead of `NumbersSmaller120` | Same mistake |
| V052 | Judge the visible proposal `48482` | `NumbersSmaller10000` instead of `NumbersSmaller100000` | Same mistake |

Of the **25 reviewed range-only failures, 19 range sets recovered** and 18 whole
scored sets became exact. V054's range recovered but a different error appeared.
Four of the seven reviewed questions whose missing value changes the required
range recovered fully. V022 now contains both required bounds, illustrating why
its remaining failure should not be described simply as inability to compute.
Quantity selection and redundant bounds remain useful categories alongside
missing-value-dependent mistakes. The existing annotations were not changed.

## Other lenses, rare labels and regressions

| Annotated lens | Epoch 1 exact | Epoch 2 exact |
|---|---:|---:|
| Largest operand width | 38/42 | 40/42 |
| Smallest operand width | 34/40 | 37/40 |
| Number kind | 114/121 | 116/121 |
| Operand count | 86/86 | 84/86 |
| Zero | 105/109 | 108/109 |

Base (108/108), representation (101/101), sign (111/111), dividend width (1/1),
divisor width (4/4) and reference frames (8/8) stayed exact on their annotated
cohorts. Small supports do not establish mastery. Number kind recovered four
images and regressed on two; smallest width recovered five and regressed on two.
Operand count introduced two regressions and remains a guardrail for a next run.

Labels with 1–4 training positives improved recall from **3/13 to 12/13**.
The 5–19-positive slice improved from 23/35 to 32/35; the 20-or-more slice from
1,360/1,449 to 1,420/1,449. The rare slice is small; its gain nevertheless argues
against treating loss reweighting as a prerequisite to further learning.

Unscored emissions increased from **687 to 875**. Dividend width rose from 130
to 219, divisor width from 129 to 146, and reference-frame labels from 121 to 147.
These are unassessed outputs, not additional false positives or successes.
Masked improvement does not establish correctness for all labels in the raw
JSON. Applicability and reviewed-empty supervision remain separate dataset
contract questions.

## Hardware, continuation and cost

Both attempts used one Secure **H100 NVL at $3.19/hour**, 215GB reported host RAM,
18 vCPUs, a 140GB volume and 30GB container disk. NF4/BF16, rank 8 / alpha 16,
constant learning rate 1e-4, microbatch one, effective batch four and the frozen
vision/bridge boundary stayed unchanged. Source and container stayed pinned to
the original training build; only execution allowances changed.

| Attempt | Allocation UTC | Outcome |
|---|---|---|
| `capacity-1`, `qysgtx2zyh7j1l` | 12:23:22 | Three-hour worker limit; stopped confirmed 15:25:56. Latest durable step 1950; last observed update 1962. |
| `tail30`, `68qx1hc8ykkehf` | 15:31:31 | Authorized 30-minute extension; step 1992 at 15:40:44, completion 15:44:15, absence observed 15:44:56. |

The worker timer could not be changed in place. The user authorized extending
the deadline, so recovery used the same run ID, a fresh attempt and a separately
prepared half-hour manifest. The exact checkpoint restored epoch 1, offset
3,816, optimizer step 1,950, current/best weights and RNG state. Forty-two
updates over the remaining 166 images completed the epoch, including **12 known
replayed updates**. This retained 996 additional update positions, with at least
1,008 updates actually executed across the attempts. Cross-GPU bitwise identity
is not promised. The original manifest remains preserved.

Observed warm full-batch mean time was **9.796 seconds on H100** (882 samples),
versus **16.208 seconds on A40** (884 samples): approximately **1.65× throughput**.
This comparison uses reshuffled cohorts, not matched step pairs. It excludes
checkpoint stalls and does not establish an uninterrupted full-epoch speedup.
H100 periodic checkpoint publication averaged about 57 seconds, versus about
24 seconds in epoch one; resumed snapshots also contain the inherited best
adapter and are larger. Peak allocated training memory was 29.22 GiB in the
original H100 attempt and 26.38 GiB in the short tail.

Allocation through observed shutdown summed to **3h16m**, with approximately
**$10.50 compute plus running disk**. Wall time from the first allocation to
completion was **3h21m**, including the recovery gap. These are observations and
rate estimates, not an invoice; stopped-volume storage, GCS storage/egress and
taxes are excluded. The stopped original Pod was removed only after final
artifact verification. REST 404 and GraphQL null confirmed **both Pods absent**
at 15:48 UTC, ending their compute and Pod-volume charges.

## Verification and reproducibility

The completion marker, model and continuation archives were downloaded and
hashed. Extracted files, exact parent checkpoint lineage, source/model/input
pins, FP32 1,311-by-5,120 head, finite adapter/optimizer tensors and final state
(epoch 2, offset 0, step 1992, phase `final`) passed verification. Exported,
current and selected-best weights agree. Original baseline and epoch-one reports
are byte-identical to their prior artifacts; every metric dictionary was
recomputed, and probabilities reproduce the saved JSON at threshold 0.5.
The inherited A40 preflight report is explicitly not H100 preflight evidence.

- Source: `191a1b2abf1f5d96f16a42bd92ce16d0ef497104`.
- Original [recipe](../experiments/edugraph-20261202-qwen38-27b-multilabel-epoch2-v1.json); actual [recovery recipe](../experiments/edugraph-20261202-qwen38-27b-multilabel-epoch2-recovery-tail30.json).
- Original manifest: `63bcbc525aa5eb97f801dafa93c2a3fe43bbdc81b80cfbbf0145447887e16378`.
- Recovery manifest: `70328061273a885c72f44da2b71667cf9e1a531627a0f04ea17fe94d3d305606`.
- Resumed step-1950 archive: `41f45506538f7ea70babead7819e859d0de2268d1c4bfbb7376815c11d276796`.
- Final model archive: `f7e2f189cb6bd5535caed0c48dda87602fa31dea32225dd4593e9d14509d18fd`.
- Final continuation archive: `cc374a3f43cb556632587d28cecf3d7b54585a09069dd8f736df8148bb031ab9`.

Durable completion is at
`gs://edugraph-classify/runpod/runs/edugraph-20261202-qwen38-27b-multilabel-epoch2-v1/completed.json`;
content-addressed archives are under the corresponding `models/` and
`checkpoints/` run prefixes. The [W&B run](https://wandb.ai/edugraph-io/edugraph-classify/runs/edugraph-20261202-qwen38-27b-multilabel-epoch2-v1)
retains training tracking. Other immutable pins match the epoch-one record.

Ignored local evidence under `reports/<run-id>/` includes
`verified/verification.json`, `verified/aggregate-runtime-observations.json`,
`verified/pod-cleanup.json`, `diagnostics/epoch-2-versus-epoch-1.json`,
`diagnostics/reviewed-range-comparison.json` and `diagnostics/comparison.md`.
The [offline diagnostics](LENS-DIAGNOSTICS.md) retain per-label supervised
support, probability changes, view/bound splits and exact paired image IDs.

## Next experiment

The gain supports testing a third epoch on the same objective and threshold,
retaining selection of the best checkpoint. Review the nine whole-set
regressions and persistent upper-bound errors alongside that comparison.
Throughput profiling should measure image preprocessing, sequential microbatches,
gradient recomputation and checkpoint publication before choosing another
expensive hardware configuration. A further paid epoch, objective change,
production promotion or final-assessment evaluation requires a separate decision.
