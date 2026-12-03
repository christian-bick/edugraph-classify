# Fourth masked multilabel epoch, completed 2026-12-03

**Completed and verified; epoch 4 is selected.** One additional A40 epoch
improved masked selection exactness from **95/128 (74.22%) to 99/128 (77.34%)**
and micro F1 from **98.16% to 98.29%**. Scope exactness rose from 98/128 to
103/128, and range exactness from 94/111 to 97/111. The gain is modest and uneven:
all seven newly incorrect whole classifications are question views. The Pod
terminated automatically; estimated GPU plus running-disk cost was **$2.9023**.

This completes the [fourth-epoch plan](MULTILABEL-EPOCH4-PLAN-20261202.md),
continuing the [third epoch](RUNPOD-MULTILABEL-EPOCH3-20261202.md) from step 2988
to 3984. Only the run ID and total epoch ceiling changed. Dataset v0.37.0-02,
ontology 0.37.0, model revision, adapter/head configuration, loss masks, LR 1e-4, effective
batch 4 and threshold 0.5 stayed fixed. All 3,982 training, 128 selection and
16 training-diagnostic images are identical. The reserved 774-image final
assessment remains untouched; no deployment or further training was launched.

## Selection results and paired changes

Metrics score unlensed labels and complete gold-active lens families. Outputs
in unannotated lenses remain unassessed. The existing checkpoint selection rule
uses whole-set exactness, then F1; both improve and select epoch four.

| Measure | Epoch 3 | Epoch 4 |
|---|---:|---:|
| Exact scored sets | 95/128 (74.22%) | 99/128 (77.34%) |
| Micro F1 | 98.16% | 98.29% |
| Mean per-image F1 | 97.73% | 97.50% |
| Precision | 98.26% | 98.72% |
| Recall | 98.06% | 97.86% |
| TP / missing / extra labels | 1468 / 29 / 26 | 1465 / 32 / 19 |
| Areas exact | 124/128 | 122/128 |
| Scopes exact | 98/128 | 103/128 |
| Abilities exact | 125/128 | 126/128 |
| Whole set, questions | 48/64 (75.00%) | 46/64 (71.88%) |
| Whole set, solutions | 47/64 (73.44%) | 53/64 (82.81%) |
| Training diagnostic exact | 14/16 | 14/16 |
| Training diagnostic F1 | 99.16% | 98.87% |

**Eleven images recovered and seven regressed**; 88 stayed exact and 22 stayed
nonexact. Of the 55 earlier label discrepancies, 35 resolved and 20 persisted;
31 new discrepancies leave 51. Five questions recovered and seven regressed; six solutions recovered
and none became newly nonexact. Individual errors can still worsen on a solution
that was already nonexact, as V121 demonstrates below. Fewer extras drive the
overall micro-F1 gain; positive-label recall and mean per-image F1 fall slightly.
The latter gives each image equal weight and exposes the harder residual cases.

The gains in exact images across additional epochs are +35, +12 and now +4.
This indicates diminishing observed returns on this selection cohort, not a
proven population plateau. Earlier pre-fix generative scores remain incomparable
without matched data, labels and scoring.

## Range and solution visibility

| Range measure | Epoch 3 | Epoch 4 |
|---|---:|---:|
| Complete range set | 94/111 (84.68%) | 97/111 (87.39%) |
| Range F1 | 92.78% | 93.84% |
| Range missing / extra | 12 / 9 | 10 / 8 |
| Complete range, questions | 48/57 (84.21%) | 49/57 (85.96%) |
| Complete range, solutions | 46/54 (85.19%) | 48/54 (88.89%) |
| Upper-bound set, questions | 49/57 | 50/57 |
| Upper-bound set, solutions | 49/54 | 49/54 |
| Lower-bound set, questions | 56/57 | 56/57 |
| Lower-bound set, solutions | 50/54 | 53/54 |
| Lower bound present in gold, questions | 15/16 | 15/16 |
| Lower bound present in gold, solutions | 16/20 | 19/20 |

Range has seven recoveries and four regressions. Both view cohorts improve,
but the solution advantage widens from 0.97 to **2.92 percentage points**.
The lower-bound solution improvement is the largest bound-specific gain; upper
solution exactness is unchanged. Lower-set rows include correctly empty gold
sets; the final two rows restrict to supplied bounds.

The original 25 epoch-one range-only failures still have 18 correct range sets:
one recovery and one regression since epoch three. Whole-set exactness in that
subset falls from 18 to 17. Six of seven previously reviewed missing-value-sensitive
questions now have correct ranges, versus five after epoch three. These are small
reviewed subsets, not a causal reasoning score. Question and solution cohorts
are not matched identical-number interventions; the observations do not identify
internal reasoning or establish that visibility-related limitations are solved.

## Remaining scope errors, with before/after examples

There are now **29 nonexact images and 51 label discrepancies**, including
**41 Scope discrepancies** (24 missing, 17 extra), versus 33 images, 55 total
and 46 Scope discrepancies previously. Seventeen current error images have one
discrepancy, seven have two, three have three, one has four and one has seven.

| Error category | Epoch 3 missing / extra | Epoch 4 missing / extra | Affected images, E3 / E4 |
|---|---:|---:|---:|
| Range | 12 / 9 | 10 / 8 | 17 / 14 |
| Number kind / fractions | 5 / 7 | 9 / 2 | 6 / 5 |
| Operand widths across roles | 2 / 3 | 2 / 3 | 4 / 3 |
| Zero | 2 / 2 | 1 / 1 | 2 / 1 |
| Other Scopes | 2 / 2 | 2 / 3 | 4 / 4 |
| Areas | 4 / 2 | 5 / 2 | 4 / 6 |
| Abilities | 2 / 1 | 3 / 0 | 3 / 2 |

Label categories are disjoint; affected-image counts overlap. Range and number
kind account for 29/41 remaining Scope discrepancies. Number-kind exactness
improves 115/121 to 116/121, while its missing labels worsen 5 to 9, concentrated
in a difficult fraction example. Counting only exact images would conceal this.

| Example | Epoch 3 | Epoch 4 |
|---|---|---|
| V042, worked `(10306 - 47) - 50 = 10209` | Wrong upper bound `NumbersSmaller10000`; missing `NumbersSmaller100000`. | Fully correct. Required-label probability rises from 0.0000639 to 0.9837. |
| V046, question requiring `27193 + 3 + 5 = 27201` | Missing `NumbersSmaller100000`. | Required label returns (0.0104 to 0.8369), but extra `NumbersSmaller1000000` keeps the range nonexact. |
| V114, `6229 / 7` | Wrong divisor width, missing lower bound and wrong zero scope. | All scored labels correct; divisor-width lens reaches 4/4. |
| V085, unit-conversion question | Missing `NumbersSmaller120`. | Fully correct. |
| V022, `75 + 41` | Correct bounds plus redundant `NumbersSmaller1000`. | Redundant label removed, but required `NumbersSmaller120` is now missing. |
| V005, answer-reasonableness question | Wrong zero scope and extra three-digit smallest-operand label. | Zero scope fixed; required `TwoDigitSmallestOperand` is now also missing. |
| V121, worked fractional prism | Three missing fraction labels and two extras. | Six missing fraction labels and extra `IntegerNumbers`: seven discrepancies. |

V121 displays fractional dimensions and a worked result. It now omits
`EighthFractions`, `HalfFractions`, `NonUnitFractions`, `QuarterFractions`,
`UnitFractions` and `UnlikeDenominators`. The `UnlikeDenominators` score falls
from 0.98659 to 0.000220. The extra `ImproperFractions` disappears, but the other
losses outweigh that repair. A visible solution therefore does not guarantee
complete fraction classification. V006 likewise shows `116 - 100 = 16`, with
estimate `120 - 100 = 20`, but its zero scope flips incorrectly despite no
zero-valued assessed quantity. V010 explicitly prohibits evaluating its
expressions, yet still lacks the required `NumbersSmaller20` and grouping/
precedence Areas. The remaining gap includes quantity roles, task demands and
fraction categories as well as recovering hidden answers.

All seven newly nonexact whole-image cases are questions:

| Case | New scored discrepancy |
|---|---|
| V056, matching groups | Extra `NumbersSmaller10`. |
| V058, one-to-one counting | Extra `ScatteredArrangement`. |
| V073, fraction number line | Missing `ImproperFractions`. |
| V076, make-ten strategy | Missing `AdditionMakeTen`. |
| V080, rounding | Missing `NumbersLarger1000`, extra `NumbersLarger120`. |
| V081, multistep unit conversion | Missing `NumbersSmaller100`, extra `NumbersSmaller1000`; correct-label score falls 0.9511 to 0.000802. |
| V107, model-to-written method | Extra `IntegerRegrouping`. |

Additional lens exactness: operand count remains 86/86, largest width 41/42,
smallest width 38/40; zero improves 107/109 to 108/109. Base, representation,
sign, dividend width and reference-frame scores remain unchanged. Smallest and
largest width F1 decline despite unchanged exact-image counts. Rare-label recall
(1-4 training positives) falls 11/13 to 10/13; the 5-19 slice falls 33/35 to
32/35. Supports are small. Unscored emissions rise 851 to 866; this is neither
an accuracy improvement nor an error count.

V104 remains a separate annotation/evaluation-contract review candidate:
`CentimeterScale` is still predicted despite empty gold scopes, while
`InformationExtraction` and now `TextualArticulation` are missing. Gold was
preserved for this comparison. A possible unit annotation repair would not
resolve its independent Ability errors.

## Saved-score loss and overfitting interpretation

These diagnostics recompute losses from archived probabilities, without new
inference, threshold changes or changes to gold. They are not logged trainer
losses. Masking matches the existing gold-active lens policy.

| Diagnostic | Epoch 2 | Epoch 3 | Epoch 4 |
|---|---:|---:|---:|
| Selection masked BCE | 0.00146595 | 0.00118070 | 0.00108006 |
| Selection Brier | 0.00034764 | 0.00027638 | 0.00025365 |
| Selection positive-only BCE | 0.06359155 | 0.07151297 | 0.08298543 |
| Train-probe masked BCE | 0.00131476 | 0.00054169 | 0.00050094 |
| Train-probe positive-only BCE | 0.05096049 | 0.02955710 | 0.04041551 |

Aggregate selection BCE improves about 8.5% and Brier about 8.2%, alongside
exactness and F1. This does not show global validation deterioration. However,
positive-only selection BCE worsens about 16.0%, with more missed labels and
weaker rare-label recall. The broad masked loss is dominated by supervised
negative decisions (162,627 negatives versus 1,497 positives).

The positive-loss deterioration is concentrated: V121 alone increases summed
gold-positive BCE by **30.8079**, while the other 127 selection images together
improve by **13.6337**, yielding a net increase of **17.1743**. This is post-hoc
attribution, not a revised score or a proposal to drop V121. The previously
identified V042/V046 upper-bound probabilities both recover strongly; errors
have shifted rather than simply deepened on those two examples.

Range positive-only BCE improves from **0.33291 to 0.27597**, while
number-kind positive-only BCE worsens from **0.11650 to 0.32723**. This separates
the improving range behavior from the concentrated fractional-kind failure.

Primary losses use all cases; no probabilities required clipping at the primary
epsilon. Sensitivity results are retained in the JSON report. Scores are not
calibrated confidence. With only 128 repeatedly used selection images and 16
training probes, these results cannot establish a reliable generalization gap
or rule out overfitting. The practical concern is uneven retention of positive
labels and confident local regressions, rather than a demonstrated global
collapse. Keep epoch four under the existing selection rule; prioritize a
controlled stability/positive-recall experiment over another unchanged epoch.
Any further training requires a separate decision.

## Runtime, lifecycle and verification

- Secure A40, $0.59/GPU-hour, 50GB host RAM and nine vCPUs.
- Allocation: **December 2, 22:53:52.779 UTC / 23:53:52.779 Madrid**.
- Training: **December 2, 23:02:28.983 UTC to December 3, 03:33:00.082 UTC**,
  or **4h30m31s**, about 8m50s shorter than epoch three. Start is inferred from
  the first resumed step timestamp and its duration; the final step is observed.
- Completion published: **December 3, 03:36:55.527 UTC / 04:36:55.527 Madrid**.
- First poll returning absence started at **03:37:29.331 UTC / 04:37:29.331 Madrid**.
  The estimated allocation interval is **4h43m36.552s**, approximately 4h44m.
  The timestamp precedes the API response, so request latency limits its precision;
  it is not an exact deletion time or a strict upper bound. Later artifact
  verification does not extend the allocation estimate.
- Estimated GPU cost **$2.78882** plus running disk **$0.11344**, total
  **$2.90227**, about $0.103 less than epoch three. This is an estimate, excluding
  GCS, taxes and any stopped-storage charges, not an invoice.
- Warm steps average **15.5445s** over 896 observations, versus 16.1049s in
  epoch three. Captured shuffled batches and incomplete logs qualify this
  comparison. Peak allocated VRAM is **29.176 GiB**.
- Captured 904/996 optimizer events and 19/20 periodic publication events;
  92 optimizer events are missing. Both training boundaries and the verified
  final position establish all 996 additional updates. Eighteen matched
  publication spans average 33.6348 seconds.

The collector waited for durable completion, SHA-checked both archives,
verified adapter/head/optimizer state and immutable inherited reports, reproduced
metrics from saved JSON/probabilities, and generated comparisons against all
three earlier epochs. The final state is epoch 4, offset 0, step 3984, best epoch
4. The 1,311-label output policy, data identity and frozen vision/bridge boundary
passed verification. REST HTTP404 and GraphQL absence were confirmed; monitor
and collector exited. The obsolete local backup guard was cancelled at
03:42:23 UTC after verified absence, with no provider mutation.

| Artifact | SHA-256 |
|---|---|
| Prepared manifest | `622768ccfcc9774e0cc7fd1467abd9718633057cfad34489e8b30ab163c44c7d` |
| Parent epoch-three continuation | `3174e8a7305a8fc99558cc76c02bee61e56f4832c657099498f84f627e9a52f7` |
| Selected model archive | `797d724a68ceb19d90ee4da39402b67cedbd869b66e137ab2913123613c4e851` |
| Final continuation archive | `27664f08ce68cabebc21fecf71000b3eb771de2b30fcd9938d50acc68b3bf164` |

Run `edugraph-20261202-qwen38-27b-multilabel-epoch4-v1` retains source
`191a1b2abf1f5d96f16a42bd92ce16d0ef497104` and the digest-pinned image in the
[plan](MULTILABEL-EPOCH4-PLAN-20261202.md). Local evidence lives in
`reports/<run-id>/verified/` and `diagnostics/`, including `verification.json`,
`pod-cleanup.json`, `epoch-4-versus-epoch-3.json`, `comparison.md`,
`scope-followup.json/.md`, reviewed range history and earlier-epoch comparisons.
Timing and operational receipts are in `temp/multilabel-epoch4/`.
