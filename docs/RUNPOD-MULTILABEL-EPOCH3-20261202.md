# Third masked multilabel epoch, 2026-12-02

**Completed and verified; epoch 3 is selected.** The third epoch improved masked
selection exact-set match from **83/128 (64.84%) to 95/128 (74.22%)** and label
F1 from **97.63% to 98.16%**. Range exactness improved from **91/111 to 94/111**.
The Secure A40 finished within its allowance, with approximately **$3.01** in
GPU plus running-disk cost. Its Pod is absent. No deployment or final-assessment
evaluation occurred.

This completes the [A40 continuation plan](MULTILABEL-EPOCH3-PLAN-20261202.md)
from the [second epoch](RUNPOD-MULTILABEL-EPOCH2-20261202.md). All model, data,
masking, optimizer and threshold settings stayed fixed. The same 3,982 training,
128 selection and 16 training-diagnostic images were used; the 774 reserved
final-assessment images remain untouched. Returning from H100 to A40 does not
promise bitwise-identical execution.

## Selection results

These are masked metrics: labels outside the lens catalog are always scored;
an annotated lens supplies its positive and negative decisions. Predictions in
unannotated lenses remain unassessed. The output threshold remains 0.5.

| Measure | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---:|---:|---:|
| Exact scored sets | 48/128 (37.50%) | 83/128 (64.84%) | 95/128 (74.22%) |
| Micro F1 | 94.67% | 97.63% | 98.16% |
| Precision | 96.86% | 97.47% | 98.26% |
| Recall | 92.59% | 97.80% | 98.06% |
| Missing / extra scored labels | 111 / 45 | 33 / 38 | 29 / 26 |
| Areas exact | 107/128 | 114/128 | 124/128 |
| Scopes exact | 66/128 | 95/128 | 98/128 |
| Abilities exact | 115/128 | 127/128 | 125/128 |
| Whole set, question view | 21/64 | 42/64 | 48/64 |
| Whole set, solution view | 27/64 | 41/64 | 47/64 |

Against epoch two, **22 images recovered and ten regressed**; 73 stayed exact
and 23 stayed nonexact. Scored-label discrepancies fell from 71 to 55. The gain
is smaller than the second epoch's but remains substantial: another 12 exact
sets, without changing gold, loss weighting, thresholds or post-processing.
Areas account for the largest dimensional gain, while Abilities regress on net.
Training-diagnostic exactness rose from 10/16 to 14/16, with F1 99.16%; these
examples belong to training and are not independent validation.

## Range and solution visibility

| Range measure | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---:|---:|---:|
| Complete range set | 70/111 (63.06%) | 91/111 (81.98%) | 94/111 (84.68%) |
| Range F1 | 78.70% | 90.91% | 92.78% |
| Complete range set, questions | 32/57 (56.14%) | 44/57 (77.19%) | 48/57 (84.21%) |
| Complete range set, solutions | 38/54 (70.37%) | 47/54 (87.04%) | 46/54 (85.19%) |
| Upper-bound set exact, questions | 42/57 | 48/57 | 49/57 |
| Upper-bound set exact, solutions | 43/54 | 51/54 | 49/54 |
| Lower-bound set exact, questions | 44/57 | 53/57 | 56/57 |
| Lower-bound set exact, solutions | 45/54 | 49/54 | 50/54 |

The solution advantage narrowed from 9.84 to **0.97 percentage points** since
epoch two. This reflects four additional exact question ranges and one fewer
exact solution range. It is not evidence that reasoning limitations are solved.
Range gains are chiefly precision: missing labels remain **12**, while extras
fall from **15 to nine**. Range has **11 recoveries and eight regressions**.
Across both views, upper-bound set exactness fell from 99/111 to 98/111.

Lower-set rows above include correctly empty gold lower sets. Where a gold lower
bound exists, exactness is **15/16 questions** and **16/20 solutions**, compared
with 14/16 and 16/20 in epoch two. These are exact-set results, not label recall.

Examples from the existing reviewed image set:

- **V007, `3 x 50 = ?`:** the missing required upper bound is now supplied;
  the range and whole scored set are correct.
- **V022, `75 + 41 = ?`:** both correct bounds remain present, but the redundant
  `NumbersSmaller1000` still prevents an exact range set.
- **V052, judging the visible proposal `48482`:** the required upper bound is
  now supplied, but an extra `NumbersSmaller10000` remains.
- **V046/V047:** the required `NumbersSmaller100000` is omitted again.

Of the original 25 epoch-one range-only failures, 18 range sets are now correct,
versus 19 after epoch two: three recoveries and four regressions within that
specific reviewed subset. Eighteen whole scored sets are exact. Five of seven
reviewed missing-value-sensitive questions now have correct ranges, versus four
after epoch two. This small, manually identified subset is not a causal reasoning
score or an independently sampled benchmark.

## Other lenses and remaining qualifications

Operand count recovered both epoch-two regressions, reaching 86/86. Largest
operand width improved 40/42 to 41/42, and smallest width 37/40 to 38/40.
Number kind slipped 116/121 to 115/121; zero 108/109 to 107/109; divisor width
4/4 to 3/4. The small divisor cohort cannot establish a population failure rate.
Base, representation, sign, dividend width and reference-frame exactness stayed
unchanged on their annotated cohorts.

Recall for labels with 1-4 training positives slipped from 12/13 to 11/13;
the 5-19 slice improved 32/35 to 33/35. These supports remain small. Unscored
emissions decreased from **875 to 851**; they remain unassessed, and a count
decrease is not an accuracy gain. Masked F1 does not measure every emitted label
in the raw JSON.

The third epoch supports continued learning with the existing objective, while
range and small-support regressions deserve attention. We have not demonstrated
a global plateau or isolated the effect of internal reasoning. This run does not
authorize another epoch, deployment or use of the reserved final assessment.
Historical pre-fix scores still use different datasets, cohorts and scoring.

## Runtime, cost and lifecycle

- One Secure A40, $0.59/GPU-hour, 50GB host RAM and nine vCPUs.
- Allocated **16:24:57 UTC / 17:24:57 Madrid**; completion published at
  **21:17:59 UTC / 22:17:59 Madrid** on December 2, 2026.
- Pod first observed absent at **21:18:37 UTC / 22:18:37 Madrid**. The measured
  allocation bound is **4h53m40s**. Later verification does not extend billing.
- Estimated GPU **$2.8878** plus running disk **$0.1175**, total **$3.0052**.
  This is not an invoice and excludes GCS, taxes and any stopped-storage charges.
- Observed training span: **4h39m21s**. Warm updates averaged **16.1049s** over
  880 captured observations, close to epoch one's A40 rate. Peak allocated
  memory was **29.176 GiB**.
- The monitor captured 891/996 optimizer events and 17/20 periodic publication
  events. The final state verifies all 996 additional updates; incomplete logs
  limit per-step timing coverage. Sixteen matched checkpoint spans averaged
  approximately 35.45s.

The H100's observed warm updates were about 1.64 times faster, but its completed
second-epoch allocation cost approximately $10.50. Recovery and replay in that
run prevent treating its elapsed time as an uninterrupted epoch benchmark.

The local collector initially confused a prediction's integer `completed`
counter with the boolean run-completion field and started too early. The
artifact downloader correctly rejected the absent durable completion marker.
Training, cloud artifacts and automatic termination were unaffected. The local
collector now requires an explicit completion event with boolean `true`;
regression checks reject prediction counters, and collection was rerun
successfully. No production training code changed.

REST HTTP404 and GraphQL absence were independently confirmed after artifact
verification. The no-longer-needed local backup stop guard was cancelled.

## Reproducibility

All archived metrics were reproduced from gold labels, saved probabilities and
JSON predictions. Checkpoint/head/optimizer tensors, inherited reports, data
identity and final position **epoch 3 / step 2988** passed verification.

| Artifact | SHA-256 |
|---|---|
| Prepared manifest | `e27820a4eb1b9f49bc5016c67efbaad90e654af18cf517d15c8ba4276fb8ff5d` |
| Epoch-two parent continuation | `cc374a3f43cb556632587d28cecf3d7b54585a09069dd8f736df8148bb031ab9` |
| Selected model archive | `10f62206691a15c7ebfc8b461b40ff6f74745b60ab3143f17380aa81b49c3736` |
| Final continuation archive | `3174e8a7305a8fc99558cc76c02bee61e56f4832c657099498f84f627e9a52f7` |

Run `edugraph-20261202-qwen38-27b-multilabel-epoch3-v1` retains source
`191a1b2abf1f5d96f16a42bd92ce16d0ef497104` and the image digest recorded in the
[plan](MULTILABEL-EPOCH3-PLAN-20261202.md). The selected model is retained for
research; it has not been deployed.

Local gitignored evidence is under `reports/<run-id>/verified/` and
`reports/<run-id>/diagnostics/`: `verification.json`, `pod-cleanup.json`, both
immutable archives, `epoch-3-versus-epoch-2.json`, `epoch-3-versus-epoch-1.json`,
`comparison.md` and `reviewed-range-comparison.json`. Timing receipts and the
collector failure/correction record are under `temp/multilabel-epoch3/`.
