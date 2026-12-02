# Epoch-one example review, 2026-12-02

**All 25 range-only failures support the released gold labels.** Visual review
found incorrect, missing or unnecessarily broad model bounds, without a
demonstrated gold-label repair in this subset. Separately, unscored predictions
include useful transfer, wrong operand widths and division-role labels on tasks
that require no division. Correctness on annotated lenses does not establish
correctness of the whole returned JSON.

This reviews the [completed one-epoch run](RUNPOD-MULTILABEL-EPOCH1-20261202.md).
It uses saved predictions at the unchanged 0.5 threshold and the original
128-image selection cohort. No new inference, training, final-assessment access,
gold edits, policy changes or filtering were performed. The official masked
metrics remain 48/128 exact sets and 94.67% micro F1. The 774 final-assessment
images remain untouched.

## Evidence and interpretation

The review uses dataset **v0.37.0-02**, source
`81625da4c9df9909a1e213c917597fa833466823`, Hugging Face revision
`79de01d322c3d4090c0bfb901003bb6311418447`, and ontology **0.37.0**.
Each case link below opens the exact released image. Case IDs V001–V128 are
assigned by sorting the prepared selection examples by their full source `id`;
they are review references, not new dataset identifiers.

The owning rules, rather than annotation presence alone, determine the review:

- [SPEC-13][spec13]: a supplied lens must be complete and precise; an absent
  lens makes neither a positive nor a negative claim.
- [SPEC-G2][specg2]: ranges use the tightest supported bounds over assessed
  quantities, including required answers and intermediates. Mere numeral
  components and incidental presentation values are not automatically operands.
- [SPEC-G3][specg3]: operand widths concern the named roles in the principal
  required expression. Results, repeated solution work and optional strategies
  do not automatically add primitive operands.
- [ONT-E1, ONT-E3 and ONT-E4][onte]: use accessible task evidence, the most
  specific defensible label and each definition's actual domain.

Ontology range endpoints are [inclusive absolute bounds][ranges], despite names
such as `NumbersSmaller100`. In the tables, **L10** means `NumbersLarger10`
(all assessed magnitudes ≥10), **U100** means `NumbersSmaller100` (all ≤100),
and **—** means no range label emitted. Canonical precision matters: U1000 plus
U10000 is still wrong when U1000 is the tightest justified upper label.

## Range errors: concrete examples

| Image and assessed task | Model output | Released gold, supported by review | Why |
|---|---|---|---|
| [V007]: derive 3 × 50 from 3 × 5 | U100 | U1000 | The required answer is 150, even though its box is blank. |
| [V013]: 8 books minus 7 | L5, U10 | U10 | The required answer 1 contradicts L5. |
| [V021]: worked 32 + 24 = 56 on a number line | U100 | L20, U100 | Auxiliary ticks such as 6 and 12 are excluded by the explicit owner contract; the task quantities are 32, 24 and 56. |
| [V052]: judge proposed 48,482 for (4644 ÷ 12) ÷ 9 | L5, U10000 | L5, U100000 | The proposal is itself assessed, although the correct answer is 43. |
| [V054]: judge proposed 461 for 81 − 35 − 4 | U1000, U10000 | U1000 | U10000 is redundant and less precise. |
| [V060]: classify and count shapes | U5 | L5, U10 | The requested counts are 6 circles, 6 squares and 5 triangles. The unasked total 17 does not set the range. |
| [V073]: partition into sixths and locate 11/6 | U10 | U20 | This owner assesses six partitions and eleven unit-fraction iterations, not only the scalar value 11/6. |
| [V085]: 7 lb to oz and 32 oz to lb, with 1 lb = 16 oz | U100 | U120 | The first required answer is 112. |

These are observable errors, not explanations of the model's internal
reasoning. They are also not all borderline threshold decisions: V007 assigns
0.824 to the wrong U100 and 0.103 to U1000; V085 assigns 0.806 to U100 and 0.020
to the correct U120. Changing a global threshold alone would not select the
correct bound in either example.

The more subtle cases follow existing contracts, rather than introducing new
rules here: [number-line scaffolding][ticks], [requested category counts][counts],
[fraction partition and iteration counts][fraction], and
[quantities in conversion tasks][conversion]. In particular, V073 is not a
general rule to treat every fraction numerator as an independent quantity.

### Complete range-only review

All 25 images were visually inspected against their saved gold and prediction
sets. Every row supports the released range annotation. These are the images
whose **scored** discrepancies are exclusively range labels; their raw JSON may
also contain unscored lens outputs. The other 16 images with range discrepancies
were not exhaustively reviewed in this audit.

| Case | Visible or necessarily required task quantities | Model range | Supported gold range |
|---|---|---|---|
| [V007] | 3 × 5 = 15; 3 × 50 = 150; scaling by 10 | U100 | U1000 |
| [V012] | 9 − 5 = 4 | L5, U10 | U10 |
| [V013] | 8 − 7 = 1 | L5, U10 | U10 |
| [V014] | 4 + 9 = 13 | L5, U20 | U20 |
| [V015] | 20 − 10 = 10 | U20 | L10, U20 |
| [V018] | 7 + ? = 9; unknown 2 | L5, U10 | U10 |
| [V020] | 100 − ? = 36; unknown 64 | U100 | L20, U100 |
| [V021] | 32 + 24 = 56; auxiliary axis ticks excluded | U100 | L20, U100 |
| [V022] | 75 + 41 = 116 | — | L20, U120 |
| [V024] | 108 − 94 = 14 | U120 | L10, U120 |
| [V034] | 9 × (5 + 5) = 45 + 45 = 90 | U100 | L5, U100 |
| [V046] | 27193 + 3 + 5 = 27201 | — | U100000 |
| [V047] | 44606 + 4 + 39 = 44649 | — | U100000 |
| [V048] | 14 × 31 × 5 = 2170 | U10000 | L5, U10000 |
| [V052] | 4644 ÷ 12 ÷ 9 = 43; assessed proposal 48482; rounded 40 and 48480 | L5, U10000 | L5, U100000 |
| [V054] | 81 − 35 − 4 = 42; assessed proposal 461; rounded 40 and 460 | U1000, U10000 | U1000 |
| [V060] | Requested category counts 6, 6, 5 | U5 | L5, U10 |
| [V064] | Count forward: 113 through 122 | L100, U120 | L100, U1000 |
| [V073] | Partition into 6 equal parts; locate 11/6 | U10 | U20 |
| [V081] | 1 m = 100 cm; 25 cm = 0.25 m; 0.25 + 5.75 = 6 m | — | U100 |
| [V084] | 1 m = 100 cm; 0.95 × 100 = 95; 90 ÷ 100 = 0.9 | — | U100 |
| [V085] | 1 lb = 16 oz; 7 × 16 = 112; 32 ÷ 16 = 2 | U100 | U120 |
| [V091] | 3 packages × 10 kg = 30 kg | — | U100 |
| [V092] | 8 + 4 = 12 kg | L5, U10, U20 | U20 |
| [V093] | $23 − $10 = $13 | L10, U20 | L10, U100 |

## Unscored lens review

Twelve images were selected to cover geometry, counting, notation, non-division
arithmetic, required division, fractions and unit conversion. This is a
purposive qualitative sample, **not an estimate of the error rate among all
687 unscored outputs**. An emitted claim is supported, contradicted, not
applicable under the required-expression contract, or unresolved. Missing gold
is never the reason for a verdict.

For compactness, role widths below list exact emitted leaves: **D** = dividend,
**d** = divisor, 1/2/3/4 = single/two/three/four digits, and **M** = the
`MultipleDigitDividend` or `MultipleDigitDivisor` label. Every frame emission
in this sample is `SingleFrameOfReference`. “None unscored” is not a verdict on
the scored frame family.

| Case and task | Emitted role widths | Role verdict and evidence | Unscored frame verdict |
|---|---|---|---|
| [V008]: derive 4 × 90 = 360 | D4; d2 | Not applicable: explicit multiplication and scaling establish no division roles. | Supported: three panels retain one base-ten frame. |
| [V022]: 75 + 41 | d1 | Not applicable: addition requires no divisor. | Supported: one numerical frame. |
| [V039]: (672 ÷ 6) ÷ 8 | D3; d1 | Supported: 672 has three digits; 6 and 8 each have one. | Supported: one item-count frame. |
| [V055]: 58 ÷ 29 + 11 | d1 | Contradicted: divisor 29 has two digits. | Supported: one item-count frame. |
| [V057]: construct Cartesian axes and their scales | D1, D3, D4, DM; d1, d2, d3 | Not applicable: the requested coordinate-system construction establishes no numerical quotient. | Supported: two axes share one Cartesian system. |
| [V060]: classify shapes and count each category | D1, D3, D4; d1, d2, dM | Not applicable: category counting establishes no division roles. | Supported: shared object-count context. |
| [V072]: complete 1/3 = ?/6 using the supplied ×2 relation | D1, D2; d1, d2 | Not applicable: the required scaling is multiplication; an optional inverse route cannot establish a definite divisor. | None unscored. |
| [V073]: construct sixths and locate 11/6 | D2, D3; d1, d2 | Not applicable: partition/iteration counts do not establish an independently required numerical division procedure. | None unscored. |
| [V083]: 1.8 hours ×60; 192 minutes ÷60 | d1 | Contradicted: divisor 60 has two digits. | Unresolved: owner rules do not settle one physical quantity versus different unit scales. |
| [V089]: 7 lb × (16 oz / 1 lb) = 112 oz | D3; d1 | Not applicable: the unit factor is one quantity in the required product; denominator 1 is not an independently assessed quotient, and result 112 is not a dividend. | Unresolved: same physical-unit boundary. |
| [V110]: compare cube/cone edge counts 12 and 1 | D1, D3 | Not applicable: shape comparison requires no division. | Supported: shared attribute-count context. |
| [V128]: read 531,831 and give its number name | D3, D4, DM; d1 | Not applicable: reading and naming establish no division roles. | Supported: same quantity across numeral and words. |

Among the **36 emitted role labels** in these images, two are supported, two
contradicted and 32 not applicable under the reviewed task contracts. Among
the ten frame labels, eight are supported by the reviewed evidence and two
remain unresolved. These are counts of emitted claims, not complete-family
accuracy. Supported frame judgments outside explicitly annotated owners remain
review inferences; they are not automatic additions to gold.

Wrong widths are sometimes confident: `SingleDigitDivisor` has probability
0.950 for divisor 29 in V055 and 0.917 for divisor 60 in V083. Conversely,
V039 demonstrates that an unannotated family can contain useful correct
predictions. Neither accepting nor rejecting all absent-family outputs is
justified by this sample.

A further spot-check of **[V052]** illustrates completeness and precision:
`MultipleDigitDividend` is too broad for the explicit primitive dividend 4644,
and `SingleDigitDivisor` covers 9 but omits the required two-digit divisor 12.
The intermediate 387 belongs in the range calculation; the released
[primitive-operand contract][primitive] does not establish a separate
three-digit dividend obligation for that intermediate. This spot-check is
additional to the 12-image counts above.

Reference frames describe mathematical context, not panel count. Released
[fraction-to-decimal][notationframe] and
[fraction-equivalence][fractionframe] owners already demonstrate that changing
notation or model can preserve a single frame. Those examples do not settle
whether hours/minutes or pounds/ounces should count as multiple frames.

## Training support explains what the scores cannot establish

The prepared training data contain 3,982 images. Presence masking supplies
within-family negative supervision when another member of that family is gold;
it supplies no all-negative family example when that family is absent.

| Family | Active training images | Positive-label support | Selection evidence |
|---|---:|---|---|
| Dividend width | 16 | Only 2–4 positives per member | 1 active image; 130 unscored labels across 80 other images |
| Divisor width | 100 | Single-digit 93; two-digit 7; other members 0 | 4 active images; 129 unscored labels across 112 other images |
| Reference frames | 174 | Single frame 174; multiple frames 0 | 8 active images; 121 unscored labels across the remaining 120 images |

`SingleFrameOfReference` has **174 supervised positives and zero supervised
negatives**. It is predicted on all 128 selection images, so a constant positive
prediction would achieve the reported 8/8 active score. This does not make every
such output false; it means that score provides no evidence of discrimination
between single and multiple frames or of applicability. One inactive image also
receives the broader `ReferenceFrameComplexity` label, accounting for 121
unscored frame labels. `MultipleFramesOfReference` is never predicted.

`SingleDigitDivisor` has 93 supervised positives and seven supervised negatives,
and appears 105 times in unannotated selection families. Dividend members do
have supervised negatives, but only within the 16 annotated training examples.
These counts are consistent with the observed unwanted outputs; they do not
prove which features caused any particular prediction.

## Consequences and proposed next decision

1. **Keep the reviewed range gold.** This audit found model-learning and output
   precision problems in the 25-case subset, not a basis for weakening the
   range contract. A later epoch can measure whether these improve, using the
   same selection policy and unchanged gold.
2. **Resolve applicability supervision before treating raw JSON as reliable.**
   Unknown and reviewed-but-empty lenses currently have the same representation:
   no family member. If the desired behavior is to suppress division-role labels
   on non-division tasks, the present mask provides no direct feedback for that
   distinction. A concrete option to discuss is explicit reviewed-empty family
   metadata while keeping genuinely unreviewed lenses masked. This would require
   a dataset-contract and training-policy decision; it is not implemented here.
   No inference lens parameter is needed for that option.
3. **Clarify reference-frame examples before expanding supervision.** In
   particular, adjudicate physical unit conversions and add genuine contrasts
   if both frame choices are intended. Panels or representational formats alone
   should not decide the label. This belongs with the dataset/ontology owners.

More training on the same labels may improve supervised distinctions but does
not add missing applicability feedback. The masked metrics remain useful for
the claims actually annotated; they should be reported alongside reviewed raw
outputs rather than presented as whole-output accuracy.

## Reproducibility

The saved model archive SHA-256 is
`df5468ffb5a015b1690627928978ae3bbc5dae59be9c138900b0bf000d17f3b6`.
Its `reports/epoch-1-predictions.json` contains the unchanged probabilities and
raw JSON. The prepared `examples.json` supplies gold, active lenses, original
image IDs and content hashes. See the [run record][run] for archive locations,
source pins and independent metric verification.

Local review artifacts are under ignored
`temp/multilabel-epoch1/review/`: `cases.json`, `range-first-half.json`,
`range-second-half.json`, `contracts.md`, `sparse-family-support.json` and
`unscored-review.json`. These are audit derivations, not replacement gold or
official evaluation output. Case references below preserve the immutable public
image paths, so the review is usable without those local files.

[run]: RUNPOD-MULTILABEL-EPOCH1-20261202.md
[spec13]: https://github.com/christian-bick/edugraph-dataset/blob/81625da4c9df9909a1e213c917597fa833466823/docs/spec-general.md#L422
[specg2]: https://github.com/christian-bick/edugraph-dataset/blob/81625da4c9df9909a1e213c917597fa833466823/docs/spec-generator.md#L35
[specg3]: https://github.com/christian-bick/edugraph-dataset/blob/81625da4c9df9909a1e213c917597fa833466823/docs/spec-generator.md#L99
[onte]: https://github.com/christian-bick/edugraph-ontology/blob/v0.37.0/docs/content-evidence.md
[ranges]: https://github.com/christian-bick/edugraph-ontology/blob/v0.37.0/core-scopes-math.ttl#L1035
[ticks]: https://github.com/christian-bick/edugraph-dataset/blob/81625da4c9df9909a1e213c917597fa833466823/docs/plan/canonical-range-source-review.md#L318
[counts]: https://github.com/christian-bick/edugraph-dataset/blob/81625da4c9df9909a1e213c917597fa833466823/src/generators/counting/canonical-classification-domains.test.ts#L60
[fraction]: https://github.com/christian-bick/edugraph-dataset/blob/81625da4c9df9909a1e213c917597fa833466823/src/generators/fraction/fraction-number-line/domain.ts#L11
[conversion]: https://github.com/christian-bick/edugraph-dataset/blob/81625da4c9df9909a1e213c917597fa833466823/src/generators/measurement/measurement-conversion-values/numeric-domain.ts#L9
[primitive]: https://github.com/christian-bick/edugraph-dataset/blob/81625da4c9df9909a1e213c917597fa833466823/src/generators/arithmetic/arithmetic-word-problems-rounding/spec.ts#L34
[notationframe]: https://github.com/christian-bick/edugraph-dataset/blob/81625da4c9df9909a1e213c917597fa833466823/src/visuals/views/numbers/numbers-fraction-to-decimal/spec.ts#L8
[fractionframe]: https://github.com/christian-bick/edugraph-dataset/blob/81625da4c9df9909a1e213c917597fa833466823/src/visuals/views/fractions/fractions-equivalence-explanation-model/spec.ts#L7
[V007]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/arithmetic-known-fact-derivation/3-NBT-A-3-one-digit-times-multiple-of-ten-c0753c57_arithmetic-known-fact-derivation_operations-known-fact-derivation_inst-0_mode-Q.png
[V008]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/arithmetic-known-fact-derivation/3-NBT-A-3-one-digit-times-multiple-of-ten-c0753c57_arithmetic-known-fact-derivation_operations-known-fact-derivation_inst-0_mode-S.png
[V012]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/arithmetic-ops-pairs/1-OA-A-1-word-problems-43382417_arithmetic-ops-pairs_operations-word-problem-inversion_inst-0_mode-S.png
[V013]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/arithmetic-ops-pairs/1-OA-A-1-word-problems-43382417_arithmetic-ops-pairs_operations-word-problem-within-100_inst-0_mode-Q.png
[V014]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/arithmetic-ops-pairs/1-OA-A-1-word-problems-d996ab90_arithmetic-ops-pairs_operations-word-problem-within-100_inst-0_mode-S.png
[V015]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/arithmetic-ops-pairs/1-OA-A-1-word-problems-e4284eb0_arithmetic-ops-pairs_operations-word-problem_inst-0_mode-Q.png
[V018]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/arithmetic-ops-pairs/2-MD-B-5-length-word-problems-0cd4dd42_arithmetic-ops-pairs_operations-word-problem-within-100-inversion_inst-0_mode-Q.png
[V020]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/arithmetic-ops-pairs/2-MD-B-5-length-word-problems-55a24444_arithmetic-ops-pairs_operations-word-problem-within-100-inversion_inst-0_mode-Q.png
[V021]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/arithmetic-ops-pairs/2-NBT-B-5-fluency-68e6ec5e_arithmetic-ops-pairs_operations-number-line-arithmetic_inst-0_mode-S.png
[V022]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/arithmetic-ops-pairs/2-NBT-B-6-two-three-addends-8697c4a7_arithmetic-ops-pairs_operations-vertical_inst-0_mode-Q.png
[V024]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/arithmetic-ops-pairs/2-NBT-B-7-written-add-subtract-c0b35168_arithmetic-ops-pairs_operations-boxes_inst-0_mode-Q.png
[V034]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/arithmetic-ops-triples/3-OA-B-5-distributive-property-bcbf8b0e_arithmetic-ops-triples_operations-vertical_inst-0_mode-Q.png
[V039]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/arithmetic-word-problems-letter-equation/4-OA-A-3-multistep-letter-equations-1be97c6d_arithmetic-word-problems-letter-equation_operations-word-problem-equation-formalization_inst-0_mode-Q.png
[V046]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/arithmetic-word-problems-letter-equation/4-OA-A-3-multistep-letter-equations-d859d52a_arithmetic-word-problems-letter-equation_operations-word-problem-equation-formalization_inst-0_mode-Q.png
[V047]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/arithmetic-word-problems-letter-equation/4-OA-A-3-multistep-letter-equations-d859d52a_arithmetic-word-problems-letter-equation_operations-word-problem-equation-formalization_inst-0_mode-S.png
[V048]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/arithmetic-word-problems-letter-equation/4-OA-A-3-multistep-letter-equations-f0402b7e_arithmetic-word-problems-letter-equation_operations-word-problem-equation-formalization_inst-0_mode-S.png
[V052]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/arithmetic-word-problems-rounding/4-OA-A-3-answer-reasonableness-64cc7b9a_arithmetic-word-problems-rounding_operations-word-problem-reasoning_inst-0_mode-S.png
[V054]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/arithmetic-word-problems-rounding/4-OA-A-3-answer-reasonableness-ffc6ac7b_arithmetic-word-problems-rounding_operations-word-problem-reasoning_inst-0_mode-S.png
[V055]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/arithmetic-word-problems-two-step/3-OA-D-8-two-step-word-problems-8e990955_arithmetic-word-problems-two-step_operations-word-problem-within-100_inst-0_mode-Q.png
[V057]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/coordinate-system/5-G-A-1-define-coordinate-system-27a5159d_coordinate-system_coordinate-system-specification_inst-0_mode-Q.png
[V060]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/counting-classify-count/K-MD-B-3-classify-count-c6ccf9b3_counting-classify-count_sorting-classify-count_inst-0_mode-Q.png
[V064]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/counting-sequence/2-NBT-A-2-count-within-1000-ff1732d6_counting-sequence_counting-number-sequence_inst-0_mode-S.png
[V072]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/fraction-equivalence/4-NF-A-1-equivalent-fraction-scaling-09856648_fraction-equivalence_numbers-fraction-line-explanation_inst-0_mode-Q.png
[V073]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/fraction-number-line/3-NF-A-2b-iterated-fractions-number-line-820cd473_fraction-number-line_numbers-fraction-line_inst-0_mode-Q.png
[V081]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/measurement-conversion-problems/5-MD-A-1-multistep-conversion-problems-53a10962_measurement-conversion-problems_measure-conversion-problems_inst-0_mode-Q.png
[V083]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/measurement-conversion-values/4-MD-A-1-convert-larger-to-smaller-9d41680e_measurement-conversion-values_measure-conversion-bidirectional_inst-0_mode-Q.png
[V084]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/measurement-conversion-values/4-MD-A-1-convert-larger-to-smaller-cdecceb8_measurement-conversion-values_measure-conversion-bidirectional_inst-0_mode-S.png
[V085]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/measurement-conversion-values/4-MD-A-1-convert-larger-to-smaller-d627fae0_measurement-conversion-values_measure-conversion-bidirectional_inst-0_mode-Q.png
[V089]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/measurement-ratio-relations/6-RP-A-3d-ratio-unit-conversion-06eab60a_measurement-ratio-relations_measure-ratio-conversion_inst-0_mode-S.png
[V091]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/measurement-word-problems/3-MD-A-2-same-unit-word-problems-71d5198a_measurement-word-problems_measurement-word-problem-grade4_inst-0_mode-Q.png
[V092]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/measurement-word-problems/3-MD-A-2-same-unit-word-problems-87e86ba9_measurement-word-problems_measurement-word-problem-grade4_inst-0_mode-S.png
[V093]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/measurement-word-problems/4-MD-A-2-measurement-word-problems-1115ac24_measurement-word-problems_measurement-word-problem-grade4_inst-0_mode-S.png
[V110]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/shape-compare-attributes/K-G-B-4-compare-shape-attributes-e6757d97_shape-compare-attributes_shape-compare-attributes_inst-0_mode-Q.png
[V128]: https://huggingface.co/datasets/christian-bick/edugraph-exercises/resolve/79de01d322c3d4090c0bfb901003bb6311418447/validation/writing/4-NBT-A-2-read-write-base-ten-numerals-114dc7a2_writing_numbers-read-standard_inst-0_mode-S.png
