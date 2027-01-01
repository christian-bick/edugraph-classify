# Dataset handover for lens supervision

**Status.** [Dataset issue #31](https://github.com/christian-bick/edugraph-dataset/issues/31) is closed. The proposal below records the original investigation. The [implemented contract](../upstream-dataset.md#per-image-lens-supervision) uses active IDs and explicit gold to represent the three states. The [training workflow](../runpod-training.md#local-preparation-and-explicit-launch) targets the KMK extension and ontology 0.43.0. Full preparation and retraining remain open.

**Request for EduGraph Dataset maintainers.** Extend the existing annotation policy so a downstream classifier can distinguish a mathematically inapplicable lens from one the dataset leaves unobserved. Compute that decision once in the dataset pipeline and release it per image. Keep the mathematical rules in the dataset project so Python consumers can use the decisions without reimplementing the TypeScript evaluator.

Start with dividend and divisor digit counts. Review the same distinction for all 12 lenses before declaring which absent families can safely supply negative examples. This is a proposed contract for review.

## Why this matters

On the official CCSS K–12 validation split of `v0.40.0-01` with ontology `v0.40.0`, the released Q4_K_M classifier emitted at least one dividend or divisor digit label on **514 of 514 images** whose gold included Addition, Subtraction or Multiplication and omitted both digit families and the literal Division label. It emitted both families on 490 of those images. These are image counts across question and solution views. This selection can include specialized operations, so it cannot establish 514 mathematical errors.

One confirmed example asks for `55° + 75°` in an angle diagram. The model predicted both two-digit and three-digit divisors. Use this example to understand the symptom. Check its resolved Areas before deciding whether the existing policy covers it.

In the 6,002 training images, only 100 had a divisor digit label and 16 had a dividend digit label. The classifier currently supervises a lens only when the image has a gold member. It ignores absent families during training and scored evaluation, then returns all labels above threshold at inference. See the [classifier evaluation rules](https://github.com/christian-bick/edugraph-classify/blob/main/docs/evaluation.md) and [validation record](https://github.com/christian-bick/edugraph-classify/blob/main/docs/history/artifacts/2026-12-13-k12-gguf-validation.md).

## Where to start in the dataset repository

The source pinned by the release is [7c736069](https://github.com/christian-bick/edugraph-dataset/tree/7c736069ebee5a0e33cb6cb87bc9283919aba59c). Check the current branch for changes before implementing.

| File | Existing behavior to preserve or extend |
| --- | --- |
| `src/validation/label-dependency-activation.ts` | Completeness checks require at least one Area under Arithmetic or IntuitiveMathematics and all Areas under those branches or FormalMathematics. Preserve exemptions and advisory checks. |
| `src/validation/label-dependencies.ts` | Under its integer and operand conditions, `LD-OPERANDS-02` accepts a member of OperandDigitCount. A smallest-operand width can satisfy it without establishing either division role. |
| `src/validation/label-lenses.ts` | Smallest operand, largest operand, dividend and divisor widths are four independent lenses. |
| `src/types/label-dependencies.ts` and `src/lib/label-dependencies.ts` | Reuse the selectors, structural ancestry, activation checks and evaluator. Today a triggered obligation reports satisfied or missing. An untriggered obligation gives no evidence that a label is impossible. |
| `src/lib/dataset-metadata.ts` and `src/lib/label-lens-release.ts` | Use resolved Areas before public projection and the exact annotations for each rendering. The existing catalog sidecar publishes membership and conflicts. |

## Decisions for the dataset owner

1. Separate **whether a role can apply** from **whether its annotation is required**. Reuse existing selectors where they suffice. Add an explicit way to establish inapplicability when the owner has enough evidence. A failed requirement trigger, an exemption or a missing Area label alone cannot establish that.
2. Decide which division contexts require dividend width, divisor width, both or neither. Cover specialized algorithms, mixed operations, symbolic expressions, fractions and decimals. A general operand-width requirement cannot settle these cases. Record the decision and supporting rule IDs for each lens. Leave unresolved cases unobserved.
3. Keep the existing Area boundary for new negative supervision. Preserve valid supplied annotations even outside that boundary. Where resolved context is incomplete, follow the existing validation rules and never infer a negative from missing evidence.

## Proposed release contract

Publish a versioned sidecar keyed by official split and image path, with one entry per released rendering. This keeps the existing public label arrays intact. The following JSON illustrates the two relevant lenses for a verified addition-only exercise. A complete entry covers every catalog lens.

```json
{
  "split": "train",
  "file_name": "example/addition-question.png",
  "lens_supervision": {
    "dividendDigits": "inapplicable",
    "divisorDigits": "inapplicable"
  }
}
```

| State | Evidence | Training and scored evaluation |
| --- | --- | --- |
| `observed` | At least one valid explicit member is supplied under the existing lens contract. | Assess every member against explicit gold. |
| `inapplicable` | An in-scope, reviewed rule establishes that no member can apply. | Assess every member as negative. |
| `unobserved` | No member is supplied and there is no justified negative decision. | Ignore the family. |

Reject contradictions between explicit labels and inapplicability. A missing mandatory annotation is a validation failure wherever completeness is enforced. Keep advisory findings visible. Never convert omissions into invented gold labels. Preserve atomic-task splits, image identities and view-specific labels.

Pin the dataset revision, source commit, ontology version, catalog digest, supervision policy digest and sidecar checksum in release metadata. Include the applicability rules in the policy digest. Make decisions traceable to rule IDs in an audit report. Legacy releases retain their original semantics.

## Acceptance tests and handback

- An in-scope integer addition with no division role receives two inapplicable decisions. An otherwise unannotated exercise outside the boundary receives two unobserved decisions.
- A division with explicit widths observes both families. A missing required width fails enforced validation. An optional omitted width remains unobserved when the role could apply.
- A partial-quotients exercise also labeled Multiplication and Subtraction retains its division roles even without literal Division. Test a generic operand-width label separately to ensure it cannot satisfy a role-specific obligation.
- Test mixed Areas, exemptions, valid annotations outside the boundary and question/solution differences. Reject contradictory states, unknown lenses, duplicate keys, missing rows and mismatched policy pins.
- Regenerate twice and verify identical output. Report counts by split, lens, state and view, plus validation failures and representative examples. Review every proposed negative rule against known positive examples.
- Hand back a documented schema, small shared fixtures with expected decisions, a local release sample and the audit. Classifier maintainers should be able to reproduce the expected masks using only catalog membership, explicit labels and released states.

The classifier project will handle ingestion, evaluation replay and any later retraining. A new image has no gold sidecar, so inference filtering remains a separate decision. No deployment or publication is required for this handover.
