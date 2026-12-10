# Adopt the CCSS K–12 dataset

The next classifier milestone is to extend the K–6 workflow to the published CCSS K–12 mathematics dataset. The December 9 release covers kindergarten through the high school domains. Its coverage assets identify the competencies present and any scope exclusions. [Dataset release v0.40.0-01](https://github.com/christian-bick/edugraph-dataset/releases/tag/v0.40.0-01) · [Pinned dataset card](https://huggingface.co/datasets/christian-bick/edugraph-exercises/blob/745936e690348c90dc1880035b1ab0cf18064bdc/README.md)

| Input | Release pin |
| --- | --- |
| Dataset | `christian-bick/edugraph-exercises` at `745936e690348c90dc1880035b1ab0cf18064bdc` (tag `v0.40.0-01`) |
| Dataset source and ontology | `christian-bick/edugraph-dataset` at `7c736069ebee5a0e33cb6cb87bc9283919aba59c`, ontology `v0.40.0` |
| Official splits | [6,002 training images](https://huggingface.co/datasets/christian-bick/edugraph-exercises/blob/745936e690348c90dc1880035b1ab0cf18064bdc/train/metadata.jsonl) and [1,362 validation images](https://huggingface.co/datasets/christian-bick/edugraph-exercises/blob/745936e690348c90dc1880035b1ab0cf18064bdc/validation/metadata.jsonl) |
| Label supervision | [Released lens catalog](https://huggingface.co/datasets/christian-bick/edugraph-exercises/blob/745936e690348c90dc1880035b1ab0cf18064bdc/label-lenses.json), SHA-256 `7a36e45ad0f18755d6c5c7ab15cc98afb0899646f3c2f5ce3a1613dd91de8bac` |

## What is ready

Use the December 5 lens-aware classifier as the baseline. Its recipe, preparation, masked multilabel loss, checkpoint selection, full-vocabulary predictor and evaluator are on `main`. On corrected K–6 selection data the epoch-four checkpoint scored 95/128 exact sets and 98.11% micro-F1. Retain its verified adapter and head in the pinned `0.37.0` environment for the paired K–6 assessment. [Baseline and artifact receipt](../history/artifacts/2026-12-05-lens-aware-checkpoint.md) · [Training policy](../runpod-training.md#pinned-training-policy) · [Scoring rules](../evaluation.md)

An isolated metadata check with the published `0.40.0` wheel resolved every released label and every member of the 12 lens families. Train contains 3,001 question and 3,001 solution images. Validation contains 681 of each. The existing balanced sampler can therefore cover this release with explicit counts. Image integrity, rendered context length, and cost are checked during full preparation.

## Release-to-assessment pipeline

| Stage | Action | Output |
| --- | --- | --- |
| 1. Pin the run | Copy the December recipe to a fresh K–12 run ID, lock the `0.40.0` ontology wheel and set the new dataset, catalog and policy pins. Keep `masked_multilabel_v1` and the 0.5 threshold. Review the epoch budget, cohort sizes and cost, then run `runpod check-config --config <recipe>`. | Reviewed K–12 recipe and lockfile. |
| 2. Prepare inputs and cohorts | Run `runpod prepare` to verify the catalog, resolve lens membership, hash images, check overlap and render model inputs. Use 6,002 train images and two disjoint, view-balanced validation cohorts totaling 1,362. Join the release indexes below to the prepared IDs for grade-band reporting. | Hashed preparation plus grade-band memberships, actual context budget and cost estimate. |
| 3. Check release compatibility | Verify the new ordered head has 1,340 eligible labels and exercise the supervision and checkpoint checks on the new pins. Start a fresh K–12 head. The December head has 1,311 columns and its resume identity binds its ontology, catalog and output order. | Passing local checks and a worker image matching the prepared commit. |
| 4. Train and select | After authorization, use `runpod stage`, `render` and `launch`. The worker trains, evaluates each epoch on the selection cohort and restores the winner. | Selected checkpoint and selection predictions with the scoring policy recorded. |
| 5. Assess | Score the selected K–12 checkpoint on its reserved final cohort. Run the December 5 checkpoint in its own pinned environment on the identical K–6 subset. Verify output label identities against the K–12 ontology, documenting any changed or unavailable labels, and score both sets of saved predictions against the same K–12 gold and lenses. Report the added grades and the whole cohort with denominators and overlaps. | Raw predictions, paired K–6 results, grade-band results and final metrics. |

**Grade-band mapping.** Join each metadata row to the release asset index by split and file name. Follow its requested-label group through the competency coverage and standards tree to the grade bands. Use the row’s actual labels as gold. Across official validation, 878 images map only to K–6, 162 only to grades 7–8, 304 only to high school, and 18 to both upper bands. Count each image once in the overall result. The index supplies no cross-rendering task ID, so record the limits of independence between validation subsets. [Pinned release assets](https://github.com/christian-bick/edugraph-dataset/releases/tag/v0.40.0-01)

**Supervision check.** The dataset applies its dependency rules when producing gold annotations. A gold member activates its family for that image. Omitting a gold member or adding an unsupported member within that family must affect training feedback and scoring. An inactive family contributes zero feedback, even if the classifier predicts a member. Labels outside the catalog retain ordinary supervision. Check the actual loss as well as the metric, for example by varying an unannotated range prediction while keeping the annotated operand width fixed. [Released supervision contract](https://github.com/christian-bick/edugraph-dataset/blob/7c736069ebee5a0e33cb6cb87bc9283919aba59c/docs/harness/release.md#L114-L122) · [Evaluation contract](../evaluation.md)

Stages 1–3 produce the local training-review handoff. Staging and paid training need separate authorization. [Training guide](../runpod-training.md#local-preparation-and-explicit-launch) · [Future inference-masking design](optional-label-inference-masking.md)
