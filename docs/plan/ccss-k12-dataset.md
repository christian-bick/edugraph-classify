# Adopt the CCSS K–12 dataset

The first classifier trained on CCSS K–12 will establish the reference score for this release. Train on all 6,002 official training images. Measure lens-aware exact-set match across all 1,362 official validation images, counting each released row once. Future K–12 runs can replay the same validation IDs and scoring policy. [Dataset release v0.40.0-01](https://github.com/christian-bick/edugraph-dataset/releases/tag/v0.40.0-01) · [Pinned dataset card](https://huggingface.co/datasets/christian-bick/edugraph-exercises/blob/745936e690348c90dc1880035b1ab0cf18064bdc/README.md)

| Input | Release pin |
| --- | --- |
| Dataset | `christian-bick/edugraph-exercises` at `745936e690348c90dc1880035b1ab0cf18064bdc` (tag `v0.40.0-01`) |
| Dataset source and ontology | `christian-bick/edugraph-dataset` at `7c736069ebee5a0e33cb6cb87bc9283919aba59c`, ontology `v0.40.0` |
| Official splits | [6,002 training images](https://huggingface.co/datasets/christian-bick/edugraph-exercises/blob/745936e690348c90dc1880035b1ab0cf18064bdc/train/metadata.jsonl) and [1,362 validation images](https://huggingface.co/datasets/christian-bick/edugraph-exercises/blob/745936e690348c90dc1880035b1ab0cf18064bdc/validation/metadata.jsonl) |
| Label supervision | [Released lens catalog](https://huggingface.co/datasets/christian-bick/edugraph-exercises/blob/745936e690348c90dc1880035b1ab0cf18064bdc/label-lenses.json), SHA-256 `7a36e45ad0f18755d6c5c7ab15cc98afb0899646f3c2f5ce3a1613dd91de8bac` |

## What is ready

The December 5 run supplies the lens-aware training objective, checkpoint-selection rule, full-vocabulary predictor and evaluator. Its 95/128 result belongs to the historical K–6 experiment. [December checkpoint record](../history/artifacts/2026-12-05-lens-aware-checkpoint.md) · [Training policy](../runpod-training.md#pinned-training-policy) · [Scoring rules](../evaluation.md)

An isolated metadata check with the published `0.40.0` wheel resolved every released label and every member of the 12 lens families. Official validation contains 681 question and 681 solution images. Preparation currently routes both splits through a seeded, view-balanced sampler. The remaining pipeline change is to read each official split directly in full. Release membership must determine the prepared IDs regardless of seed, view counts or prior use. [Current preparation](../../src/edugraph_classify/learning_data.py)

## Release-to-assessment pipeline

| Stage | Action | Output |
| --- | --- | --- |
| 1. Pin the run | Create a fresh K–12 recipe from the December training method. Pin the `0.40.0` ontology wheel, dataset, catalog and policy. Keep `masked_multilabel_v1` and the 0.5 threshold. Budget for training and full validation at each evaluated epoch. | Reviewed K–12 recipe and lockfile. |
| 2. Prepare the official splits | Add full-split preparation to `runpod prepare`. Verify the catalog, render and hash the images, and check train/validation overlap. Compare prepared IDs directly with each official metadata file and require exact coverage. | Manifest with all 6,002 train IDs and all 1,362 validation IDs, image hashes and rendered context lengths. |
| 3. Check release compatibility | Verify the new ordered head has 1,340 eligible labels and exercise the supervision and checkpoint checks on the new pins. Start a fresh K–12 head. The December head has 1,311 columns and its resume identity binds its ontology, catalog and output order. | Passing local checks and a worker image matching the prepared commit. |
| 4. Train and validate | After authorization, stage and launch the run. At each evaluated epoch, score the entire official validation split. Apply the existing checkpoint rule of lens-aware exact match, then micro-F1. | Selected checkpoint, epoch and full-validation predictions. |
| 5. Record the first K–12 reference | Verify exactly one prediction per official validation ID for the selected checkpoint. Replay the saved predictions with the pinned gold and lenses. Report exact sets out of 1,362, micro-F1 and the view and grade-band breakdowns. | Reproducible full-validation reference score, raw predictions and checkpoint receipt. |

**Grade-band reporting.** Join the scored rows to the release asset index by split and file name. Follow each requested-label group through the competency coverage and standards tree to its grade bands. Use the row’s actual labels as gold. Across official validation, 878 images map only to K–6, 162 only to grades 7–8, 304 only to high school, and 18 to both upper bands. The 18 shared images each count once in the overall denominator of 1,362. [Pinned release assets](https://github.com/christian-bick/edugraph-dataset/releases/tag/v0.40.0-01)

**Supervision check.** The dataset applies its dependency rules when producing gold annotations. A gold member activates its family for that image. Omitting a gold member or adding an unsupported member within that family must affect training feedback and scoring. An inactive family contributes zero feedback, even if the classifier predicts a member. Labels outside the catalog retain ordinary supervision. Check the actual loss as well as the metric, for example by varying an unannotated range prediction while keeping the annotated operand width fixed. [Released supervision contract](https://github.com/christian-bick/edugraph-dataset/blob/7c736069ebee5a0e33cb6cb87bc9283919aba59c/docs/harness/release.md#L114-L122) · [Evaluation contract](../evaluation.md)

Stages 1–3 produce the local training-review handoff. Staging and paid training need separate authorization. [Training guide](../runpod-training.md#local-preparation-and-explicit-launch) · [Future inference-masking design](optional-label-inference-masking.md)
