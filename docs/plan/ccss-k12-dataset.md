# Adopt the CCSS K–12 dataset

The next classifier milestone is to extend the K–6 workflow to the published CCSS K–12 mathematics dataset. The December 9 release covers kindergarten through the high school domains. Its coverage assets identify the competencies present and any scope exclusions. [Dataset release v0.40.0-01](https://github.com/christian-bick/edugraph-dataset/releases/tag/v0.40.0-01) · [Pinned dataset card](https://huggingface.co/datasets/christian-bick/edugraph-exercises/blob/745936e690348c90dc1880035b1ab0cf18064bdc/README.md)

| Input | Release pin |
| --- | --- |
| Dataset | `christian-bick/edugraph-exercises` at `745936e690348c90dc1880035b1ab0cf18064bdc` (tag `v0.40.0-01`) |
| Dataset source and ontology | `christian-bick/edugraph-dataset` at `7c736069ebee5a0e33cb6cb87bc9283919aba59c`, ontology `v0.40.0` |
| Official splits | [6,002 training images](https://huggingface.co/datasets/christian-bick/edugraph-exercises/blob/745936e690348c90dc1880035b1ab0cf18064bdc/train/metadata.jsonl) and [1,362 validation images](https://huggingface.co/datasets/christian-bick/edugraph-exercises/blob/745936e690348c90dc1880035b1ab0cf18064bdc/validation/metadata.jsonl) |
| Label supervision | [Released lens catalog](https://huggingface.co/datasets/christian-bick/edugraph-exercises/blob/745936e690348c90dc1880035b1ab0cf18064bdc/label-lenses.json), SHA-256 `7a36e45ad0f18755d6c5c7ab15cc98afb0899646f3c2f5ce3a1613dd91de8bac` |

## Migration steps

1. **Verify ingestion.** Load the images, split metadata, and lens catalog from the pinned revision. Check the split counts, image hashes and cross-split overlap. Resolve every released label against the matching ontology client. Test that gold labels activate the appropriate lenses and that absent optional lenses are masked. [Dataset contract](../upstream-dataset.md) · [Ontology contract](../upstream-ontology.md)
2. **Prepare the K–12 recipe locally.** Keep all renderings of a task in its official split. Check the longest newly added tasks against the model context limit. Record the release pins, catalog digest, cohort counts, token limits, and cost estimate in the prepared manifest. [Training guide](../runpod-training.md)
3. **Define the comparison before training.** Reserve separate checkpoint-selection and final-assessment cohorts. Use the release’s coverage and asset indexes to identify K–6, grades 7–8, and high school tasks. Report each group's denominator and any overlap. Compare the candidate and prior model on the same K–6 examples under the same scoring contract, then report performance on the added material and across the full K–12 cohort. [Evaluation contract](../evaluation.md)

The migration is ready for training review when the local preparation passes, the manifest reproduces the release identities and counts, and the evaluation cohorts are recorded. Paid training is a separate decision.
