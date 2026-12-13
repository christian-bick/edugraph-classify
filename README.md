# EduGraph Classify

EduGraph Classify trains and evaluates vision-language models that assign ontology labels to individual educational tasks. It consumes the labeled images and official splits from [EduGraph Dataset](https://github.com/christian-bick/edugraph-dataset) and the label definitions from [EduGraph Ontology](https://github.com/christian-bick/edugraph-ontology).

## Released models

**CCSS K–12 reference.** The [Qwen3.8-27B adapter and classifier head](https://huggingface.co/christian-bick/EduGraph-Classifier-Qwen3.8-27B/tree/ba3b86bb338b40a25d79fcd96ebbbd92bb21d9b4) work together with the pinned Qwen base model. The classifier trained on all 6,002 images in the official training split of `v0.40.0-01`. It matched the assessed labels exactly on **1,153/1,362 validation images (84.65%)**. The same full split guided model selection. [Validation results and limitations](docs/history/artifacts/2026-12-13-k12-baseline.md)

**Imagine K–6 release.** Imagine still uses the [Q4_K_M GGUF and BF16 vision projector](https://huggingface.co/christian-bick/EduGraph-Classifier-Qwen3.8-27B-GGUF/tree/140480b1d3893f0fb678a6f2d0f92103a60a936b) trained on `v0.31.0-01`. This model generates JSON and uses a different evaluation cohort. [October 26 rollout and scores](docs/history/artifacts/2026-10-26-imagine-k6-rollout.md)

## Get started

From the repository root, use Python 3.12 and [uv](https://docs.astral.sh/uv/) to install the locked training environment. The configuration check reads the K–12 full-split recipe locally.

```sh
uv sync --locked --group training
uv run --no-sync edugraph-classify runpod check-config
```

To classify an image, follow the [K–12 model card](https://huggingface.co/christian-bick/EduGraph-Classifier-Qwen3.8-27B). For a new experiment, follow the [Runpod training guide](docs/runpod-training.md). For development, testing, release workflows, and documentation conventions, start with the [contributor guide](docs/README.md).

## License

The code is licensed under [Apache-2.0](LICENSE). Each model card documents the weight license and upstream attribution.
