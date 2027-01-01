# EduGraph Classify

EduGraph Classify trains and evaluates vision-language models that assign ontology labels to individual educational tasks. It consumes the labeled images and official splits from [EduGraph Dataset](https://github.com/christian-bick/edugraph-dataset) and the label definitions from [EduGraph Ontology](https://github.com/christian-bick/edugraph-ontology).

## Released models

**CCSS K–12 reference.** The [Qwen3.8-27B adapter and classifier head](https://huggingface.co/christian-bick/EduGraph-Classifier-Qwen3.8-27B/tree/ba3b86bb338b40a25d79fcd96ebbbd92bb21d9b4) work together with the pinned Qwen base model. The classifier trained on all 6,002 images in the official training split of `v0.40.0-01`. It matched the assessed labels exactly on **1,153/1,362 validation images (84.65%)**. The same full split guided model selection. [Validation results and limitations](docs/history/artifacts/2026-12-13-k12-baseline.md)

**CCSS K–12 GGUF.** The [Q4_K_M release](https://huggingface.co/christian-bick/EduGraph-Classifier-Qwen3.8-27B-GGUF/tree/279e5f24ec21065a4fbbba9605bd339c0029062e) matched **1,139/1,362 assessed sets (83.63%)** on the same validation split. Download the whole repository. The [predictor](docs/model-to-production.md#serve-k12-to-imagine) uses the BF16 projector and applies the FP32 classifier head to the final prompt token. Loading the two GGUF files alone bypasses the classifier. [Matched comparison](docs/history/artifacts/2026-12-13-k12-gguf-validation.md)

**Imagine production.** [Imagine](https://demo.edugraph.io) serves the K–12 Q4_K_M release with its FP32 classifier head and ontology 0.40.0 on an NVIDIA L4. It keeps all thresholded labels, including optional labels. When areas or abilities would be empty, Imagine adds the highest-scoring label in each empty dimension. [Serving policy](docs/model-to-production.md#serve-k12-to-imagine) · [December 31 production checks](docs/history/artifacts/2026-12-31-imagine-fallback.md)

## Get started

From the repository root, use Python 3.12 and [uv](https://docs.astral.sh/uv/) to install the locked training environment with ontology 0.43.0. The local configuration check below reads the historical K–12 settings. For CCSS and KMK training, [verify the tagged release and prepare the four-A40 recipe](docs/runpod-training.md#local-preparation-and-explicit-launch). It requires [schema 2 supervision pins](docs/upstream-dataset.md#per-image-lens-supervision).

```sh
uv sync --locked --group training
uv run --no-sync edugraph-classify runpod check-config
```

To classify an image, follow the [K–12 model card](https://huggingface.co/christian-bick/EduGraph-Classifier-Qwen3.8-27B). For a new experiment, follow the [Runpod training guide](docs/runpod-training.md). For development, testing, release workflows, and documentation conventions, start with the [contributor guide](docs/README.md).

## License

The code is licensed under [Apache-2.0](LICENSE). Each model card documents the weight license and upstream attribution.
