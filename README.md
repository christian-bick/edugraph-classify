# EduGraph Classify

EduGraph Classify trains and evaluates vision-language models that assign ontology labels to individual educational tasks. It consumes the labeled images and official splits from [EduGraph Dataset](https://github.com/christian-bick/edugraph-dataset) and the label definitions from [EduGraph Ontology](https://github.com/christian-bick/edugraph-ontology).

## Released model

On October 26, 2026, Imagine promoted the **K–6 Qwen3.8-27B Q4_K_M GGUF** and its BF16 vision projector, trained on dataset `v0.31.0-01` with ontology `0.31.0`. On the same 64 selection images, the source checkpoint scored **47/64** exact sets and the GGUF scored **43/64**. The separate **306/414** assessment measured the source checkpoint. [Published K–6 model](https://huggingface.co/christian-bick/EduGraph-Classifier-Qwen3.8-27B-GGUF/tree/140480b1d3893f0fb678a6f2d0f92103a60a936b) · [October 26 release record and evaluation limits](docs/history/artifacts/2026-10-26-imagine-k6-rollout.md)

The October 22 release used an earlier model, ontology and selection cohort. Its training and export measurements are recorded separately. [October 22 rollout](docs/history/artifacts/2026-10-22-imagine-rollout.md) · [Paired export evaluation](docs/history/002-paired-export-evaluation.md)

## Get started

The first K–12 run will use the December 5 lens-aware training method and establish a reference score on all 1,362 official validation images. [K–12 adoption pipeline](docs/plan/ccss-k12-dataset.md) · [December K–6 checkpoint and receipt](docs/history/artifacts/2026-12-05-lens-aware-checkpoint.md)

From the repository root, use Python 3.12 and [uv](https://docs.astral.sh/uv/) to install the locked training environment. The configuration check reads the K–12 full-split recipe locally.

```sh
uv sync --locked --group training
uv run --no-sync edugraph-classify runpod check-config
```

For a new experiment, follow the [Runpod training guide](docs/runpod-training.md). For development, testing, release workflows, and documentation conventions, start with the [contributor guide](docs/README.md).

## License

The code is licensed under [Apache-2.0](LICENSE). The K–6 model card documents its weight license and upstream attribution. [K–6 model card](https://huggingface.co/christian-bick/EduGraph-Classifier-Qwen3.8-27B-GGUF/blob/140480b1d3893f0fb678a6f2d0f92103a60a936b/README.md)
