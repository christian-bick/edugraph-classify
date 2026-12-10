# EduGraph Classify

EduGraph Classify trains and evaluates vision-language models that assign ontology labels to individual educational tasks. It consumes the labeled images and official splits from [EduGraph Dataset](https://github.com/christian-bick/edugraph-dataset) and the label definitions from [EduGraph Ontology](https://github.com/christian-bick/edugraph-ontology).

## Released model

The Qwen3.8-27B classifier is available as a Q4_K_M GGUF with its vision projector. The October 22 Imagine cutover used this export. The source A40 training checkpoint achieved **181/250 exact-set matches (72.4%)** on its final assessment. On the separate 64-image validation cohort, the source checkpoint scored **43/64** and the GGUF scored **37/64**. [Published model](https://huggingface.co/christian-bick/EduGraph-Classifier-Qwen3.8-27B-GGUF) · [Training result](docs/history/artifacts/2026-10-03-runpod-a40-training.md) · [Paired comparison](docs/history/002-paired-export-evaluation.md) · [Imagine release record](docs/history/artifacts/2026-10-22-imagine-rollout.md)

## Get started

The K–12 training baseline is the December 5 lens-aware classifier. Its adapter and head scored 95/128 exact sets on corrected K–6 selection images. [Checkpoint and receipt](docs/history/artifacts/2026-12-05-lens-aware-checkpoint.md) · [K–12 adoption pipeline](docs/plan/ccss-k12-dataset.md)

From the repository root, use Python 3.12 and [uv](https://docs.astral.sh/uv/) to install the locked training environment. The configuration check reads the December 5 recipe locally.

```sh
uv sync --locked --group training
uv run --no-sync edugraph-classify runpod check-config
```

For a new experiment, follow the [Runpod training guide](docs/runpod-training.md). For development, testing, release workflows, and documentation conventions, start with the [contributor guide](docs/README.md).

## License

The code is licensed under [Apache-2.0](LICENSE). The [model release guide](docs/huggingface-gguf-release.md) documents the upstream weight license and attribution for the published GGUF.
