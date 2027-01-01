# Classifier commands

Run commands from the repository root with the locked environment installed. Prefix each command in the tables with `uv run --no-sync edugraph-classify`. Append `--help` to any command or group for parser help. Brackets in the options column mark optional arguments. Each option takes a value.

## Runpod training

| Command | Options | Effect |
| --- | --- | --- |
| `runpod check-config` | [`--config`] | Validate local recipe settings and report whether per-image supervision is pinned. Historical multilabel recipes without these pins cannot be prepared. Defaults to the [K–12 full-split recipe](../experiments/edugraph-20261211-qwen38-27b-ccss-k12-epoch2-v1.json). |
| `runpod pin-dataset` | `--template` `--output` | Resolve the named public EduGraph tag and verify the release manifest, catalog, supervision and both metadata files. Write a new local recipe only after validation. Downloads no images or weights. |
| `runpod prepare` | `--config` [`--runs-root`] | Download pinned public processor and dataset inputs, convert them locally, and write the manifest under the run ID. Include selected validation rows from matching local [rule evidence](evaluation.md#lens-rule-audit) when available. |
| `runpod report` | `--prepared-directory` `--reports-directory` `--output` [`--lens-audit`] | Build a new [offline HTML report](evaluation.md#interactive-run-report) from the matching preparation and saved training metrics. Optionally supply a local rule audit JSON file. Requires no provider credentials, weights or live services. |
| `runpod stage` | `--manifest` `--confirm-run-id` [`--env-file`] | Upload the verified prepared bundle to GCS and save its reference to `staged.json`. |
| `runpod render` | `--manifest` `--image` [`--env-file`] [`--resume-reference`] [`--attempt`] | Read the staged reference and write a local `pod-request.json` for review. |
| `runpod launch` | `--manifest` `--image` `--confirm-run-id` [`--env-file`] [`--resume-reference`] [`--attempt`] | Create a paid Secure Pod and record the request and allocation. |
| `runpod status` | `--launch-record` [`--env-file`] | Read the recorded Pod's status from Runpod. |
| `runpod stop` | `--launch-record` `--confirm-run-id` [`--env-file`] | Stop the recorded Pod and read back its status. |

Use a new run ID for a new recipe. For recovery, `--resume-reference` takes a local checkpoint reference JSON and `--attempt` names a fresh attempt of the same run. The [training guide](runpod-training.md) owns the recovery procedure.

## Multilabel prediction and diagnostics

| Command | Options | Effect |
| --- | --- | --- |
| `multilabel predict` | `--model-directory` `--image` | Load an unpacked, verified adapter and head with their pinned backbone and processor. Classify one image across the full output vocabulary. |
| `multilabel diagnose` | `--prepared-directory` `--predictions` `--output` [`--previous-predictions`] | Replay saved full-vocabulary probabilities against the original selection preparation. Report active-empty false positives, annotated recall, inactive emissions and view diagnostics, optionally paired with earlier predictions. |

For `diagnose`, use a preparation containing selection and training data only. Keep the output outside the prepared directory and separate from the raw predictions. The training worker scores a reserved final cohort separately. [Scoring rules](evaluation.md) · [December 5 replay inputs](history/artifacts/2026-12-05-lens-aware-checkpoint.md)

## Inference benchmarks

| Command | Options | Effect |
| --- | --- | --- |
| `inference-benchmark check-config` | `--config` | Validate a local benchmark recipe and print its expected cost. |
| `inference-benchmark prepare` | `--config` `--training-manifest` `--model-bundle` [`--runs-root`] | Verify the local training export and assemble the hashed validation inputs under the benchmark run ID. |
| `inference-benchmark stage` | `--manifest` `--confirm-run-id` [`--env-file`] | Upload the benchmark bundle to GCS and save its reference to `staged.json`. |
| `inference-benchmark render` | `--manifest` `--image` [`--env-file`] | Read the staged reference and write a local `pod-request.json` for review. |
| `inference-benchmark launch` | `--manifest` `--image` `--confirm-run-id` [`--env-file`] | Create a paid Secure Pod to run the selected benchmark. |
| `inference-benchmark status` | `--launch-record` [`--env-file`] | Read the benchmark Pod's status from Runpod. |
| `inference-benchmark stop` | `--launch-record` `--confirm-run-id` [`--env-file`] | Stop the benchmark Pod and read back its status. |
| `inference-benchmark compare` | `--training-manifest` `--source-model-bundle` `--selected-epoch` `--training-predictions` `--training-metrics` `--benchmark-manifest` `--benchmark-result` `--output` | Replay local validation reports. Match each manifest to its result in argument order, with one pair per route. Write comparison JSON under `reports/` or `temp/`. |

The [benchmark guide](runpod-inference-benchmark.md) describes the two routes. The [paired comparison example](model-to-production.md#2-benchmark-material-changes-on-the-same-cohort) identifies the files to pass for each route.

For both Runpod groups, `prepare`, `stage`, `render`, and `launch` require a clean committed checkout. Staging, rendering, and launching verify the prepared manifest against the checkout commit. The default `--runs-root` is `runs`, and `--env-file` defaults to `.env`. Supply a digest-pinned public image to `--image`. A `--confirm-run-id` must match the relevant manifest or launch record. External uploads, paid runs and deployment changes require explicit user authorization under the [repository instructions](../AGENTS.md).

## Hugging Face model release

| Command | Options | Effect |
| --- | --- | --- |
| `hf-gguf-release` | `--recipe` `--candidate-tar` `--output` [`--model-license-id`] [`--model-license-file`] | Verify the local GGUF archive and stage release files locally. Supply both license options for a publishable candidate. Omitting both produces a draft with a license-pending marker. |

An in-repository release output must be under `artifacts/`, `runs/`, `reports/`, or `temp/`. The [release guide](huggingface-gguf-release.md) covers license review and the separate Hub publication step.

## Contributor checks

Run `uv run --offline --no-sync python scripts/check_docs.py` from a synchronized development checkout. It checks the required entry points, local Markdown destinations and headings, routes from the contributor guide, and skill names and guide links. It compares the command tables above with this checkout's classifier parser. Every cited evaluation rule ID must have one definition in the [evaluation rules](evaluation.md#rules) and appear in that guide's audit. These checks run locally. Run `uv run --no-sync pytest --cov=edugraph_classify --cov-report=term-missing` for the full test suite and coverage gate.
