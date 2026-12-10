# Instructions for coding agents

Read the [project README](README.md) and the [contributor guide](docs/README.md) at the start of a task. Follow the task table to the contract or runbook that owns the behavior before editing or reviewing it. When behavior changes, update that document. The [documentation placement rules](docs/README.md#what-goes-where) apply to skills as well as guides.

## Working with the user

- Answer questions directly. Get explicit confirmation before starting implementation in response to a question.
- Plan larger changes. Summarize what changed, what you verified, and decisions you made. If repeated attempts fail, explain the issue and ask for help.
- Obtain explicit user confirmation before external uploads, paid runs, creating or scaling deployments, or other actions that incur provider cost. Read-only capability checks and local dry runs are allowed. Keep credentials in environment variables or an approved secret manager and out of tracked files, prompts, fixtures, and logs.

## Implementation and verification

- Use Python 3.12 and `uv` for environments, dependencies, execution, locking, and builds. Keep `pyproject.toml` and `uv.lock` synchronized.
- Prefer small composable functions with clear names. Document inherently complex behavior. Keep provider adapters thin so data preparation, ontology validation, inference contracts, and evaluation work offline. Distinguish provider identity from serverless, provider-hosted dedicated, and self-hosted execution.
- Add and run unit tests for production code. Use fakes or recorded fixtures for provider calls. Run `uv run --no-sync pytest --cov=edugraph_classify --cov-report=term-missing` for full verification. The configured minimum is 95% total coverage with branch measurement enabled.
- Put scratch output under `temp/<task>/` and generated data, manifests, models, and reports in their corresponding ignored directories. Remove temporary files when they are no longer needed.

## Classifier responsibilities

- Preserve the upstream atomic-task split and explicit gold labels across every rendering. The dataset project owns its release contract and the ontology project owns identifiers, dimensions, definitions, and relations. Use their [dataset](docs/UPSTREAM-DATASET.md) and [ontology](docs/UPSTREAM-ONTOLOGY.md) consumer contracts.
- Pin dataset, ontology, prompt/schema, code commit, model/provider configuration, and evaluation settings for each run. Keep conversion, serialization, validation, and report inputs deterministic. Verify a provider's eligibility for the proposed model and training surface. For any future Fireworks work, this includes a live `Tunable: true` check and compatible vision training support.
- Preserve raw predictions alongside canonicalized predictions and keep ontology-derived closure separate. The `integrates` relation is not logical entailment. Use generated exact-set match as the primary outcome, with precision, recall, F1, dimension, view, frequency, invalid-output, latency, and cost diagnostics. Base promotion on generated predictions and verified artifacts.
