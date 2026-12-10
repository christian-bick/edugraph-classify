# Classifier contributor guide

A release of the dataset supplies atomic task images, explicit gold labels, and official splits. The pinned ontology supplies eligible labels and relations. This repository converts those inputs to training and evaluation records, trains a checkpoint, compares its predictions with serving exports, and prepares model artifacts for publication. The Imagine server and web repositories own deployment and browser cutover. [Dataset contract](UPSTREAM-DATASET.md) · [Ontology contract](UPSTREAM-ONTOLOGY.md) · [Model to production](MODEL-TO-PRODUCTION.md)

## Choose a task

| Task | Read first | First check |
| --- | --- | --- |
| Adopt a dataset or ontology release | [Dataset contract](UPSTREAM-DATASET.md), [ontology contract](UPSTREAM-ONTOLOGY.md) | Check immutable release pins, metadata field names, eligibility, and atomic-task grouping. Exercise `tests/test_dataset.py` and `tests/test_ontology.py`. |
| Change a prompt, output schema, or image rendering | [Training policy](RUNPOD-TRAINING.md#pinned-training-policy), [ontology contract](UPSTREAM-ONTOLOGY.md) | Exercise `tests/test_contracts.py` and `tests/test_prepared_rendering.py` against the pinned model inputs. |
| Prepare training or change the worker image | [Runpod training](RUNPOD-TRAINING.md), [container images](CONTAINER-IMAGES.md), [experiment preparation skill](../.agents/skills/prepare-classifier-experiment/SKILL.md) | Run `edugraph-classify runpod check-config` on the recipe. Check the [dated training costs](TRAINING-COSTS.md) for the assumptions behind earlier estimates. |
| Investigate a difference between the training checkpoint and serving export | [Evaluation rules and audit](evaluation.md), [evaluation review skill](../.agents/skills/review-classifier-evaluation/SKILL.md), [inference benchmark](RUNPOD-INFERENCE-BENCHMARK.md) | Check validation IDs and artifact hashes before comparing predictions. |
| Publish a GGUF or hand off to Imagine | [Hub release guide](HUGGINGFACE-GGUF-RELEASE.md), [promotion skill](../.agents/skills/promote-imagine-model/SKILL.md) | Verify the selected model bundle and compare it on matched validation examples. The [promotion record](IMAGINE-BASELINE-PROMOTION.md) links the production receipts. |
| Investigate a missing label or disputed range | [Label audit](LABEL-CONVENTION-AUDIT-20261003.md), [annotation handoff](UPSTREAM-ANNOTATION-HANDOFF-20261003.md) | Inspect the task image and pinned release before assigning the issue to the classifier, dataset, or ontology. |
| Review documentation or retire a plan | [Documentation review skill](../.agents/skills/review-docs/SKILL.md), [archival skill](../.agents/skills/archive-plan/SKILL.md) | Trace a task through the index and match completed work to its Git or run evidence. |
| Add a project skill or troubleshoot Claude discovery | [Project skills and checkout hook](agent-skills.md) | Match the directory name to the skill name and verify discovery from the intended checkout. |

## What goes where

Give each instruction one maintained home. Link to it from the task table and from the skill that uses it. Update that home when a procedure, command, or contract changes.

| Material | Home |
| --- | --- |
| Published model, project purpose, installation, first command | The [root README](../README.md). |
| Instructions that apply to every coding agent, including authorization and verification | [AGENTS.md](../AGENTS.md). |
| Architecture, task routing, and documentation placement | This contributor guide. |
| CLI actions, flags, and side effects | The [command reference](commands.md). Each operational runbook explains when to use a command and how to interpret the result. |
| Released input semantics, classifier evaluation rules, and reusable operating procedures | The relevant contract or runbook under `docs/`. In a rule reference, give reviewable rules stable IDs and an audit checklist. Cite the owning ID in findings and keep retired IDs unused. |
| Unresolved work and investigations | The [open-work index](plan/README.md) and the active plans it links. Carry forward concrete follow-ups when retiring a plan. |
| A lasting change to architecture or workflow | A concise chapter in the [history index](history/README.md). Follow its archival procedure to establish when the change landed and preserve its evidence. |
| A particular run, evaluation, migration, or cutover | A dated record with the inputs, result, limitations, and references needed for reproduction. Keep tracked recipes and machine-readable receipts under `experiments/`. Preserve published paths and unique measurements when retiring plans. |
| Agent workflows | `.agents/skills/<name>/SKILL.md`. Describe when to use the skill, which runbook to follow, and what evidence to return. |
| Generated material | Downloaded inputs under `data/`, model artifacts under `artifacts/`, run state under `runs/`, generated evaluations under `reports/`, and scratch output under `temp/<task>/`. These directories are ignored. |

## Development

Use the locked environment from the [setup instructions](../README.md#get-started). Review documentation and skill changes with the [offline documentation check](commands.md#contributor-checks). Run a focused pytest module while editing, then run the full suite with its configured coverage threshold. Use the build command when changing packaging.

```sh
uv run --no-sync pytest tests/test_dataset.py
uv run --no-sync pytest --cov=edugraph_classify --cov-report=term-missing
uv build
```

## Existing decisions and evidence

The [A40 label audit](LABEL-CONVENTION-AUDIT-20261003.md) and [annotation handoff](UPSTREAM-ANNOTATION-HANDOFF-20261003.md) trace questions raised by the October baseline. The [classifier refinement plan](plan/classifier-refinement.md) tracks the remaining work. For measured results, see the [full training run](RUNPOD-FULL-A40-20261002.md), [BF16 benchmark](RUNPOD-BF16-BENCHMARK-20261005.md), and [GGUF benchmark](RUNPOD-GGUF-BENCHMARK-20261004.md).

Older implementation and provider records retain the pins and diagnostics from those runs. [Fireworks](FIREWORKS-TRAINING-API.md) · [Vertex](VERTEX-AI-TRAINING.md) · [GCP cleanup](GCP-CLEANUP.md)
