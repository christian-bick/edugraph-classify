# Classifier contributor guide

A release of the dataset supplies atomic task images, explicit gold labels, and official splits. The pinned ontology supplies eligible labels and relations. This repository converts those inputs to training and evaluation records, trains a classifier, compares its predictions with serving exports, and prepares model artifacts for publication. The Imagine server and web repositories own deployment and browser cutover. [Dataset contract](upstream-dataset.md) · [Ontology contract](upstream-ontology.md) · [Model to production](model-to-production.md)

## Choose a task

| Task | Read first | First check |
| --- | --- | --- |
| Adopt a dataset or ontology release | [Dataset contract](upstream-dataset.md), [ontology contract](upstream-ontology.md), [K–12 migration](history/005-full-split-k12.md) | Check immutable release pins, label fields, lens supervision, eligibility, and atomic-task grouping. Exercise [ingestion tests](../tests/test_learning.py) and [ontology tests](../tests/test_ontology.py). |
| Change a prompt, output schema, or image rendering | [Training policy](runpod-training.md#pinned-training-policy), [ontology contract](upstream-ontology.md) | Exercise `tests/test_contracts.py` and `tests/test_prepared_rendering.py` against the pinned model inputs. |
| Prepare training or change the worker image | [Runpod training](runpod-training.md), [container images](container-images.md), [experiment preparation skill](../.agents/skills/prepare-classifier-experiment/SKILL.md) | Run `edugraph-classify runpod check-config --config <recipe>`. Match the image build revision to the prepared manifest before launch. |
| Investigate a difference between the trained model and serving export | [Evaluation rules and audit](evaluation.md), [evaluation review skill](../.agents/skills/review-classifier-evaluation/SKILL.md), [inference benchmark](runpod-inference-benchmark.md) | Check validation IDs and artifact hashes before comparing predictions. |
| Publish a GGUF or hand off to Imagine | [Model handoff](model-to-production.md), [Hub release guide](huggingface-gguf-release.md), [promotion skill](../.agents/skills/promote-imagine-model/SKILL.md) | Verify the model bundle and its matched validation report. See the [K–12 rollout](history/006-imagine-k12.md) and [October releases](history/003-imagine-rollout.md) for deployment evidence. |
| Investigate a missing label or disputed range | [Evaluation rules](evaluation.md), [A40 baseline and annotation findings](history/001-full-training-baseline.md) | Inspect the task image and pinned release before assigning the issue to the classifier, dataset, or ontology. |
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
| A particular run, evaluation, migration, or cutover | Put the dated Markdown record under `docs/history/artifacts/`. Include the inputs, result, limitations, and references needed for reproduction. Link it from the relevant history chapter. Keep tracked recipes and machine-readable receipts under `experiments/`. |
| Agent workflows | `.agents/skills/<name>/SKILL.md`. Describe when to use the skill, which runbook to follow, and what evidence to return. |
| Generated material | Downloaded inputs under `data/`, model artifacts under `artifacts/`, run state under `runs/`, generated evaluations under `reports/`, and scratch output under `temp/<task>/`. These directories are ignored. |

## Development

Use the locked environment from the [setup instructions](../README.md#get-started). Review documentation and skill changes with the [offline documentation check](commands.md#contributor-checks). Run a focused pytest module while editing, then run the full suite with its configured coverage threshold. Use the build command when changing packaging.

Create `temp/` on a fresh checkout before running pytest. Its configured base directory is `temp/pytest`.

```sh
uv run --no-sync pytest tests/test_dataset.py
uv run --no-sync pytest --cov=edugraph_classify --cov-report=term-missing
uv build
```

## Existing decisions and evidence

The [project history](history/README.md) traces the October K–6 training and Imagine releases, the [December transition to lens-aware supervision](history/004-lens-aware-classifier.md), the [first K–12 reference](history/005-full-split-k12.md) and the [K–12 Imagine release](history/006-imagine-k12.md). Each chapter links its measurements and release receipts.
