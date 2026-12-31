"""Verify that full-split preparation preserves every released example once."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from edugraph_classify import learning_data, runpod_config, self_hosted_run
from edugraph_classify.dataset import file_sha256
from test_label_lenses import companion, configured, payload, tiny_ontology
from test_learning import ROOT, png, renderer_factory
from test_multilabel_preparation import COMMIT, HeadEngine, head_recipe
from test_runpod import Store


# Reuse filenames across official splits. Both splits are odd and have unequal view counts.
VIEWS = {"train": [False, True, False, True, False], "validation": [True, False, False]}


@pytest.fixture
def prepare_split(tmp_path, monkeypatch):
    catalog = tiny_ontology()
    monkeypatch.setattr(learning_data.OntologyCatalog, "load", lambda version: catalog)
    monkeypatch.setattr(learning_data, "audit_qwen_language_targets", lambda *args: {"verified": True})
    processor = tmp_path / "processor"
    processor.mkdir()
    (processor / "config.json").write_text("{}")
    lens_bytes = json.dumps(payload()).encode()

    dataset = configured(lens_bytes)
    supervision = companion(dataset, lens_bytes, [
        {"split": split, "file_name": f"{i}.png", "active_lens_ids": ["digits"]}
        for split, views in VIEWS.items() for i in range(len(views))])

    def fetch(url):
        if url.endswith("/lens-supervision.json"):
            return supervision
        if url.endswith("/label-lenses.json"):
            return lens_bytes
        split, name = url.rsplit("/", 2)[1:]
        if name == "metadata.jsonl":
            records = [
                {"file_name": f"{i}.png", "labels": ["Addition", "OneDigit"], "solution": solution}
                for i, solution in enumerate(VIEWS[split])
            ]
            return "\n".join(json.dumps(row) for row in reversed(records)).encode()
        return png(int(name.split(".")[0]) * 20 + (110 if split == "validation" else 0))

    def prepare(name="run", **selection):
        config = head_recipe()
        config["dataset"] = dataset
        config["ontology_version"] = catalog.package_version
        config["selection"].update(train="all", validation="all", train_diagnostic=0, final_validation=0)
        config["selection"].update(selection)
        recipe_path = tmp_path / f"{name}.json"
        learning_data.write_json(recipe_path, config)
        run = tmp_path / name
        learning_data.prepare_learning(runpod_config.load_runpod_recipe(recipe_path), ROOT, run, processor,
                                       COMMIT, fetch, {}, renderer_factory, runtime_packages=("pillow",))
        return run / "manifest.json"

    return prepare


def test_full_splits_bypass_sampling_and_keep_official_ids_and_views(prepare_split, monkeypatch):
    def unexpected_sampling(*args):
        pytest.fail("full splits or disabled probes entered the stratified sampler")

    monkeypatch.setattr(learning_data, "select_cohort", unexpected_sampling)
    expected = {f"{split}/{i}.png": (split, solution)
                for split, views in VIEWS.items() for i, solution in enumerate(views)}
    for seed in (17, 91):
        path = prepare_split(f"run-{seed}", seed=seed)
        manifest, examples = learning_data.verify_prepared(path, COMMIT)
        assert len(examples) == len(expected)
        assert {row["id"]: (row["split"], row["solution"]) for row in examples} == expected
        assert not any(row["train_diagnostic"] for row in examples)
        assert manifest["cohort_counts"] == {"train": 5, "validation": 3, "final_validation": 0}
        assert manifest["optimizer_steps"] == 6  # Two epochs, three batches per epoch.
        assert manifest["token_budget"]["sample"] == 0


def test_training_scores_every_official_validation_id_at_each_epoch(prepare_split, tmp_path):
    path = prepare_split()
    manifest, rows = learning_data.verify_prepared(path, COMMIT)
    prepared = SimpleNamespace(run=path.parent, manifest=manifest, config=manifest["recipe"], examples=rows)
    work = tmp_path / "training"
    result = self_hosted_run.execute_self_hosted(
        path, COMMIT, work, lambda *args: HeadEngine(prepared), lambda *args, **kwargs: Mock(),
        Store(tmp_path / "store"), renderer_factory=renderer_factory,
    )
    expected_ids = sorted(f"validation/{i}.png" for i in range(len(VIEWS["validation"])))
    assert result["epochs_completed"] == 2
    for phase in ("baseline", "epoch-1", "epoch-2"):
        predictions = json.loads((work / "reports" / f"{phase}-predictions.json").read_text())
        assert sorted(row["id"] for row in predictions) == expected_ids
        metrics = json.loads((work / "reports" / f"{phase}-metrics.json").read_text())
        assert set(metrics) == {"validation"}
        assert metrics["validation"]["explicit"]["n"] == len(expected_ids)
    assert not (work / "reports/final-metrics.json").exists()


@pytest.mark.parametrize(("train", "validation", "train_count", "validation_count"),
                         [(4, 2, 4, 2), ("all", 2, 5, 2), (4, "all", 4, 3)])
def test_numeric_cohorts_and_probes_still_use_balanced_views(prepare_split, train, validation,
                                                             train_count, validation_count):
    path = prepare_split(train=train, validation=validation, train_diagnostic=2)
    manifest, examples = learning_data.verify_prepared(path, COMMIT)
    assert manifest["cohort_counts"] == {"train": train_count, "validation": validation_count,
                                        "final_validation": 0}
    for split, expected_solutions in (("train", 2), ("validation", 1)):
        assert sum(row["solution"] for row in examples if row["split"] == split) == expected_solutions
    probes = [row for row in examples if row["train_diagnostic"]]
    assert len(probes) == 2 and all(row["split"] == "train" for row in probes)
    assert sum(row["solution"] for row in probes) == 1


def test_entire_official_validation_cannot_also_allocate_a_final_subset(prepare_split):
    with pytest.raises(ValueError):
        prepare_split(final_validation=2)


@pytest.mark.parametrize("change", ["wrong-id", "wrong-filename", "foreign-row", "wrong-split",
                                    "duplicate", "omission", "count"])
def test_verify_full_splits_checks_membership_and_counts_after_rehash(prepare_split, change):
    path = prepare_split()
    manifest, examples = learning_data.verify_prepared(path, COMMIT)
    offsets = [i for i, row in enumerate(examples) if row["split"] == "validation"]
    first, second = offsets[:2]
    if change == "wrong-id":
        examples[first]["id"] = "validation/foreign.png"
    elif change == "wrong-filename":
        examples[first]["file_name"] = "foreign.png"
    elif change == "foreign-row":
        examples[first].update(id="validation/foreign.png", file_name="foreign.png")
    elif change == "wrong-split":
        examples[first]["split"] = "train"
    elif change == "duplicate":
        examples[first] = examples[second]
    elif change == "omission":
        examples.pop(first)
        manifest["cohort_counts"]["validation"] -= 1
        manifest["selected_images_validated"] -= 1
    else:
        manifest["cohort_counts"]["validation"] += 1
    examples_path = path.parent / "examples.json"
    learning_data.write_json(examples_path, examples)
    manifest["files_sha256"]["examples.json"] = file_sha256(examples_path)
    learning_data.write_json(path, manifest)
    with pytest.raises(ValueError):
        learning_data.verify_prepared(path, COMMIT)
