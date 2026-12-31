"""Offline preparation, replay, selection and export of the single-pass head."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from edugraph_classify import checkpoint_storage, learning_data, runpod_config, runpod_worker, self_hosted_run
from edugraph_classify.contracts import LabelSet
from edugraph_classify.dataset import file_sha256
from edugraph_classify.label_lenses import load_prepared_lenses
from edugraph_classify.multilabel import OBJECTIVE, OutputPolicy
from edugraph_classify.ontology import OntologyCatalog
from edugraph_classify.prepared_rendering import render_prepared
from test_label_lenses import companion, schema_two_catalog
from test_learning import K12_RECIPE, ROOT, png, recipe, renderer_factory
from test_runpod import Engine, Store

COMMIT = "a" * 40
CATALOG = schema_two_catalog(json.loads(K12_RECIPE.read_bytes())["dataset"])
GOLDS = [
    ["Addition"],
    ["Addition", "ThreeOperands"],
    ["Addition", "ThreeOperands", "SingleDigitSmallestOperand"],
    ["Addition", "TwoDigitLargestOperand"],
]


def head_recipe(catalog_path="label-lenses.json"):
    config = recipe()
    config["run_id"] = "tiny-multilabel-preparation"
    config["dataset"] = json.loads(K12_RECIPE.read_bytes())["dataset"]
    config["dataset"]["lens_catalog"].update(path=catalog_path, sha256=hashlib.sha256(CATALOG).hexdigest())
    config["training"].update(objective=OBJECTIVE, epochs=2, batch_size=2, max_context_tokens=50000)
    config["evaluation"].update(output_mode="multilabel", max_tokens=0, threshold=.5)
    config["execution"]["checkpoint_steps"] = 1
    return config


@pytest.fixture
def prepare(tmp_path, monkeypatch):
    monkeypatch.setattr(learning_data, "audit_qwen_language_targets", lambda *a: {"fake": True})
    processor = tmp_path / "processor"
    processor.mkdir()
    (processor / "config.json").write_text("{}")
    calls = []

    def make(name="prepared", *, catalog_path="label-lenses.json", golds=None, duplicate=False, selection=None):
        config = head_recipe(catalog_path)
        if selection:
            config["selection"].update(selection)
        records = [{"file_name": f"{i}.png", "labels": labels, "solution": bool(i % 2)}
                   for i, labels in enumerate(golds or GOLDS)]
        membership = {iri.rsplit("/", 1)[-1]: lens["id"] for lens in json.loads(CATALOG)["catalog"]["lenses"]
                      for iri in lens["members"]}
        masks = []
        for split in ("train", "validation"):
            for record in records:
                active = {membership[label] for label in record["labels"] if label in membership}
                if split == "train":
                    active.add("divisorDigits")
                masks.append({"split": split, "file_name": record["file_name"], "active_lens_ids": sorted(active)})
        supervision = companion(config["dataset"], CATALOG, masks)

        def fetch(url):
            calls.append(url)
            if url.endswith(catalog_path):
                return CATALOG
            if url.endswith("/lens-supervision.json"):
                return supervision
            if url.endswith("metadata.jsonl"):
                return "\n".join(json.dumps(row) for row in records).encode()
            index = int(url.rsplit("/", 1)[-1].split(".")[0])
            if duplicate and "/train/" in url and index == 1:
                index = 0
            return png(index * 30 + (150 if "/validation/" in url else 0))
        directory = tmp_path / name
        manifest = learning_data.prepare_learning(config, ROOT, directory, processor, COMMIT,
                                                   fetch, {"offline_fixture": True}, renderer_factory,
                                                   runtime_packages=("pillow",))
        examples = json.loads((directory / "examples.json").read_text())
        return NS(run=directory, path=directory / "manifest.json", manifest=manifest,
                  config=config, examples=examples, calls=calls)
    return make


def policy_for(prepared):
    ontology = OntologyCatalog.load(prepared.config["ontology_version"])
    lenses = load_prepared_lenses(prepared.run, prepared.manifest, ontology)
    policy = OutputPolicy.from_mapping(prepared.manifest["multilabel_policy"], ontology)
    return ontology, lenses, policy


def replay(prepared):
    prompt = json.loads((prepared.run / "prompt.json").read_text())
    return render_prepared(prepared.run, prepared.config, prepared.examples, renderer_factory(prompt=prompt))


def test_prepare_verify_replay_keep_gold_out_of_inputs_and_pin_masks(prepare, tmp_path):
    prepared = prepare()
    recipe_path = tmp_path / "validated-recipe.json"
    learning_data.write_json(recipe_path, prepared.config)
    assert runpod_config.load_runpod_recipe(recipe_path) == prepared.config
    manifest, examples = learning_data.verify_prepared(prepared.path, COMMIT)
    assert manifest == prepared.manifest and examples == prepared.examples
    ontology, lenses, policy = policy_for(prepared)
    rendered = replay(prepared)
    assert set(rendered) == {row["id"] for row in examples}
    assert manifest["token_budget"]["sample"] == 0
    assert manifest["selected_images_validated"] == 8
    assert manifest["cohort_counts"] == {"train": 4, "validation": 4, "final_validation": 0}
    assert manifest["train_lens_counts"]["operandCount"] == 2
    assert manifest["train_lens_counts"]["smallestOperandDigits"] == 1
    assert manifest["train_lens_counts"]["largestOperandDigits"] == 1
    assert manifest["train_lens_counts"]["numberKind"] == 0
    assert manifest["lens_catalog"] == lenses.identity
    assert manifest["multilabel_policy"] == policy.to_mapping()
    assert manifest["files_sha256"]["label-lenses.json"] == lenses.sha256
    assert manifest["files_sha256"]["multilabel.json"] == file_sha256(prepared.run / "multilabel.json")
    assert all(f"/resolve/{prepared.config['dataset']['revision']}/" in url for url in prepared.calls)
    assert len(policy.labels) == len(ontology.eligible_labels)
    indices = {label: policy.labels.index(label) for label in (
        "Addition", "ThreeOperands", "TwoOperands", "SingleDigitSmallestOperand",
        "TwoDigitSmallestOperand", "TwoDigitLargestOperand", "SingleDigitLargestOperand", "EvenNumbers")}
    for row in examples:
        example = rendered[row["id"]]
        assert example.completion == () and row["supervised_tokens"] == 0
        assert example.training_tokens == example.prompt_tokens == row["training_tokens"]
        text = "".join(map(chr, (*example.before_image, *example.after_image)))
        assert "ThreeOperands" not in text and row["target"] not in text
        assert example.sampling_tokens().count(example.image_marker_id) == 1
        assert len(example.label_targets) == len(example.label_mask) == len(policy.labels)
        assert example.fingerprint() == row["render_sha256"]
        expected = set(lenses.supplied_lenses(LabelSet.from_mapping(row["gold"])))
        if row["split"] == "train":
            expected.add("divisorDigits")
        assert row["active_lenses"] == sorted(expected)
        divisor = policy.labels.index("SingleDigitDivisor")
        assert example.label_mask[divisor] == (row["split"] == "train")
        assert example.label_targets[divisor] == 0
        assert row["supervised_labels"] == sum(example.label_mask)
        assert example.label_mask[indices["Addition"]] and example.label_mask[indices["EvenNumbers"]]
        assert example.label_targets[indices["Addition"]] == 1
        if "ThreeOperands" in row["gold"]["scopes"]:
            assert example.label_mask[indices["ThreeOperands"]] and example.label_mask[indices["TwoOperands"]]
            assert example.label_targets[indices["ThreeOperands"]] == 1
            assert example.label_targets[indices["TwoOperands"]] == 0
        else:
            assert not example.label_mask[indices["ThreeOperands"]]
        if "SingleDigitSmallestOperand" in row["gold"]["scopes"]:
            assert example.label_mask[indices["TwoDigitSmallestOperand"]]
            assert not example.label_mask[indices["SingleDigitLargestOperand"]]
        if "TwoDigitLargestOperand" in row["gold"]["scopes"]:
            assert example.label_mask[indices["SingleDigitLargestOperand"]]
            assert not example.label_mask[indices["SingleDigitSmallestOperand"]]


def test_same_image_and_prompt_have_identical_forward_tokens_for_different_gold(prepare):
    prepared = prepare()
    _, lenses, policy = policy_for(prepared)
    renderer = renderer_factory()
    one = learning_data.render_multilabel(renderer, png(), LabelSet(areas=("Addition",)), prepared.config, policy, lenses, [])
    two = learning_data.render_multilabel(renderer, png(), LabelSet(areas=("Addition",), scopes=("ThreeOperands",)), prepared.config, policy, lenses, ["operandCount"])
    assert one.sampling_tokens() == two.sampling_tokens() and one.image == two.image
    assert one.completion == two.completion == ()
    assert one.fingerprint() != two.fingerprint()
    assert replace(two, label_targets=one.label_targets, label_mask=one.label_mask).fingerprint() == one.fingerprint()
    assert replace(two, label_targets=one.label_targets).fingerprint() != one.fingerprint()
    assert replace(two, label_mask=one.label_mask).fingerprint() != one.fingerprint()


@pytest.mark.parametrize("mutation", ["catalog_bytes", "catalog_identity", "policy_threshold", "policy_vocabulary", "policy_manifest", "policy_unhashed"])
def test_verify_rejects_catalog_and_policy_tampering_even_after_file_rehash(prepare, mutation):
    prepared = prepare()
    manifest = deepcopy(prepared.manifest)
    if mutation == "catalog_bytes":
        (prepared.run / "label-lenses.json").write_bytes(CATALOG + b" ")
        manifest["files_sha256"]["label-lenses.json"] = file_sha256(prepared.run / "label-lenses.json")
    elif mutation == "catalog_identity":
        manifest["lens_catalog"]["source_sha"] = "f" * 40
    elif mutation == "policy_unhashed":
        manifest["files_sha256"].pop("multilabel.json")
    elif mutation == "policy_manifest":
        manifest["multilabel_policy"]["threshold"] = .7
    else:
        policy = json.loads((prepared.run / "multilabel.json").read_text())
        if mutation == "policy_threshold":
            policy["threshold"] = .7
        else:
            policy["labels"].pop()
        learning_data.write_json(prepared.run / "multilabel.json", policy)
        manifest["multilabel_policy"] = policy
        manifest["files_sha256"]["multilabel.json"] = file_sha256(prepared.run / "multilabel.json")
    learning_data.write_json(prepared.path, manifest)
    with pytest.raises(ValueError):
        learning_data.verify_prepared(prepared.path, COMMIT)


@pytest.mark.parametrize("mutation", ["gold", "active_lenses", "supervised_labels", "image"])
def test_replay_rejects_changed_supervision_or_forward_input(prepare, mutation):
    prepared = prepare()
    row = prepared.examples[0]
    if mutation == "gold":
        row["gold"]["scopes"] = ["ThreeOperands"]
    elif mutation == "active_lenses":
        row["active_lenses"] = ["operandCount"]
    elif mutation == "supervised_labels":
        row["supervised_labels"] += 1
    else:
        (prepared.run / row["image_path"]).write_bytes(png(250))
    with pytest.raises(ValueError, match="rendering|supervision"):
        replay(prepared)


def test_partial_lens_duplicate_annotations_are_compatible_but_active_conflicts_are_not(prepare):
    partial = prepare("partial", duplicate=True)
    assert partial.manifest["duplicate_image_counts"]["train"] == 1
    assert partial.manifest["training_data_conflicts"] == []
    assert partial.examples[0]["gold"] != partial.examples[1]["gold"]
    golds = deepcopy(GOLDS)
    golds[0] = ["Addition", "TwoOperands"]
    conflict = prepare("conflict", golds=golds, duplicate=True)
    assert len(conflict.manifest["training_data_conflicts"]) == 1
    engine_factory = Mock()
    with pytest.raises(ValueError, match="conflicting gold"):
        self_hosted_run.execute_self_hosted(conflict.path, COMMIT, conflict.run / "blocked", engine_factory,
                                           Mock(), Mock(), renderer_factory=renderer_factory)
    engine_factory.assert_not_called()
    golds[0] = ["Subtraction"]
    unlensed = prepare("unlensed-conflict", golds=golds, duplicate=True)
    assert len(unlensed.manifest["training_data_conflicts"]) == 1


def test_active_empty_conflicts_with_a_positive_on_identical_bytes(prepare):
    golds = deepcopy(GOLDS)
    golds[1] = ["Addition", "SingleDigitDivisor"]
    prepared = prepare(golds=golds, duplicate=True)
    assert len(prepared.manifest["training_data_conflicts"]) == 1


@pytest.mark.parametrize("mutation", ["mask", "gold", "unhashed", "companion"])
def test_verify_rejects_rehashed_supervision_changes(prepare, mutation):
    prepared = prepare()
    files = prepared.manifest["files_sha256"]
    name = "lens-supervision.json"
    if mutation == "unhashed":
        del files[name]
    elif mutation == "companion":
        path = prepared.run / name
        path.write_bytes(path.read_bytes() + b" ")
        files[name] = file_sha256(path)
    else:
        if mutation == "mask":
            prepared.examples[0]["active_lenses"] = []
        else:
            prepared.examples[0]["gold"]["scopes"] = ["SingleDigitDivisor"]
        path = prepared.run / "examples.json"
        learning_data.write_json(path, prepared.examples)
        files[path.name] = file_sha256(path)
    learning_data.write_json(prepared.path, prepared.manifest)
    with pytest.raises(ValueError, match="supervision"):
        learning_data.verify_prepared(prepared.path, COMMIT)


class HeadEngine(Engine):
    """Deterministic fake: epoch one wins masked metrics despite a worse raw score."""
    def __init__(self, prepared):
        super().__init__()
        self.policy = policy_for(prepared)[2]
        rendered = replay(prepared)
        self.by_image = {hashlib.sha256(rendered[row["id"]].image).hexdigest(): row["gold"]
                         for row in prepared.examples}
        assert len(self.by_image) == len(prepared.examples)
        self.observed_inputs = []

    def preflight(self, example):
        assert self.steps == 0 and not self.observed_inputs
        return {"status": "passed", "prompt_tokens": example.prompt_tokens,
                "supervised_labels": sum(example.label_mask), "optimizer_steps": 0}

    def train_batch(self, examples):
        assert all(not example.completion and example.label_targets and example.label_mask for example in examples)
        return super().train_batch(examples)

    def predict(self, example, evaluation, schema):
        assert not example.completion and evaluation["max_tokens"] == 0
        self.observed_inputs.append(tuple(example.sampling_tokens()))
        gold = self.by_image[hashlib.sha256(example.image).hexdigest()]
        chosen = {name for labels in gold.values() for name in labels} if self.steps else set()
        if self.steps == 2:
            chosen.add("ProperFractions")  # The number-kind lens is inactive in every example.
        elif self.steps >= 4:
            chosen.discard("ThreeOperands")
        probabilities = [.9 if name in chosen else .1 for name in self.policy.labels]
        return {"text": self.policy.decode(probabilities).to_json(), "probabilities": probabilities,
                "latency_seconds": .1, "usage": {"prompt_tokens": example.prompt_tokens, "completion_tokens": 0}}

    def save_adapter(self, path):
        super().save_adapter(path)
        (path / "classifier_head.safetensors").write_bytes(b"offline-fake-head")
        learning_data.write_json(path / "multilabel.json", self.policy.to_mapping())


@pytest.mark.parametrize("catalog_path", ["label-lenses.json", "policies/label-lenses.json"])
def test_head_selection_uses_mask_and_exports_all_required_controls(prepare, tmp_path, catalog_path):
    prepared = prepare(catalog_path=catalog_path)
    engine = HeadEngine(prepared)
    tracker = Mock()
    store = Store(tmp_path / "store")
    work = tmp_path / "training"
    result = self_hosted_run.execute_self_hosted(prepared.path, COMMIT, work, lambda *args: engine,
                                               lambda *args, **kwargs: tracker, store,
                                               renderer_factory=renderer_factory)
    assert result["status"] == "completed" and result["selected_epoch"] == 1 and result["step"] == 4
    assert engine.steps == 2 and tracker.finish.call_args.args == (True,)
    first = json.loads((work / "reports/epoch-1-metrics.json").read_text())["validation"]
    last = json.loads((work / "reports/epoch-2-metrics.json").read_text())["validation"]
    assert first["explicit"]["exact_set_match"] == 1 and first["unmasked"]["explicit"]["exact_set_match"] == 0
    assert last["explicit"]["exact_set_match"] == last["unmasked"]["explicit"]["exact_set_match"] == .5
    predictions = json.loads((work / "reports/epoch-1-predictions.json").read_text())
    assert all("ProperFractions" in json.loads(row["text"])["scopes"] for row in predictions)
    assert all(len(row["probabilities"]) == len(engine.policy.labels) for row in predictions)
    export = work / "export"
    assert (export / catalog_path).read_bytes() == CATALOG
    assert json.loads((export / "multilabel.json").read_text()) == prepared.manifest["multilabel_policy"]
    assert (export / "adapter/classifier_head.safetensors").read_bytes() == b"offline-fake-head"
    assert json.loads((export / "adapter/weights.json").read_text())["steps"] == 2
    continuation = tmp_path / "continuation"
    ref = result["continuation"]
    checkpoint_storage.unpack_verified(store.root / (ref["sha256"] + ".tar"), ref["sha256"], continuation)
    assert json.loads((continuation / "adapter/weights.json").read_text())["steps"] == 4
    assert json.loads((continuation / "best-adapter/weights.json").read_text())["steps"] == 2


def test_selected_head_scores_reserved_final_images_only_after_selection(prepare, tmp_path):
    prepared = prepare(golds=[["Addition", "ThreeOperands"]] * 4,
                       selection={"validation": 2, "final_validation": 2})
    engine = HeadEngine(prepared)
    store = Store(tmp_path / "store")
    result = self_hosted_run.execute_self_hosted(
        prepared.path, COMMIT, tmp_path / "training", lambda *args: engine,
        lambda *args, **kwargs: Mock(), store, renderer_factory=renderer_factory,
    )
    assert result["selected_epoch"] == 1 and result["epochs_completed"] == 2
    bundle = result["model"]
    export = tmp_path / "selected"
    checkpoint_storage.unpack_verified(store.root / (bundle["sha256"] + ".tar"), bundle["sha256"], export)
    reports = export / "reports"
    final_ids = {row["id"] for row in prepared.examples if row["split"] == "final_validation"}
    assert len(final_ids) == 2
    for phase in ("baseline", "epoch-1", "epoch-2"):
        predictions = json.loads((reports / f"{phase}-predictions.json").read_text())
        assert final_ids.isdisjoint(row["id"] for row in predictions)

    final = json.loads((reports / "final-predictions.json").read_text())
    assert len(final) == 2 and {row["id"] for row in final} == final_ids
    # Only the selected first epoch predicts this unannotated family member.
    assert all("ProperFractions" in json.loads(row["text"])["scopes"] for row in final)
    assert all(len(row["probabilities"]) == len(engine.policy.labels) for row in final)
    metrics = json.loads((reports / "final-metrics.json").read_text())["final_validation"]
    assert metrics["explicit"]["n"] == 2
    assert metrics["explicit"]["exact_set_match"] == 1
    assert metrics["unmasked"]["explicit"]["exact_set_match"] == 0


def test_worker_dispatches_to_head_loader_without_loading_any_model(prepare, tmp_path, monkeypatch):
    prepared = prepare()
    worker_root = tmp_path / "worker"
    worker_root.mkdir()
    store = Store(tmp_path / "worker-store")
    archive = tmp_path / "bundle.tar"
    checkpoint_storage.pack_files(prepared.run, ["manifest.json", *prepared.manifest["files_sha256"]], archive)
    ref = store.publish(archive, "gs://edugraph-classify/runpod/inputs", prepared.config["run_id"])
    for key, value in {
        "RUNPOD_POD_ID": "pod1", "RUNPOD_API_KEY": "fake-pod", "WANDB_API_KEY": "fake-wandb",
        "EDUGRAPH_MAX_HOURS": "12", "EDUGRAPH_EXPECTED_COMMIT": COMMIT, "EDUGRAPH_CODE_COMMIT": COMMIT,
        "EDUGRAPH_BUNDLE_URI": ref["uri"], "EDUGRAPH_BUNDLE_SHA256": ref["sha256"],
        "EDUGRAPH_RUN_ID": prepared.config["run_id"],
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("EDUGRAPH_RESUME_URI", raising=False)
    monkeypatch.setattr(runpod_worker, "file_sha256", lambda _: prepared.manifest["uv_lock_sha256"])
    monkeypatch.setattr(runpod_worker.signal, "signal", Mock())
    generative, head = Mock(), Mock()
    monkeypatch.setitem(sys.modules, "edugraph_classify.self_hosted_training", NS(load_qlora=generative))
    monkeypatch.setitem(sys.modules, "edugraph_classify.multilabel_training", NS(load_multilabel=head))
    client, timer = Mock(), Mock()
    client.get.return_value = {"costPerHr": ".53", "machine": {"secureCloud": True}}
    execute = Mock(return_value={"status": "completed", "model": ref})
    result = runpod_worker.run_worker(worker_root, store_factory=lambda: store, client_factory=lambda _: client,
                                      execute=execute, timer_factory=lambda *args: timer)
    assert result["status"] == "completed" and execute.call_args.args[3] is head
    generative.assert_not_called()
    head.assert_not_called()
    timer.cancel.assert_called_once()
    client.terminate.assert_called_once_with("pod1")


SUPERVISION_ERRORS = (
    "bad_companion", "unknown_objective", "missing_catalog", "causal_with_catalog", "null_catalog",
    "zero_threshold", "one_threshold", "boolean_threshold", "nan_threshold",
    "generated_tokens", "boolean_tokens", "wrong_output_mode", "missing_output_mode",
)


def invalid_supervision(config, mutation):
    value = deepcopy(config)
    if mutation == "bad_companion":
        value["dataset"]["lens_supervision"] = {}
    elif mutation == "unknown_objective":
        value["training"]["objective"] = "silently_unmasked"
    elif mutation == "missing_catalog":
        value["dataset"].pop("lens_catalog")
    elif mutation == "causal_with_catalog":
        value["training"]["objective"] = "causal_lm"
    elif mutation == "null_catalog":
        value["dataset"]["lens_catalog"] = None
    elif mutation.endswith("threshold"):
        value["evaluation"]["threshold"] = {
            "zero_threshold": 0, "one_threshold": 1, "boolean_threshold": True,
            "nan_threshold": float("nan"),
        }[mutation]
    elif mutation == "generated_tokens":
        value["evaluation"]["max_tokens"] = 1
    elif mutation == "boolean_tokens":
        value["evaluation"]["max_tokens"] = False
    elif mutation == "wrong_output_mode":
        value["evaluation"]["output_mode"] = "json_schema"
    else:
        value["evaluation"].pop("output_mode")
    return value


@pytest.mark.parametrize("boundary", ["recipe_file", "in_memory_runpod", "direct_prepare", "prepared_verify"])
@pytest.mark.parametrize("mutation", SUPERVISION_ERRORS)
def test_supervision_contract_fails_closed_at_every_entry_point(prepare, tmp_path, boundary, mutation):
    bad = invalid_supervision(head_recipe(), mutation)
    if boundary == "recipe_file":
        path = tmp_path / "invalid-recipe.json"
        learning_data.write_json(path, bad)
        invoke = lambda: runpod_config.load_runpod_recipe(path)
    elif boundary == "in_memory_runpod":
        invoke = lambda: runpod_config.validate_runpod_recipe(bad)
    elif boundary == "direct_prepare":
        fetch = Mock(side_effect=AssertionError("invalid supervision must fail before fetching"))
        destination = tmp_path / "never-created"
        invoke = lambda: learning_data.prepare_learning(bad, ROOT, destination, tmp_path / "unused-processor",
                                                       COMMIT, fetch, {}, renderer_factory,
                                                       runtime_packages=("pillow",))
    else:
        prepared = prepare()
        manifest = deepcopy(prepared.manifest)
        manifest["recipe"] = bad
        learning_data.write_json(prepared.run / "recipe.json", bad)
        manifest["files_sha256"]["recipe.json"] = file_sha256(prepared.run / "recipe.json")
        learning_data.write_json(prepared.path, manifest)
        invoke = lambda: learning_data.verify_prepared(prepared.path, COMMIT)
    with pytest.raises(ValueError, match="objective|catalog|threshold|tokens|pins"):
        invoke()
    if boundary == "direct_prepare":
        fetch.assert_not_called()
        assert not destination.exists()


def test_manifest_head_policy_cannot_be_reinterpreted_as_legacy_sft(prepare):
    prepared = prepare()
    manifest = deepcopy(prepared.manifest)
    config = manifest["recipe"]
    config["training"]["objective"] = "causal_lm"
    config["dataset"].pop("lens_catalog")
    with pytest.raises(ValueError, match="require a lens catalog"):
        runpod_config.validate_runpod_recipe(config)
    config["dataset"].pop("lens_supervision")
    config["evaluation"].update(output_mode="json_schema", max_tokens=512)
    learning_data.write_json(prepared.run / "recipe.json", config)
    manifest["files_sha256"]["recipe.json"] = file_sha256(prepared.run / "recipe.json")
    # This passes recipe-level legacy supervision; the persisted head policy must still fail.
    runpod_config.validate_runpod_recipe(config)
    learning_data.write_json(prepared.path, manifest)
    with pytest.raises(ValueError, match="multilabel manifest cannot be downgraded"):
        learning_data.verify_prepared(prepared.path, COMMIT)
