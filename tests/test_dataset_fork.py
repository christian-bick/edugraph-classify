import json
from copy import deepcopy
from unittest.mock import Mock

import pytest

from edugraph_classify import checkpoint_storage, dataset_fork, self_hosted_run
from edugraph_classify.dataset import file_sha256
from edugraph_classify.learning_data import write_json
import test_multilabel_preparation as prep
from test_learning import renderer_factory
from test_multilabel_preparation import prepare
from test_runpod import Store


@pytest.fixture
def pair(prepare, tmp_path, monkeypatch):
    parent = prepare()
    child_recipe = deepcopy(parent.config)
    child_recipe["run_id"] = "corrected-fraction-run"
    child_recipe["training"]["epochs"] += 1
    dataset = child_recipe["dataset"]
    dataset.update(revision="3" * 40, release="v0.43.0-02")
    release = json.loads(prep.CATALOG)
    release["dataset"]["revision"] = dataset["release"]
    release["source"]["sha"] = dataset["lens_catalog"]["source_sha"] = "4" * 40
    release["lens_policy_hash"] = dataset["lens_catalog"]["lens_policy_hash"] = "5" * 64
    new_catalog = tmp_path / "corrected-lenses.json"
    write_json(new_catalog, release)
    dataset["lens_catalog"]["sha256"] = file_sha256(new_catalog)
    monkeypatch.setattr(prep, "head_recipe", lambda *args: child_recipe)
    monkeypatch.setattr(prep, "CATALOG", new_catalog.read_bytes())
    child = prepare("child", golds=[["Addition", "HalfFractions"], *prep.GOLDS[1:]])
    return parent, child


def parent_archive(parent, tmp_path):
    source = tmp_path / "old-state"
    (source / "adapter").mkdir(parents=True)
    (source / "reports").mkdir()
    (source / "best-adapter").mkdir()
    write_json(source / "reports/baseline-metrics.json", {"historical": True})
    write_json(source / "best-adapter/other-weights.json", {"steps": 2})
    write_json(source / "adapter/adapter_config.json", {"fake": True})
    (source / "adapter/adapter_model.safetensors").write_bytes(b"4")
    (source / "adapter/classifier_head.safetensors").write_bytes(b"testing-head")
    (source / "optimizer.pt").write_bytes(b"4")
    if parent.config["execution"]["gpu_count"] > 1:
        (source / "rank-rng.pt").write_bytes(b"four states")
    write_json(source / "adapter/multilabel.json", parent.manifest["multilabel_policy"])
    write_json(source / "manifest.json", parent.manifest)
    write_json(source / "state.json", {
        "epoch": 2, "step": 4, "offset": 0, "phase": "final", "run_id": parent.config["run_id"],
        "identity": self_hosted_run.resume_identity(parent.manifest), "best": {"epoch": 1, "score": [1, 1]},
    })
    archive = tmp_path / "parent.tar"
    names = [p.relative_to(source).as_posix() for p in source.rglob("*") if p.is_file()]
    return source, archive, checkpoint_storage.pack_files(source, names, archive)


def test_fork_replays_epoch_from_current_weights_with_new_gold(pair, tmp_path):
    parent, child = pair
    source, archive, digest = parent_archive(parent, tmp_path)
    with pytest.raises(ValueError, match="incompatible"):
        self_hosted_run.verify_resume(child.manifest, source)
    out = tmp_path / "child.tar"
    args = (archive, digest, parent.run, child.run, out)
    receipt = dataset_fork.fork_checkpoint(*args)
    assert dataset_fork.fork_checkpoint(*args) == receipt
    fork = tmp_path / "restored"
    checkpoint_storage.unpack_verified(out, receipt["sha256"], fork)
    state = self_hosted_run.verify_resume(child.manifest, fork)
    assert (state["epoch"], state["step"], state["phase"], state["best"]) == (2, 4, "baseline", None)
    assert not (fork / "best-adapter").exists()
    assert [p.name for p in (fork / "reports").iterdir()] == ["dataset-fork.json"]
    for name, sha in receipt["preserved_files_sha256"].items():
        assert sha == file_sha256(source / name) == file_sha256(fork / name)
    assert (fork / "adapter/multilabel.json").read_bytes() == (child.run / "multilabel.json").read_bytes()

    class RestoredEngine(prep.HeadEngine):
        def restore(self, directory):
            self.steps = int((directory / "optimizer.pt").read_bytes())
            assert self.steps == int((directory / "adapter/adapter_model.safetensors").read_bytes())
            assert json.loads((directory / "adapter/multilabel.json").read_text()) == self.policy.to_mapping()

        def predict(self, *args):
            return {**super().predict(*args), "output_policy_sha256": self.policy.sha256}

    engine = RestoredEngine(child)
    work = tmp_path / "work"
    result = self_hosted_run.execute_self_hosted(child.path, prep.COMMIT, work, lambda *args: engine,
        lambda *args, **kwargs: Mock(), Store(tmp_path / "store"), resume=fork, renderer_factory=renderer_factory)
    assert result["step"] == 6 and result["selected_epoch"] == 3 and engine.steps == 6
    assert (work / "export/reports/dataset-fork.json").is_file()
    assert not (work / "reports/epoch-2-metrics.json").exists()
    for phase in ("baseline", "epoch-3"):
        rows = json.loads((work / f"reports/{phase}-predictions.json").read_text())
        assert len(rows) == 6 and all(row["output_policy_sha256"] == engine.policy.sha256 for row in rows)
    assert file_sha256(archive) == digest
    out.write_bytes(b"other artifact")
    with pytest.raises(ValueError, match="different fork output"):
        dataset_fork.fork_checkpoint(*args)
    with pytest.raises(ValueError, match="checksum mismatch"):
        dataset_fork.fork_checkpoint(archive, "0" * 64, parent.run, child.run, out)


def test_fork_checks_cohort_and_model_controls(pair):
    parent, child = pair
    def check():
        dataset_fork._check_data_change(parent.manifest, child.manifest, parent.examples, child.examples)
    child.examples.reverse()
    with pytest.raises(ValueError, match="training order"):
        check()
    child.examples.reverse()
    policy = child.manifest["multilabel_policy"]
    policy["labels"].reverse()
    with pytest.raises(ValueError, match="head vocabulary"):
        check()
    policy["labels"].reverse()
    child.manifest["files_sha256"]["processor/config.json"] = "9" * 64
    with pytest.raises(ValueError, match="fixed input"):
        check()


def test_fork_preserves_replica_states_and_rejects_gpu_count_change(pair, tmp_path):
    parent, child = pair
    for data in pair:
        data.config["execution"]["gpu_count"] = 4
        data.config["training"]["batch_size"] = 4
        write_json(data.run / "recipe.json", data.config)
        data.manifest["files_sha256"]["recipe.json"] = file_sha256(data.run / "recipe.json")
        write_json(data.path, data.manifest)
    source, archive, _ = parent_archive(parent, tmp_path)
    state = json.loads((source / "state.json").read_bytes())
    write_json(source / "state.json", {**state, "step": 2})
    names = [p.relative_to(source).as_posix() for p in source.rglob("*") if p.is_file()]
    digest = checkpoint_storage.pack_files(source, names, archive)
    result = dataset_fork.fork_checkpoint(archive, digest, parent.run, child.run, tmp_path / "out.tar")
    assert result["preserved_files_sha256"]["rank-rng.pt"] == file_sha256(source / "rank-rng.pt")
    child.config["execution"]["gpu_count"] = 1
    with pytest.raises(ValueError, match="GPU count"):
        dataset_fork._check_data_change(parent.manifest, child.manifest, parent.examples, child.examples)


def test_fork_rejects_changed_lens_semantics_and_unfinished_parent(pair, tmp_path):
    parent, child = pair
    source, archive, digest = parent_archive(parent, tmp_path)
    lens_path = child.run / "label-lenses.json"
    release = json.loads(lens_path.read_bytes())
    # A conflict can legally be omitted by a different catalog, but then the
    # changes extend beyond the matched fraction data comparison.
    release["catalog"]["conflicts"].pop()
    write_json(lens_path, release)
    sha = file_sha256(lens_path)
    child.manifest["files_sha256"]["label-lenses.json"] = sha
    child.manifest["lens_catalog"]["sha256"] = sha
    child.manifest["multilabel_policy"]["lens_catalog_sha256"] = sha
    child.config["dataset"]["lens_catalog"]["sha256"] = sha
    companion = child.run / "lens-supervision.json"
    write_json(companion, {**json.loads(companion.read_bytes()), "catalog_sha256": sha})
    child.manifest["files_sha256"][companion.name] = file_sha256(companion)
    child.config["dataset"]["lens_supervision"]["sha256"] = file_sha256(companion)
    child.manifest["lens_catalog"]["lens_supervision"] = child.config["dataset"]["lens_supervision"]
    for name, value in (("multilabel.json", child.manifest["multilabel_policy"]), ("recipe.json", child.config)):
        write_json(child.run / name, value)
        child.manifest["files_sha256"][name] = file_sha256(child.run / name)
    write_json(child.path, child.manifest)
    out = tmp_path / "child.tar"
    with pytest.raises(ValueError, match="lens membership"):
        dataset_fork.fork_checkpoint(archive, digest, parent.run, child.run, out)
    state = json.loads((source / "state.json").read_bytes())
    state["offset"] = 1
    write_json(source / "state.json", state)
    names = [p.relative_to(source).as_posix() for p in source.rglob("*") if p.is_file()]
    digest = checkpoint_storage.pack_files(source, names, archive)
    with pytest.raises(ValueError, match="epoch boundary"):
        dataset_fork.fork_checkpoint(archive, digest, parent.run, child.run, out)
    assert not out.exists()
