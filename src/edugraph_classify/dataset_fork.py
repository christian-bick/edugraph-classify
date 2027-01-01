"""Initialize a new, matched one-epoch experiment from a completed multilabel run.

The archive uses the ordinary recovery format of the original trainer. It starts
at the parent's optimizer boundary and evaluates that model on the new selection
gold before taking its first update. All historical scores stay with the parent.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import tempfile
from pathlib import Path

from .checkpoint_storage import pack_files, unpack_verified
from .dataset import file_sha256
from .learning_data import verify_prepared, write_json
from .multilabel import uses_multilabel
from .self_hosted_run import resume_identity, verify_resume


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _except(mapping, keys):
    return {key: value for key, value in mapping.items() if key not in keys}


def _check_data_change(parent, child, old_rows, new_rows):
    old, new = parent["recipe"], child["recipe"]
    if not uses_multilabel(old) or not uses_multilabel(new) or old["run_id"] == new["run_id"]:
        raise ValueError("the child must be a distinct masked multilabel run")
    if new["dataset"]["revision"] == old["dataset"]["revision"]:
        raise ValueError("a dataset fork needs two distinct immutable releases")
    pins = {"revision", "release", "lens_catalog", "lens_supervision"}
    if _except(old["dataset"], pins) != _except(new["dataset"], pins):
        raise ValueError("dataset repository, label contract or ontology changed")
    controlled = ("model", "ontology_version", "selection", "evaluation", "prompt_path", "schema_path")
    if any(old[key] != new[key] for key in controlled):
        raise ValueError("model, ontology, cohort or evaluation settings changed")
    if old["execution"]["gpu_count"] != new["execution"]["gpu_count"]:
        raise ValueError("a matched fork must preserve the training GPU count")
    if (_except(old["training"], {"epochs"}) != _except(new["training"], {"epochs"}) or
            new["training"]["epochs"] != old["training"]["epochs"] + 1):
        raise ValueError("a matched fork changes the training ceiling by exactly one epoch")
    for key in ("code_commit", "uv_lock_sha256", "runtime_versions", "ontology_snapshot_sha256", "language_target_audit"):
        if parent[key] != child[key]:
            raise ValueError(f"training control changed: {key}")
    for manifest in (parent, child):
        if (manifest["run_id"] != manifest["recipe"]["run_id"] or manifest["training_data_conflicts"] or
                manifest["recipe"]["selection"].get("final_validation", 0) != 0):
            raise ValueError("a matched fork needs consistent manifests and selection-only data")
    def controls(manifest):
        variable = {"examples.json", "train-metadata.jsonl", "validation-metadata.jsonl", "recipe.json",
                    "multilabel.json", "lens-supervision.json", "lens-audit.json", "lens-reference.json",
                    manifest["recipe"]["dataset"]["lens_catalog"]["path"]}
        return {name: digest for name, digest in manifest["files_sha256"].items()
                if name not in variable and not name.startswith("images/")}
    if controls(parent) != controls(child):
        raise ValueError("prepared processor, prompt, schema or other fixed input changed")
    def cohort(rows):
        return [(row["id"], row["split"], row["file_name"], row["solution"], row["train_diagnostic"])
                for row in rows]
    if (cohort(old_rows) != cohort(new_rows) or len({row["id"] for row in old_rows}) != len(old_rows) or
            any(row["split"] not in ("train", "validation") for row in old_rows)):
        raise ValueError("matched training order, selection or diagnostic cohort changed")
    for split in ("train", "validation"):
        expected = old["selection"][split]
        if expected == "all":
            expected = parent["metadata_rows_validated"][split]
        if sum(row["split"] == split for row in old_rows) != expected:
            raise ValueError("cohort counts differ from the selected inputs")
    if sum(bool(r["train_diagnostic"]) for r in old_rows if r["split"] == "train") != old["selection"]["train_diagnostic"]:
        raise ValueError("training diagnostic count differs from the selected inputs")
    old_policy, new_policy = parent["multilabel_policy"], child["multilabel_policy"]
    if _except(old_policy, {"lens_catalog_sha256"}) != _except(new_policy, {"lens_catalog_sha256"}):
        raise ValueError("head vocabulary, dimensions, pooling or threshold changed")


def fork_checkpoint(parent_archive: Path, parent_sha256: str, parent_inputs: Path,
                    child_inputs: Path, output: Path) -> dict:
    """Write a deterministic, checksummed child snapshot, without modifying either run."""
    for inputs in (parent_inputs, child_inputs):
        if output.resolve().is_relative_to(inputs.resolve()):
            raise ValueError("the fork output must be outside the prepared inputs")
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        scratch = Path(scratch)
        source, target = scratch / "source", scratch / "target"
        unpack_verified(parent_archive, parent_sha256, source)
        archived_manifest = _read(source / "manifest.json")
        code = archived_manifest["code_commit"]
        parent, old_rows = verify_prepared(parent_inputs / "manifest.json", code)
        child, new_rows = verify_prepared(child_inputs / "manifest.json", code)
        if archived_manifest != parent:
            raise ValueError("the continuation does not belong to the supplied parent preparation")
        state = verify_resume(parent, source)
        epoch = parent["recipe"]["training"]["epochs"]
        train_count = sum(row["split"] == "train" for row in old_rows)
        steps = math.ceil(train_count / parent["recipe"]["training"]["batch_size"])
        if (state["run_id"] != parent["run_id"] or state["phase"] != "final" or state["epoch"] != epoch or
                state["offset"] != 0 or state["step"] != epoch * steps):
            raise ValueError("the parent must have completed its final optimizer update at an epoch boundary")
        _check_data_change(parent, child, old_rows, new_rows)
        catalogs = [_read(path / m["recipe"]["dataset"]["lens_catalog"]["path"])
                    for path, m in ((parent_inputs, parent), (child_inputs, child))]
        for field in ("catalog", "ontology", "schema_version"):
            if catalogs[0][field] != catalogs[1][field]:
                raise ValueError(f"released lens membership, conflicts or ontology changed: {field}")
        if _read(source / "adapter/multilabel.json") != parent["multilabel_policy"]:
            raise ValueError("the restored head is bound to a different output policy")
        (target / "adapter").mkdir(parents=True)
        (target / "reports").mkdir()
        # Current weights share the optimizer's update boundary. A separately
        # selected best-adapter may come from an earlier epoch.
        preserved = {}
        files = ["adapter/adapter_config.json", "adapter/adapter_model.safetensors",
                 "adapter/classifier_head.safetensors", "optimizer.pt"]
        if parent["recipe"]["execution"]["gpu_count"] > 1:
            files.append("rank-rng.pt")
        for name in files:
            shutil.copyfile(source / name, target / name)
            preserved[name] = file_sha256(target / name)
        shutil.copyfile(child_inputs / "multilabel.json", target / "adapter/multilabel.json")
        shutil.copyfile(child_inputs / "manifest.json", target / "manifest.json")
        lineage = {
            "kind": "matched_dataset_fork_v1", "parent_run_id": parent["run_id"], "child_run_id": child["run_id"],
            "parent_archive_sha256": parent_sha256, "parent_resume_identity": state["identity"],
            "child_resume_identity": resume_identity(child), "parent_epoch": epoch, "parent_step": state["step"],
            "parent_dataset": parent["recipe"]["dataset"], "child_dataset": child["recipe"]["dataset"],
            "parent_manifest_sha256": file_sha256(source / "manifest.json"),
            "child_manifest_sha256": file_sha256(target / "manifest.json"), "preserved_files_sha256": preserved,
        }
        write_json(target / "reports/dataset-fork.json", lineage)
        # Retain the source run ID for the worker's continuation provenance.
        # Baseline triggers fresh child predictions after restoring weights and
        # optimizer/RNG. Reset selection history so old gold cannot select a model.
        write_json(target / "state.json", {
            "run_id": parent["run_id"], "identity": lineage["child_resume_identity"], "phase": "baseline",
            "epoch": epoch, "step": state["step"], "offset": 0, "best": None, "stale_epochs": 0,
            "dataset_fork_parent_sha256": parent_sha256,
        })
        verify_resume(child, target)
        bundle = scratch / "child.tar"
        names = [path.relative_to(target).as_posix() for path in target.rglob("*") if path.is_file()]
        digest = pack_files(target, names, bundle)
        try:
            if os.name == "nt":
                bundle.rename(output)  # Windows rename is atomic and refuses an existing path.
            else:
                os.link(bundle, output)
        except FileExistsError:
            if file_sha256(output) != digest:
                raise ValueError("a different fork output already exists") from None
        return {**lineage, "archive": str(output), "sha256": digest, "bytes": output.stat().st_size}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-archive", required=True, type=Path)
    parser.add_argument("--parent-sha256", required=True)
    parser.add_argument("--parent-inputs", required=True, type=Path)
    parser.add_argument("--child-inputs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    print(json.dumps(fork_checkpoint(**vars(parser.parse_args(argv))), indent=2))


if __name__ == "__main__":
    main()
