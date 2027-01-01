"""Reconcile local rule evidence only with validation views of the released images."""

import hashlib
import json
from copy import deepcopy

import pytest

from edugraph_classify.lens_audit import load_lens_audit

FAMILIES = {"operandCount": ["ThreeOperands", "TwoOperands"], "zero": ["Zero"]}
MANIFEST = {
    "lens_catalog": {"schema_version": 2},
    "recipe": {"ontology_version": "0.43.0", "dataset": {
        "release": "v0.43.0-01", "source_ontology_version": "0.43.0",
        "lens_catalog": {"path": "label-lenses.json", "sha256": "a" * 64, "source_sha": "b" * 40,
                         "lens_policy_hash": "0" * 64},
        "lens_supervision": {"sha256": "c" * 64, "supervision_policy_hash": "d" * 64,
                             "evidence_sha256": "e" * 64}}},
}
ARCHIVE = {"lens_catalog": {"schema_version": 1}}


def example(name, digest, *, solution=False, split="validation"):
    source = "validation" if split == "final_validation" else split
    return {"id": f"{source}/{name}", "file_name": name, "image_sha256": digest * 64, "split": split,
            "solution": solution, "gold": {"areas": ["Addition"], "scopes": ["TwoOperands"], "abilities": []},
            "active_lenses": ["operandCount"]}


def row(name, digest, **overrides):
    return {"file_name": name, "image_sha256": digest * 64, "solution": False, "gold": ["Addition", "TwoOperands"],
            "active": ["operandCount"], "required": {"zero": ["LD-NUM-01"]}, **overrides}


def evidence(*rows):
    return {"version": 1, "release": "v0.43.0-01", "source": "b" * 40, "ontology": "0.43.0",
            "catalog_sha256": "a" * 64, "supervision_sha256": "c" * 64, "policy_hash": "d" * 64,
            "audit_policy_hash": "f" * 64, "evidence_sha256": "e" * 64,
            "families": FAMILIES, "rows": list(rows)}


def write(tmp_path, document):
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_current_preparation_binds_selection_and_reserved_cohort(tmp_path):
    examples = [example("a.png", "1"), example("b.png", "2", split="final_validation", solution=True),
                example("c.png", "3", split="train")]
    examples[1]["active_lenses"].append("zero")
    original = deepcopy(examples)
    document = evidence(row("a.png", "1"), row("b.png", "2", solution=True,
                        active=["operandCount", "zero"], required={}), row("unselected.png", "4"))
    path = write(tmp_path, document)
    result = load_lens_audit(path, MANIFEST, examples, FAMILIES)
    assert examples == original
    assert result["meta"] == {**{k: v for k, v in document.items() if k not in ("version", "families", "rows")},
                              "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    assert set(result["rows"]) == {"validation/a.png", "validation/b.png"}
    assert result["rows"]["validation/b.png"] == {
        "file_name": "b.png", "active": ["operandCount", "zero"], "supplied": ["operandCount"],
        "required": {}, "gold": ["Addition", "TwoOperands"], "changed": False}


def test_archive_pairs_only_unique_validation_bytes_and_views_across_renames(tmp_path):
    examples = [example("old.png", "1"), example("reused.png", "2"), example("duplicate.png", "3"),
                example("also-duplicate.png", "3"), example("ambiguous.png", "4"), example("different.png", "5"),
                example("train.png", "6", split="train"), example("final.png", "7", split="final_validation"),
                example("other.png", "1", solution=True)]
    document = evidence(row("renamed.png", "1", gold=["Addition"], active=[]), row("reused.png", "9"),
                        row("duplicate.png", "3"), row("ambiguous.png", "4"), row("more.png", "4"),
                        row("different.png", "5", solution=True), row("train.png", "6"), row("final.png", "7"),
                        row("other.png", "1", solution=True))
    result = load_lens_audit(write(tmp_path, document), ARCHIVE, examples,
                             {"operandCount": ["TwoOperands", "OperandCardinality"]})
    assert result["members"] == {"TwoOperands": "operandCount", "ThreeOperands": "operandCount", "Zero": "zero"}
    assert set(result["rows"]) == {"validation/old.png", "validation/other.png"}
    assert result["rows"]["validation/old.png"] == {
        "file_name": "renamed.png", "active": [], "supplied": [], "required": {"zero": ["LD-NUM-01"]},
        "gold": ["Addition"], "changed": True}
    assert not result["rows"]["validation/other.png"]["changed"]


@pytest.mark.parametrize("changes", [
    {"version": True}, {"release": "v0.43.0-02"}, {"ontology": "0.40.0"}, {"source": "a" * 40},
    {"catalog_sha256": "b" * 64}, {"supervision_sha256": "b" * 64}, {"policy_hash": "b" * 64},
    {"evidence_sha256": "b" * 64}, {"audit_policy_hash": "unverified"}, {"families": {}},
    {"families": {**FAMILIES, "new": ["Zero"]}}, {"families": {**FAMILIES, "new": ["New"]}},
    {"rows": []}, {"rows": [row("a.png", "1"), row("a.png", "1")]},
])
def test_rejects_bad_evidence_and_mismatched_release(changes, tmp_path):
    path = write(tmp_path, {**evidence(row("a.png", "1")), **changes})
    with pytest.raises(ValueError):
        load_lens_audit(path, MANIFEST, [example("a.png", "1")], FAMILIES)


@pytest.mark.parametrize("changes", [
    {"image_sha256": "2" * 64}, {"solution": 0}, {"solution": True}, {"file_name": "b.png"},
    {"file_name": "../a.png"}, {"gold": ["TwoOperands"]}, {"gold": ["TwoOperands", "TwoOperands"]},
    {"active": []}, {"active": ["operandCount", "unknown"]}, {"active": ["operandCount", "zero"], "required": {}},
    {"required": {"operandCount": ["LD-NUM-01"]}}, {"required": {"unknown": ["LD-NUM-01"]}},
    {"required": {"zero": []}}, {"required": {"zero": ["LD-NUM-01", "LD-NUM-01"]}},
    {"split": "train"},
])
def test_rejects_invalid_rows_or_mismatched_current_view(changes, tmp_path):
    path = write(tmp_path, evidence({**row("a.png", "1"), **changes}))
    with pytest.raises(ValueError):
        load_lens_audit(path, MANIFEST, [example("a.png", "1")], FAMILIES)


def test_rejects_incomplete_or_inconsistent_preparations(tmp_path):
    path = write(tmp_path, evidence(row("a.png", "1")))
    a = example("a.png", "1")
    b = example("b.png", "2", split="final_validation")
    with pytest.raises(ValueError, match="missing"):
        load_lens_audit(path, MANIFEST, [a, b], FAMILIES)
    with pytest.raises(ValueError, match="duplicate prepared"):
        load_lens_audit(path, MANIFEST, [a, a], FAMILIES)
    with pytest.raises(ValueError, match="lens-aware"):
        load_lens_audit(path, {}, [a], {})
    manifest = deepcopy(MANIFEST)
    manifest["recipe"]["ontology_version"] = "0.40.0"
    with pytest.raises(ValueError, match="ontology pins"):
        load_lens_audit(path, manifest, [a], FAMILIES)
