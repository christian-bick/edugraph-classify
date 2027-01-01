"""Historical and current lens counts must use the same release evidence and views."""
from copy import deepcopy
import json

import pytest

from edugraph_classify.dataset import file_sha256
from edugraph_classify.learning_data import write_json
from edugraph_classify.lens_audit import load_lens_audit
from edugraph_classify.report_comparison import (
    REFERENCE_FILE, compare_lenses, load_lens_reference, main, stage_lens_reference, write_lens_reference,
)
from edugraph_classify.report_rules import AUDIT_FILE
from test_lens_audit import FAMILIES, MANIFEST, evidence, example, row, write
from test_run_report_cli import historical


@pytest.fixture
def paired(tmp_path, historical):
    old, reports, _ = historical
    examples = old / "examples.json"
    write_json(examples, [dict(json.loads(examples.read_bytes())[0], image_sha256="1" * 64)])
    manifest = json.loads((old / "manifest.json").read_bytes())
    manifest["files_sha256"]["examples.json"] = file_sha256(examples)
    write_json(old / "manifest.json", manifest)
    write_json(reports.parent / "manifest.json", manifest)
    receipt = reports.parent / "report-sha256.json"
    write_json(receipt, {**json.loads(receipt.read_bytes()), "manifest.json": file_sha256(old / "manifest.json")})

    active = ["operandCount", "zero"]
    audit = write(tmp_path, evidence(row("renamed.png", "1", active=active, required={}),
                                     row("other.png", "2")))
    path = write_lens_reference(old, reports, audit, tmp_path)
    current = deepcopy(MANIFEST)
    current["recipe"]["selection"] = {"validation": "all"}
    current["files_sha256"] = {AUDIT_FILE: file_sha256(audit)}
    images = [example("other.png", "2"), dict(example("renamed.png", "1"), active_lenses=active)]
    checked = load_lens_audit(audit, current, images, FAMILIES)
    stage_lens_reference(tmp_path, tmp_path, current)
    assert current["files_sha256"][REFERENCE_FILE] == file_sha256(path)
    return current, images, checked, path


def test_comparison_only_uses_shared_validation_images(paired, tmp_path, historical, monkeypatch, capsys):
    current, images, checked, path = paired
    reference = load_lens_reference(tmp_path, current, checked, images)
    assert reference["ids"] == ["validation/renamed.png"]
    assert reference["changed"] == 1 and reference["epoch"] == 4
    assert reference["before"]["operandCount"]["gold"] == 1
    assert reference["before"]["operandCount"]["tp"] == 0
    assert b"renamed.png" not in path.read_bytes() and b"assessments" not in path.read_bytes()
    old, reports, _ = historical
    monkeypatch.chdir(tmp_path)
    main([str(old), str(reports), "audit.json"])
    assert capsys.readouterr().out.strip() == str(path)
    metrics = {"assessments": [{"id": image["id"], "canonical": {
        "scopes": ["TwoOperands", "ThreeOperands", "Zero", "Zero", "OperandCardinality"]}}
        for image in images]}
    originals = deepcopy((checked, metrics, reference))
    result = compare_lenses(reference, checked, metrics)
    assert (checked, metrics, reference) == originals
    assert result["matched"] == 1 and result["changed"] == 1
    assert result["after"]["operandCount"]["tp"] == result["after"]["operandCount"]["extras"] == 1
    assert result["after"]["zero"]["empty_decisions"] == result["after"]["zero"]["empty_hits"] == 1
    assert result["after"]["zero"]["rejected"] == 1
    assert result["after"]["zero"]["inactive"] == 0
    with pytest.raises(ValueError, match="exactly one"):
        compare_lenses(reference, checked, {"assessments": metrics["assessments"] * 2})
    reference["before"]["zero"]["empty_decisions"] += 1
    with pytest.raises(ValueError, match="disagree"):
        compare_lenses(reference, checked, metrics)


def test_rejects_different_cohort_and_unpinned_counts(paired, tmp_path):
    current, images, checked, _ = paired
    for edit in ({"split": "final_validation"}, {"solution": True}, {"image_sha256": "0" * 64}):
        with pytest.raises(ValueError, match="cohort"):
            load_lens_reference(tmp_path, current, checked, [images[0], images[1] | edit])
    with pytest.raises(ValueError, match="duplicate"):
        load_lens_reference(tmp_path, current, checked, images * 2)
    with pytest.raises(ValueError, match="matching rule audit"):
        load_lens_reference(tmp_path, current, None, images)
    checked["meta"]["audit_policy_hash"] = "0" * 64
    with pytest.raises(ValueError, match="matching rule audit"):
        load_lens_reference(tmp_path, current, checked, images)
    path = tmp_path / REFERENCE_FILE
    write_json(path, {**json.loads(path.read_bytes()), "changed": 2})
    with pytest.raises(ValueError, match="hash mismatch"):
        load_lens_reference(tmp_path, current, checked, images)
    current["files_sha256"][REFERENCE_FILE] = file_sha256(path)
    checked["meta"]["audit_policy_hash"] = "f" * 64
    with pytest.raises(ValueError, match="change count"):
        load_lens_reference(tmp_path, current, checked, images)


def test_skip_without_full_validation_or_reference(paired, tmp_path):
    current, images, checked, path = paired
    del current["files_sha256"][REFERENCE_FILE]
    current["recipe"]["selection"]["validation"] = 1
    stage_lens_reference(tmp_path, tmp_path, current)
    assert load_lens_reference(tmp_path, current, checked, images) is None
    current["recipe"]["selection"]["validation"] = "all"
    path.unlink()
    stage_lens_reference(tmp_path, tmp_path, current)
    assert REFERENCE_FILE not in current["files_sha256"]


def test_requires_reproducible_historical_inputs(paired, historical, tmp_path):
    _, _, _, target = paired
    old, reports, _ = historical
    target.write_bytes(b"{}")
    audit = tmp_path / "audit.json"
    with pytest.raises(ValueError, match="different lens reference"):
        write_lens_reference(old, reports, audit, tmp_path)
    write(tmp_path, evidence(row("other.png", "2")))
    with pytest.raises(ValueError, match="no shared"):
        write_lens_reference(old, reports, audit, tmp_path)
    path = reports / "epoch-4-metrics.json"
    document = json.loads(path.read_bytes())
    document["validation"]["lens_catalog"]["schema_version"] = 2
    write_json(path, document)
    with pytest.raises(ValueError, match="SHA256"):
        write_lens_reference(old, reports, audit, tmp_path)
    receipt = reports.parent / "report-sha256.json"
    write_json(receipt, {**json.loads(receipt.read_bytes()), "reports/" + path.name: file_sha256(path)})
    with pytest.raises(ValueError, match="catalog differs"):
        write_lens_reference(old, reports, audit, tmp_path)
    receipt.unlink()
    with pytest.raises(ValueError, match="hash receipt"):
        write_lens_reference(old, reports, audit, tmp_path)
