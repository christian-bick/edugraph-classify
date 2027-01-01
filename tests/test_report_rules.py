"""Regression checks for the rule audit, distinct from the original evaluator."""
from copy import deepcopy
import json

import pytest

from edugraph_classify import cli, report_rules
from edugraph_classify.dataset import file_sha256
from edugraph_classify.learning_data import write_json
from edugraph_classify.run_report import _families
from test_lens_audit import evidence, row
from test_multilabel_preparation import HeadEngine, prepare
from test_run_report_cli import _data, historical
from test_runpod import Store, execute


def test_counts_emissions_separately_from_images_and_rules():
    cases = [{"id": name, "exact": True} for name in "abcde"]
    details = {"cases": cases}
    requirements = {"digits": ["LD-WIDTH", "LD-WIDTH-2"]}
    context = {"changed": False, "active": [], "required": {}, "supplied": [], "gold": []}
    audit = {"members": {"Single": "digits", "Double": "digits", "Plus": "sign"}, "rows": {
        "a": {**context, "required": requirements},
        "b": {**context, "active": ["digits"], "changed": True, "gold": ["Addition"]},
        "c": {**context, "active": ["sign"], "supplied": ["sign"], "gold": ["Plus"]},
        "d": {**context, "required": requirements},
    }}
    predictions = {"areas": ["Single"], "scopes": ["Single", "Single", "Double", "Plus", "Other"]}
    metrics = {"assessments": [{"id": name, "canonical": None if name == "d" else predictions}
                                for name in "edcba"]}
    saved = deepcopy(metrics)
    result = report_rules.audit_predictions(details, audit, metrics)
    assert result["matched"] == 4 and result["changed"] == 1
    assert result["overall"] == {"tp": 1, "gold": 1, "extras": 0, "annotated_decisions": 1,
                                 "inactive": 6, "backed": 2, "outside": 4,
                                 "hits": 3, "opportunities": 4, "rejected": 2,
                                 "empty_hits": 1, "empty_decisions": 1}
    assert result["labels"]["Single"] == {"backed": 1, "outside": 1, "rejected": 1}
    assert result["labels"]["Plus"] == {"outside": 2, "found": 1}
    assert cases[0]["audit"]["rules"] == requirements
    assert cases[0]["audit"]["backed"] == ["Double", "Single"]
    assert cases[1]["audit"]["gold"] == ["Addition"]
    assert cases[2]["audit"]["outside"] == ["Double", "Single"]
    assert "audit" not in cases[-1] and all(c["exact"] for c in cases)
    assert metrics == saved


def test_historical_report_cli_does_not_change_selection_or_scores(historical, tmp_path):
    prepared, reports, output = historical
    examples = prepared / "examples.json"
    original = json.loads(examples.read_bytes())
    write_json(examples, [{**original[0], "image_sha256": "1" * 64}])
    manifest = json.loads((prepared / "manifest.json").read_bytes())
    manifest["files_sha256"]["examples.json"] = file_sha256(examples)
    write_json(prepared / "manifest.json", manifest)
    write_json(reports.parent / "manifest.json", manifest)
    receipt = reports.parent / "report-sha256.json"
    write_json(receipt, {**json.loads(receipt.read_bytes()), "manifest.json": file_sha256(prepared / "manifest.json")})
    audit = tmp_path / "rule-input.json"
    write_json(audit, evidence(row("renamed.png", "1")))
    assert cli.main(["runpod", "report", "--prepared-directory", str(prepared),
                     "--reports-directory", str(reports), "--output", str(output),
                     "--lens-audit", str(audit)]) == 0
    data = _data(output)
    assert data["run"]["schema"] == 1 and data["run"]["selected"] == 4
    assert data["run"]["audit"]["sha256"] == file_sha256(audit)
    phase = data["phases"][0]
    assert phase["audit"]["matched"] == phase["audit"]["changed"] == 1
    assert phase["explicit"]["exact_set_match"] == 1
    assert phase["cases"][0]["audit"]["changed"]
    with pytest.raises(ValueError, match="lens-aware"):
        report_rules.report_evidence(prepared, manifest, original, {}, audit)


def test_preparation_carries_only_selected_validation_rule_evidence(prepare, tmp_path, monkeypatch):
    settings = {"validation": 2, "final_validation": 2}
    reference = prepare(selection=settings)
    families = _families(reference.run, reference.manifest)
    dataset = reference.config["dataset"]
    pins = dataset["lens_catalog"]
    digest = dataset["lens_supervision"]["sha256"]
    document = evidence()
    document.update(catalog_sha256=pins["sha256"], source=pins["source_sha"], policy_hash="f" * 64,
                    supervision_sha256=digest, families=families)
    for ex in reference.examples:
        if ex["split"] != "train":
            document["rows"].append({"file_name": ex["file_name"], "image_sha256": ex["image_sha256"],
                "solution": ex["solution"], "gold": sorted(n for group in ex["gold"].values() for n in group),
                "active": ex["active_lenses"], "required": {"sign": ["LD-NUM-01"]}})
    document["rows"].append(row("unused.png", "1", required={}))
    source = tmp_path / "data" / "lens-audit" / (digest + ".json")
    source.parent.mkdir(parents=True)
    write_json(source, document)
    stage = report_rules.stage_rule_evidence
    monkeypatch.setattr(report_rules, "stage_rule_evidence", lambda root, *args: stage(tmp_path, *args))
    inputs = prepare("with-audit", selection=settings)
    assert inputs.examples == reference.examples
    path = inputs.run / report_rules.AUDIT_FILE
    assert inputs.manifest["files_sha256"][path.name] == file_sha256(path)
    assert len(json.loads(path.read_bytes())["rows"]) == 4
    work = tmp_path / "work"
    execute(inputs, work, Store(tmp_path / "store"), HeadEngine(inputs))
    data = _data(work / "reports" / "run-report.html")
    assert [phase["audit"]["matched"] for phase in data["phases"]] == [2, 2, 2]
    assert all(phase["audit"]["changed"] == 0 for phase in data["phases"])
    path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="hash mismatch"):
        report_rules.report_evidence(inputs.run, inputs.manifest, inputs.examples, families, None)
