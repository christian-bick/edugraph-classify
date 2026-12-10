"""Saved-output diagnostics preserve provenance, fixed thresholds and held-out boundaries."""

from copy import deepcopy
import json

import pytest

from edugraph_classify import cli, diagnostics_cli
from edugraph_classify.dataset import file_sha256
from edugraph_classify.learning_data import write_json
from test_multilabel_preparation import prepare, policy_for  # noqa: F401


def prediction_file(prepared, path):
    _, _, policy = policy_for(prepared)
    records = []
    for row in prepared.examples:
        if row["split"] != "validation" and not row.get("train_diagnostic"):
            continue
        gold = {label for values in row["gold"].values() for label in values}
        probabilities = [.9 if label in gold else .1 for label in policy.labels]
        records.append({"id": row["id"], "label_order": list(policy.labels),
                        "output_policy_sha256": policy.sha256, "probabilities": probabilities,
                        "text": policy.decode(probabilities).to_json(), "latency_seconds": 1})
    write_json(path, records)
    return records


def test_offline_report_verifies_preparation_preserves_inputs_and_compares(prepare, tmp_path):
    prepared = prepare(golds=[["Addition", "NumbersSmaller100"], ["Addition", "NumbersSmaller10"],
                              ["Addition"], ["Addition", "NumbersLarger5", "NumbersSmaller10"]])
    predictions = tmp_path / "predictions.json"
    prediction_file(prepared, predictions)
    before = {path: file_sha256(path) for path in (prepared.path, predictions, prepared.run / "examples.json")}
    output = tmp_path / "reports" / "diagnostics.json"
    result = diagnostics_cli.diagnose_prepared(prepared.run, predictions, output, predictions)
    report = json.loads(output.read_text())
    assert result["status"] == "written"
    assert report["overall"]["n"] == 4
    assert report["overall"]["exact_set_match"] == 1
    assert report["provenance"]["cohort"] == "selection_validation"
    assert report["provenance"]["threshold"] == .5
    assert report["provenance"]["predictions_sha256"] == report["provenance"]["previous_predictions_sha256"]
    assert report["comparison"] is not None
    assert before == {path: file_sha256(path) for path in before}
    first = output.read_bytes()
    diagnostics_cli.diagnose_prepared(prepared.run, predictions, output, predictions)
    assert output.read_bytes() == first
    diagnostics_cli.diagnose_prepared(prepared.run, predictions, output)
    assert json.loads(output.read_text())["provenance"]["previous_predictions_sha256"] is None


@pytest.mark.parametrize("kind", ["object", "nonrecord", "missing", "duplicate", "unexpected", "invalid_id",
                                  "vocabulary", "policy", "no_probabilities", "bad_probability", "text"])
def test_rejects_mismatched_or_tampered_saved_outputs(prepare, tmp_path, kind):
    prepared = prepare()
    path = tmp_path / "predictions.json"
    records = prediction_file(prepared, path)
    selected_index = next(i for i, row in enumerate(records) if row["id"].startswith("validation/"))
    row = records[selected_index]
    if kind == "object":
        records = {}
    elif kind == "nonrecord":
        records = [None]
    elif kind == "missing":
        records.pop(selected_index)
    elif kind == "duplicate":
        records.append(deepcopy(row))
    elif kind == "unexpected":
        records.append({**row, "id": "final_validation/heldout.png"})
    elif kind == "invalid_id":
        row["id"] = []
    elif kind == "vocabulary":
        row["label_order"].reverse()
    elif kind == "policy":
        row["output_policy_sha256"] = "f" * 64
    elif kind == "no_probabilities":
        row.pop("probabilities")
    elif kind == "bad_probability":
        row["probabilities"][0] = 2
    else:
        row["text"] = '{}'
    write_json(path, records)
    with pytest.raises(ValueError):
        diagnostics_cli.diagnose_prepared(prepared.run, path, tmp_path / "output.json")
    assert not (tmp_path / "output.json").exists()


@pytest.mark.parametrize("destination", ["prepared", "predictions", "previous", "temporary"])
def test_cannot_overwrite_input_evidence(prepare, tmp_path, destination):
    prepared = prepare()
    path, previous = tmp_path / "predictions.json", tmp_path / "previous.json"
    if destination == "temporary":
        path = tmp_path / "report.json.tmp"
    prediction_file(prepared, path)
    prediction_file(prepared, previous)
    output = {"prepared": prepared.run / "anything.json", "predictions": path, "previous": previous,
              "temporary": tmp_path / "report.json"}[destination]
    with pytest.raises(ValueError, match="overwrite"):
        diagnostics_cli.diagnose_prepared(prepared.run, path, output, previous)


@pytest.mark.parametrize("kind", ["generative", "final_header", "final_rows", "empty_selection"])
def test_selection_only_boundary(prepare, tmp_path, monkeypatch, kind):
    prepared = prepare()
    header = deepcopy(prepared.manifest)
    if kind == "generative":
        header["recipe"]["training"]["objective"] = "causal_lm"
    elif kind == "final_header":
        header["cohort_counts"]["final_validation"] = 2
    else:
        rows = deepcopy(prepared.examples)
        for row in rows:
            if row["split"] == "validation":
                row["split"] = "final_validation" if kind == "final_rows" else "train"
        monkeypatch.setattr(diagnostics_cli, "verify_prepared", lambda *a: (header, rows))
    write_json(prepared.path, header)
    with pytest.raises(ValueError, match="masked multilabel|final.assessment|selection cohort"):
        diagnostics_cli.diagnose_prepared(prepared.run, tmp_path / "absent.json", tmp_path / "out.json")


def test_cli_dispatches_diagnostics_without_loading_model(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(diagnostics_cli, "diagnose_prepared", lambda *args: calls.append(args) or {"status": "written"})
    args = ["multilabel", "diagnose", "--prepared-directory", "prepared", "--predictions", "current.json",
            "--output", "report.json"]
    assert cli.main(args) == 0
    assert calls[-1][-1] is None
    assert cli.main(args + ["--previous-predictions", "prior.json"]) == 0
    assert str(calls[-1][-1]) == "prior.json"
    assert '"status": "written"' in capsys.readouterr().out
