"""Automatic reports and regeneration from local evidence only."""

import json
import shutil

import pytest

from edugraph_classify import checkpoint_storage, cli, run_report_io, runpod_cli
from edugraph_classify.dataset import file_sha256
from edugraph_classify.evaluation import evaluate
from edugraph_classify.learning_data import write_json
from test_learning import GOLD, ROOT
from test_label_lenses import tiny_ontology
from test_multilabel_preparation import HeadEngine, prepare
from test_runpod import Engine, Store, execute, prepared


def _report(preparation, reports, output):
    return cli.main(["runpod", "report", "--prepared-directory", str(preparation),
                     "--reports-directory", str(reports), "--output", str(output)])


def _data(path):
    html = path.read_text(encoding="utf-8")
    return json.loads(html.split('<script id="report-data" type="application/json">')[1].split("</script>")[0])


@pytest.mark.parametrize("multilabel", [False, True])
def test_automatic_report_export_and_offline_regeneration(multilabel, request, tmp_path, monkeypatch, capsys):
    inputs = request.getfixturevalue("prepare")() if multilabel else request.getfixturevalue("prepared")
    engine = HeadEngine(inputs) if multilabel else Engine()
    store = Store(tmp_path / "store")
    work = tmp_path / "work"
    result, _ = execute(inputs, work, store, engine)
    html = work / "reports" / "run-report.html"
    data = _data(html)
    assert data["run"]["id"] == result["run_id"]
    assert data["run"]["selected"] == result["selected_epoch"] == 1
    assert [row["epoch"] for row in data["phases"]] == ([1, 2] if multilabel else [1, 2, "final"])
    assert data["phases"][0]["explicit"] == result["selected_validation"]
    for kind in ("model", "continuation"):
        digest = result[kind]["sha256"]
        checkpoint_storage.unpack_verified(store.root / (digest + ".tar"), digest, tmp_path / kind)
    reports = tmp_path / "model" / "reports"
    assert (reports / "run-report.html").read_bytes() == html.read_bytes()
    assert not (tmp_path / "continuation" / "reports" / "run-report.html").exists()

    def forbidden(*args, **kwargs):
        pytest.fail("rendering local evidence attempted to access Git or a provider")

    monkeypatch.setattr(cli, "_code_commit", forbidden)
    monkeypatch.setattr(runpod_cli, "load_local_environment", forbidden)
    monkeypatch.setattr(runpod_cli, "RunpodClient", forbidden)
    for predictions in reports.glob("*-predictions.json"):
        predictions.unlink()
    output = tmp_path / "offline" / "report.html"
    capsys.readouterr()
    assert _report(inputs.run, reports, output) == 0
    assert json.loads(capsys.readouterr().out) == {
        "status": "written", "output": str(output), "run_id": result["run_id"],
        "selected_epoch": 1, "source": "saved_metrics"}
    assert output.read_bytes() == html.read_bytes()
    for path in (output, inputs.run / "report.html", reports / "epoch-1-metrics.json"):
        assert _report(inputs.run, reports, path) == 2
        assert "new report path" in capsys.readouterr().err
    assert output.read_bytes() == html.read_bytes()
    assert not (inputs.run / "report.html").exists()
    if multilabel:
        write_json(inputs.path, {**inputs.manifest, "ontology_snapshot_sha256": "0" * 64})
        assert _report(inputs.run, reports, tmp_path / "bad.html") == 2
        assert "ontology snapshot" in capsys.readouterr().err
        write_json(inputs.path, inputs.manifest)
        (inputs.run / "lens-supervision.json").write_bytes(b"{}")
        assert _report(inputs.run, reports, tmp_path / "bad.html") == 2
        assert "artifact hash changed" in capsys.readouterr().err
    else:
        (reports / "final-metrics.json").unlink()
        assert _report(inputs.run, reports, tmp_path / "bad.html") == 2
        assert "final assessment" in capsys.readouterr().err
    assert not (tmp_path / "bad.html").exists()


def test_epoch_selection_matches_training_and_checks_saved_result(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    epochs = {}
    for epoch, exact, f1 in [(10, .8, .7), (2, .8, .7), (1, .8, .6), (3, .7, .9)]:
        epochs[epoch] = reports / f"epoch-{epoch}-metrics.json"
        write_json(epochs[epoch], {"validation": {"explicit": {"exact_set_match": exact, "f1": f1}}})
    assert run_report_io._selected_epoch(reports, "run", epochs) == 2
    result = tmp_path / "result.json"
    write_json(result, {"run_id": "run", "selected_epoch": 1})
    assert run_report_io._selected_epoch(reports, "run", epochs) == 1
    for name, selected in (("other", 1), ("run", True), ("run", 9)):
        write_json(result, {"run_id": name, "selected_epoch": selected})
        with pytest.raises(ValueError, match="saved result"):
            run_report_io._selected_epoch(reports, "run", epochs)
    write_json(result, {"run_id": "run", "selected_epoch": 1, "selected_validation": {}})
    with pytest.raises(ValueError, match="selected validation"):
        run_report_io._selected_epoch(reports, "run", epochs)
    result.unlink()
    write_json(epochs[1], {"validation": {"explicit": {"exact_set_match": 1, "f1": 1.1}}})
    with pytest.raises(ValueError, match="invalid validation score"):
        run_report_io._selected_epoch(reports, "run", epochs)


@pytest.fixture
def historical(tmp_path):
    inputs, reports = tmp_path / "prepared", tmp_path / "verified" / "reports"
    inputs.mkdir()
    reports.mkdir(parents=True)
    recipe = json.loads((ROOT / "experiments/edugraph-20261211-qwen38-27b-ccss-k12-epoch2-v1.json").read_bytes())
    catalog = {**recipe["dataset"]["lens_catalog"], "schema_version": 1}
    shutil.copyfile(ROOT / "tests/fixtures/label-lenses-v0.40.0-01.json", inputs / catalog["path"])
    write_json(inputs / "recipe.json", recipe)
    write_json(inputs / "prompt.json", {})
    write_json(inputs / "examples.json", [{"id": "item", "split": "validation", "solution": False, "gold": GOLD}])
    manifest = {"recipe": recipe, "run_id": recipe["run_id"], "code_commit": "a" * 40,
                "files_sha256": {p.name: file_sha256(p) for p in inputs.iterdir()}, "lens_catalog": catalog,
                "ontology_snapshot_sha256": "b" * 64, "runtime_versions": {}, "uv_lock_sha256": "c" * 64,
                "cohort_counts": {"train": 0, "validation": 1, "final_validation": 0}}
    write_json(inputs / "manifest.json", manifest)
    shutil.copyfile(inputs / "manifest.json", reports.parent / "manifest.json")
    assessment = {"id": "item", "canonical": GOLD, "scored": GOLD, "valid": True, "scored_valid": True,
                  "findings": [], "active_lens_ids": [], "ignored_labels": {name: [] for name in GOLD}}
    metrics = evaluate(json.loads((inputs / "examples.json").read_bytes()),
                       [{"id": "item", "text": json.dumps(GOLD), "latency_seconds": 1.0}], [], tiny_ontology())
    metrics.update(lens_catalog=catalog, assessments=[assessment], scored_invalid_output_rate=0,
                   unmasked={k: metrics[k] for k in ("explicit", "canonical")})
    write_json(reports / "epoch-4-metrics.json", {"validation": metrics})
    write_json(reports / "runtime-audit.json", {})
    receipt = {key: file_sha256(reports.parent / key) for key in (
        "manifest.json", "reports/epoch-4-metrics.json", "reports/runtime-audit.json")}
    write_json(reports.parent / "report-sha256.json", receipt)
    return inputs, reports, tmp_path / "archive.html"


def test_historical_catalog_uses_saved_evidence_only(historical, monkeypatch, capsys):
    monkeypatch.setattr(run_report_io, "verify_prepared", lambda *a: pytest.fail("loaded current ontology"))
    assert _report(*historical) == 0
    assert json.loads(capsys.readouterr().out)["source"] == "saved_metrics"
    data = _data(historical[-1])
    assert data["run"]["schema"] == 1 and data["run"]["selected"] == 4
    assert data["baseline"] is None


@pytest.mark.parametrize("file, message", [
    ("prepared/examples.json", "input hash"), ("prepared/label-lenses.json", "input hash"),
    ("verified/manifest.json", "manifest differs"), ("verified/reports/epoch-4-metrics.json", "SHA256"),
])
def test_historical_cli_rejects_modified_evidence(historical, tmp_path, file, message, capsys):
    path = tmp_path / file
    path.write_bytes(path.read_bytes() + b" ")
    assert _report(*historical) == 2
    assert message in capsys.readouterr().err
    assert not historical[-1].exists()


@pytest.mark.parametrize("change, message", [
    ("id", "run ID"), ("remove_hash", "must be hashed"), ("supervision", "prepared pins"),
    ("recipe", "recorded recipe"), ("missing_epoch", "missing epoch metrics"),
])
def test_historical_cli_checks_manifest_pins_and_receipts(historical, change, message, capsys):
    inputs, reports, output = historical
    path = inputs / "manifest.json"
    manifest = json.loads(path.read_bytes())
    if change == "id":
        manifest["run_id"] = "different"
    elif change == "remove_hash":
        del manifest["files_sha256"]["examples.json"]
    elif change == "supervision":
        manifest["recipe"]["dataset"]["lens_supervision"] = {}
    elif change == "recipe":
        manifest["recipe"]["dataset"]["release"] = "other"
    else:
        receipt = reports.parent / "report-sha256.json"
        write_json(receipt, {**json.loads(receipt.read_bytes()), "reports/epoch-3-metrics.json": "d" * 64})
    write_json(path, manifest)
    assert _report(*historical) == 2
    assert message in capsys.readouterr().err
    assert not output.exists()
