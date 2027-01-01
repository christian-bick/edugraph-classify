"""Validation and serialization boundaries of the offline presentation."""
import base64
import hashlib
import json
import re
from copy import deepcopy

import pytest

from edugraph_classify.learning_data import write_json
from edugraph_classify.run_report import epoch_files, render_run_report
from test_run_report_cli import historical


def _render(historical):
    prepared, reports, _ = historical
    return render_run_report(prepared, reports, json.loads((prepared / "manifest.json").read_bytes()),
                             json.loads((prepared / "examples.json").read_bytes()), 4)


def test_portable_report_is_deterministic_and_does_not_execute_inputs(historical):
    prepared, reports, _ = historical
    attack = """</script><img src=x onerror=alert(1)>&"""
    manifest = json.loads((prepared / "manifest.json").read_bytes())
    manifest["recipe"]["model"]["id"] = attack
    manifest["recipe"]["tracking"]["private"] = "excluded credentials"
    write_json(prepared / "manifest.json", manifest)
    source = reports / "epoch-4-metrics.json"
    metrics = json.loads(source.read_bytes())
    metrics["validation"]["assessments"][0].update(findings=[attack], raw_text="raw output excluded")
    write_json(source, metrics)
    html = _render(historical)
    assert html == _render(historical)
    assert attack not in html and "excluded credentials" not in html and "raw output excluded" not in html
    assert html.count("</script>") == 2 and "<script src=" not in html
    assert json.loads(re.search('application/json">(.*?)</script>', html).group(1))["run"]["model"] == attack
    script = re.search("<script>(.*?)</script>", html, re.DOTALL).group(1)
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    assert f"script-src 'sha256-{digest}'" in html and "default-src 'none'" in html


def test_epochs_are_numeric_and_unambiguous(tmp_path):
    with pytest.raises(ValueError, match="requires saved"):
        epoch_files(tmp_path)
    for name in ("10", "2"):
        (tmp_path / f"epoch-{name}-metrics.json").touch()
    assert list(epoch_files(tmp_path)) == [2, 10]
    (tmp_path / "epoch-02-metrics.json").touch()
    with pytest.raises(ValueError, match="invalid epoch"):
        epoch_files(tmp_path)


@pytest.mark.parametrize("change,message", [
    ("epoch", "selected epoch"), ("count", "cohort counts"), ("baseline", "baseline cohort"),
    ("schema", "lens schema"), ("catalog", "pinned lens"), ("identity", "lens identity"),
    ("summary", "required evaluation"), ("final", "final assessment"),
])
def test_mismatched_review_data_is_rejected(historical, change, message):
    prepared, reports, _ = historical
    path = prepared / "manifest.json"
    manifest = json.loads(path.read_bytes())
    source = reports / "epoch-4-metrics.json"
    document = json.loads(source.read_bytes())
    if change == "epoch":
        source.rename(reports / "epoch-5-metrics.json")
    elif change == "count":
        manifest["cohort_counts"]["validation"] += 1
    elif change == "schema":
        manifest["lens_catalog"]["schema_version"] = 2
    elif change == "catalog":
        (prepared / "label-lenses.json").write_bytes(b"changed")
    elif change == "baseline":
        baseline = deepcopy(document)
        baseline["validation"]["assessments"][0]["id"] = "other"
        write_json(reports / "baseline-metrics.json", baseline)
    elif change == "identity":
        del document["validation"]["lens_catalog"]
        write_json(source, document)
    elif change == "summary":
        del document["validation"]["per_dimension"]
        write_json(source, document)
    else:
        write_json(reports / "final-metrics.json", document)
    write_json(path, manifest)
    with pytest.raises(ValueError, match=message):
        _render(historical)
