"""Verify local report inputs and write a new, self-contained training report."""
from __future__ import annotations

import json
from pathlib import Path

from .dataset import file_sha256
from .label_lenses import SUPERVISION_FILE, lens_catalog_pins
from .learning_data import verify_prepared
from .multilabel import uses_multilabel


def _historical_examples(prepared: Path, manifest: dict) -> list[dict]:
    """Read schema 1 evidence without loading a different ontology or inferring new masks."""
    config = manifest["recipe"]
    dataset, hashes = config["dataset"], manifest["files_sha256"]
    pins = lens_catalog_pins(dataset)
    if (type(manifest["lens_catalog"]["schema_version"]) is not int
            or not uses_multilabel(config) or not pins or "lens_supervision" in dataset
            or SUPERVISION_FILE in hashes or hashes.get(pins["path"]) != pins["sha256"]
            or any(manifest["lens_catalog"].get(k) != v for k, v in pins.items())):
        raise ValueError("historical lens catalog differs from the prepared pins")
    for name in ("recipe.json", "examples.json", pins["path"]):
        source = prepared / name
        if (not source.resolve().is_relative_to(prepared.resolve()) or not source.is_file()
                or file_sha256(source) != hashes.get(name)):
            raise ValueError(f"historical report input hash mismatch for {name}")
    catalog = json.loads((prepared / pins["path"]).read_bytes())
    if (config != json.loads((prepared / "recipe.json").read_bytes())
            or type(catalog.get("schema_version")) is not int or catalog["schema_version"] != 1
            or catalog["dataset"] != {"repository": dataset["repository"], "revision": dataset["release"]}
            or catalog["ontology"]["version"].removeprefix("v") != config["ontology_version"]
            or catalog["source"]["sha"] != pins["source_sha"]
            or catalog["lens_policy_hash"] != pins["lens_policy_hash"]):
        raise ValueError("historical report inputs disagree with the recorded recipe")
    return json.loads((prepared / "examples.json").read_bytes())


def _verify_reports(prepared: Path, reports: Path, epochs: dict[int, Path]) -> None:
    """Match the export and any saved SHA receipt to the files used for display."""
    root = reports.parent
    copied_manifest = root / "manifest.json"
    original = prepared / "manifest.json"
    if copied_manifest.exists() and file_sha256(copied_manifest) != file_sha256(original):
        raise ValueError("report manifest differs from the prepared run")
    receipt = root / "report-sha256.json"
    if not receipt.exists():
        return
    hashes = json.loads(receipt.read_bytes())
    files = {"manifest.json": original, **{f"reports/{p.name}": p for p in epochs.values()}}
    if any(key.startswith("reports/epoch-") and key.endswith("-metrics.json") and key not in files
           for key in hashes):
        raise ValueError("missing epoch metrics listed in report SHA256 receipt")
    for name in ("result.json", "reports/baseline-metrics.json", "reports/final-metrics.json",
                 "reports/runtime-audit.json", "reports/gpu-preflight.json"):
        path = root / name if name == "result.json" else reports / Path(name).name
        if path.exists() or name in hashes:
            files[name] = path
    for name, path in files.items():
        if not path.is_file() or file_sha256(path) != hashes.get(name):
            raise ValueError(f"report SHA256 mismatch for {name}")


def _selected_epoch(reports: Path, run_id: str, epochs: dict[int, Path]) -> int:
    result = reports.parent / "result.json"
    if result.exists():
        saved = json.loads(result.read_bytes())
        selected = saved.get("selected_epoch")
        if saved.get("run_id") != run_id or type(selected) is not int or selected not in epochs:
            raise ValueError("saved result does not match the run ID or available epochs")
        if "selected_validation" in saved:
            explicit = json.loads(epochs[selected].read_bytes())["validation"]["explicit"]
            if explicit != saved["selected_validation"]:
                raise ValueError("selected validation metrics differ from the saved result")
        return selected

    def score(epoch):
        validation = json.loads(epochs[epoch].read_bytes())["validation"]["explicit"]
        metrics = validation["exact_set_match"], validation["f1"]
        if any(type(value) not in (int, float) or not 0 <= value <= 1 for value in metrics):
            raise ValueError("invalid validation score in saved epoch metrics")
        return (*metrics, -epoch)

    return max(epochs, key=score)


def write_run_report(prepared: Path, reports: Path, manifest: dict, examples: list[dict],
                     selected_epoch: int, output: Path, lens_audit: Path | None = None) -> None:
    from .run_report import render_run_report

    if output.resolve().is_relative_to(prepared.resolve()) or output.exists() or output.is_symlink():
        raise ValueError("choose a new report path outside the prepared inputs")
    html = render_run_report(prepared, reports, manifest, examples, selected_epoch, lens_audit)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(html)


def regenerate_run_report(prepared: Path, reports: Path, output: Path, lens_audit: Path | None = None) -> dict:
    """Regenerate from saved metrics only. This never prepares, launches or re-scores a run."""
    from .run_report import epoch_files

    path = prepared / "manifest.json"
    manifest = json.loads(path.read_bytes())
    if manifest["run_id"] != manifest["recipe"]["run_id"]:
        raise ValueError("prepared run ID differs from the recipe")
    if not {"examples.json", "recipe.json", "prompt.json"} <= manifest["files_sha256"].keys():
        raise ValueError("the prepared report inputs must be hashed")
    if manifest.get("lens_catalog", {}).get("schema_version") == 1:
        examples = _historical_examples(prepared, manifest)
    else:
        manifest, examples = verify_prepared(path, manifest["code_commit"])
        if (uses_multilabel(manifest["recipe"]) and
                manifest["ontology_snapshot_sha256"] != manifest["multilabel_policy"]["ontology_snapshot_sha256"]):
            raise ValueError("prepared ontology snapshot differs from the output policy")
    epochs = epoch_files(reports)
    _verify_reports(prepared, reports, epochs)
    selected = _selected_epoch(reports, manifest["run_id"], epochs)
    write_run_report(prepared, reports, manifest, examples, selected, output, lens_audit)
    return {"status": "written", "output": str(output), "run_id": manifest["run_id"],
            "selected_epoch": selected, "source": "saved_metrics"}
