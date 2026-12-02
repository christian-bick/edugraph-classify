"""Offline selection diagnostics from immutable prepared inputs and saved outputs."""

from __future__ import annotations

import json
from pathlib import Path

from .dataset import file_sha256
from .label_lenses import load_prepared_lenses
from .learning_data import verify_prepared, write_json
from .multilabel import OutputPolicy, uses_multilabel
from .ontology import OntologyCatalog


def _selection_predictions(path: Path, examples: list[dict], policy: OutputPolicy) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    selected = {row["id"] for row in examples if row["split"] == "validation"}
    allowed = selected | {row["id"] for row in examples
                          if row["split"] == "train" and row.get("train_diagnostic")}
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("prediction report must be an array of records")
    ids = [row.get("id") for row in rows]
    if (any(not isinstance(value, str) for value in ids) or len(set(ids)) != len(ids)
            or not selected.issubset(ids) or not set(ids).issubset(allowed)):
        raise ValueError("predictions must cover selection exactly, with only declared training diagnostics as extras")
    for row in rows:
        if (row.get("label_order") != list(policy.labels)
                or row.get("output_policy_sha256") != policy.sha256):
            raise ValueError("prediction vocabulary or output policy differs from preparation")
        probabilities = row.get("probabilities")
        if not isinstance(probabilities, list):
            raise ValueError("saved predictions require probability arrays")
        if policy.decode(probabilities).to_json() != row.get("text"):
            raise ValueError("saved prediction text differs from fixed-threshold probabilities")
    return [row for row in rows if row["id"] in selected]


def diagnose_prepared(run: Path, predictions: Path, output: Path,
                      previous_predictions: Path | None = None) -> dict:
    """Recompute selection diagnostics without loading a model or changing run metrics.

    The historical training commit is verified as input provenance. This offline
    reporter deliberately need not be the code that performed training; it cannot
    authorize a launch or modify the source preparation.
    """
    from .lens_diagnostics import build_lens_diagnostics

    manifest_path = run / "manifest.json"
    header = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not uses_multilabel(header["recipe"]):
        raise ValueError("lens diagnostics require a prepared masked multilabel run")
    if header.get("cohort_counts", {}).get("final_validation", 0):
        raise ValueError("selection diagnostics require preparation with no final-assessment images")
    source_paths = {predictions.resolve(), manifest_path.resolve()}
    if previous_predictions is not None:
        source_paths.add(previous_predictions.resolve())
    destinations = (output, output.with_suffix(output.suffix + ".tmp"))
    if any(path.resolve().is_relative_to(run.resolve()) or path.resolve() in source_paths for path in destinations):
        raise ValueError("diagnostic output must not overwrite prepared inputs or raw predictions")
    manifest, examples = verify_prepared(manifest_path, header["code_commit"])
    if (any(row["split"] not in ("train", "validation") for row in examples)
            or not any(row["split"] == "validation" for row in examples)):
        raise ValueError("selection diagnostics require a nonempty selection cohort and no final assessment")
    ontology = OntologyCatalog.load(manifest["recipe"]["ontology_version"])
    lenses = load_prepared_lenses(run, manifest, ontology)
    policy = OutputPolicy.from_mapping(manifest["multilabel_policy"], ontology)
    current = _selection_predictions(predictions, examples, policy)
    previous = (_selection_predictions(previous_predictions, examples, policy)
                if previous_predictions is not None else None)
    report = build_lens_diagnostics(
        [row for row in examples if row["split"] == "validation"], current,
        [row for row in examples if row["split"] == "train"], ontology, lenses,
        previous_predictions=previous,
    )
    report["provenance"] = {
        "run_id": manifest["run_id"], "cohort": "selection_validation",
        "training_code_commit": manifest["code_commit"],
        "manifest_sha256": file_sha256(manifest_path),
        "examples_sha256": file_sha256(run / "examples.json"),
        "predictions_sha256": file_sha256(predictions),
        "previous_predictions_sha256": file_sha256(previous_predictions) if previous_predictions else None,
        "dataset": manifest["recipe"]["dataset"], "lens_catalog": lenses.identity,
        "output_policy_sha256": policy.sha256, "threshold": policy.threshold,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    return {"status": "written", "output": str(output), "provenance": report["provenance"],
            "overall": report["overall"], "per_view": report["per_view"]}
