"""Build a portable, offline review from saved evaluator outputs. No model or provider."""
from __future__ import annotations

import base64
import hashlib
import json
import re
from importlib.resources import files
from pathlib import Path

from .dataset import file_sha256
from .label_lenses import lens_catalog_pins
from .report_comparison import compare_lenses, load_lens_reference
from .report_details import cohort_details
from .report_rules import audit_predictions, report_evidence


def epoch_files(reports: Path) -> dict[int, Path]:
    """Continuations and dataset forks can start above epoch one."""
    result = {}
    for path in reports.glob("epoch-*-metrics.json"):
        match = re.fullmatch(r"epoch-([1-9]\d*)-metrics\.json", path.name)
        if not match or path.is_symlink():
            raise ValueError(f"invalid epoch metrics file {path.name}")
        result[int(match[1])] = path
    if not result:
        raise ValueError("report requires saved epoch metrics")
    return dict(sorted(result.items()))


def _families(prepared: Path, manifest: dict) -> dict[str, list[str]]:
    """Read the exact saved membership, including for historical gold-active reports."""
    pins = lens_catalog_pins(manifest["recipe"]["dataset"])
    if pins is None:
        return {}
    path = prepared / pins["path"]
    if not path.resolve().is_relative_to(prepared.resolve()) or file_sha256(path) != pins["sha256"]:
        raise ValueError("the report requires the pinned lens catalog")
    snapshot = json.loads(path.read_bytes())
    if snapshot["schema_version"] != manifest["lens_catalog"]["schema_version"]:
        raise ValueError("saved lens schema differs from the preparation")
    return {family["id"]: [iri.rsplit("/", 1)[-1] for iri in family["members"]]
            for family in snapshot["catalog"]["lenses"]}


def _metadata(manifest: dict, selected_epoch: int) -> dict:
    # Use an allowlist. Never embed the complete manifest, provider payload or tracking config.
    recipe = manifest["recipe"]
    dataset, model = recipe["dataset"], recipe["model"]
    training, execution = recipe["training"], recipe["execution"]
    return {
        "id": manifest["run_id"], "selected": selected_epoch, "commit": manifest["code_commit"],
        "model": model["id"], "revision": model["hf_revision"], "release": dataset["release"],
        "dataset": dataset["revision"], "repository": dataset["repository"],
        "ontology": recipe["ontology_version"], "snapshot": manifest["ontology_snapshot_sha256"],
        "schema": manifest.get("lens_catalog", {}).get("schema_version"),
        "catalog": dataset.get("lens_catalog", {}).get("sha256"),
        "supervision": dataset.get("lens_supervision", {}).get("sha256"),
        "threshold": recipe["evaluation"].get("threshold"),
        "counts": manifest["cohort_counts"], "full": recipe["selection"]["validation"] == "all",
        "gpu": execution["gpu_type"], "devices": execution["gpu_count"], "batch": training["batch_size"],
        "budget": manifest.get("estimated_run_cost_usd"), "method": training["method"],
        "examples": manifest["files_sha256"]["examples.json"], "lock": manifest["uv_lock_sha256"],
        "prompt": manifest["files_sha256"]["prompt.json"], "runtime": manifest["runtime_versions"],
    }


def _metrics(path: Path, key: str, manifest: dict) -> dict:
    document = json.loads(path.read_bytes())
    if key not in document or document[key].get("lens_catalog") != manifest.get("lens_catalog"):
        raise ValueError(f"{path.name} cohort or lens identity differs from preparation")
    return document[key]


def _summary(metrics: dict) -> dict:
    fields = {"explicit", "canonical", "label_macro_f1", "invalid_output_rate", "per_dimension",
              "per_view", "training_frequency_slices", "latency_seconds", "usage"}
    if "lens_catalog" in metrics:
        fields.update(("scored_invalid_output_rate", "unmasked"))
    if not fields <= metrics.keys():
        raise ValueError("the saved metrics lack required evaluation summaries")
    return {key: metrics[key] for key in fields}


def _report_data(prepared: Path, reports: Path, manifest: dict, examples: list[dict],
                 selected_epoch: int, lens_audit: Path | None) -> dict:
    paths = epoch_files(reports)
    if selected_epoch not in paths:
        raise ValueError("selected epoch is missing from the saved reports")
    families = _families(prepared, manifest)
    train = [row for row in examples if row["split"] == "train"]
    validation = [row for row in examples if row["split"] == "validation"]
    final = [row for row in examples if row["split"] == "final_validation"]
    if not validation or any(len(rows) != manifest["cohort_counts"][split] for split, rows in (
            ("validation", validation), ("train", train), ("final_validation", final))):
        raise ValueError("prepared cohort counts differ from the saved examples")

    evidence = report_evidence(prepared, manifest, examples, families, lens_audit)
    reference = load_lens_reference(prepared, manifest, evidence, examples)
    run = _metadata(manifest, selected_epoch)
    if evidence:
        run["audit"] = {**evidence["meta"], "members": evidence["members"]}

    phases = []

    def append_phase(epoch, path, key, cohort, previous=None):
        current = _metrics(path, key, manifest)
        details = cohort_details(current, cohort, train, families, previous)
        if evidence:
            details["audit"] = audit_predictions(details, evidence, current)
        if reference and key == "validation":
            details["comparison"] = compare_lenses(reference, evidence, current)
        phases.append({"epoch": epoch, "sha": file_sha256(path), **_summary(current), **details})
        return current

    previous = None
    for epoch, path in paths.items():
        previous = append_phase(epoch, path, "validation", validation, previous)

    # A final assessment is never part of the selection curve or a paired epoch comparison.
    final_path = reports / "final-metrics.json"
    if bool(final) != final_path.exists():
        raise ValueError("final assessment and prepared cohort must agree")
    if final:
        append_phase("final", final_path, "final_validation", final)

    baseline = reports / "baseline-metrics.json"
    reference = None
    if baseline.is_file():
        # The untrained head can emit hundreds of labels per image. Keep the summary only.
        initial = _metrics(baseline, "validation", manifest)
        reference = _summary(initial)
        if (reference["explicit"]["n"] != len(validation) or
                sorted(a["id"] for a in initial["assessments"]) != sorted(r["id"] for r in validation)):
            raise ValueError("baseline cohort differs from selection")
    return {"run": run, "phases": phases, "baseline": reference}


def render_run_report(prepared: Path, reports: Path, manifest: dict, examples: list[dict],
                      selected_epoch: int, lens_audit: Path | None = None) -> str:
    """Return one deterministic file with local charts and no network dependencies."""
    data = _report_data(prepared, reports, manifest, examples, selected_epoch, lens_audit)
    payload = json.dumps(data, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)
    # A JSON script element is raw text until the HTML parser sees an end tag.
    payload = payload.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    assets = files("edugraph_classify").joinpath("report_assets")
    template = assets.joinpath("report.html").read_text(encoding="utf-8")
    style = assets.joinpath("report.css").read_text(encoding="utf-8")
    script = "\n".join(assets.joinpath(name).read_text(encoding="utf-8")
                       for name in ("report.js", "rules.js"))
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    return (template.replace("{{script_hash}}", digest).replace("{{style}}", style)
            .replace("{{script}}", script).replace("{{data}}", payload))
