"""Compare saved checkpoints on the same validation renderings and target lens policy."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .dataset import file_sha256
from .label_lenses import _object, _strings, _text, _unique_object
from .lens_audit import load_lens_audit
from .report_details import cohort_details
from .report_rules import AUDIT_FILE, audit_predictions
from .run_report_io import _historical_examples, _selected_epoch, _verify_reports

REFERENCE_FILE = "lens-reference.json"
_DENOMINATORS = ("gold", "annotated_decisions", "empty_decisions", "opportunities")


def _encode(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _views(examples: list[dict], evidence: dict) -> dict[str, str]:
    """Bind the target filename and supervision even if the historical filename changed."""
    views = {}
    for ex in examples:
        key = ex["id"]
        row = evidence["rows"].get(key)
        if ex["split"] != "validation" or row is None:
            continue
        # 'changed' compares the old and new annotations and differs between runs.
        identity = [ex["image_sha256"], ex["solution"], row["file_name"],
                    row["gold"], row["active"], row["required"]]
        digest = hashlib.sha256(_encode(identity)).hexdigest()
        if digest in views:
            raise ValueError("duplicate validation view in lens comparison")
        views[digest] = key
    return views


def _policy(evidence: dict) -> str:
    # Staging rewrites the audit file and may reorder rows. Bind its semantic inputs.
    pins = {k: v for k, v in evidence["meta"].items() if k != "sha256"}
    return hashlib.sha256(_encode([pins, evidence["members"]])).hexdigest()


def _aggregate(ids: list[str], evidence: dict, metrics: dict) -> dict:
    wanted = set(ids)
    if sorted(row["id"] for row in metrics["assessments"] if row["id"] in wanted) != sorted(ids):
        raise ValueError("lens comparison needs exactly one assessment per matched image")
    return audit_predictions({"cases": [{"id": key} for key in ids]}, evidence, metrics)


def write_lens_reference(prepared: Path, reports: Path, audit: Path, root: Path) -> Path:
    """Freeze aggregate counts from a verified schema 1 report under the new audit."""
    manifest = json.loads((prepared / "manifest.json").read_bytes())
    if (manifest["lens_catalog"]["schema_version"] != 1
            or manifest["run_id"] != manifest["recipe"]["run_id"]
            or not (reports.parent / "report-sha256.json").is_file()):
        raise ValueError("lens reference requires a historical run and report hash receipt")
    examples = _historical_examples(prepared, manifest)
    epochs = {int(p.name.split("-")[1]): p for p in reports.glob("epoch-*-metrics.json")}
    _verify_reports(prepared, reports, epochs)
    epoch = _selected_epoch(reports, manifest["run_id"], epochs)
    metrics = json.loads(epochs[epoch].read_bytes())["validation"]
    if metrics["lens_catalog"] != manifest["lens_catalog"]:
        raise ValueError("lens reference catalog differs from saved metrics")
    catalog = json.loads((prepared / manifest["lens_catalog"]["path"]).read_bytes())
    families = {item["id"]: [iri.rsplit("/", 1)[-1] for iri in item["members"]]
                for item in catalog["catalog"]["lenses"]}
    cohort_details(metrics, [ex for ex in examples if ex["split"] == "validation"], [], families)
    evidence = load_lens_audit(audit, manifest, examples, families)
    views = _views(examples, evidence)
    if not views:
        raise ValueError("no shared validation images for lens reference")
    counts = _aggregate(list(views.values()), evidence, metrics)
    reference = {"version": 1, "run_id": manifest["run_id"], "epoch": epoch,
                 "manifest_sha256": file_sha256(prepared / "manifest.json"),
                 "metrics_sha256": file_sha256(epochs[epoch]), "policy": _policy(evidence),
                 "views": sorted(views), "changed": counts["changed"], "before": counts["per_lens"]}
    target = root / "data" / "lens-reference" / (evidence["meta"]["supervision_sha256"] + ".json")
    target.parent.mkdir(parents=True, exist_ok=True)
    content = _encode(reference)
    if target.exists():
        if target.read_bytes() != content:
            raise ValueError("a different lens reference exists for this supervision release")
    else:
        with target.open("xb") as stream:
            stream.write(content)
    return target


def stage_lens_reference(root: Path, run: Path, manifest: dict) -> None:
    """A sampled or reserved cohort cannot replace the complete paired cohort."""
    recipe = manifest["recipe"]
    if AUDIT_FILE not in manifest["files_sha256"] or recipe["selection"]["validation"] != "all":
        return
    digest = recipe["dataset"]["lens_supervision"]["sha256"]
    source = root / "data" / "lens-reference" / f"{digest}.json"
    if source.is_file():
        target = run / REFERENCE_FILE
        target.write_bytes(source.read_bytes())
        manifest["files_sha256"][REFERENCE_FILE] = file_sha256(target)


def load_lens_reference(prepared: Path, manifest: dict, evidence: dict | None,
                        examples: list[dict]) -> dict | None:
    digest = manifest["files_sha256"].get(REFERENCE_FILE)
    if digest is None:
        return None
    path = prepared / REFERENCE_FILE
    if path.is_symlink() or file_sha256(path) != digest:
        raise ValueError("prepared lens reference hash mismatch")
    ref = json.loads(path.read_bytes(), object_pairs_hook=_unique_object)
    _object(ref, {"version", "run_id", "epoch", "manifest_sha256", "metrics_sha256",
                  "policy", "views", "changed", "before"}, "lens reference")
    if not evidence or ref["policy"] != _policy(evidence):
        raise ValueError("lens reference requires the matching rule audit")
    _text(ref["run_id"], "reference run ID", r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
    for key in ("manifest_sha256", "metrics_sha256"):
        _text(ref[key], key, r"[a-f0-9]{64}")
    views = _views(examples, evidence)
    cohort = _strings(ref["views"], "lens reference views")
    if not set(cohort) <= views.keys():
        raise ValueError("lens reference cohort differs from prepared validation images")
    if (type(ref["version"]) is not int or ref["version"] != 1
            or type(ref["epoch"]) is not int or ref["epoch"] < 1
            or type(ref["changed"]) is not int or not 0 <= ref["changed"] <= len(cohort)):
        raise ValueError("invalid lens reference version, epoch or change count")
    return {**ref, "ids": [views[view] for view in cohort]}


def compare_lenses(reference: dict, evidence: dict, metrics: dict) -> dict:
    """Use only the original matched views. Never re-score or modify the primary evaluation."""
    result = _aggregate(reference["ids"], evidence, metrics)
    before, after = reference["before"], result["per_lens"]
    _object(before, set(after), "reference lens families")
    for lens, current in after.items():
        saved = _object(before[lens], set(current), "reference lens counts")
        if (any(type(n) is not int or n < 0 for n in saved.values())
                or any(saved[key] != current[key] for key in _DENOMINATORS)
                or saved["tp"] > saved["gold"]
                or saved["hits"] > min(saved["opportunities"], saved["outside"])
                or saved["empty_hits"] > min(saved["empty_decisions"], saved["rejected"])
                or saved["outside"] + saved["backed"] != saved["inactive"]):
            raise ValueError("lens reference counts disagree with the matched cohort")
    return {key: reference[key] for key in ("run_id", "epoch", "changed", "before",
                                             "manifest_sha256", "metrics_sha256")} | {
        "after": after, "matched": result["matched"]}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "reports", "audit"):
        parser.add_argument(name, type=Path)
    options = parser.parse_args(argv)
    print(write_lens_reference(options.prepared, options.reports, options.audit, Path.cwd()))


if __name__ == "__main__":
    main()
