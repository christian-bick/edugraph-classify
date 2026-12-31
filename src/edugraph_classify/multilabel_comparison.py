"""Replay all official validation rows against native and preconverted GGUF heads."""

from __future__ import annotations

import json
import math
from pathlib import Path

from .benchmark_comparison import _paired
from .contracts import LabelSet
from .dataset import file_sha256
from .evaluation import evaluate
from .label_lenses import load_prepared_lenses
from .learning_data import verify_prepared
from .lens_diagnostics import build_lens_diagnostics
from .multilabel import OutputPolicy, uses_multilabel
from .ontology import OntologyCatalog


def _records(path: Path, native: bool):
    if native:
        # The training worker saved a single JSON array before the GGUF replay.
        rows = json.loads(path.read_bytes())
        if not isinstance(rows, list):
            raise ValueError("native predictions must be an array")
        yield from rows
    else:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)


def _predictions(path, native, examples, policy):
    expected = {example["id"]: example for example in examples}
    order, digest = list(policy.labels), policy.sha256
    indexed = {}
    for row in _records(path, native):
        key = row.get("id") if isinstance(row, dict) else None
        if not isinstance(key, str) or key not in expected or key in indexed:
            raise ValueError("predictions must have unique official validation IDs")
        example = expected[key]
        # Native training output only carried the ID. A supplied hash always binds.
        if (not native or "image_sha256" in row) and row.get("image_sha256") != example["image_sha256"]:
            raise ValueError(f"prediction image hash differs for {key}")
        if row.get("output_policy_sha256") != digest or row.get("label_order") != order:
            raise ValueError(f"output policy or label order differs for {key}")
        scores = row.get("probabilities")
        if not isinstance(scores, list) or policy.decode(scores).to_json() != row.get("text"):
            raise ValueError(f"prediction text differs from fixed-threshold probabilities for {key}")
        latency, usage = row.get("latency_seconds"), row.get("usage")
        if (type(latency) not in (int, float) or not math.isfinite(latency) or latency < 0
                or usage != {"prompt_tokens": example["prompt_tokens"], "completion_tokens": 0}
                or any(type(value) is not int for value in usage.values())):
            raise ValueError(f"invalid latency or token counts for {key}")
        row["label_order"] = order  # Share the verified vocabulary across all rows.
        indexed[key] = row
    if indexed.keys() != expected.keys():
        raise ValueError("predictions must cover every official validation ID")
    return [indexed[key] for key in expected]


def _probability_shift(before, after, masks, policy):
    """Report movement on each side of the gold supervision boundary."""
    result = {}
    for assessed, name in ((True, "assessed"), (False, "unassessed")):
        total = maximum = 0.0
        count = added = dropped = changed_images = 0
        for previous, current, mask in zip(before, after, masks, strict=True):
            changed = False
            for old, new, visible in zip(previous["probabilities"], current["probabilities"], mask, strict=True):
                if visible != assessed:
                    continue
                count += 1
                delta = abs(new - old)
                total += delta
                maximum = max(maximum, delta)
                if old < policy.threshold <= new:
                    added += 1
                    changed = True
                elif new < policy.threshold <= old:
                    dropped += 1
                    changed = True
            changed_images += changed
        result[name] = {"decisions": count, "mean_absolute_change": total / count if count else None,
                        "max_absolute_change": maximum if count else None, "changed_images": changed_images,
                        "added_predictions": added, "dropped_predictions": dropped}
    return result


def compare_multilabel(prepared: Path, native_predictions: Path, bf16_predictions: Path,
                       q4_predictions: Path) -> dict:
    """Compare verified native JSON and two GGUF JSONL exports on the full split.

    The caller verifies the artifact digests against their external receipts.
    Training gold supplies the frequency reference. Only validation is scored.
    """
    path = prepared / "manifest.json"
    header = json.loads(path.read_bytes())
    selection = header["recipe"].get("selection", {})
    if (not uses_multilabel(header["recipe"]) or selection.get("train") != "all"
            or selection.get("validation") != "all" or selection.get("train_diagnostic")):
        raise ValueError("comparison requires full multilabel train and validation splits without probes")
    manifest, examples = verify_prepared(path, header["code_commit"])
    catalog = OntologyCatalog.load(manifest["recipe"]["ontology_version"])
    lenses = load_prepared_lenses(prepared, manifest, catalog)
    policy = OutputPolicy.from_mapping(manifest["multilabel_policy"], catalog)
    if any(row["image_sha256"] != manifest["files_sha256"].get(row["image_path"]) for row in examples):
        raise ValueError("prepared image hashes differ from the manifest")
    train = [row for row in examples if row["split"] == "train"]
    validation = [row for row in examples if row["split"] == "validation"]
    masks = [lenses.supervision_mask(LabelSet.from_mapping(row["gold"]), policy.labels, row["active_lenses"])
             for row in validation]
    paths = {"native": native_predictions, "BF16": bf16_predictions, "Q4_K_M": q4_predictions}
    rows = {name: _predictions(file, name == "native", validation, policy) for name, file in paths.items()}
    routes, pairs = {}, {}
    for name, predictions in rows.items():
        metrics = evaluate(validation, predictions, train, catalog, lenses)
        diagnostics = build_lens_diagnostics(validation, predictions, train, catalog, lenses)
        metrics.update(exact_count=diagnostics["overall"]["exact"],
                       invalid_count=sum(not r["valid"] for r in metrics["assessments"]),
                       per_label=diagnostics["per_label"], per_lens=diagnostics["per_lens"],
                       inactive_predictions=diagnostics["inactive_predictions"])
        routes[name] = metrics
    for previous, current in (("native", "BF16"), ("native", "Q4_K_M"), ("BF16", "Q4_K_M")):
        before, after = rows[previous], rows[current]
        pairs[f"{previous}_to_{current}"] = {
            **_paired(validation, before, after, catalog, lenses),
            "probability_shift": _probability_shift(before, after, masks, policy),
        }
    provenance = {
        "training_run": manifest["run_id"], "training_code_commit": manifest["code_commit"],
        "manifest_sha256": file_sha256(path), "dataset": manifest["recipe"]["dataset"],
        "cohort_counts": manifest["cohort_counts"], "lens_catalog": lenses.identity,
        "output_policy_sha256": policy.sha256, "threshold": policy.threshold,
        "predictions_sha256": {name: file_sha256(file) for name, file in paths.items()},
    }
    return {"provenance": provenance, "routes": routes, "pairs": pairs}
