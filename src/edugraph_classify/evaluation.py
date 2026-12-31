"""Deterministic explicit-label evaluation; no repair or ontology closure."""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter
from typing import TYPE_CHECKING

from .contracts import ContractError, LabelSet, canonicalize_structure
from .ontology import OntologyCatalog

if TYPE_CHECKING:
    from .label_lenses import LensCatalog

DIMENSIONS = ("areas", "scopes", "abilities")


def _prediction_structure(text: str) -> LabelSet | None:
    try:
        payload = json.loads(text)
        if not isinstance(payload, dict) or any(not isinstance(v, list) for v in payload.values()):
            raise ContractError("prediction must be a dimension object with arrays")
        return LabelSet.from_mapping(payload)
    except (ValueError, TypeError):
        return None


def _assess_structure(parsed: LabelSet | None, catalog: OntologyCatalog) -> dict:
    if parsed is None:
        return {"valid": False, "canonical_valid": False, "canonical": None, "findings": ["invalid_json_or_schema"]}
    canonical = canonicalize_structure(parsed)
    invalid = [name for field in DIMENSIONS for name in getattr(parsed, field)
               if name not in catalog.eligible_labels or catalog.dimensions.get(name) != field]
    duplicates = any(len(set(getattr(parsed, f))) != len(getattr(parsed, f)) for f in DIMENSIONS)
    return {
        "valid": not invalid and not duplicates,
        "canonical_valid": not invalid,
        "canonical": canonical.labels.to_mapping(),
        "findings": [*canonical.findings, *[f"invalid_label:{v}" for v in invalid]],
    }


def parse_prediction(text: str, catalog: OntologyCatalog) -> dict:
    """Keep raw validity separate from sorted/deduplicated structural output."""
    return _assess_structure(_prediction_structure(text), catalog)


def assess_prediction(text: str, gold: dict, catalog: OntologyCatalog,
                      lens_catalog: LensCatalog | None = None, active_lenses: list[str] | None = None) -> dict:
    """Score only release-supervised families, retaining every raw prediction diagnostic.

    Family-local errors are judged after masking: inactive duplicate or misplaced
    family members cannot invalidate the scored result. Unknown labels, unlensed
    labels and global JSON/schema errors are never hidden by the mask.
    """
    structure = _prediction_structure(text)
    raw = _assess_structure(structure, catalog)
    if lens_catalog is None:
        return raw
    active = lens_catalog.validate_active(LabelSet.from_mapping(gold), active_lenses)
    active_set = set(active)
    ignored = {field: [] for field in DIMENSIONS}
    scored_structure = None
    if structure is not None:
        retained = {field: [] for field in DIMENSIONS}
        for field in DIMENSIONS:
            for name in getattr(structure, field):
                family = lens_catalog.lens_by_label.get(name)
                destination = ignored if family is not None and family not in active_set else retained
                destination[field].append(name)
        # Preserve occurrences and dimension placement until scored validation.
        scored_structure = LabelSet.from_mapping(retained)
    scored = _assess_structure(scored_structure, catalog)
    return {
        **raw, "raw_text": text, "active_lens_ids": list(active),
        "scored": scored["canonical"], "scored_valid": scored["valid"],
        "scored_canonical_valid": scored["canonical_valid"],
        "scored_findings": scored["findings"],
        "ignored_labels": canonicalize_structure(LabelSet.from_mapping(ignored)).labels.to_mapping(),
    }


def prediction_is_exact(assessment: dict, gold: dict) -> bool:
    """Use the same scored view for metrics and paired route comparisons."""
    labels = assessment.get("scored", assessment["canonical"])
    valid = assessment.get("scored_valid", assessment["valid"])
    return bool(valid and labels is not None and label_pairs(labels) == label_pairs(gold))


def label_pairs(labels: dict) -> set[tuple[str, str]]:
    return {(field, label) for field in DIMENSIONS for label in labels[field]}


def counts_metrics(tp: int, fp: int, fn: int) -> dict:
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "tp": tp, "fp": fp, "fn": fn,
    }


def _metrics(rows: list[dict], dimension: str | None = None, allowed: set | None = None) -> dict:
    tp = fp = fn = exact = 0
    per_example = []
    for row in rows:
        gold, prediction = row["gold_pairs"], row["pred_pairs"]
        if dimension:
            gold = {v for v in gold if v[0] == dimension}
            prediction = {v for v in prediction if v[0] == dimension}
        if allowed is not None:
            gold, prediction = gold & allowed, prediction & allowed
        a, b, c = len(gold & prediction), len(prediction - gold), len(gold - prediction)
        tp += a
        fp += b
        fn += c
        exact += row["valid"] and gold == prediction
        per_example.append(counts_metrics(a, b, c)["f1"])
    return {"n": len(rows), "exact_set_match": exact / len(rows) if rows else None,
            "example_mean_f1": statistics.mean(per_example) if rows else None,
            **counts_metrics(tp, fp, fn)}


def lens_breakdown(records, catalog):
    """Count image-family decisions separately from individual dimension-label pairs."""
    totals = Counter()
    families = {name: Counter() for name in sorted(catalog.lenses)}
    for active, gold, predictions in records:
        for name, counts in families.items():
            members = catalog.lenses[name].members
            expected = {pair for pair in gold if pair[1] in members}
            emitted = {pair for pair in predictions if pair[1] in members}
            if name not in active:
                counts["inactive"] += 1
                counts["inactive_hits"] += bool(emitted)
                counts["unassessed"] += len(emitted)
            elif expected:
                counts["annotated"] += 1
                counts["gold"] += len(expected)
                counts["tp"] += len(expected & emitted)
            else:
                counts["empty"] += 1
                counts["empty_hits"] += bool(emitted)
                counts["fp"] += len(emitted)

    def summary(c):
        return {
            "active_empty": {"decisions": c["empty"], "with_predictions": c["empty_hits"],
                             "false_positive_labels": c["fp"],
                             "prediction_rate": c["empty_hits"] / c["empty"] if c["empty"] else None},
            "annotated": {"decisions": c["annotated"], "gold_labels": c["gold"], "true_positives": c["tp"],
                          "recall": c["tp"] / c["gold"] if c["gold"] else None},
            "inactive": {"decisions": c["inactive"], "with_predictions": c["inactive_hits"],
                         "unassessed_labels": c["unassessed"],
                         "prediction_rate": c["inactive_hits"] / c["inactive"] if c["inactive"] else None},
        }

    for counts in families.values():
        totals.update(counts)
    return {"overall": summary(totals), "per_lens": {name: summary(c) for name, c in families.items()}}


def evaluate(examples: list[dict], predictions: list[dict], training: list[dict], catalog: OntologyCatalog,
             lens_catalog: LensCatalog | None = None) -> dict:
    expected = [row["id"] for row in examples]
    actual = [row["id"] for row in predictions]
    if len(set(expected)) != len(expected) or len(set(actual)) != len(actual) or set(expected) != set(actual):
        raise ValueError("evaluation requires exactly one prediction for each selected example")
    by_id = {row["id"]: row for row in predictions}
    rows, canonical_rows, assessments, raw_rows, raw_canonical_rows = [], [], [], [], []
    for example in examples:
        result = by_id[example["id"]]
        parsed = assess_prediction(result["text"], example["gold"], catalog, lens_catalog, example.get("active_lenses"))
        pairs = label_pairs(parsed["canonical"]) if parsed["canonical"] else set()
        # Unknown/misdimensioned labels remain false positives; unparseable JSON
        # supplies no usable labels and misses every gold label.
        row = {"valid": parsed["valid"], "gold_pairs": label_pairs(example["gold"]),
               "pred_pairs": pairs, "solution": example["solution"]}
        raw_rows.append(row)
        raw_canonical_rows.append({**row, "valid": parsed["canonical_valid"]})
        if lens_catalog is not None:
            row = {**row, "valid": parsed["scored_valid"],
                   "pred_pairs": label_pairs(parsed["scored"]) if parsed["scored"] is not None else set()}
        rows.append(row)
        canonical_rows.append({**row, "valid": parsed.get("scored_canonical_valid", parsed["canonical_valid"])})
        assessments.append({"id": example["id"], **parsed})
    frequencies = Counter(pair for example in training for pair in label_pairs(example["gold"]))
    vocabulary = {(catalog.dimensions[name], name) for name in catalog.eligible_labels}
    slices = {"unseen": {v for v in vocabulary if frequencies[v] == 0},
              "rare_1_4": {v for v in vocabulary if 1 <= frequencies[v] <= 4},
              "common_5_plus": {v for v in vocabulary if frequencies[v] >= 5}}
    latencies = sorted(float(p["latency_seconds"]) for p in predictions)
    label_metrics = [_metrics(rows, allowed={v}) for v in vocabulary
                     if any(v in row["gold_pairs"] or v in row["pred_pairs"] for row in rows)]
    report = {
        "explicit": _metrics(rows), "canonical": _metrics(canonical_rows),
        "label_macro_f1": statistics.mean(v["f1"] for v in label_metrics) if label_metrics else 0.0,
        "invalid_output_rate": sum(not r["valid"] for r in raw_rows) / len(raw_rows) if raw_rows else None,
        "per_dimension": {field: _metrics(rows, field) for field in DIMENSIONS},
        "per_view": {name: _metrics([r for r in rows if r["solution"] == flag])
                     for name, flag in (("question", False), ("solution", True))},
        "training_frequency_slices": {name: _metrics(rows, allowed=labels) for name, labels in slices.items()},
        "latency_seconds": {"median": statistics.median(latencies) if latencies else None,
                            "p95": latencies[math.ceil(len(latencies) * .95) - 1] if latencies else None},
        "usage": {key: sum(p.get("usage", {}).get(key, 0) for p in predictions)
                  for key in ("prompt_tokens", "completion_tokens")},
        "assessments": assessments,
    }
    if lens_catalog is not None:
        report.update({
            "lens_catalog": lens_catalog.identity,
            "lens_diagnostics": lens_breakdown(
                ((a["active_lens_ids"], r["gold_pairs"], r["pred_pairs"])
                 for a, r in zip(assessments, raw_rows, strict=True)), lens_catalog),
            "scored_invalid_output_rate": sum(not r["valid"] for r in rows) / len(rows) if rows else None,
            "unmasked": {"explicit": _metrics(raw_rows), "canonical": _metrics(raw_canonical_rows)},
            "active_lens_counts": {lens_id: sum(lens_id in row["active_lens_ids"] for row in assessments)
                                   for lens_id in sorted(lens_catalog.lenses)},
        })
    return report
