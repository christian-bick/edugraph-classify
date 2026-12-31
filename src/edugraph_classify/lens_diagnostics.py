"""Offline, release-masked diagnostics over saved predictions; no model execution.

These supplemental reports do not alter checkpoint selection or infer the truth
of unannotated labels. Question/solution slices are descriptive, not matched tasks.
"""

from __future__ import annotations

import math
from collections import Counter

from .contracts import LabelSet
from .evaluation import assess_prediction, label_pairs, lens_breakdown


def _indexed(records, context):
    identifiers = [row.get("id") for row in records]
    if any(not isinstance(value, str) or not value for value in identifiers) or len(set(identifiers)) != len(identifiers):
        raise ValueError(f"{context} requires unique nonempty IDs")
    return dict(zip(identifiers, records))


def _scores(predictions, catalog):
    """Reject partial, reordered or malformed probability columns, when supplied."""
    expected = sorted(catalog.eligible_labels)
    present = ["probabilities" in row or "label_order" in row for row in predictions]
    if any(present) and not all(present):
        raise ValueError("probability fields must cover every prediction or none")
    result = {}
    for row in predictions:
        if not ("probabilities" in row or "label_order" in row):
            result[row["id"]] = None
            continue
        values = row.get("probabilities")
        if (row.get("label_order") != expected or not isinstance(values, list) or len(values) != len(expected)
                or any(type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1
                       for value in values)):
            raise ValueError("probabilities require the sorted eligible vocabulary and finite values in [0, 1]")
        result[row["id"]] = dict(zip(expected, values))
    return result


def _gold(value, catalog):
    labels = LabelSet.from_mapping(value)
    pairs = [(field, name) for field, names in labels.to_mapping().items() for name in names]
    if len(set(pairs)) != len(pairs) or any(
            name not in catalog.eligible_labels or catalog.dimensions[name] != field for field, name in pairs):
        raise ValueError("gold labels must be unique and in their eligible ontology dimensions")
    return labels


def _rows(examples, predictions, catalog, lenses):
    selected, outputs = _indexed(examples, "examples"), _indexed(predictions, "predictions")
    if selected.keys() != outputs.keys():
        raise ValueError("diagnostics requires exactly one prediction for each selected example")
    scores = _scores(predictions, catalog)
    unlensed = catalog.eligible_labels - lenses.members
    rows = []
    for identifier, example in sorted(selected.items()):
        if type(example.get("solution")) is not bool:
            raise ValueError("examples require a boolean solution view")
        gold = label_pairs(_gold(example["gold"], catalog).to_mapping())
        parsed = assess_prediction(outputs[identifier]["text"], example["gold"], catalog, lenses,
                                   example.get("active_lenses"))
        active = parsed["active_lens_ids"]
        observed = unlensed | frozenset(name for lens in active for name in lenses.lenses[lens].members)
        rows.append({"id": identifier, "solution": example["solution"], "gold": gold,
                     "predicted": label_pairs(parsed["scored"]) if parsed["scored"] is not None else set(),
                     "valid": parsed["scored_valid"], "raw_valid": parsed["valid"],
                     "findings": parsed["scored_findings"], "raw_findings": parsed["findings"],
                     "active": active, "observed": observed,
                     "ignored": label_pairs(parsed["ignored_labels"]), "scores": scores[identifier]})
    return rows


def _metrics(rows, allowed=None):
    def select(pairs):
        return pairs if allowed is None else {pair for pair in pairs if pair[1] in allowed}

    pairs = [(select(row["gold"]), select(row["predicted"])) for row in rows]
    tp = sum(len(gold & predicted) for gold, predicted in pairs)
    fp = sum(len(predicted - gold) for gold, predicted in pairs)
    fn = sum(len(gold - predicted) for gold, predicted in pairs)
    exact = sum(row["valid"] and gold == predicted for row, (gold, predicted) in zip(rows, pairs))
    return {"n": len(rows), "exact": exact, "exact_set_match": exact / len(rows) if rows else None,
            "gold_labels": tp + fn, "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None}


def _views(rows, allowed=None):
    return {name: _metrics([row for row in rows if row["solution"] == value], allowed)
            for name, value in (("question", False), ("solution", True))}


def _grouped(pairs, lenses):
    groups = {}
    for dimension, name in sorted(pairs):
        groups.setdefault(lenses.lens_by_label.get(name, dimension), []).append(name)
    return dict(sorted(groups.items()))


def _example(row, lenses):
    missing, extra = row["gold"] - row["predicted"], row["predicted"] - row["gold"]
    groups = _grouped(missing | extra, lenses)
    relevant = {name for _, name in row["gold"] | row["predicted"] | row["ignored"]}
    return {"id": row["id"], "solution": row["solution"], "active_lenses": row["active"],
            "exact": row["valid"] and row["gold"] == row["predicted"],
            "scored_valid": row["valid"], "raw_valid": row["raw_valid"],
            "scored_findings": row["findings"], "raw_findings": row["raw_findings"],
            "missing_by_group": _grouped(missing, lenses), "extra_by_group": _grouped(extra, lenses),
            "range_only_error": row["valid"] and set(groups) == {"range"},
            "unscored_by_lens": _grouped(row["ignored"], lenses),
            "scores": {label: row["scores"][label] for label in sorted(relevant) if label in row["scores"]}
                      if row["scores"] is not None else None}


def _paired(current, previous, allowed=None):
    buckets = {key: [] for key in ("both_correct", "recovered", "regressed", "both_wrong")}
    for row, before in zip(current, previous):
        now_exact, was_exact = bool(_metrics([row], allowed)["exact"]), bool(_metrics([before], allowed)["exact"])
        status = ("both_correct" if was_exact else "recovered") if now_exact else ("regressed" if was_exact else "both_wrong")
        buckets[status].append(row["id"])
    return {"counts": {key: len(value) for key, value in buckets.items()}, "ids": buckets,
            "previous": _metrics(previous, allowed), "current": _metrics(current, allowed)}


def build_lens_diagnostics(examples, predictions, training, catalog, lens_catalog, previous_predictions=None):
    """Describe supplied cohorts without changing gold, predictions or their masks.

    ``previous_predictions`` must cover exactly the same examples. Probability
    arrays are optional, but supplied arrays must use every eligible ontology
    label in sorted order. Empty denominators are null, never invented success.
    """
    rows = _rows(examples, predictions, catalog, lens_catalog)
    train_gold = [_gold(row["gold"], catalog) for row in training]
    positive = Counter(name for gold in train_gold for _, name in label_pairs(gold.to_mapping()))
    train_active = Counter(lens for row, gold in zip(training, train_gold, strict=True)
                           for lens in lens_catalog.validate_active(gold, row.get("active_lenses")))
    per_label = {}
    for name in sorted(catalog.eligible_labels):
        lens = lens_catalog.lens_by_label.get(name)
        observed = train_active[lens] if lens else len(training)
        selected = [row for row in rows if name in row["observed"]]
        per_label[name] = {"dimension": catalog.dimensions[name], "lens": lens,
                           "train_positive": positive[name], "train_supervised_negative": observed - positive[name],
                           "train_unobserved": len(training) - observed, **_metrics(selected, {name}),
                           "per_view": _views(selected, {name})}
    per_lens, inactive = {}, {}
    for name, lens in sorted(lens_catalog.lenses.items()):
        selected = [row for row in rows if name in row["active"]]
        per_lens[name] = {**_metrics(selected, lens.members), "per_view": _views(selected, lens.members),
                          "train_active_images": train_active[name], "train_unobserved_images": len(training) - train_active[name]}
        counts = Counter(label for row in rows for _, label in row["ignored"] if label in lens.members)
        inactive[name] = {"correctness": "unassessed", "labels": sum(counts.values()),
                          "images": sum(any(label in lens.members for _, label in row["ignored"]) for row in rows),
                          "by_label": dict(sorted(counts.items()))}
    frequency_slices = {}
    for name, low, high in (("unseen", 0, 0), ("rare_1_4", 1, 4), ("5_19", 5, 19), ("20_plus", 20, math.inf)):
        allowed = {label for label in catalog.eligible_labels if low <= positive[label] <= high}
        selected = [row for row in rows if row["observed"] & allowed]
        frequency_slices[name] = {**_metrics(selected, allowed), "per_view": _views(selected, allowed)}
    range_rows = [row for row in rows if "range" in row["active"]]
    range_lens = lens_catalog.lenses.get("range")
    bounds = {}
    for name, prefix in (("lower", "NumbersLarger"), ("upper", "NumbersSmaller")):
        members = {label for label in range_lens.members if label.startswith(prefix)} if range_lens else set()
        selected = range_rows if members else []
        gold_present = [row for row in selected if any(label in members for _, label in row["gold"])]
        bounds[name] = {"members": sorted(members), "all_active": _metrics(selected, members),
                        "per_view": _views(selected, members), "gold_present": _metrics(gold_present, members),
                        "gold_present_per_view": _views(gold_present, members)}
    result = {"schema_version": 1, "lens_catalog": lens_catalog.identity,
              "lens_diagnostics": lens_breakdown(
                  ((r["active"], r["gold"], r["predicted"] | r["ignored"]) for r in rows), lens_catalog),
              "semantics": {"scoring": "Released active lenses and all unlensed labels are supervised.",
                            "undefined_metrics": "Null when their denominator is zero.",
                            "exact_validity": "Exact metrics require whole scored-output validity, matching official evaluation.",
                            "range_bounds": "Lower/upper decisions include absent bound labels within active range lenses; gold_present excludes those negatives.",
                            "views": "Descriptive solution flags; not a controlled comparison of identical tasks.",
                            "inactive_predictions": "Unassessed emissions, never correctness or applicability judgments."},
              "overall": _metrics(rows), "per_view": _views(rows), "per_lens": per_lens,
              "range_bounds": bounds, "per_label": per_label, "frequency_slices": frequency_slices,
              "inactive_predictions": {"correctness": "unassessed", "labels": sum(len(row["ignored"]) for row in rows),
                                       "images": sum(bool(row["ignored"]) for row in rows), "per_lens": inactive},
              "examples": [_example(row, lens_catalog) for row in rows], "comparison": None}
    if previous_predictions is not None:
        previous = _rows(examples, previous_predictions, catalog, lens_catalog)
        result["comparison"] = {"overall": _paired(rows, previous),
            "per_lens": {name: {**_paired([r for r in rows if name in r["active"]],
                                           [r for r in previous if name in r["active"]], lens.members),
                                "per_view": {view: _paired(
                                    [r for r in rows if name in r["active"] and r["solution"] == value],
                                    [r for r in previous if name in r["active"] and r["solution"] == value], lens.members)
                                    for view, value in (("question", False), ("solution", True))}}
                         for name, lens in sorted(lens_catalog.lenses.items())},
            "per_view": {name: _paired([r for r in rows if r["solution"] == value],
                                        [r for r in previous if r["solution"] == value])
                         for name, value in (("question", False), ("solution", True))},
            "confidence_changes": [{"id": row["id"], "labels": {
                label: {"previous": before["scores"][label], "current": row["scores"][label],
                        "delta": row["scores"][label] - before["scores"][label]}
                for label in sorted({label for _, label in row["gold"] | row["predicted"] | before["predicted"]
                                     | row["ignored"] | before["ignored"]} & catalog.eligible_labels)}}
                for row, before in zip(rows, previous) if row["scores"] is not None and before["scores"] is not None]}
    return result
