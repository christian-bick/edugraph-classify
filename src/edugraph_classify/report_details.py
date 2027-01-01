"""Reconcile saved evaluations with prepared gold before exposing report filters."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from types import SimpleNamespace

from .contracts import LabelSet
from .evaluation import counts_metrics, label_pairs, lens_breakdown

Pair = tuple[str, str]


@dataclass(slots=True)
class _Case:
    id: str
    solution: bool
    active: list[str]
    gold: set[Pair]
    scored: set[Pair]
    ignored: set[Pair]
    valid: bool
    raw_valid: bool
    findings: list[str]

    @property
    def exact(self):
        return self.valid and self.gold == self.scored


def _pairs(value):
    if not isinstance(value, dict):
        raise ValueError("expected dimension arrays in the saved evaluation")
    return label_pairs(LabelSet.from_mapping(value).to_mapping())


def _index(rows):
    result = {}
    for row in rows:
        key = row.get("id") if isinstance(row, dict) else None
        if not isinstance(key, str) or not key or key in result:
            raise ValueError("each cohort row needs a unique nonempty ID")
        result[key] = row
    return result


def _active_lenses(example, saved, gold, membership, legacy):
    active = saved.get("active_lens_ids")
    if not isinstance(active, list) or not all(isinstance(name, str) for name in active):
        raise ValueError(f"missing or invalid active lenses for {example['id']}")
    supplied = {membership[name] for _, name in gold if name in membership}
    # Schema 1 only recorded gold-active families. Never infer an absent
    # assessment mask or turn a legacy negative into an active-empty decision.
    prepared = example.get("active_lenses", active if legacy else None)
    if (active != prepared or active != sorted(set(active))
            or not supplied <= set(active) <= set(membership.values())
            or (legacy and set(active) != supplied)):
        raise ValueError(f"active lenses disagree with saved supervision for {example['id']}")
    return active


def _case(example, saved, membership, legacy):
    if not {"canonical", "valid", "findings"} <= saved.keys():
        raise ValueError(f"incomplete assessment for {example['id']}")
    gold = _pairs(example["gold"])
    raw = _pairs(saved["canonical"]) if saved["canonical"] is not None else set()
    active, ignored = [], set()
    raw_valid = valid = saved["valid"]
    if membership:
        active = _active_lenses(example, saved, gold, membership, legacy)
        if not {"scored_valid", "scored", "ignored_labels"} <= saved.keys():
            raise ValueError(f"incomplete masked assessment for {example['id']}")
        ignored = {pair for pair in raw if pair[1] in membership and membership[pair[1]] not in active}
        valid = saved["scored_valid"]
        if ((saved["scored"] is None) != (saved["canonical"] is None)
                or (saved["scored"] is not None and _pairs(saved["scored"]) != raw - ignored)
                or _pairs(saved["ignored_labels"]) != ignored):
            raise ValueError(f"saved scored or ignored labels disagree with the mask for {example['id']}")
    elif "scored" in saved or "active_lens_ids" in saved or example.get("active_lenses"):
        raise ValueError("a masked assessment needs its lens catalog")
    if (type(valid) is not bool or type(raw_valid) is not bool or type(example["solution"]) is not bool
            or (saved["canonical"] is None and (raw_valid or valid))):
        raise ValueError(f"invalid view or validity flags for {example['id']}")
    return _Case(example["id"], example["solution"], active, gold, raw - ignored, ignored,
                 valid, raw_valid, saved["findings"])


def _verify_summary(metrics, decisions):
    n = exact = tp = fp = fn = 0
    for valid, gold, predicted in decisions:
        n += 1
        exact += valid and gold == predicted
        tp += len(gold & predicted)
        fp += len(predicted - gold)
        fn += len(gold - predicted)
    expected = {"n": n, "exact_set_match": exact / n if n else None, **counts_metrics(tp, fp, fn)}
    if not expected.items() <= metrics["explicit"].items():
        raise ValueError("saved assessments disagree with the explicit cohort summary")


def _checked_cases(metrics, examples, membership):
    saved = _index(metrics["assessments"])
    if saved.keys() != examples.keys():
        raise ValueError("assessment IDs must cover the selected cohort exactly")
    if bool(membership) != ("lens_catalog" in metrics):
        raise ValueError("lens catalog differs from the saved evaluation")
    legacy = metrics.get("lens_catalog", {}).get("schema_version") == 1
    rows = [_case(example, saved[key], membership, legacy) for key, example in examples.items()]
    _verify_summary(metrics, ((r.valid, r.gold, r.scored) for r in rows))
    if "unmasked" in metrics:
        _verify_summary(metrics["unmasked"], ((r.raw_valid, r.gold, r.scored | r.ignored) for r in rows))
    for key, attr in (("invalid_output_rate", "raw_valid"), ("scored_invalid_output_rate", "valid")):
        invalid = sum(not getattr(r, attr) for r in rows) / len(rows) if rows else None
        if key in metrics and metrics[key] != invalid:
            raise ValueError(f"saved assessments disagree with {key}")
    if "active_lens_counts" in metrics:
        counts = Counter(name for row in rows for name in row.active)
        if metrics["active_lens_counts"] != {name: counts[name] for name in set(membership.values())}:
            raise ValueError("saved active lens counts disagree with the cohort")
    return rows


def _display_case(row, names, previous):
    def labels(pairs):
        return sorted(names[pair] for pair in pairs)

    change = "unpaired"
    if row.id in previous:
        change = "stable" if previous[row.id] == row.exact else ("recovered" if row.exact else "regressed")
    return {"id": row.id, "solution": row.solution, "active": row.active, "gold": labels(row.gold),
            "extra": labels(row.scored - row.gold), "missed": labels(row.gold - row.scored),
            "ignored": labels(row.ignored), "valid": row.valid, "raw_valid": row.raw_valid,
            "exact": row.exact, "findings": row.findings, "change": change}


def cohort_details(metrics: dict, examples: list[dict], training: list[dict], families: dict[str, list[str]],
                   previous: dict | None = None) -> dict:
    """Build paired case, label and lens views without loading a different ontology."""
    examples_by_id = _index(examples)
    membership = {name: lens for lens, names in families.items() for name in names}
    if len(membership) != sum(map(len, families.values())) or any(not names for names in families.values()):
        raise ValueError("lens families must be nonempty and disjoint")
    rows = _checked_cases(metrics, examples_by_id, membership)
    prior = {}
    if previous is not None:
        if previous.get("lens_catalog") != metrics.get("lens_catalog"):
            raise ValueError("paired evaluations require the same lens catalog")
        prior = {row.id: row.exact for row in _checked_cases(previous, examples_by_id, membership)}

    lenses = None
    if families:
        # The evaluator needs only membership for these counts, even for an
        # archived catalog whose ontology is no longer installed.
        catalog = SimpleNamespace(lenses={key: SimpleNamespace(members=set(names))
                                         for key, names in families.items()})
        lenses = lens_breakdown(((row.active, row.gold, row.scored | row.ignored) for row in rows), catalog)
        if "lens_diagnostics" in metrics and metrics["lens_diagnostics"] != lenses:
            raise ValueError("saved lens diagnostics disagree with the cohort")

    frequencies = Counter(pair for example in training for pair in label_pairs(example["gold"]))
    tp = Counter(pair for row in rows for pair in row.gold & row.scored)
    fp = Counter(pair for row in rows for pair in row.scored - row.gold)
    fn = Counter(pair for row in rows for pair in row.gold - row.scored)
    ignored = Counter(pair for row in rows for pair in row.ignored)
    observed = tp.keys() | fp.keys() | fn.keys() | ignored.keys()
    # Keep misplaced labels distinct in both filter keys and displayed cases.
    dimensions = Counter(name for _, name in observed | frequencies.keys())
    names = {(dim, name): f"{name} [{dim}]" if dimensions[name] > 1 else name for dim, name in observed}
    labels = [{"name": names[pair], "dimension": pair[0], "lens": membership.get(pair[1]),
               "train": frequencies[pair], "tp": tp[pair], "fp": fp[pair], "fn": fn[pair],
               "ignored": ignored[pair]} for pair in sorted(observed, key=names.get)]
    return {"cases": [_display_case(row, names, prior) for row in rows], "labels": labels, "lenses": lenses}
