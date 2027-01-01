from __future__ import annotations

import copy
import json

import pytest

from edugraph_classify.evaluation import evaluate
from edugraph_classify.report_details import cohort_details
from test_label_lenses import load, tiny_ontology


FAMILIES = {"digits": ["OneDigit", "TwoDigits"], "sign": ["Negative", "Nonnegative"]}


def labels(*scopes, areas=()):
    return {"areas": list(areas), "scopes": list(scopes), "abilities": []}


def score(examples, predictions, *, lenses=True):
    results = [{"id": row["id"], "text": json.dumps(value), "latency_seconds": 1.0}
               for row, value in zip(examples, predictions, strict=True)]
    return evaluate(examples, results, [], tiny_ontology(), load() if lenses else None)


@pytest.fixture
def cohort():
    examples = [
        {"id": "a", "solution": False, "gold": labels("OneDigit", areas=["Addition"]), "active_lenses": ["digits"]},
        {"id": "b", "solution": True, "gold": labels(areas=["Addition"]), "active_lenses": ["sign"]},
        {"id": "c", "solution": False, "gold": labels("TwoDigits"), "active_lenses": ["digits"]},
        {"id": "d", "solution": True, "gold": labels(), "active_lenses": []},
    ]
    current = score(examples, [
        labels("OneDigit", "Negative", "Negative", areas=["Addition"]),
        labels("Negative", "Unlensed", "TwoDigits", areas=["Addition"]),
        labels("OneDigit", areas=["TwoDigits"]),
        None,
    ])
    return examples, current


def test_masked_labels_use_pair_counts_and_preserve_raw_validity(cohort):
    examples, current = cohort
    training = [{"gold": examples[0]["gold"]}, {"gold": labels("Negative", areas=["Addition"])}]
    original = copy.deepcopy(current)
    details = cohort_details(current, examples, training, FAMILIES)
    assert current == original
    assert set(details) == {"cases", "labels", "lenses"}
    a, b, c, d = details["cases"]
    assert a == {"id": "a", "solution": False, "active": ["digits"], "gold": ["Addition", "OneDigit"],
                 "extra": [], "missed": [], "ignored": ["Negative"], "valid": True, "raw_valid": False,
                 "exact": True, "findings": current["assessments"][0]["findings"], "change": "unpaired"}
    assert "removed duplicate scopes labels" in a["findings"]
    assert b["extra"] == ["Negative", "Unlensed"] and b["ignored"] == ["TwoDigits [scopes]"]
    assert c["extra"] == ["OneDigit", "TwoDigits [areas]"] and c["missed"] == ["TwoDigits [scopes]"]
    assert not c["valid"] and not d["exact"] and d["findings"] == ["invalid_json_or_schema"]
    rows = {r["name"]: r for r in details["labels"]}
    assert rows["Negative"] == {"name": "Negative", "dimension": "scopes", "lens": "sign", "train": 1,
                                "tp": 0, "fp": 1, "fn": 0, "ignored": 1}
    assert rows["Addition"]["train"] == rows["Addition"]["tp"] == 2
    assert rows["Unlensed"]["lens"] is None
    assert rows["TwoDigits [areas]"]["fp"] == rows["TwoDigits [scopes]"]["fn"] == 1
    tp, fp, fn = (sum(row[key] for row in rows.values()) for key in ("tp", "fp", "fn"))
    assert (tp, fp, fn) == (3, 4, 1)
    assert tp / (tp + fp) == current["explicit"]["precision"] == 3 / 7
    assert details["lenses"] == current["lens_diagnostics"]
    assert details["lenses"]["overall"]["active_empty"] == {
        "decisions": 1, "with_predictions": 1, "false_positive_labels": 1, "prediction_rate": 1.0}
    assert details["lenses"]["overall"]["annotated"]["recall"] == 0.5
    assert details["lenses"]["overall"]["inactive"]["unassessed_labels"] == 2


def test_pair_by_identity_with_assessed_exact_match(cohort):
    examples, current = cohort
    previous = score(examples, [labels(), examples[1]["gold"], labels(), None])
    previous["assessments"].reverse()
    current["assessments"].reverse()
    cases = cohort_details(current, examples, [], FAMILIES, previous)["cases"]
    assert [(row["id"], row["change"]) for row in cases] == [
        ("a", "recovered"), ("b", "regressed"), ("c", "stable"), ("d", "stable")]


def test_legacy_masks_require_recorded_gold_active_families(cohort):
    examples, current = cohort
    current["lens_catalog"]["schema_version"] = 1
    with pytest.raises(ValueError, match="active lenses"):
        cohort_details(current, examples, [], FAMILIES)
    examples = examples[:1]
    legacy = score(examples, [labels("OneDigit", "Negative", areas=["Addition"])])
    legacy["lens_catalog"]["schema_version"] = 1
    legacy.pop("lens_diagnostics")
    examples[0].pop("active_lenses")
    details = cohort_details(legacy, examples, [], FAMILIES)
    assert details["cases"][0]["exact"] and details["cases"][0]["active"] == ["digits"]
    assert details["lenses"]["overall"]["active_empty"]["prediction_rate"] is None
    assert details["lenses"]["per_lens"]["sign"]["inactive"]["unassessed_labels"] == 1
    legacy["assessments"][0].pop("active_lens_ids")
    with pytest.raises(ValueError, match="active lenses"):
        cohort_details(legacy, examples, [], FAMILIES)


def test_generation_uses_unmasked_scores_and_keeps_canonical_duplicates_invalid():
    examples = [{"id": "a", "solution": True, "gold": labels("OneDigit")}]
    metrics = score(examples, [labels("OneDigit", "OneDigit", "Unknown")], lenses=False)
    details = cohort_details(metrics, examples, [], {})
    assert details["lenses"] is None
    case = details["cases"][0]
    assert not case["exact"] and not case["valid"] and case["extra"] == ["Unknown"]
    assert case["ignored"] == case["active"] == []
    assert [row["tp"] for row in details["labels"]] == [1, 0]
    assert cohort_details(score([], [], lenses=False), [], [], {}) == {"cases": [], "labels": [], "lenses": None}


@pytest.mark.parametrize("mutate,reason", [
    (lambda e, m: e.append(e[0]), "unique"),
    (lambda e, m: m["assessments"].append(m["assessments"][0]), "unique"),
    (lambda e, m: m["assessments"][0].update(id="other"), "cover"),
    (lambda e, m: m["assessments"].pop(), "cover"),
    (lambda e, m: m["assessments"][1].pop("canonical"), "incomplete"),
    (lambda e, m: m["assessments"][1].pop("scored"), "incomplete masked"),
    (lambda e, m: e[1].pop("active_lenses"), "active lenses"),
    (lambda e, m: e[1].update(active_lenses=[]), "active lenses"),
    (lambda e, m: m["assessments"][0].update(active_lens_ids=[]), "active lenses"),
    (lambda e, m: m["assessments"][1].update(scored=labels()), "mask"),
    (lambda e, m: m["assessments"][0].update(ignored_labels=labels()), "mask"),
    (lambda e, m: m["assessments"][1].update(scored=None), "mask"),
    (lambda e, m: m["assessments"][1].update(ignored_labels=None), "dimension"),
    (lambda e, m: m["assessments"][3].update(scored_valid=True), "validity"),
    (lambda e, m: m["unmasked"]["explicit"].update(tp=0), "explicit"),
    (lambda e, m: m.update(invalid_output_rate=0.1), "invalid_output_rate"),
    (lambda e, m: m.update(scored_invalid_output_rate=0.1), "scored_invalid_output_rate"),
    (lambda e, m: m["active_lens_counts"].update(digits=0), "counts"),
    (lambda e, m: m.update(lens_diagnostics={}), "diagnostics"),
    (lambda e, m: m.pop("lens_catalog"), "lens catalog"),
])
def test_reject_inconsistent_masks_or_cohorts(cohort, mutate, reason):
    examples, current = cohort
    mutate(examples, current)
    with pytest.raises(ValueError, match=reason):
        cohort_details(current, examples, [], FAMILIES)


@pytest.mark.parametrize("field", ["n", "tp", "fp", "fn", "exact_set_match", "precision", "recall", "f1"])
def test_reconcile_counts_and_rates_without_rounding(cohort, field):
    examples, current = cohort
    current["explicit"][field] += 1e-8
    with pytest.raises(ValueError, match="explicit"):
        cohort_details(current, examples, [], FAMILIES)


def test_require_matching_membership_and_previous_coverage(cohort):
    examples, current = cohort
    with pytest.raises(ValueError, match="disjoint"):
        cohort_details(current, examples, [], {**FAMILIES, "other": ["OneDigit"]})
    previous = copy.deepcopy(current)
    previous["assessments"].pop()
    with pytest.raises(ValueError, match="cover"):
        cohort_details(current, examples, [], FAMILIES, previous)
    previous["lens_catalog"]["schema_version"] = 1
    with pytest.raises(ValueError, match="same lens catalog"):
        cohort_details(current, examples, [], FAMILIES, previous)
    current.pop("lens_catalog")
    with pytest.raises(ValueError, match="masked assessment"):
        cohort_details(current, examples, [], {})
