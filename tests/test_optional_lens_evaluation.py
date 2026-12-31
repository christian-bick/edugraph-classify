"""Per-image scoring masks never change model predictions or historical metrics."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from types import MappingProxyType

import pytest

from edugraph_classify.benchmark_comparison import _checked_metrics, _exact_by_id, _paired, _summary
from edugraph_classify.evaluation import assess_prediction, evaluate, parse_prediction, prediction_is_exact
from edugraph_classify.label_lenses import LabelLens, LensCatalog
from edugraph_classify.ontology import OntologyCatalog


def labels(*scopes, areas=("Addition",), abilities=()):
    return {"areas": list(areas), "scopes": list(scopes), "abilities": list(abilities)}


FAMILIES = {
    "cardinality": ("MultipleOperands", "ThreeOperands", "TwoOperands"),
    "largest_width": ("SingleDigitLargestOperand", "TwoDigitLargestOperand"),
    "number_kind": ("FractionNumbers", "ImproperFractions", "ProperFractions"),
    "smallest_width": ("SingleDigitSmallestOperand", "TwoDigitSmallestOperand"),
}


@pytest.fixture
def catalogs():
    families = FAMILIES
    dimensions = {"Addition": "areas", "Triangle": "areas", "ProcedureExecution": "abilities",
                  "EvenNumbers": "scopes", **{name: "scopes" for values in families.values() for name in values}}
    iris = {name: "http://edugraph.io/edu/" + name for name in dimensions}
    ontology = OntologyCatalog("0.37.0", MappingProxyType(dimensions), MappingProxyType(iris),
                               frozenset(dimensions), "a" * 64)
    membership = {name: family for family, values in families.items() for name in values}
    identity = {"sha256": "b" * 64, "lens_policy_hash": "c" * 64}
    lenses = LensCatalog(MappingProxyType({key: LabelLens(key, key, frozenset(values))
                                          for key, values in families.items()}),
                         MappingProxyType(membership), frozenset(membership), (), "b" * 64,
                         json.dumps(identity), ontology,
                         MappingProxyType({iri: name for name, iri in iris.items()}))
    return ontology, lenses


def inputs(golds, outputs):
    examples = [{"id": str(i), "gold": gold, "solution": bool(i % 2),
                 "active_lenses": sorted(k for k, members in FAMILIES.items() if set(members) & set(gold["scopes"]))}
                for i, gold in enumerate(golds)]
    predictions = [{"id": str(i), "text": output if isinstance(output, str) else json.dumps(output),
                    "latency_seconds": i + 1, "usage": {"prompt_tokens": 20, "completion_tokens": 4}}
                   for i, output in enumerate(outputs)]
    return examples, predictions


def test_legacy_report_matches_frozen_pre_lens_evaluator(catalogs):
    # Captured from origin/main c9fe8106 before the evaluator was changed.
    ontology, _ = catalogs
    examples, predictions = inputs([labels()] * 4, [labels(), "garbage", labels(areas=("Invented",)),
                                                    labels(areas=("Addition", "Addition"))])
    expected = json.loads((Path(__file__).parent / "fixtures" / "legacy-evaluation-report.json").read_text())
    assert evaluate(examples, predictions, examples, ontology) == expected
    assert evaluate(examples, predictions, examples, ontology, None) == expected
    assert assess_prediction(predictions[3]["text"], examples[3]["gold"], ontology) == parse_prediction(predictions[3]["text"], ontology)


def test_inactive_predictions_have_no_metric_effect_and_raw_evidence_survives(catalogs):
    ontology, lenses = catalogs
    gold = labels(areas=("Triangle",))
    predicted = labels("ProperFractions", "ThreeOperands", areas=("Triangle",))
    examples, predictions = inputs([gold, gold], [predicted, gold])
    before = deepcopy((examples, predictions))
    report = evaluate(examples, predictions, examples, ontology, lenses)
    assert report["explicit"]["exact_set_match"] == report["canonical"]["exact_set_match"] == 1
    assert report["explicit"]["tp"] == 2 and report["explicit"]["fp"] == report["explicit"]["fn"] == 0
    assert report["label_macro_f1"] == 1
    assert all(value["exact_set_match"] == 1 for value in report["per_dimension"].values())
    assert all(value["exact_set_match"] == 1 for value in report["per_view"].values())
    assert all(value["exact_set_match"] == 1 for value in report["training_frequency_slices"].values())
    assert report["unmasked"]["explicit"]["exact_set_match"] == .5
    assert report["unmasked"]["explicit"]["fp"] == 2
    assert report["active_lens_counts"] == dict.fromkeys(lenses.lenses, 0)
    row = report["assessments"][0]
    assert row["canonical"] == predicted and row["scored"] == gold
    assert row["ignored_labels"] == labels("ProperFractions", "ThreeOperands", areas=())
    assert row["raw_text"] == predictions[0]["text"] and row["active_lens_ids"] == []
    assert report["lens_catalog"] == lenses.identity
    assert report["latency_seconds"] == {"median": 1.5, "p95": 2.0}
    assert report["usage"] == {"prompt_tokens": 40, "completion_tokens": 8}
    assert (examples, predictions) == before


@pytest.mark.parametrize("prediction,expected", [
    (labels(), (0, 0, 1)),
    (labels("MultipleOperands"), (0, 1, 1)),
    (labels("ThreeOperands", "MultipleOperands"), (1, 1, 0)),
    (labels("ThreeOperands", "TwoOperands"), (1, 1, 0)),
])
def test_active_family_requires_exact_complete_set_without_ancestor_repair(catalogs, prediction, expected):
    ontology, lenses = catalogs
    gold = labels("ThreeOperands")
    examples, predictions = inputs([gold], [prediction])
    report = evaluate(examples, predictions, examples, ontology, lenses)
    metric = report["per_dimension"]["scopes"]
    assert (metric["tp"], metric["fp"], metric["fn"]) == expected
    assert report["explicit"]["exact_set_match"] == 0
    row = report["assessments"][0]
    assert row["active_lens_ids"] == ["cardinality"]
    assert set(row["scored"]["scopes"]) == set(prediction["scopes"])
    assert not prediction_is_exact(row, gold)


def test_role_families_activate_independently_and_predictions_do_not_activate(catalogs):
    ontology, lenses = catalogs
    gold = labels("SingleDigitSmallestOperand", "ThreeOperands")
    prediction = labels("ThreeOperands", "TwoDigitSmallestOperand", "TwoDigitLargestOperand")
    examples, predictions = inputs([gold], [prediction])
    report = evaluate(examples, predictions, examples, ontology, lenses)
    assert report["active_lens_counts"] == {"cardinality": 1, "largest_width": 0, "number_kind": 0, "smallest_width": 1}
    assert report["per_dimension"]["scopes"]["fp"] == report["per_dimension"]["scopes"]["fn"] == 1
    assert report["assessments"][0]["ignored_labels"]["scopes"] == ["TwoDigitLargestOperand"]


@pytest.mark.parametrize("gold,prediction,fp,fn", [
    (labels(), labels("EvenNumbers"), 1, 0),
    (labels(abilities=("ProcedureExecution",)), labels(), 0, 1),
    (labels(), labels(areas=("Triangle",)), 1, 1),
])
def test_unlensed_scopes_abilities_and_areas_always_count(catalogs, gold, prediction, fp, fn):
    ontology, lenses = catalogs
    examples, predictions = inputs([gold], [prediction])
    report = evaluate(examples, predictions, examples, ontology, lenses)
    assert report["explicit"]["fp"] == fp and report["explicit"]["fn"] == fn
    assert report["explicit"]["exact_set_match"] == 0


@pytest.mark.parametrize("prediction", [labels("ThreeOperands", "ThreeOperands"),
                                         labels(areas=("Addition", "ThreeOperands", "ThreeOperands"))])
def test_inactive_family_errors_are_masked_but_raw_invalidity_is_retained(catalogs, prediction):
    ontology, lenses = catalogs
    examples, predictions = inputs([labels()], [prediction])
    report = evaluate(examples, predictions, examples, ontology, lenses)
    assert report["explicit"]["exact_set_match"] == report["canonical"]["exact_set_match"] == 1
    assert report["invalid_output_rate"] == 1 and report["scored_invalid_output_rate"] == 0
    row = report["assessments"][0]
    assert not row["valid"] and row["findings"]
    assert row["scored_valid"] and row["scored_findings"] == []
    assert prediction_is_exact(row, labels())


@pytest.mark.parametrize("prediction", [labels("ThreeOperands", "ThreeOperands"),
                                         labels(areas=("Addition", "ThreeOperands"))])
def test_active_family_errors_still_fail_scored_exactness(catalogs, prediction):
    ontology, lenses = catalogs
    gold = labels("ThreeOperands")
    result = assess_prediction(json.dumps(prediction), gold, ontology, lenses, ["cardinality"])
    assert not result["scored_valid"] and result["scored_findings"]
    assert not prediction_is_exact(result, gold)
    if prediction["scopes"]:
        assert result["scored_canonical_valid"]  # Duplicate diagnostics remain distinct from canonical set metrics.
    else:
        assert not result["scored_canonical_valid"]


@pytest.mark.parametrize("text", ["garbage", "[]", '{"areas":[],"scopes":[]}',
                                  '{"areas":[],"scopes":[4],"abilities":[]}',
                                  json.dumps(labels("Invented", "ThreeOperands")),
                                  json.dumps(labels(areas=("Addition", "Addition")))])
def test_schema_unknown_and_unlensed_duplicate_errors_cannot_be_masked(catalogs, text):
    ontology, lenses = catalogs
    result = assess_prediction(text, labels(), ontology, lenses, [])
    assert not result["scored_valid"] and not prediction_is_exact(result, labels())
    if "Invented" in text:
        assert result["scored"]["scopes"] == ["Invented"]
    if result["canonical"] is None:
        assert result["scored"] is None and result["scored_findings"] == ["invalid_json_or_schema"]


def test_paired_comparisons_and_report_replay_use_the_identical_mask(catalogs):
    ontology, lenses = catalogs
    examples, baseline = inputs([labels(), labels("ThreeOperands")],
                                 [labels("ProperFractions"), labels("MultipleOperands")])
    _, candidate = inputs([row["gold"] for row in examples],
                           [labels("ThreeOperands", "ThreeOperands"), labels("ThreeOperands")])
    assert _exact_by_id(examples, baseline, ontology, lenses) == {"0": True, "1": False}
    assert _exact_by_id(examples, candidate, ontology, lenses) == {"0": True, "1": True}
    assert _paired(examples, baseline, candidate, ontology, lenses) == {
        "counts": {"both_correct": 1, "regressed": 0, "recovered": 1, "both_wrong": 0},
        "regressed_ids": [], "recovered_ids": ["1"],
    }
    report = evaluate(examples, candidate, examples, ontology, lenses)
    assert _checked_metrics(examples, candidate, examples, ontology, report, lenses) == report
    with pytest.raises(ValueError, match="differ from replayed"):
        _checked_metrics(examples, candidate, examples, ontology, report)


def test_empty_lens_evaluation_has_no_invented_activity(catalogs):
    ontology, lenses = catalogs
    report = evaluate([], [], [], ontology, lenses)
    assert report["explicit"]["n"] == 0 and report["explicit"]["exact_set_match"] is None
    assert report["scored_invalid_output_rate"] is None and report["invalid_output_rate"] is None
    assert report["active_lens_counts"] == dict.fromkeys(lenses.lenses, 0)


def test_multiple_gold_members_activate_one_complete_family(catalogs):
    ontology, lenses = catalogs
    gold = labels("ImproperFractions", "ProperFractions")
    examples, predictions = inputs([gold], [labels("FractionNumbers", "ProperFractions")])
    report = evaluate(examples, predictions, examples, ontology, lenses)
    assert report["active_lens_counts"]["number_kind"] == 1
    assert report["per_dimension"]["scopes"]["tp"] == 1
    assert report["per_dimension"]["scopes"]["fp"] == report["per_dimension"]["scopes"]["fn"] == 1
    assert report["explicit"]["exact_set_match"] == 0


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "foreign", "duplicate_gold"])
def test_masking_never_hides_prediction_cohort_mismatch(catalogs, mutation):
    ontology, lenses = catalogs
    examples, predictions = inputs([labels()], [labels("ProperFractions")])
    if mutation == "missing":
        predictions = []
    elif mutation == "duplicate":
        predictions += deepcopy(predictions)
    elif mutation == "foreign":
        predictions[0]["id"] = "foreign"
    else:
        examples += deepcopy(examples)
    with pytest.raises(ValueError, match="exactly one prediction"):
        evaluate(examples, predictions, examples, ontology, lenses)


def test_comparison_summary_preserves_raw_invalidity_and_scored_contract(catalogs):
    ontology, lenses = catalogs
    examples, predictions = inputs([labels()], [labels("ThreeOperands", "ThreeOperands")])
    report = evaluate(examples, predictions, examples, ontology, lenses)
    summary = _summary(report)
    assert summary["exact_count"] == 1
    assert summary["invalid_count"] == 1 and summary["scored_invalid_count"] == 0
    assert summary["unmasked"]["explicit"]["exact_set_match"] == 0
    assert summary["lens_catalog"] == lenses.identity
