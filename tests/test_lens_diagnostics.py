"""Saved-prediction diagnostics preserve masking and expose evidence denominators."""

from copy import deepcopy
import json
from types import MappingProxyType

import pytest

from edugraph_classify.evaluation import evaluate
from edugraph_classify.label_lenses import LabelLens, LensCatalog
from edugraph_classify.lens_diagnostics import build_lens_diagnostics
from edugraph_classify.ontology import OntologyCatalog


def labels(*scopes, areas=("Addition",)):
    return {"areas": list(areas), "scopes": list(scopes), "abilities": []}


FAMILIES = {"range": ("NumbersLarger5", "NumbersLarger10", "NumbersSmaller10", "NumbersSmaller100"),
            "divisorDigits": ("SingleDigitDivisor", "TwoDigitDivisor"),
            "referenceFrames": ("SingleFrameOfReference", "MultipleFramesOfReference")}


@pytest.fixture
def catalogs():
    families = FAMILIES
    dimensions = {"Addition": "areas", "Triangle": "areas", "Interpretation": "abilities",
                  **{name: "scopes" for values in families.values() for name in values}}
    iris = {name: "http://edugraph.io/edu/" + name for name in dimensions}
    ontology = OntologyCatalog("0.37.0", MappingProxyType(dimensions), MappingProxyType(iris),
                               frozenset(dimensions), "a" * 64)
    membership = {name: family for family, values in families.items() for name in values}
    lenses = LensCatalog(MappingProxyType({key: LabelLens(key, key, frozenset(values)) for key, values in families.items()}),
                         MappingProxyType(membership), frozenset(membership), (), "b" * 64,
                         json.dumps({"sha256": "b" * 64}), ontology,
                         MappingProxyType({iri: name for name, iri in iris.items()}))
    return ontology, lenses


def inputs(golds, outputs):
    examples = [{"id": str(i), "gold": gold, "solution": bool(i % 2),
                 "active_lenses": sorted(k for k, members in FAMILIES.items() if set(members) & set(gold["scopes"]))}
                for i, gold in enumerate(golds)]
    predictions = [{"id": str(i), "text": output if isinstance(output, str) else json.dumps(output),
                    "latency_seconds": 1} for i, output in enumerate(outputs)]
    return examples, predictions


def score(predictions, catalog, value):
    for row in predictions:
        row["label_order"] = sorted(catalog.eligible_labels)
        row["probabilities"] = [value] * len(row["label_order"])
    return predictions


def test_identical_gold_can_have_different_supervision_and_attribution(catalogs):
    ontology, lenses = catalogs
    examples, predictions = inputs(
        [labels(), labels(), labels(), labels("SingleDigitDivisor"), labels("TwoDigitDivisor")],
        [labels("SingleDigitDivisor", "TwoDigitDivisor"), labels("SingleDigitDivisor"),
         labels(), labels("SingleDigitDivisor"), labels()])
    for i in (0, 2):
        examples[i]["active_lenses"] = ["divisorDigits"]
    report = evaluate(examples, predictions[::-1], examples, ontology, lenses)
    offline = build_lens_diagnostics(examples, predictions, examples, ontology, lenses)
    assert report["explicit"]["fp"] == 2
    assert report["explicit"]["exact_set_match"] == 3 / 5
    assert report["lens_diagnostics"] == offline["lens_diagnostics"]
    divisor = report["lens_diagnostics"]["per_lens"]["divisorDigits"]
    assert divisor["active_empty"] == {
        "decisions": 2, "with_predictions": 1, "false_positive_labels": 2, "prediction_rate": .5}
    assert divisor["annotated"] == {"decisions": 2, "gold_labels": 2, "true_positives": 1, "recall": .5}
    assert divisor["inactive"] == {
        "decisions": 1, "with_predictions": 1, "unassessed_labels": 1, "prediction_rate": 1}
    assert offline["per_label"]["SingleDigitDivisor"]["train_supervised_negative"] == 3
    assert offline["per_label"]["SingleDigitDivisor"]["train_unobserved"] == 1
    assert report["lens_diagnostics"]["per_lens"]["range"]["annotated"]["recall"] is None
    examples[0].pop("active_lenses")
    with pytest.raises(ValueError, match="supervision"):
        evaluate(examples, predictions, examples, ontology, lenses)


def test_active_lens_views_bound_negatives_and_unscored_outputs(catalogs):
    ontology, lenses = catalogs
    golds = [labels("NumbersLarger5", "NumbersSmaller100"), labels("NumbersSmaller100"), labels()]
    examples, predictions = inputs(golds, [labels("NumbersLarger10", "NumbersSmaller100"),
                                           labels("NumbersSmaller100", "SingleDigitDivisor"),
                                           labels("NumbersSmaller10", "SingleDigitDivisor")])
    training = examples + [{"gold": labels("SingleDigitDivisor"), "active_lenses": ["divisorDigits"]}]
    untouched = deepcopy((examples, predictions, training))
    report = build_lens_diagnostics(examples, predictions, training, ontology, lenses)
    official = evaluate(examples, predictions, training, ontology, lenses)["explicit"]
    assert {key: report["overall"][key] for key in ("n", "exact_set_match", "tp", "fp", "fn", "f1")} == {
        key: official[key] for key in ("n", "exact_set_match", "tp", "fp", "fn", "f1")}
    active = report["per_lens"]["range"]
    assert (active["n"], active["exact"], active["tp"], active["fp"], active["fn"]) == (2, 1, 2, 1, 1)
    assert active["per_view"]["question"]["exact_set_match"] == 0
    assert active["per_view"]["solution"]["exact_set_match"] == 1
    assert report["per_view"]["question"]["exact_set_match"] == .5
    lower = report["range_bounds"]["lower"]
    assert (lower["all_active"]["n"], lower["all_active"]["exact"], lower["gold_present"]["n"]) == (2, 1, 1)
    assert lower["gold_present"]["recall"] == 0
    assert lower["gold_present_per_view"]["solution"]["recall"] is None
    assert report["per_label"]["NumbersSmaller100"]["train_positive"] == 2
    assert report["per_label"]["NumbersSmaller100"]["train_supervised_negative"] == 0
    assert report["per_label"]["NumbersSmaller100"]["train_unobserved"] == 2
    assert report["per_label"]["NumbersLarger5"]["train_supervised_negative"] == 1
    assert report["per_label"]["Triangle"]["train_supervised_negative"] == 4
    assert report["per_label"]["SingleDigitDivisor"]["n"] == 0
    assert report["per_label"]["SingleDigitDivisor"]["exact_set_match"] is None
    assert report["inactive_predictions"]["labels"] == 3
    assert report["inactive_predictions"]["images"] == 2
    assert report["inactive_predictions"]["per_lens"]["divisorDigits"]["by_label"] == {"SingleDigitDivisor": 2}
    assert report["examples"][0]["range_only_error"]
    assert report["examples"][0]["missing_by_group"] == {"range": ["NumbersLarger5"]}
    assert report["examples"][2]["exact"] and not report["examples"][2]["range_only_error"]
    assert report == build_lens_diagnostics(list(reversed(examples)), list(reversed(predictions)), list(reversed(training)), ontology, lenses)
    assert (examples, predictions, training) == untouched


def test_comparison_tracks_recovery_regression_and_probabilities(catalogs):
    ontology, lenses = catalogs
    golds = [labels("NumbersSmaller100")] * 4
    examples, current = inputs(golds, [labels(), golds[1], golds[2], labels()])
    _, previous = inputs(golds, [golds[0], labels(), golds[2], labels()])
    score(current, ontology, .6)
    score(previous, ontology, .4)
    report = build_lens_diagnostics(examples, current, examples, ontology, lenses, previous)
    paired = report["comparison"]
    assert paired["overall"]["counts"] == {"both_correct": 1, "recovered": 1, "regressed": 1, "both_wrong": 1}
    assert paired["overall"]["ids"]["regressed"] == ["0"]
    assert paired["per_lens"]["range"]["counts"] == paired["overall"]["counts"]
    assert paired["per_view"]["question"]["counts"]["regressed"] == 1
    range_views = paired["per_lens"]["range"]["per_view"]
    assert range_views["question"]["ids"]["regressed"] == ["0"]
    assert range_views["question"]["ids"]["recovered"] == []
    assert range_views["solution"]["ids"]["recovered"] == ["1"]
    assert range_views["solution"]["current"]["n"] == 2
    assert paired["per_lens"]["divisorDigits"]["per_view"]["question"]["current"]["exact_set_match"] is None
    assert paired["confidence_changes"][0]["labels"]["NumbersSmaller100"]["delta"] == pytest.approx(.2)
    assert report["examples"][0]["scores"]["NumbersSmaller100"] == .6
    assert paired["per_lens"]["divisorDigits"]["current"]["n"] == 0
    assert build_lens_diagnostics(examples, current, examples, ontology, lenses,
                                  inputs(golds, golds)[1])["comparison"]["confidence_changes"] == []


@pytest.mark.parametrize("output,raw_valid,scored_valid,fn", [
    ("not JSON", False, False, 2),
    (labels("NumbersSmaller100", "NumbersSmaller100"), False, False, 0),
    (labels("NumbersSmaller100", "SingleDigitDivisor", "SingleDigitDivisor"), False, True, 0),
    (labels("NumbersSmaller100", "Unknown"), False, False, 0),
    (labels(areas=("Addition", "NumbersSmaller100")), False, False, 1),
])
def test_invalid_predictions_retain_official_scored_validity(catalogs, output, raw_valid, scored_valid, fn):
    ontology, lenses = catalogs
    examples, predictions = inputs([labels("NumbersSmaller100")], [output])
    report = build_lens_diagnostics(examples, predictions, examples, ontology, lenses)
    row = report["examples"][0]
    assert row["raw_valid"] is raw_valid and row["scored_valid"] is scored_valid
    assert report["overall"]["fn"] == fn
    assert report["per_lens"]["range"]["exact"] == int(scored_valid)
    assert row["raw_findings"]


@pytest.mark.parametrize("mutation", ["missing", "foreign", "duplicate", "duplicate_gold", "empty_id", "bad_view", "bad_gold"])
def test_input_validation_prevents_misaligned_or_invalid_cohorts(catalogs, mutation):
    ontology, lenses = catalogs
    examples, predictions = inputs([labels("NumbersSmaller100")], [labels("NumbersSmaller100")])
    if mutation == "missing":
        predictions.clear()
    elif mutation == "foreign":
        predictions[0]["id"] = "foreign"
    elif mutation == "duplicate":
        predictions *= 2
    elif mutation == "duplicate_gold":
        examples *= 2
    elif mutation == "empty_id":
        predictions[0]["id"] = ""
    elif mutation == "bad_view":
        examples[0]["solution"] = 1
    else:
        examples[0]["gold"] = labels(areas=("NumbersSmaller100",))
    with pytest.raises(ValueError):
        build_lens_diagnostics(examples, predictions, examples, ontology, lenses)


@pytest.mark.parametrize("mutation", ["partial", "missing_values", "missing_order", "duplicate_label", "reordered", "short", "nan", "inf", "negative", "above_one", "bool"])
def test_confidence_columns_are_complete_finite_and_pinned(catalogs, mutation):
    ontology, lenses = catalogs
    examples, predictions = inputs([labels(), labels()], [labels(), labels()])
    score(predictions, ontology, .5)
    if mutation == "partial":
        predictions[1].pop("label_order")
        predictions[1].pop("probabilities")
    elif mutation == "missing_values":
        predictions[0].pop("probabilities")
    elif mutation == "missing_order":
        predictions[0].pop("label_order")
    elif mutation == "duplicate_label":
        predictions[0]["label_order"][0] = predictions[0]["label_order"][1]
    elif mutation == "reordered":
        predictions[0]["label_order"].reverse()
    elif mutation == "short":
        predictions[0]["probabilities"].pop()
    else:
        predictions[0]["probabilities"][0] = {"nan": float("nan"), "inf": float("inf"), "negative": -.1,
                                               "above_one": 1.1, "bool": True}[mutation]
    with pytest.raises(ValueError, match="probabilit"):
        build_lens_diagnostics(examples, predictions, examples, ontology, lenses)


@pytest.mark.parametrize("gold", [labels("NumbersSmaller100", "NumbersSmaller100"),
                                 labels(areas=("SingleDigitDivisor",)), labels("Unknown")])
def test_training_gold_cannot_distort_supervised_negative_counts(catalogs, gold):
    ontology, lenses = catalogs
    with pytest.raises(ValueError, match="gold labels"):
        build_lens_diagnostics([], [], [{"gold": gold}], ontology, lenses)


def test_previous_cohort_must_match_and_frequency_slices_preserve_support(catalogs):
    ontology, lenses = catalogs
    examples, predictions = inputs([labels("NumbersSmaller100")], [labels("NumbersSmaller100")])
    with pytest.raises(ValueError, match="exactly one prediction"):
        build_lens_diagnostics(examples, predictions, examples, ontology, lenses, [])
    training = [{"gold": labels("NumbersSmaller100"), "active_lenses": ["range"]}] * 20 + [{"gold": labels("NumbersSmaller10"), "active_lenses": ["range"]}] * 6
    report = build_lens_diagnostics(examples, predictions, training, ontology, lenses)
    assert report["frequency_slices"]["20_plus"]["tp"] == 2
    assert report["frequency_slices"]["5_19"]["gold_labels"] == 0
    assert report["frequency_slices"]["5_19"]["recall"] is None
    assert report["frequency_slices"]["rare_1_4"]["n"] == 0
    assert report["per_label"]["NumbersSmaller10"]["train_supervised_negative"] == 20


def test_empty_cohort_and_catalog_without_range_do_not_invent_success(catalogs):
    ontology, lenses = catalogs
    empty = build_lens_diagnostics([], [], [], ontology, lenses, [])
    assert empty["overall"]["n"] == 0 and empty["overall"]["exact_set_match"] is None
    assert empty["range_bounds"]["lower"]["gold_present"]["f1"] is None
    assert empty["comparison"]["confidence_changes"] == []
    from dataclasses import replace
    no_range = replace(lenses, lenses={key: value for key, value in lenses.lenses.items() if key != "range"})
    report = build_lens_diagnostics([], [], [], ontology, no_range)
    assert report["range_bounds"]["upper"]["members"] == []
