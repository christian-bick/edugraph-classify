from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path

import pytest

from edugraph_classify.contracts import LabelSet
from edugraph_classify.label_lenses import LensCatalog
from edugraph_classify.multilabel import OBJECTIVE, OutputPolicy, require_generative, uses_multilabel
from edugraph_classify.ontology import OntologyCatalog


@pytest.fixture(scope="module")
def semantics():
    ontology = OntologyCatalog.load("0.37.0")
    content = (Path(__file__).parent / "fixtures" / "label-lenses-v0.37.0-02.json").read_bytes()
    dataset = {"repository": "christian-bick/edugraph-exercises", "release": "v0.37.0-02",
               "revision": "79de01d322c3d4090c0bfb901003bb6311418447", "source_ontology_version": "0.37.0",
               "lens_catalog": {"path": "label-lenses.json", "sha256": "a464d009cc98accbc8a55daf0512b3a888f98c224b99fe7955ee5afe2ecdb439",
                                "source_sha": "81625da4c9df9909a1e213c917597fa833466823",
                                "lens_policy_hash": "c0365efc1ac19049892b9b11cd327cd350b694c1b0fb509575c3d8b72f648913"}}
    lenses = LensCatalog.from_bytes(content, ontology, dataset)
    return ontology, lenses


@pytest.fixture
def policy(semantics):
    return OutputPolicy.from_catalog(*semantics)


def test_columns_cover_all_and_only_eligible_labels_with_canonical_dimensions(policy, semantics):
    ontology, lenses = semantics
    assert policy.labels == tuple(sorted(ontology.eligible_labels))
    assert len(set(policy.labels)) == len(policy.labels)
    assert policy.dimensions == tuple(ontology.dimensions[name] for name in policy.labels)
    assert policy.lens_catalog_sha256 == lenses.sha256
    assert policy.ontology_version == ontology.package_version
    assert policy.ontology_snapshot_sha256 == ontology.snapshot_sha256
    assert not set(policy.labels) & (set(ontology.dimensions) - ontology.eligible_labels)


def test_policy_roundtrip_and_hash_bind_every_semantic_setting(policy, semantics):
    ontology, _ = semantics
    value = policy.to_mapping()
    assert OutputPolicy.from_mapping(value, ontology) == policy
    assert OutputPolicy.from_mapping(dict(reversed(list(value.items())))).sha256 == policy.sha256
    assert len(policy.sha256) == 64
    for field, replacement in (("threshold", 0.6), ("ontology_snapshot_sha256", "a" * 64),
                               ("lens_catalog_sha256", "a" * 64), ("ontology_version", "0.36.0")):
        changed = {**value, field: replacement}
        assert OutputPolicy.from_mapping(changed).sha256 != policy.sha256
    value["labels"][0]["name"] = "mutated"
    assert policy.to_mapping()["labels"][0]["name"] != "mutated"


def test_gold_presence_masks_whole_families_and_keeps_all_unlensed_columns(policy, semantics):
    _, lenses = semantics
    gold = LabelSet(areas=("Addition",), scopes=("ThreeOperands", "TwoDigitLargestOperand"))
    targets, mask = policy.supervision(gold, lenses)
    columns = {name: (target, observed) for name, target, observed in zip(policy.labels, targets, mask)}
    assert columns["Addition"] == (1.0, True)
    assert columns["ThreeOperands"] == (1.0, True)
    assert columns["TwoOperands"] == (0.0, True)  # Wrong alternatives in an active lens are negatives.
    assert columns["TwoDigitLargestOperand"] == (1.0, True)
    assert columns["SingleDigitLargestOperand"] == (0.0, True)
    assert columns["SingleDigitSmallestOperand"] == (0.0, False)  # Independent role is not activated.
    assert columns["SingleDigitDivisor"] == (0.0, False)
    assert columns["NumbersWithNegatives"] == (0.0, False)
    active = set(lenses.active_lenses(gold))
    assert mask == tuple(name not in lenses.members or lenses.lens_by_label[name] in active for name in policy.labels)
    assert sum(targets) == 3
    assert all(observed for name, observed in zip(policy.labels, mask) if name not in lenses.members)


def test_empty_gold_ignores_every_lens_but_supervises_unlensed_negatives(policy, semantics):
    _, lenses = semantics
    targets, mask = policy.supervision(LabelSet(), lenses)
    assert not any(targets)
    assert mask == tuple(name not in lenses.members for name in policy.labels)
    assert any(mask) and not all(mask)


def test_supervision_rejects_another_catalog_and_outside_gold(policy, semantics):
    _, lenses = semantics
    with pytest.raises(ValueError, match="catalog"):
        policy.supervision(LabelSet(), replace(lenses, sha256="a" * 64))
    with pytest.raises(ValueError, match="outside"):
        policy.supervision(LabelSet(scopes=("UnknownDescriptor",)), lenses)


def test_decoding_is_single_pass_over_all_labels_without_lens_arguments(policy, semantics):
    ontology, _ = semantics
    scores = [0.0] * len(policy.labels)
    scores[policy.labels.index("Addition")] = policy.threshold
    scores[policy.labels.index("Base16")] = 0.99  # A lens label is emitted without an activation query.
    scores[policy.labels.index("ThreeOperands")] = policy.threshold - 0.000001
    decoded = policy.decode(scores)
    assert decoded == LabelSet(areas=("Addition",), scopes=("Base16",))
    assert json.loads(decoded.to_json()) == {"areas": ["Addition"], "scopes": ["Base16"], "abilities": []}
    assert policy.decode([0.0] * len(policy.labels)) == LabelSet()
    all_labels = policy.decode([1.0] * len(policy.labels))
    assert all_labels == ontology.labels(list(policy.labels))
    with pytest.raises(TypeError):
        policy.decode(scores, active_lenses=[])


@pytest.mark.parametrize("threshold", [0, 1, -0.1, 1.1, float("nan"), float("inf"), "0.5", True, None])
def test_threshold_must_be_explicit_finite_probability(semantics, threshold):
    with pytest.raises(ValueError, match="threshold"):
        OutputPolicy.from_catalog(*semantics, threshold=threshold)


@pytest.mark.parametrize("mutation", [
    lambda p: p.update(extra="x"), lambda p: p.pop("labels"),
    lambda p: p.update(version=True), lambda p: p.update(version=2),
    lambda p: p.update(objective="causal_lm"), lambda p: p.update(pooling="mean"),
    lambda p: p.update(loss_reduction="all_labels_mean"),
    lambda p: p.update(labels=[]), lambda p: p.update(labels="Addition"),
    lambda p: p["labels"].reverse(), lambda p: p["labels"].append(copy.deepcopy(p["labels"][-1])),
    lambda p: p["labels"].__setitem__(0, "Addition"),
    lambda p: p["labels"][0].update(extra=True), lambda p: p["labels"][0].update(name=None),
    lambda p: p["labels"][0].update(name=""), lambda p: p["labels"][0].update(dimension="other"),
    lambda p: p.update(ontology_snapshot_sha256="x"), lambda p: p.update(lens_catalog_sha256=123),
    lambda p: p.update(lens_catalog_sha256="A" * 64), lambda p: p.update(ontology_version=""),
    lambda p: p.update(ontology_version=None),
])
def test_serialized_policy_rejects_invalid_structure_and_provenance(policy, mutation):
    value = policy.to_mapping()
    mutation(value)
    with pytest.raises(ValueError):
        OutputPolicy.from_mapping(value)


def test_nonmapping_policy_is_rejected():
    with pytest.raises(ValueError, match="fields"):
        OutputPolicy.from_mapping([])


@pytest.mark.parametrize("mutation", [
    lambda p: p["labels"].pop(),
    lambda p: p["labels"][0].update(dimension="areas" if p["labels"][0]["dimension"] != "areas" else "scopes"),
    lambda p: p.update(ontology_version="0.36.0"),
    lambda p: p.update(ontology_snapshot_sha256="a" * 64),
])
def test_semantic_columns_and_provenance_must_equal_pinned_ontology(policy, semantics, mutation):
    value = policy.to_mapping()
    mutation(value)
    with pytest.raises(ValueError, match="pinned ontology"):
        OutputPolicy.from_mapping(value, semantics[0])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.1, 1.1, True, "0.9", None])
def test_decode_rejects_invalid_probability_values(policy, bad):
    values = [0.0] * len(policy.labels)
    values[0] = bad
    with pytest.raises(ValueError, match="finite probability"):
        policy.decode(values)


def test_decode_requires_exact_head_width(policy):
    for width in (0, len(policy.labels) - 1, len(policy.labels) + 1):
        with pytest.raises(ValueError, match="one finite probability"):
            policy.decode([0.0] * width)


def test_objective_dispatch_does_not_silently_change_historical_paths():
    for config in ({}, {"training": {}}, {"training": {"objective": "causal_lm"}}):
        assert not uses_multilabel(config)
        require_generative(config)
    assert uses_multilabel({"training": {"objective": OBJECTIVE}})
    for objective in (OBJECTIVE, "unknown"):
        with pytest.raises(ValueError, match="cannot preserve"):
            require_generative({"training": {"objective": objective}})
