from __future__ import annotations

import base64
import copy
import hashlib
import json
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from types import MappingProxyType

import pytest

from edugraph_classify.contracts import LabelSet
from edugraph_classify.label_lenses import (
    LensCatalog, LensCatalogError, lens_catalog_pins, load_prepared_lenses, supervision_rows,
)
from edugraph_classify.ontology import OntologyCatalog
from test_learning import ONTOLOGY_VERSION, recipe

IRI = "http://edugraph.io/edu/"


def tiny_ontology():
    dimensions = {"Addition": "areas", "Interpretation": "abilities", "Unlensed": "scopes",
                  "Digits": "scopes", "OneDigit": "scopes", "TwoDigits": "scopes",
                  "Sign": "scopes", "Negative": "scopes", "Nonnegative": "scopes"}
    return OntologyCatalog("0.37.0", MappingProxyType(dimensions),
                           MappingProxyType({name: IRI + name for name in dimensions}),
                           frozenset(dimensions) - {"Digits", "Sign"}, "f" * 64)


def payload():
    return {
        "schema_version": 2,
        "supervision": {"filename": "lens-supervision.json", "schema_version": 1},
        "dataset": {"repository": "owner/data", "revision": "v0.37.0-02"},
        "source": {"sha": "b" * 40},
        "ontology": {"package": "edugraph-ts", "version": "v0.37.0", "dependency": "pinned-dependency",
                     "resolved": "pinned-resolution", "integrity": "sha512-" + base64.b64encode(b"x" * 64).decode()},
        "lens_policy_hash": "c" * 64,
        "catalog": {"version": 1, "lenses": [
            {"id": "digits", "root": IRI + "Digits", "completeness": "owner-contract",
             "members": [IRI + "OneDigit", IRI + "TwoDigits"]},
            {"id": "sign", "root": IRI + "Sign", "completeness": "owner-contract",
             "members": [IRI + "Negative", IRI + "Nonnegative"]}],
            "conflicts": [{"id": "SIGN", "lensId": "sign", "labels": [IRI + "Negative", IRI + "Nonnegative"]}]},
    }


def configured(content: bytes | None = None):
    content = json.dumps(payload()).encode() if content is None else content
    return {"repository": "owner/data", "release": "v0.37.0-02", "revision": "a" * 40,
            "source_ontology_version": "0.37.0", "label_field": "labels",
            "lens_catalog": {"path": "label-lenses.json", "sha256": hashlib.sha256(content).hexdigest(),
                             "source_sha": "b" * 40, "lens_policy_hash": "c" * 64}}


def load(value=None):
    content = json.dumps(payload() if value is None else value).encode()
    return LensCatalog.from_bytes(content, tiny_ontology(), configured(content))


def test_released_active_set_supervises_even_empty_families():
    catalog = load()
    vocabulary = ["Addition", "Interpretation", "Negative", "Nonnegative", "OneDigit", "TwoDigits", "Unlensed"]
    gold = LabelSet(areas=("Addition",), scopes=("OneDigit",))
    assert catalog.supplied_lenses(gold) == ("digits",)
    assert catalog.supplied_lenses([IRI + "Negative", "OneDigit"]) == ("digits", "sign")
    assert catalog.supervision_mask(gold, vocabulary, ["digits"]) == (True, True, False, False, True, True, True)
    assert catalog.supervision_mask([], vocabulary, []) == (True, True, False, False, False, False, True)
    assert catalog.supervision_mask(["Negative", "TwoDigits"], vocabulary, ["digits", "sign"]) == (True,) * len(vocabulary)
    assert catalog.supervision_mask([], vocabulary, ["digits", "sign"]) == (True,) * len(vocabulary)
    assert catalog.supplied_lenses(["Unlensed"]) == ()


def test_catalog_is_immutable_and_preserves_independent_provenance():
    catalog = load()
    assert catalog.lenses["digits"].root == "Digits"  # An organizational root is deliberately not a member.
    assert catalog.lenses["digits"].members == frozenset({"OneDigit", "TwoDigits"})
    assert catalog.members == frozenset({"OneDigit", "TwoDigits", "Negative", "Nonnegative"})
    assert catalog.lens_by_label["Nonnegative"] == "sign"
    assert catalog.conflicts[0].lens_id == "sign"
    assert catalog.conflicts[0].labels == ("Negative", "Nonnegative")
    assert catalog.identity["dataset"] == {"repository": "owner/data", "release": "v0.37.0-02", "revision": "a" * 40}
    assert catalog.identity["source_sha"] == "b" * 40
    assert catalog.identity["sha256"] == catalog.sha256
    identity = catalog.identity
    identity["ontology"]["version"] = "tampered"
    assert catalog.identity["ontology"]["version"] == "v0.37.0"
    with pytest.raises(TypeError):
        catalog.lenses["new"] = catalog.lenses["digits"]
    with pytest.raises(FrozenInstanceError):
        catalog.lenses["digits"].root = "Sign"
    assert not hasattr(catalog, "filter_labels")  # Lenses are supervision, not an inference-query option.


def test_explicit_pins_and_historical_absence():
    content = json.dumps(payload()).encode()
    dataset = configured(content)
    pins = dataset.pop("lens_catalog")
    assert lens_catalog_pins(dataset) is None
    assert LensCatalog.from_bytes(content, tiny_ontology(), dataset, pins).sha256 == pins["sha256"]
    with pytest.raises(LensCatalogError, match="required"):
        LensCatalog.from_bytes(content, tiny_ontology(), dataset)
    dataset["lens_catalog"] = pins
    with pytest.raises(LensCatalogError, match="differ from the dataset recipe"):
        LensCatalog.from_bytes(content, tiny_ontology(), dataset, {**pins, "source_sha": "d" * 40})
    copied = lens_catalog_pins(dataset)
    copied["sha256"] = "d" * 64
    assert dataset["lens_catalog"]["sha256"] == pins["sha256"]


@pytest.mark.parametrize("bad", [None, [], "catalog"])
def test_rejects_nonobject_dataset_configuration(bad):
    with pytest.raises(LensCatalogError, match="dataset config"):
        lens_catalog_pins(bad)


@pytest.mark.parametrize("mutation", [
    lambda p: p.update(extra="x"), lambda p: p.pop("source_sha"),
    lambda p: p.update(sha256="x"), lambda p: p.update(source_sha="main"),
    lambda p: p.update(lens_policy_hash="x"), lambda p: p.update(path=""),
    *[lambda p, path=path: p.update(path=path) for path in
      ("/root", "../escape", "a/../b", "a\\b", "C:/drive", "./file", "a//b", "a/", "file?x", "file#x", " x", "x\0y")],
])
def test_rejects_unpinned_or_escaping_catalog_paths(mutation):
    dataset = configured()
    mutation(dataset["lens_catalog"])
    with pytest.raises(LensCatalogError):
        lens_catalog_pins(dataset)


def test_explicit_null_policy_is_not_historical_absence():
    with pytest.raises(LensCatalogError, match="pins"):
        lens_catalog_pins({"lens_catalog": None})


@pytest.mark.parametrize("raw", [b"not json", b"\xff", b'{"schema_version":1,"schema_version":1}'])
def test_rejects_malformed_or_ambiguous_json(raw):
    with pytest.raises(LensCatalogError):
        LensCatalog.from_bytes(raw, tiny_ontology(), configured(raw))


def test_rejects_hash_changes_and_nonbyte_content_before_decoding():
    with pytest.raises(LensCatalogError, match="SHA256"):
        LensCatalog.from_bytes(b"changed", tiny_ontology(), configured())
    with pytest.raises(LensCatalogError, match="bytes"):
        LensCatalog.from_bytes("text", tiny_ontology(), configured())


@pytest.mark.parametrize("mutation", [
    lambda d: d.update(revision="main"), lambda d: d.update(repository="invalid"),
    lambda d: d.update(repository="other/data"), lambda d: d.update(release="v0.37.0-03"),
    lambda d: d.update(release="main"), lambda d: d.update(source_ontology_version="0.36.0"),
    lambda d: d.update(source_ontology_version="v0.37.0"),
    lambda d: d["lens_catalog"].update(source_sha="d" * 40),
    lambda d: d["lens_catalog"].update(lens_policy_hash="d" * 64),
])
def test_rejects_mismatched_download_release_source_and_policy(mutation):
    content = json.dumps(payload()).encode()
    dataset = configured(content)
    mutation(dataset)
    with pytest.raises(LensCatalogError):
        LensCatalog.from_bytes(content, tiny_ontology(), dataset)


@pytest.mark.parametrize("mutation", [
    lambda p: p.update(extra=True), lambda p: p.update(schema_version=True),
    lambda p: p["supervision"].update(filename="../lens-supervision.json"),
    lambda p: p["supervision"].update(schema_version=True),
    lambda p: p.update(schema_version=1), lambda p: p.update(catalog=[]),
    lambda p: p["dataset"].update(extra=True), lambda p: p["source"].update(extra=True),
    lambda p: p["ontology"].update(package="edugraph-py"),
    lambda p: p["ontology"].update(version="v0.36.0"), lambda p: p["ontology"].update(version="latest"),
    lambda p: p["ontology"].update(dependency=""), lambda p: p["ontology"].update(resolved=None),
    lambda p: p["ontology"].update(integrity="sha256-abc"),
    lambda p: p["ontology"].update(integrity="sha512-YQ=="),
    lambda p: p["ontology"].update(integrity="sha512-abcde"),
    lambda p: p["catalog"].update(version=True), lambda p: p["catalog"].update(version=2),
    lambda p: p["catalog"].update(lenses=[]), lambda p: p["catalog"].update(lenses={}),
    lambda p: p["catalog"].update(conflicts={}),
    lambda p: p["catalog"]["lenses"].reverse(),
    lambda p: p["catalog"]["lenses"][0].update(id="bad ID"),
    lambda p: p["catalog"]["lenses"][1].update(id="digits"),
    lambda p: p["catalog"]["lenses"][0].update(completeness="guess"),
    lambda p: p["catalog"]["lenses"][0].update(root=IRI + "Missing"),
    lambda p: p["catalog"]["lenses"][0].update(root=IRI + "Addition"),
    lambda p: p["catalog"]["lenses"][0].update(members=[]),
    lambda p: p["catalog"]["lenses"][0].update(members="OneDigit"),
    lambda p: p["catalog"]["lenses"][0].update(members=[IRI + "Missing"]),
    lambda p: p["catalog"]["lenses"][0].update(members=[IRI + "Addition"]),
    lambda p: p["catalog"]["lenses"][0].update(members=[IRI + "Digits"]),
    lambda p: p["catalog"]["lenses"][0].update(members=[IRI + "OneDigit"] * 2),
    lambda p: p["catalog"]["lenses"][0]["members"].reverse(),
    lambda p: p["catalog"]["lenses"][0].update(members=[IRI + "Negative"]),
    lambda p: p["catalog"]["conflicts"][0].update(lensId="missing"),
    lambda p: p["catalog"]["conflicts"][0].update(labels=[IRI + "Negative"]),
    lambda p: p["catalog"]["conflicts"][0].update(labels=[IRI + "OneDigit", IRI + "TwoDigits"]),
    lambda p: p["catalog"]["conflicts"].append(copy.deepcopy(p["catalog"]["conflicts"][0])),
    lambda p: p["catalog"]["conflicts"].append({"id": "A", "lensId": "sign", "labels": [IRI + "Negative", IRI + "Nonnegative"]}),
])
def test_rejects_malformed_catalog_membership_and_provenance(mutation):
    value = payload()
    mutation(value)
    with pytest.raises(LensCatalogError):
        load(value)


def test_rejects_installed_ontology_mismatch_and_release_alignment():
    content = json.dumps(payload()).encode()
    with pytest.raises(LensCatalogError, match="versions"):
        LensCatalog.from_bytes(content, replace(tiny_ontology(), package_version="0.36.0"), configured(content))
    value = payload()
    value["dataset"]["revision"] = "v0.36.0-01"
    content = json.dumps(value).encode()
    dataset = configured(content)
    dataset["release"] = "v0.36.0-01"
    with pytest.raises(LensCatalogError, match="versions"):
        LensCatalog.from_bytes(content, tiny_ontology(), dataset)


@pytest.mark.parametrize("values", ["OneDigit", b"OneDigit", None, {"OneDigit": True}, [None], ["Missing"], ["Digits"], ["https://elsewhere/OneDigit"]])
def test_supervision_does_not_hide_invalid_ontology_labels(values):
    with pytest.raises(LensCatalogError):
        load().supplied_lenses(values)


def test_head_columns_cannot_alias_the_same_label():
    with pytest.raises(LensCatalogError, match="repeats"):
        load().supervision_mask([], ["OneDigit", IRI + "OneDigit"], [])


def prepared(tmp_path):
    content = json.dumps(payload()).encode()
    config = configured(content)
    catalog = LensCatalog.from_bytes(content, tiny_ontology(), config)
    (tmp_path / "label-lenses.json").write_bytes(content)
    manifest = {"recipe": {"dataset": config}, "files_sha256": {"label-lenses.json": catalog.sha256},
                "lens_catalog": catalog.identity}
    return manifest


def test_prepared_catalog_is_bound_to_files_and_recorded_identity(tmp_path):
    manifest = prepared(tmp_path)
    loaded = load_prepared_lenses(tmp_path, manifest, tiny_ontology())
    assert loaded.identity == manifest["lens_catalog"]
    assert load_prepared_lenses(tmp_path, {"recipe": {"dataset": {}}}, tiny_ontology()) is None
    assert load_prepared_lenses(tmp_path, {"recipe": {"ontology_version": "0.30.0"}}, tiny_ontology()) is None
    with pytest.raises(LensCatalogError, match="dataset config"):
        load_prepared_lenses(tmp_path, {"recipe": {"dataset": None}}, tiny_ontology())
    for field in ("files_sha256", "lens_catalog"):
        changed = copy.deepcopy(manifest)
        changed.pop(field)
        with pytest.raises(LensCatalogError, match="manifest|identity"):
            load_prepared_lenses(tmp_path, changed, tiny_ontology())
    (tmp_path / "label-lenses.json").write_bytes(b"changed")
    with pytest.raises(LensCatalogError, match="SHA256"):
        load_prepared_lenses(tmp_path, manifest, tiny_ontology())
    (tmp_path / "label-lenses.json").unlink()
    with pytest.raises(LensCatalogError, match="missing"):
        load_prepared_lenses(tmp_path, manifest, tiny_ontology())


def test_prepared_catalog_rejects_resolved_path_escape(tmp_path, monkeypatch):
    manifest = prepared(tmp_path)
    real_resolve = Path.resolve
    def outside(path, *args, **kwargs):
        return tmp_path.parent / "outside.json" if path.name == "label-lenses.json" else real_resolve(path, *args, **kwargs)
    monkeypatch.setattr(Path, "resolve", outside)
    with pytest.raises(LensCatalogError, match="escapes"):
        load_prepared_lenses(tmp_path, manifest, tiny_ontology())


def test_historical_catalog_cannot_be_used_with_current_ontology():
    content = (Path(__file__).parent / "fixtures" / "label-lenses-v0.37.0-02.json").read_bytes()
    dataset = {"repository": "christian-bick/edugraph-exercises", "release": "v0.37.0-02",
               "revision": "79de01d322c3d4090c0bfb901003bb6311418447", "source_ontology_version": "0.37.0",
               "lens_catalog": {"path": "label-lenses.json", "sha256": "a464d009cc98accbc8a55daf0512b3a888f98c224b99fe7955ee5afe2ecdb439",
                                "source_sha": "81625da4c9df9909a1e213c917597fa833466823",
                                "lens_policy_hash": "c0365efc1ac19049892b9b11cd327cd350b694c1b0fb509575c3d8b72f648913"}}
    with pytest.raises(LensCatalogError, match="catalog release"):
        LensCatalog.from_bytes(content, OntologyCatalog.load(ONTOLOGY_VERSION), dataset)


def test_schema_two_fixture_against_pinned_ontology():
    config = recipe()
    ontology = OntologyCatalog.load(config["ontology_version"])
    catalog = LensCatalog.from_bytes(schema_two_catalog(config["dataset"]), ontology, config["dataset"])
    assert len(ontology.eligible_labels) == 1_355
    assert "OperandCardinality" not in catalog.members
    assert catalog.supervision_mask(["DecimalDividend"], ["DecimalDividend", "DecimalDivisor", "IntegerDividend"],
                                    ["dividendType"]) == (True, False, True)
    assert catalog.supplied_lenses(ontology.labels(["Addition", "ThreeOperands", "TwoDigitLargestOperand"])) == ("largestOperandDigits", "operandCount")
    assert "LargestOperandDigitCount" not in catalog.members
    assert catalog.supervision_mask(["ThreeOperands"], ["TwoOperands", "ThreeOperands", "SingleDigitDivisor", "Addition"], ["operandCount"]) == (True, True, False, True)


def schema_two_catalog(dataset):
    """Small test-only families for the current ontology, independent of historical releases."""
    families = {
        "base": ("NumericBase", "Base16"),
        "dividendType": ("DividendNumberType", "DecimalDividend", "IntegerDividend"),
        "divisorDigits": ("DivisorDigitCount", "SingleDigitDivisor", "TwoDigitDivisor"),
        "divisorType": ("DivisorNumberType", "DecimalDivisor", "IntegerDivisor"),
        "largestOperandDigits": ("LargestOperandDigitCount", "SingleDigitLargestOperand", "TwoDigitLargestOperand"),
        "numberKind": ("NumericSpace", "HalfFractions", "ProperFractions"),
        "operandCount": ("OperandCardinality", "ThreeOperands", "TwoOperands"),
        "sign": ("NumericSign", "NumbersWithNegatives", "NumbersWithoutNegatives"),
        "smallestOperandDigits": ("SmallestOperandDigitCount", "SingleDigitSmallestOperand", "TwoDigitSmallestOperand"),
    }
    value = payload()
    value["dataset"].update(repository=dataset["repository"], revision=dataset["release"])
    value["ontology"]["version"] = "v" + dataset["source_ontology_version"]
    value["catalog"]["lenses"] = [
        {"id": key, "root": IRI + root, "completeness": "owner-contract",
         "members": [IRI + label for label in members]}
        for key, (root, *members) in families.items()
    ]
    value["catalog"]["conflicts"][0]["labels"] = [IRI + label for label in families["sign"][1:]]
    content = json.dumps(value).encode()
    dataset["lens_catalog"] = configured(content)["lens_catalog"]
    return content


def companion(dataset, content, rows):
    release = json.loads(content)
    data = {field: release[field] for field in ("dataset", "source", "ontology")}
    data.update(schema_version=1, catalog_sha256=hashlib.sha256(content).hexdigest(),
                evidence_sha256="e" * 64, supervision_policy_hash="f" * 64, rows=rows)
    raw = json.dumps(data).encode()
    dataset["lens_supervision"] = {"sha256": hashlib.sha256(raw).hexdigest(),
                                   "evidence_sha256": "e" * 64, "supervision_policy_hash": "f" * 64}
    return raw


@pytest.mark.parametrize("mutation", [
    lambda v: v.update(schema_version=True),
    lambda v: v.update(catalog_sha256="b" * 64),
    lambda v: v.update(supervision_policy_hash="b" * 64),
    lambda v: v.update(evidence_sha256="b" * 64),
    lambda v: v["source"].update(sha="a" * 40),
    lambda v: v["ontology"].update(version="v0.38.0"),
    lambda v: v["dataset"].update(revision="v0.37.0-03"),
    lambda v: v["rows"].pop(),
    lambda v: v["rows"].reverse(),
    lambda v: v["rows"][1].update(split="train"),
    lambda v: v["rows"][0].update(file_name="../x.png"),
    lambda v: v["rows"][0].update(active_lens_ids=[]),
    lambda v: v["rows"][0].update(active_lens_ids=["digits", "unknown"]),
    lambda v: v["rows"][0].update(active_lens_ids=["digits", "digits"]),
    lambda v: v["rows"][0].update(active_lens_ids=["sign", "digits"]),
])
def test_rejects_bad_companion_even_with_matching_file_digest(mutation):
    content = json.dumps(payload()).encode()
    dataset = configured(content)
    metadata = {split: [{"file_name": "x.png", "labels": ["OneDigit"]}] for split in ("train", "validation")}
    value = json.loads(companion(dataset, content, [
        {"split": split, "file_name": "x.png", "active_lens_ids": ["digits"]} for split in metadata]))
    mutation(value)
    raw = json.dumps(value).encode()
    dataset["lens_supervision"]["sha256"] = hashlib.sha256(raw).hexdigest()
    with pytest.raises(LensCatalogError):
        supervision_rows(raw, dataset, load(), metadata)


def test_companion_pins_and_immutable_revision():
    dataset = configured()
    dataset["release"] = dataset["revision"]
    value = payload()
    value["dataset"]["revision"] = dataset["release"]
    content = json.dumps(value).encode()
    dataset["lens_catalog"]["sha256"] = hashlib.sha256(content).hexdigest()
    catalog = LensCatalog.from_bytes(content, tiny_ontology(), dataset)
    with pytest.raises(LensCatalogError, match="pins"):
        supervision_rows(b"", dataset, catalog, {})
    raw = companion(dataset, content, [])
    with pytest.raises(LensCatalogError, match="SHA256"):
        supervision_rows(raw + b" ", dataset, catalog, {})
    dataset["lens_supervision"]["sha256"] = hashlib.sha256(b"{").hexdigest()
    with pytest.raises(LensCatalogError, match="UTF-8 JSON"):
        supervision_rows(b"{", dataset, catalog, {})
