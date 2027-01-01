"""Pair report-only rule evidence with saved validation views without altering scores."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from .label_lenses import _object, _strings, _text, _unique_object, lens_catalog_pins, supervision_pins
from .learning_data import safe_relative

_HASHES = ("supervision_sha256", "catalog_sha256", "policy_hash", "audit_policy_hash", "evidence_sha256")
_SHA256 = r"[a-f0-9]{64}"
_ID = r"[A-Za-z][A-Za-z0-9_-]*"


def _read(path: Path) -> tuple[dict, dict, list]:
    content = path.read_bytes()
    value = json.loads(content.decode("utf-8"), object_pairs_hook=_unique_object)
    _object(value, {"version", "release", "source", "ontology", *_HASHES, "families", "rows"}, "lens audit")
    if type(value["version"]) is not int or value["version"] != 1:
        raise ValueError("unsupported lens audit version")
    release = _text(value["release"], "audit release", r"v\d+\.\d+\.\d+(?:-\d+)?")
    if value["ontology"] != release[1:].split("-")[0]:
        raise ValueError("lens audit release and ontology disagree")
    _text(value["source"], "audit source", r"[a-f0-9]{40}")
    for key in _HASHES:
        _text(value[key], key, _SHA256)
    if not isinstance(value["rows"], list) or not value["rows"]:
        raise ValueError("lens audit needs validation rows")
    meta = {key: value[key] for key in ("release", "source", "ontology", *_HASHES)}
    meta["sha256"] = hashlib.sha256(content).hexdigest()
    return meta, value["families"], value["rows"]


def _check_pins(manifest: dict, meta: dict) -> None:
    recipe = manifest["recipe"]
    dataset = recipe["dataset"]
    catalog, supervision = lens_catalog_pins(dataset), supervision_pins(dataset)
    if not catalog or dataset["source_ontology_version"] != recipe["ontology_version"]:
        raise ValueError("lens audit needs consistent catalog and ontology pins")
    expected = {"release": dataset["release"], "ontology": recipe["ontology_version"],
                "source": catalog["source_sha"], "catalog_sha256": catalog["sha256"],
                "supervision_sha256": supervision["sha256"], "evidence_sha256": supervision["evidence_sha256"],
                "policy_hash": supervision["supervision_policy_hash"]}
    if not expected.items() <= meta.items():
        raise ValueError("lens audit differs from the prepared release pins")


def _members(families: dict) -> dict[str, str]:
    if not isinstance(families, dict) or not families:
        raise ValueError("missing lens audit families")
    result = {}
    for lens, names in families.items():
        _text(lens, "audit lens ID", _ID)
        for name in _strings(names, "audit members"):
            _text(name, "audit label", _ID)
            if name in result:
                raise ValueError("lens audit families overlap")
            result[name] = lens
    return result


def _view(row: dict) -> tuple[str, bool]:
    if type(row["solution"]) is not bool:
        raise ValueError("invalid lens audit solution flag")
    return _text(row["image_sha256"], "image SHA256", _SHA256), row["solution"]


def _validation_rows(rows: list, members: dict) -> dict[str, dict]:
    lenses = set(members.values())
    result = {}
    for row in rows:
        _object(row, {"file_name", "image_sha256", "solution", "gold", "active", "required"}, "lens audit row")
        name = safe_relative(_text(row["file_name"], "audit file name"))
        if name in result:
            raise ValueError("duplicate lens audit file name")
        _view(row)
        gold = _strings(row["gold"], "audit gold", minimum=0)
        for label in gold:
            _text(label, "audit label", _ID)
        supplied = {members[label] for label in gold if label in members}
        active = set(_strings(row["active"], "audit active lenses", minimum=0))
        if not supplied <= active <= lenses:
            raise ValueError("lens audit has unknown active families or suppresses supplied gold")
        required = row["required"]
        if not isinstance(required, dict) or not required.keys() <= lenses - active:
            raise ValueError("rule evidence must refer to inactive lens families")
        for rules in required.values():
            for rule in _strings(rules, "audit rules"):
                _text(rule, "audit rule ID", _ID)
        result[name] = {**row, "supplied": sorted(supplied)}
    return result


def load_lens_audit(path: Path, manifest: dict, examples: list[dict], families: dict[str, list[str]]) -> dict:
    """Use exact release identities for schema 2 and unique PNG/view pairs for historical reports."""
    schema = manifest.get("lens_catalog", {}).get("schema_version")
    if type(schema) is not int or schema not in (1, 2):
        raise ValueError("lens audit requires a lens-aware preparation")
    meta, target, records = _read(path)
    members = _members(target)
    rows = _validation_rows(records, members)
    if schema == 2:
        _check_pins(manifest, meta)
        if families != target:
            raise ValueError("lens audit families differ from the prepared catalog")
        validation = [ex for ex in examples if ex["split"] in ("validation", "final_validation")]
    else:
        # A filename can be reused for a different rendering or renamed across releases.
        # A repeated view on either side cannot establish a one-to-one pairing.
        validation = [ex for ex in examples if ex["split"] == "validation"]
        original_counts = Counter(map(_view, validation))
        target_counts = Counter(map(_view, records))
        unique = {_view(row): row for row in rows.values() if target_counts[_view(row)] == 1}

    matched = {}
    for example in validation:
        key = example["id"]
        if schema == 2:
            name = example["file_name"]
            row = rows.get(name)
            if (not row or key != f"validation/{name}" or _view(row) != _view(example)
                    or row["active"] != example["active_lenses"]):
                raise ValueError(f"lens audit is missing or disagrees with prepared view {key}")
        else:
            view = _view(example)
            if original_counts[view] != 1 or view not in unique:
                continue
            row = unique[view]
        changed = sorted(name for labels in example["gold"].values() for name in labels) != row["gold"]
        if schema == 2 and changed:
            raise ValueError(f"lens audit gold differs from preparation for {key}")
        if key in matched:
            raise ValueError("duplicate prepared validation ID in lens audit")
        matched[key] = {k: row[k] for k in ("active", "supplied", "required", "file_name", "gold")}
        matched[key]["changed"] = changed
    return {"meta": meta, "members": members, "rows": matched}
