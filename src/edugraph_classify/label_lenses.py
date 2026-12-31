"""Released lens membership and per-image supervision; no inference controls.

The dataset owns family boundaries. This loader validates the released snapshot
against the pinned ontology without rebuilding families through graph traversal.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import MappingProxyType

from .contracts import LabelSet
from .ontology import OntologyCatalog

SUPERVISION_FILE = "lens-supervision.json"


class LensCatalogError(ValueError):
    """The released catalog or its independently pinned identity is invalid."""


def _object(value: object, keys: set[str], context: str) -> Mapping:
    if not isinstance(value, Mapping) or set(value) != keys:
        raise LensCatalogError(f"invalid {context} fields")
    return value


def _text(value: object, context: str, pattern: str | None = None) -> str:
    if not isinstance(value, str) or not value or value.strip() != value or "\0" in value:
        raise LensCatalogError(f"invalid {context}")
    if pattern is not None and re.fullmatch(pattern, value) is None:
        raise LensCatalogError(f"invalid {context}")
    return value


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise LensCatalogError(f"duplicate catalog JSON field {key!r}")
        result[key] = value
    return result


def _strings(value: object, context: str, *, minimum: int = 1) -> tuple[str, ...]:
    if not isinstance(value, list) or len(value) < minimum:
        raise LensCatalogError(f"invalid {context}")
    values = tuple(_text(item, context) for item in value)
    if len(set(values)) != len(values) or values != tuple(sorted(values)):
        raise LensCatalogError(f"{context} must be unique and sorted")
    return values


def _pins(value: object) -> dict[str, str]:
    pins = _object(value, {"path", "sha256", "source_sha", "lens_policy_hash"}, "lens catalog pins")
    path = _text(pins["path"], "lens catalog path")
    relative = PurePosixPath(path)
    if (relative.is_absolute() or any(part in ("", ".", "..") for part in path.split("/"))
            or "\\" in path or ":" in path or "?" in path or "#" in path):
        raise LensCatalogError("lens catalog path must be a safe relative artifact path")
    return {"path": path, "sha256": _text(pins["sha256"], "catalog SHA256", r"[a-f0-9]{64}"),
            "source_sha": _text(pins["source_sha"], "dataset source SHA", r"[a-f0-9]{40}"),
            "lens_policy_hash": _text(pins["lens_policy_hash"], "lens policy hash", r"[a-f0-9]{64}")}


def lens_catalog_pins(dataset_config: Mapping) -> dict[str, str] | None:
    """An absent pin preserves historical supervision; an explicit null is invalid."""
    if not isinstance(dataset_config, Mapping):
        raise LensCatalogError("dataset config must be an object")
    return _pins(dataset_config["lens_catalog"]) if "lens_catalog" in dataset_config else None


@dataclass(frozen=True, slots=True)
class LabelLens:
    id: str
    root: str
    members: frozenset[str]
    completeness: str = "owner-contract"


@dataclass(frozen=True, slots=True)
class LensConflict:
    id: str
    lens_id: str
    labels: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class LensCatalog:
    lenses: Mapping[str, LabelLens]
    lens_by_label: Mapping[str, str]
    members: frozenset[str]
    conflicts: tuple[LensConflict, ...]
    sha256: str
    _identity_json: str = field(repr=False)
    _ontology: OntologyCatalog = field(repr=False)
    _names_by_iri: Mapping[str, str] = field(repr=False)

    @classmethod
    def from_bytes(cls, content: bytes, ontology: OntologyCatalog,
                   dataset_config: Mapping, expected_pins: Mapping | None = None) -> LensCatalog:
        """Validate exact release bytes before exposing any supervision membership.

        ``dataset.revision`` in the sidecar identifies its release. The recipe's
        immutable HF commit is the download revision. ``source.sha`` identifies
        dataset source, independently of the classifier's conversion commit.
        The upstream policy hash also binds ontology assertions and is opaque
        here: it is not the digest of the membership-only catalog JSON.
        """
        configured = lens_catalog_pins(dataset_config)
        pins = _pins(expected_pins) if expected_pins is not None else configured
        if pins is None:
            raise LensCatalogError("lens catalog pins are required")
        if configured is not None and configured != pins:
            raise LensCatalogError("explicit catalog pins differ from the dataset recipe")
        if not isinstance(content, bytes):
            raise LensCatalogError("catalog content must be bytes")
        digest = hashlib.sha256(content).hexdigest()
        if digest != pins["sha256"]:
            raise LensCatalogError("catalog SHA256 differs from its pinned bytes")
        try:
            value = json.loads(content.decode("utf-8"), object_pairs_hook=_unique_object)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise LensCatalogError("catalog must be valid UTF-8 JSON") from error
        release = _object(value, {"schema_version", "dataset", "source", "ontology",
                                  "lens_policy_hash", "catalog", "supervision"}, "catalog release")
        if type(release["schema_version"]) is not int or release["schema_version"] != 2:
            raise LensCatalogError("unsupported lens catalog release schema")
        binding = _object(release["supervision"], {"filename", "schema_version"}, "supervision binding")
        if (binding["filename"] != SUPERVISION_FILE or type(binding["schema_version"]) is not int
                or binding["schema_version"] != 1 or pins["path"] == SUPERVISION_FILE):
            raise LensCatalogError("invalid supervision companion binding")
        repository = _text(dataset_config.get("repository"), "dataset repository",
                           r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*")
        revision = _text(dataset_config.get("revision"), "immutable dataset revision", r"[a-f0-9]{40}")
        tag = _text(dataset_config.get("release"), "dataset release")
        if tag != revision and not re.fullmatch(r"v\d+\.\d+\.\d+(?:-\d+)?", tag):
            raise LensCatalogError("dataset release must be a version tag or the pinned revision")
        dataset = _object(release["dataset"], {"repository", "revision"}, "catalog dataset")
        if dataset != {"repository": repository, "revision": tag}:
            raise LensCatalogError("catalog dataset differs from the pinned release")
        source = _object(release["source"], {"sha"}, "catalog source")
        if source["sha"] != pins["source_sha"] or release["lens_policy_hash"] != pins["lens_policy_hash"]:
            raise LensCatalogError("catalog source or policy differs from its pins")
        provenance = _object(release["ontology"], {"package", "version", "dependency", "resolved", "integrity"},
                             "catalog ontology provenance")
        version_pattern = r"\d+\.\d+\.\d+(?:-[a-zA-Z0-9.-]+)?"
        expected_version = _text(dataset_config.get("source_ontology_version"), "dataset ontology version",
                                 version_pattern)
        released_version = _text(provenance["version"], "catalog ontology version", "v?" + version_pattern).removeprefix("v")
        if (provenance["package"] != "edugraph-ts" or released_version != expected_version
                or ontology.package_version != expected_version
                or (tag != revision and tag[1:].split("-")[0] != expected_version)):
            raise LensCatalogError("catalog, dataset and installed ontology versions must agree")
        for name in ("dependency", "resolved"):
            _text(provenance[name], f"ontology {name}")
        integrity = _text(provenance["integrity"], "ontology integrity", r"sha512-[A-Za-z0-9+/]+={0,2}")
        try:
            if len(base64.b64decode(integrity[7:], validate=True)) != 64:
                raise ValueError("wrong digest size")
        except ValueError as error:
            raise LensCatalogError("invalid ontology integrity digest") from error
        snapshot = _object(release["catalog"], {"version", "lenses", "conflicts"}, "lens snapshot")
        if type(snapshot["version"]) is not int or snapshot["version"] != 1:
            raise LensCatalogError("unsupported lens snapshot version")
        if not isinstance(snapshot["lenses"], list) or not snapshot["lenses"]:
            raise LensCatalogError("lenses must be a nonempty array")
        names_by_iri = {iri: name for name, iri in ontology.iris.items()}

        def scope(iri: object, *, eligible: bool) -> str:
            name = names_by_iri.get(_text(iri, "Scope IRI"))
            if name is None or ontology.dimensions.get(name) != "scopes":
                raise LensCatalogError(f"unknown Scope IRI {iri!r}")
            if eligible and name not in ontology.eligible_labels:
                raise LensCatalogError(f"lens member {name!r} is not eligible for direct labeling")
            return name

        lenses, membership = {}, {}
        for item in snapshot["lenses"]:
            item = _object(item, {"id", "root", "completeness", "members"}, "lens")
            lens_id = _text(item["id"], "lens ID", r"[A-Za-z][A-Za-z0-9_-]*")
            if lens_id in lenses or item["completeness"] != "owner-contract":
                raise LensCatalogError("duplicate lens ID or unsupported completeness contract")
            root = scope(item["root"], eligible=False)
            members = frozenset(scope(iri, eligible=True) for iri in _strings(item["members"], "lens members"))
            if members & membership.keys():
                raise LensCatalogError("lens families overlap")
            lenses[lens_id] = LabelLens(lens_id, root, members)
            membership.update(dict.fromkeys(members, lens_id))
        if list(lenses) != sorted(lenses):
            raise LensCatalogError("lens IDs must be sorted")
        if not isinstance(snapshot["conflicts"], list):
            raise LensCatalogError("conflicts must be an array")
        conflicts, conflict_ids = [], set()
        for item in snapshot["conflicts"]:
            item = _object(item, {"id", "lensId", "labels"}, "lens conflict")
            conflict_id = _text(item["id"], "conflict ID")
            lens_id = _text(item["lensId"], "conflict lens ID")
            if conflict_id in conflict_ids or lens_id not in lenses:
                raise LensCatalogError("duplicate conflict ID or unknown conflict lens")
            labels = tuple(scope(iri, eligible=True) for iri in _strings(item["labels"], "conflict labels", minimum=2))
            if any(membership.get(label) != lens_id for label in labels):
                raise LensCatalogError("conflict labels must belong to their declared lens")
            conflicts.append(LensConflict(conflict_id, lens_id, labels))
            conflict_ids.add(conflict_id)
        if [rule.id for rule in conflicts] != sorted(conflict_ids):
            raise LensCatalogError("conflict IDs must be sorted")
        identity = {**pins, "schema_version": 2, "catalog_version": 1,
                    "dataset": {"repository": repository, "release": tag, "revision": revision},
                    "ontology": dict(provenance)}
        if "lens_supervision" in dataset_config:
            identity["lens_supervision"] = supervision_pins(dataset_config)
        return cls(MappingProxyType(lenses), MappingProxyType(membership), frozenset(membership),
                   tuple(conflicts), digest, json.dumps(identity, sort_keys=True), ontology,
                   MappingProxyType(names_by_iri))

    @property
    def identity(self) -> dict:
        """Fresh JSON-compatible provenance; callers cannot mutate the registry."""
        return json.loads(self._identity_json)

    def _normalize(self, values: Iterable[str] | LabelSet) -> tuple[str, ...]:
        if isinstance(values, LabelSet):
            values = (*values.areas, *values.scopes, *values.abilities)
        if isinstance(values, (str, bytes, Mapping)) or not isinstance(values, Iterable):
            raise LensCatalogError("labels must be an iterable of ontology identifiers")
        normalized = []
        for value in values:
            value = _text(value, "ontology label")
            name = self._names_by_iri.get(value, value)
            if name not in self._ontology.eligible_labels:
                raise LensCatalogError(f"unknown or ineligible ontology label {value!r}")
            normalized.append(name)
        return tuple(normalized)

    def supplied_lenses(self, gold: Iterable[str] | LabelSet) -> tuple[str, ...]:
        """Identify supplied families for consistency checks only."""
        return tuple(sorted({self.lens_by_label[label] for label in self._normalize(gold)
                             if label in self.lens_by_label}))

    def validate_active(self, gold: Iterable[str] | LabelSet, active: object) -> tuple[str, ...]:
        ids = _strings(active, "supervision active lens IDs", minimum=0)
        if set(ids) - self.lenses.keys() or not set(self.supplied_lenses(gold)).issubset(ids):
            raise LensCatalogError("supervision contains unknown lenses or suppresses supplied gold")
        return ids

    def supervision_mask(self, gold: Iterable[str] | LabelSet, vocabulary: Iterable[str],
                         active_lenses: list[str]) -> tuple[bool, ...]:
        """Every member of an active empty family is a supervised negative."""
        active = frozenset(self.validate_active(gold, active_lenses))
        names = self._normalize(vocabulary)
        if len(set(names)) != len(names):
            raise LensCatalogError("supervision vocabulary repeats a label")
        return tuple(label not in self.lens_by_label or self.lens_by_label[label] in active for label in names)


def supervision_pins(dataset: Mapping) -> dict[str, str]:
    keys = {"sha256", "evidence_sha256", "supervision_policy_hash"}
    pins = _object(dataset.get("lens_supervision"), keys, "lens supervision pins")
    return {key: _text(pins[key], key, r"[a-f0-9]{64}") for key in sorted(keys)}


def supervision_rows(content: bytes, dataset: Mapping, catalog: LensCatalog,
                     metadata: Mapping[str, list[dict]]) -> dict[str, list[str]]:
    """Bind the whole release before sampling, including unselected renderings."""
    pins = supervision_pins(dataset)
    if hashlib.sha256(content).hexdigest() != pins["sha256"]:
        raise LensCatalogError("supervision SHA256 differs from its pinned bytes")
    identity = catalog.identity
    header = {
        "schema_version": 1,
        "dataset": {"repository": identity["dataset"]["repository"], "revision": identity["dataset"]["release"]},
        "source": {"sha": identity["source_sha"]},
        "ontology": identity["ontology"],
        "catalog_sha256": catalog.sha256,
        "evidence_sha256": pins["evidence_sha256"],
        "supervision_policy_hash": pins["supervision_policy_hash"],
    }
    try:
        decoded = json.loads(content.decode("utf-8"), object_pairs_hook=_unique_object)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise LensCatalogError("supervision must be valid UTF-8 JSON") from error
    value = _object(decoded, {*header, "rows"}, "supervision release")
    if (type(value["schema_version"]) is not int or any(value[k] != v for k, v in header.items())
            or not isinstance(value["rows"], list)):
        raise LensCatalogError("supervision release differs from catalog or pinned provenance")
    gold = {(split, row["file_name"]): row["labels"] for split, rows in metadata.items() for row in rows}
    if len(value["rows"]) != len(gold):
        raise LensCatalogError("supervision must cover all official metadata rows")
    result = {}
    for entry, key in zip(value["rows"], sorted(gold), strict=True):
        row = _object(entry, {"split", "file_name", "active_lens_ids"}, "supervision row")
        if (row["split"], row["file_name"]) != key:
            raise LensCatalogError(f"expected unique sorted supervision row for {key}")
        result["/".join(key)] = list(catalog.validate_active(gold[key], row["active_lens_ids"]))
    return result


def load_prepared_lenses(run: Path, manifest: Mapping, ontology: OntologyCatalog) -> LensCatalog | None:
    """Reload pinned supervision from a prepared run, without fetching anything."""
    dataset = manifest["recipe"].get("dataset", {})
    pins = lens_catalog_pins(dataset)
    if pins is None:
        return None
    if manifest.get("files_sha256", {}).get(pins["path"]) != pins["sha256"]:
        raise LensCatalogError("prepared manifest does not bind the pinned lens artifact")
    path = run / pins["path"]
    if not path.resolve().is_relative_to(run.resolve()):
        raise LensCatalogError("prepared lens artifact escapes the run directory")
    try:
        content = path.read_bytes()
    except OSError as error:
        raise LensCatalogError("prepared lens artifact is missing or unreadable") from error
    catalog = LensCatalog.from_bytes(content, ontology, dataset)
    if manifest.get("lens_catalog") != catalog.identity:
        raise LensCatalogError("prepared lens catalog identity is missing or inconsistent")
    return catalog
