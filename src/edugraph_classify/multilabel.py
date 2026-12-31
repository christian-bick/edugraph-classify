"""Versioned single-pass output contract; lenses affect supervision, never inference."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

from .contracts import LabelSet
from .label_lenses import lens_catalog_pins, supervision_pins

OBJECTIVE = "masked_multilabel_v1"


def uses_multilabel(config: dict) -> bool:
    return config.get("training", {}).get("objective") == OBJECTIVE


def validate_supervision(config: dict) -> None:
    """Use at every preparation/launch boundary, including in-memory recipes."""
    objective = config.get("training", {}).get("objective")
    if objective not in (None, "causal_lm", OBJECTIVE):
        raise ValueError("unsupported training objective")
    pins = lens_catalog_pins(config.get("dataset", {}))
    if bool(pins) != uses_multilabel(config):
        raise ValueError("masked multilabel training and the released lens catalog must be enabled together")
    if "lens_supervision" in config.get("dataset", {}):
        if not pins:
            raise ValueError("lens supervision pins require a lens catalog")
        supervision_pins(config["dataset"])
    if uses_multilabel(config):
        evaluation = config.get("evaluation", {})
        threshold = evaluation.get("threshold")
        if (type(threshold) not in (int, float) or not math.isfinite(threshold) or
                not 0 < threshold < 1 or type(evaluation.get("max_tokens")) is not int or
                evaluation["max_tokens"] != 0 or evaluation.get("output_mode") != "multilabel"):
            raise ValueError("multilabel evaluation requires a fixed probability threshold and zero generated tokens")


def require_generative(config: dict) -> None:
    if config.get("training", {}).get("objective") not in (None, "causal_lm"):
        raise ValueError("this text-generation path cannot preserve a multilabel head; use multilabel inference")


@dataclass(frozen=True)
class OutputPolicy:
    labels: tuple[str, ...]
    dimensions: tuple[str, ...]
    threshold: float
    ontology_version: str
    ontology_snapshot_sha256: str
    lens_catalog_sha256: str

    @classmethod
    def from_catalog(cls, ontology, lenses, threshold=0.5):
        if (lenses.identity["ontology"]["version"].removeprefix("v") != ontology.package_version or
                not lenses.members.issubset(ontology.eligible_labels)):
            raise ValueError("lens catalog differs from the output ontology")
        labels = tuple(sorted(ontology.eligible_labels))
        return cls.from_mapping({
            "version": 1, "objective": OBJECTIVE, "pooling": "last_prompt_token",
            "loss_reduction": "observed_labels_mean", "threshold": threshold,
            "labels": [{"name": name, "dimension": ontology.dimensions[name]} for name in labels],
            "ontology_version": ontology.package_version,
            "ontology_snapshot_sha256": ontology.snapshot_sha256,
            "lens_catalog_sha256": lenses.sha256,
        }, ontology)

    @classmethod
    def from_mapping(cls, value, ontology=None):
        keys = {"version", "objective", "pooling", "loss_reduction", "threshold", "labels",
                "ontology_version", "ontology_snapshot_sha256", "lens_catalog_sha256"}
        if not isinstance(value, dict) or set(value) != keys:
            raise ValueError("invalid multilabel output policy fields")
        if (type(value["version"]) is not int or value["version"] != 1 or
                value["objective"] != OBJECTIVE or value["pooling"] != "last_prompt_token" or
                value["loss_reduction"] != "observed_labels_mean"):
            raise ValueError("unsupported multilabel output policy")
        threshold = value["threshold"]
        if type(threshold) not in (int, float) or not math.isfinite(threshold) or not 0 < threshold < 1:
            raise ValueError("multilabel threshold must be finite and between zero and one")
        records = value["labels"]
        if not isinstance(records, list) or not records:
            raise ValueError("multilabel vocabulary must be nonempty")
        if any(not isinstance(row, dict) or set(row) != {"name", "dimension"} or
               not isinstance(row["name"], str) or not row["name"] or row["name"].strip() != row["name"] or
               row["dimension"] not in ("areas", "scopes", "abilities") for row in records):
            raise ValueError("invalid multilabel vocabulary entry")
        names = tuple(row["name"] for row in records)
        if names != tuple(sorted(set(names))):
            raise ValueError("multilabel columns must be unique and sorted")
        for key in ("ontology_snapshot_sha256", "lens_catalog_sha256"):
            digest = value[key]
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("invalid multilabel provenance hash")
        if (not isinstance(value["ontology_version"], str) or not value["ontology_version"] or
                value["ontology_version"].strip() != value["ontology_version"]):
            raise ValueError("missing multilabel ontology version")
        if ontology is not None and (
                names != tuple(sorted(ontology.eligible_labels)) or
                any(ontology.dimensions[row["name"]] != row["dimension"] for row in records) or
                ontology.package_version != value["ontology_version"] or
                ontology.snapshot_sha256 != value["ontology_snapshot_sha256"]):
            raise ValueError("multilabel columns differ from the pinned ontology")
        return cls(names, tuple(row["dimension"] for row in records), float(threshold),
                   value["ontology_version"], value["ontology_snapshot_sha256"], value["lens_catalog_sha256"])

    def to_mapping(self):
        return {"version": 1, "objective": OBJECTIVE, "pooling": "last_prompt_token",
                "loss_reduction": "observed_labels_mean", "threshold": self.threshold,
                "labels": [{"name": name, "dimension": dimension}
                           for name, dimension in zip(self.labels, self.dimensions)],
                "ontology_version": self.ontology_version,
                "ontology_snapshot_sha256": self.ontology_snapshot_sha256,
                "lens_catalog_sha256": self.lens_catalog_sha256}

    @property
    def sha256(self):
        return hashlib.sha256(json.dumps(self.to_mapping(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def supervision(self, gold: LabelSet, lenses, active_lenses):
        if lenses.sha256 != self.lens_catalog_sha256:
            raise ValueError("supervision catalog differs from the output policy")
        dimensions = dict(zip(self.labels, self.dimensions))
        flattened = [name for values in gold.to_mapping().values() for name in values]
        if not set(flattened).issubset(self.labels):
            raise ValueError("gold label is outside the output vocabulary")
        if (len(flattened) != len(set(flattened)) or any(dimensions.get(name) != dimension
                for dimension, labels in gold.to_mapping().items() for name in labels)):
            raise ValueError("gold labels must be unique and in their ontology dimensions")
        names = set(flattened)
        return tuple(float(name in names) for name in self.labels), lenses.supervision_mask(gold, self.labels, active_lenses)

    def decode(self, probabilities):
        scores = tuple(probabilities)
        if len(scores) != len(self.labels) or any(type(score) not in (float, int) or
                not math.isfinite(score) or not 0 <= score <= 1 for score in scores):
            raise ValueError("prediction must contain one finite probability per output label")
        grouped = {dimension: [] for dimension in ("areas", "scopes", "abilities")}
        for name, dimension, score in zip(self.labels, self.dimensions, scores):
            if score >= self.threshold:
                grouped[dimension].append(name)
        return LabelSet(**{dimension: tuple(names) for dimension, names in grouped.items()})
