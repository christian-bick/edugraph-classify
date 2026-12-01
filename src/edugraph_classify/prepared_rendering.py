"""Recreate prepared vision examples and verify their pinned renderings."""

from __future__ import annotations

from pathlib import Path
import json

from .contracts import LabelSet
from .label_lenses import load_prepared_lenses
from .multilabel import OutputPolicy, uses_multilabel
from .ontology import OntologyCatalog


def render_prepared(run: Path, config: dict, examples: list[dict], renderer) -> dict:
    policy, lenses = None, None
    if uses_multilabel(config):
        from .learning_data import render_multilabel
        ontology = OntologyCatalog.load(config["ontology_version"])
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        lenses = load_prepared_lenses(run, manifest, ontology)
        policy = OutputPolicy.from_mapping(manifest["multilabel_policy"], ontology)
    rendered = {}
    for row in examples:
        example = render_multilabel(renderer, (run / row["image_path"]).read_bytes(),
            LabelSet.from_mapping(row["gold"]), config, policy, lenses) if policy else renderer.render(
            (run / row["image_path"]).read_bytes(),
            row["target"],
            max_tokens=config["training"]["max_context_tokens"],
            max_output=config["evaluation"]["max_tokens"],
        )
        if example.fingerprint() != row["render_sha256"]:
            raise ValueError("rendering differs from the prepared manifest")
        if policy and (row["active_lenses"] != list(lenses.active_lenses(LabelSet.from_mapping(row["gold"]))) or
                       row["supervised_labels"] != sum(example.label_mask)):
            raise ValueError("supervision differs from the prepared manifest")
        rendered[row["id"]] = example
    return rendered
