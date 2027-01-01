"""Resolve a public dataset tag once and check both official splits before pinning."""
from __future__ import annotations

import json
import re
from collections.abc import Callable

from .label_lenses import LensCatalog, SUPERVISION_FILE, supervision_rows
from .learning_data import metadata_rows
from .ontology import OntologyCatalog


def pin_dataset(template: dict, fetch: Callable[[str], bytes]) -> tuple[dict, dict]:
    request = template["dataset"]
    version = template["ontology_version"]
    if (set(request) != {"repository", "release"}
            or request["repository"] != "christian-bick/edugraph-exercises"
            or not re.fullmatch(r"v" + re.escape(version) + r"-\d+", request["release"])):
        raise ValueError("expected an unpinned EduGraph dataset tag matching the template ontology")
    repository, tag = request["repository"], request["release"]
    refs = json.loads(fetch(f"https://huggingface.co/api/datasets/{repository}/refs"))
    commits = [item["targetCommit"] for item in refs["tags"] if item["name"] == tag]
    if len(commits) != 1 or not re.fullmatch(r"[a-f0-9]{40}", commits[0]):
        raise ValueError(f"dataset tag {tag} has no unique published revision")
    base = f"https://huggingface.co/datasets/{repository}/resolve/{commits[0]}"
    manifest = json.loads(fetch(f"{base}/release-manifest.json"))
    binding = manifest.get("lensSupervision", {})
    catalog = binding.get("catalog", {})
    if (manifest.get("release") != tag or manifest.get("ontologyVersion") != "v" + version
            or type(binding.get("schemaVersion")) is not int or binding["schemaVersion"] != 1
            or binding.get("filename") != SUPERVISION_FILE or catalog.get("filename") != "label-lenses.json"):
        raise ValueError("release manifest lacks matching catalog and supervision provenance")
    content = fetch(f"{base}/label-lenses.json")
    dataset = {
        **request, "revision": commits[0], "source_ontology_version": version, "label_field": "labels",
        "lens_catalog": {"path": catalog["filename"], "sha256": catalog.get("sha256"),
                         "source_sha": manifest.get("sourceSha"), "lens_policy_hash": json.loads(content).get("lens_policy_hash")},
        "lens_supervision": {"sha256": binding.get("sha256"), "evidence_sha256": binding.get("evidenceSha256"),
                             "supervision_policy_hash": binding.get("policyHash")},
    }
    ontology = OntologyCatalog.load(version)
    lenses = LensCatalog.from_bytes(content, ontology, dataset)
    metadata = {split: metadata_rows(fetch(f"{base}/{split}/metadata.jsonl"), ontology)
                for split in ("train", "validation")}
    if not all(metadata.values()):
        raise ValueError("both official dataset splits must be nonempty")
    rows = supervision_rows(fetch(f"{base}/{SUPERVISION_FILE}"), dataset, lenses, metadata)
    counts = {split: len(records) for split, records in metadata.items()}
    return dataset, {"images": counts, "supervision_rows": len(rows), "lenses": len(lenses.lenses),
                     "eligible_labels": len(ontology.eligible_labels)}
