"""Report-only analysis of where the classifier emits lens labels.

The owner evaluator supplies the counterfactual requirements. No classifier
prediction participates in deciding which rule fires or which lens is active.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from .dataset import file_sha256
from .lens_audit import load_lens_audit

AUDIT_FILE = "lens-audit.json"


def stage_rule_evidence(root: Path, run: Path, manifest: dict, examples: list[dict], lenses) -> None:
    """Include just the selected validation views when local owner evidence exists."""
    digest = manifest["recipe"]["dataset"]["lens_supervision"]["sha256"]
    source = root / "data" / "lens-audit" / f"{digest}.json"
    if not source.is_file():
        return
    families = {key: sorted(lens.members) for key, lens in lenses.lenses.items()}
    checked = load_lens_audit(source, manifest, examples, families)
    content = {key: value for key, value in checked["meta"].items() if key != "sha256"}
    content.update(version=1, families=families, rows=[])
    for ex in examples:
        if ex["split"] in ("validation", "final_validation"):
            record = checked["rows"][ex["id"]]
            content["rows"].append({key: record[key] for key in ("file_name", "active", "required", "gold")} |
                                   {"image_sha256": ex["image_sha256"], "solution": ex["solution"]})
    target = run / AUDIT_FILE
    target.write_bytes(json.dumps(content, sort_keys=True, separators=(",", ":")).encode())
    manifest["files_sha256"][AUDIT_FILE] = file_sha256(target)


def report_evidence(prepared: Path, manifest: dict, examples: list[dict],
                    families: dict, override: Path | None) -> dict | None:
    if override is None:
        digest = manifest["files_sha256"].get(AUDIT_FILE)
        if digest is None:
            return None
        override = prepared / AUDIT_FILE
        if override.is_symlink() or file_sha256(override) != digest:
            raise ValueError("prepared lens audit hash mismatch")
    if not families:
        raise ValueError("rule audits require a lens-aware report")
    return load_lens_audit(override, manifest, examples, families)


def _counts():
    return dict(tp=0, gold=0, extras=0, annotated_decisions=0,
                inactive=0, backed=0, outside=0, hits=0, opportunities=0,
                rejected=0, empty_hits=0, empty_decisions=0)


def audit_predictions(details: dict, evidence: dict, metrics: dict) -> dict:
    """Partition canonical scope predictions on matched validation images.

    Count a family once per image for rates, each emitted member once for
    volume. Keep active-empty errors separate from unassessed predictions.
    """
    members = evidence["members"]
    # Read the checked, dimension-aware sets before display names are disambiguated.
    scopes = {row["id"]: sorted(set((row["canonical"] or {}).get("scopes", [])))
              for row in metrics["assessments"]}
    families = {name: _counts() for name in sorted(set(members.values()))}
    label_counts = defaultdict(Counter)
    matched = changed = 0
    for case in details["cases"]:
        context = evidence["rows"].get(case["id"])
        if context is None:
            continue
        matched += 1
        changed += context["changed"]
        audit = {"outside": [], "backed": [], "rejected": [], "rules": {}, "changed": context["changed"],
                 "found": [], "omitted": [], "surplus": []}
        case["audit"] = audit
        if context["changed"]:
            audit["gold"] = context["gold"]
        expected = defaultdict(set)
        for label in context["gold"]:
            if label in members:
                expected[members[label]].add(label)
        by_family = defaultdict(list)
        for label in scopes[case["id"]]:
            if label in members:
                by_family[members[label]].append(label)

        for lens, totals in families.items():
            labels = by_family[lens]
            if lens in context["supplied"]:
                gold = expected[lens]
                found = gold.intersection(labels)
                totals["annotated_decisions"] += 1
                totals["gold"] += len(gold)
                totals["tp"] += len(found)
                totals["extras"] += len(labels) - len(found)
                for category, values in (("found", found), ("omitted", gold - found),
                                         ("surplus", set(labels) - gold)):
                    audit[category].extend(sorted(values))
                    for label in values:
                        label_counts[label][category] += 1
                continue
            if lens in context["active"]:
                category = "rejected"
                totals["empty_decisions"] += 1
                totals["empty_hits"] += bool(labels)
            else:
                totals["inactive"] += len(labels)
                if lens in context["required"]:
                    category = "backed"
                    if labels:
                        audit["rules"][lens] = context["required"][lens]
                else:
                    category = "outside"
                    totals["opportunities"] += 1
                    totals["hits"] += bool(labels)
            totals[category] += len(labels)
            audit[category].extend(labels)
            for label in labels:
                label_counts[label][category] += 1
    overall = {key: sum(row[key] for row in families.values()) for key in _counts()}
    return {"matched": matched, "changed": changed, "per_lens": families, "overall": overall,
            "labels": dict(label_counts)}
