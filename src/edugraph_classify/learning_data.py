"""Pinned, deterministic learning cohorts and portable prompt artifacts."""

from __future__ import annotations

import errno
import hashlib
import io
import json
import math
import re
import shutil
import tempfile
from importlib.metadata import version
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from dataclasses import replace

from PIL import Image

from .dataset import PromptTemplate, file_sha256
from .ontology import OntologyCatalog
from .output_contract import closed_vocabulary_schema
from .qwen_training_policy import audit_qwen_language_targets
from .qwen_rendering import QwenVisionRenderer
from .label_lenses import (SUPERVISION_FILE, LensCatalog, lens_catalog_pins, load_prepared_lenses,
                           supervision_pins, supervision_rows)
from .multilabel import OutputPolicy, uses_multilabel, validate_supervision

RUNTIME_PACKAGES = ("torch", "torchvision", "transformers", "accelerate", "peft", "bitsandbytes",
                    "wandb", "lm-format-enforcer", "edugraph-py", "pillow")


def write_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def safe_relative(value: str) -> str:
    path = PurePosixPath(value)
    if not value or path.is_absolute() or ".." in path.parts or "\\" in value or ":" in value:
        raise ValueError("artifact paths must be safe relative paths")
    return value


def _validate_selection(selection: dict) -> None:
    if not isinstance(selection, dict):
        raise ValueError("selection must be an object")
    for split in ("train", "validation"):
        size = selection.get(split)
        if size != "all" and (type(size) is not int or size <= 0 or size % 2):
            raise ValueError(f"selection.{split} must be 'all' or a positive even integer")
    diagnostic = selection.get("train_diagnostic")
    final = selection.get("final_validation", 0)
    for name, size in (("train_diagnostic", diagnostic), ("final_validation", final)):
        if type(size) is not int or size < 0 or size % 2:
            raise ValueError(f"selection.{name} must be a nonnegative even integer")
    if selection["validation"] == "all" and final:
        raise ValueError("all official validation rows leave no final_validation complement")
    if selection["train"] != "all" and diagnostic > selection["train"]:
        raise ValueError("training diagnostic must be a subset of training")
    sampled = selection["train"] != "all" or selection["validation"] != "all" or diagnostic
    if (sampled or "seed" in selection) and type(selection.get("seed")) is not int:
        raise ValueError("selection.seed must be an integer for sampled cohorts")


def load_recipe(path: Path, *, extra_fields: frozenset[str] = frozenset()) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    return validate_recipe(config, extra_fields=extra_fields)


def validate_recipe(config: dict, *, extra_fields: frozenset[str] = frozenset()) -> dict:
    expected = {"run_id", "dataset", "ontology_version", "prompt_path", "schema_path", "model",
                "selection", "training", "evaluation", "pricing", "estimated_cost_limit_usd"}
    if set(config) != expected | extra_fields or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", config["run_id"]):
        raise ValueError("invalid learning recipe fields or run_id")
    for revision in (config["dataset"]["revision"], config["model"]["hf_revision"]):
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("dataset and model must use immutable commit revisions")
    if config["dataset"]["label_field"] != "labels" or config["dataset"]["source_ontology_version"] != config["ontology_version"]:
        raise ValueError("dataset labels contract and ontology must match")
    _validate_selection(config["selection"])
    for section, names in (("training", ("epochs", "batch_size", "rank", "alpha", "max_context_tokens")),
                           ("evaluation", () if uses_multilabel(config) else ("max_tokens",))):
        for name in names:
            value = config[section][name]
            if type(value) is not int or value <= 0:
                raise ValueError(f"{section}.{name} must be a positive integer")
    if set(config["pricing"]) != {"compute_hour_usd", "disk_hour_usd", "estimated_hours"}:
        raise ValueError("pricing must specify Runpod compute, disk, and estimated hours")
    for value in (*config["pricing"].values(), config["estimated_cost_limit_usd"], config["training"]["learning_rate"]):
        if not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
            raise ValueError("learning rate, prices, and cost limit must be positive finite numbers")
    if config["evaluation"]["temperature"] != 0:
        raise ValueError("paired learning evaluation requires greedy sampling")
    validate_supervision(config)
    expected_mode = "multilabel" if uses_multilabel(config) else "json_schema"
    if config["evaluation"].get("output_mode") != expected_mode:
        raise ValueError(f"evaluation requires {expected_mode} output")
    if config["evaluation"].get("every_epoch") is not True:
        raise ValueError("Runpod evaluation must generate predictions every epoch")
    patience = config["training"].get("early_stop_patience")
    if patience is not None and (type(patience) is not int or patience <= 0 or not config["evaluation"].get("every_epoch", False)):
        raise ValueError("early_stop_patience requires every-epoch evaluation and a positive integer")
    targets = config["training"].get("expected_target_modules")
    if targets is not None and (not isinstance(targets, list) or any(not isinstance(v, str) for v in targets)):
        raise ValueError("training.expected_target_modules must be a list of module names")
    if targets is not None and any(name not in config["training"] for name in ("train_attn", "train_mlp", "train_unembed")):
        raise ValueError("explicit LoRA targets require explicit SDK train_attn, train_mlp, and train_unembed flags")
    for name in ("train_attn", "train_mlp", "train_unembed"):
        if name in config["training"] and type(config["training"][name]) is not bool:
            raise ValueError(f"training.{name} must be boolean")
    safe_relative(config["prompt_path"])
    safe_relative(config["schema_path"])
    return config


def metadata_rows(content: bytes, catalog: OntologyCatalog) -> list[dict]:
    rows = [json.loads(line) for line in content.decode("utf-8").splitlines() if line.strip()]
    paths = set()
    for row in rows:
        if set(row) != {"file_name", "labels", "solution"} or type(row["solution"]) is not bool:
            raise ValueError("released metadata violates the pinned labels contract")
        safe_relative(row["file_name"])
        if row["file_name"] in paths:
            raise ValueError("duplicate source path in official split")
        paths.add(row["file_name"])
        catalog.labels(row["labels"])
    return rows


def select_cohort(rows: list[dict], count: int, seed: int) -> list[dict]:
    """Hash-sample each public view; filename is an opaque locator, never a group."""
    selected = []
    for solution in (False, True):
        candidates = [row for row in rows if row["solution"] == solution]
        candidates.sort(key=lambda row: hashlib.sha256(f"{seed}:{row['file_name']}".encode()).hexdigest())
        if len(candidates) < count // 2:
            raise ValueError("not enough examples in one question/solution stratum")
        selected.extend(candidates[:count // 2])
    return sorted(selected, key=lambda row: row["file_name"])


def _selection_policy(selection: dict) -> str:
    sampled = "SHA256(seed:opaque_filename) within equally weighted question/solution strata"
    parts = []
    for split in ("train", "validation"):
        policy = "all official rows in opaque filename order" if selection[split] == "all" else sampled
        parts.append(f"{split}: {policy}")
    parts.append(f"train_diagnostic: {sampled} from train using selection.seed + 1" if selection["train_diagnostic"] else
                 "train_diagnostic: disabled")
    parts.append(f"final_validation: {sampled} from the official validation complement using selection.seed + 2, excluded from checkpoint selection"
                 if selection.get("final_validation") else "final_validation: disabled")
    return ". ".join(parts) + "."


def _verify_full_cohorts(manifest: dict, examples: list[dict], full_metadata: dict[str, list[dict]]) -> None:
    """Compare the final prepared rows with the official metadata independently of selection."""
    selection = manifest["recipe"]["selection"]
    expected_counts = {split: selection[split] for split in ("train", "validation")}
    expected_counts["final_validation"] = selection.get("final_validation", 0)
    for split, metadata in full_metadata.items():
        expected = sorted((f"{split}/{row['file_name']}", row["file_name"], row["solution"]) for row in metadata)
        actual = [(row["id"], row["file_name"], row["solution"]) for row in examples if row["split"] == split]
        if not expected or actual != expected:
            raise ValueError(f"prepared {split} must include every official row exactly once in filename order")
        if len(metadata) != manifest["metadata_rows_validated"][split]:
            raise ValueError(f"official {split} metadata count differs from the manifest")
        expected_counts[split] = len(metadata)
    if len({row["id"] for row in examples}) != len(examples):
        raise ValueError("prepared source IDs must be unique across cohorts")
    if (Counter(row["split"] for row in examples) != Counter(expected_counts) or
            manifest["cohort_counts"] != expected_counts or manifest["selected_images_validated"] != len(examples)):
        raise ValueError("prepared cohort counts differ from the selected inputs")
    diagnostic = [row for row in examples if row["train_diagnostic"]]
    if len(diagnostic) != selection["train_diagnostic"] or any(row["split"] != "train" for row in diagnostic):
        raise ValueError("training diagnostic differs from the selected inputs")


def conflicting_duplicate_images(examples: list[dict], lenses=None) -> list[dict]:
    """Flag identical train images with distinct explicit gold sets without changing either row."""
    groups = {}
    for row in examples:
        if row["split"] == "train":
            groups.setdefault(row["image_sha256"], []).append(row)
    def disagree(left, right):
        if lenses is None:
            return left["target"] != right["target"]
        a = {name for labels in left["gold"].values() for name in labels}
        b = {name for labels in right["gold"].values() for name in labels}
        if a - lenses.members != b - lenses.members:
            return True
        return any(a & lens.members != b & lens.members for name, lens in lenses.lenses.items()
                   if name in left["active_lenses"] and name in right["active_lenses"])
    return [{"image_sha256": digest,
             "examples": [{"id": row["id"], "gold": row["gold"]} for row in sorted(rows, key=lambda item: item["id"])]}
            for digest, rows in sorted(groups.items())
            if any(disagree(left, right) for i, left in enumerate(rows) for right in rows[i + 1:])]


def render_multilabel(renderer, image, gold, config, policy, lenses, active_lenses):
    """Gold determines supervision vectors only; the encoder sees the image prompt."""
    targets, mask = policy.supervision(gold, lenses, active_lenses)
    example = renderer.render(image, None, max_tokens=config["training"]["max_context_tokens"], max_output=0)
    return replace(example, label_targets=targets, label_mask=mask)


def prepare_learning(config: dict, root: Path, run: Path, processor: Path, code_commit: str,
                     fetch, capabilities: dict, renderer_factory=QwenVisionRenderer.load,
                     runtime_packages=RUNTIME_PACKAGES) -> dict:
    """Prepare locally and publish the run directory only after every artifact is ready."""
    def require_new_directory():
        if run.exists() or run.is_symlink():
            raise FileExistsError(errno.EEXIST, "run directory already exists", run)

    require_new_directory()
    run.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=run.parent) as scratch:
        staged = Path(scratch) / "run"
        manifest = _write_prepared_run(config, root, staged, processor, code_commit, fetch,
                                       capabilities, renderer_factory, runtime_packages)
        # A caller may have created even an empty directory during the download.
        require_new_directory()
        # If two preparations reach this rename together, the first publishes a
        # nonempty directory, which the second rename cannot replace on Windows or POSIX.
        staged.rename(run)
    return manifest


def _write_prepared_run(config: dict, root: Path, run: Path, processor: Path, code_commit: str,
                        fetch, capabilities: dict, renderer_factory, runtime_packages) -> dict:
    selection = config["selection"]
    _validate_selection(selection)
    validate_supervision(config)
    catalog = OntologyCatalog.load(config["ontology_version"])
    run.mkdir()
    write_json(run / "recipe.json", config)
    dataset = config["dataset"]
    base = f"https://huggingface.co/datasets/{dataset['repository']}/resolve/{dataset['revision']}"
    lenses, policy = None, None
    pins = lens_catalog_pins(dataset)
    if pins:
        supervision_pins(dataset)
        content = fetch(f"{base}/{pins['path']}")
        lenses = LensCatalog.from_bytes(content, catalog, dataset)
        (run / pins["path"]).parent.mkdir(parents=True, exist_ok=True)
        (run / pins["path"]).write_bytes(content)
        policy = OutputPolicy.from_catalog(catalog, lenses, config["evaluation"]["threshold"])
        write_json(run / "multilabel.json", policy.to_mapping())
    schema = json.loads((root / config["schema_path"]).read_text(encoding="utf-8"))
    write_json(run / "schema.json", schema)
    write_json(run / "closed_schema.json", closed_vocabulary_schema(schema, catalog))
    prompt = PromptTemplate.load(root / config["prompt_path"]).to_mapping()
    write_json(run / "prompt.json", prompt)
    (run / "processor").mkdir()
    for file in sorted(processor.iterdir()):
        if file.is_file() and not file.name.startswith("."):
            shutil.copyfile(file, run / "processor" / file.name)
    target_audit = None
    if config["training"].get("expected_target_modules") is not None:
        target_audit = audit_qwen_language_targets(run / "processor", config["training"]["expected_target_modules"])
        write_json(run / "language_target_audit.json", target_audit)
    renderer = renderer_factory(run / "processor", prompt)
    (run / "chat_template.jinja").write_text(renderer.export_template(), encoding="utf-8")
    (run / "images").mkdir()
    final_validation = selection.get("final_validation", 0)
    metadata = {}
    counts, selected = {}, []
    for split in ("train", "validation"):
        content = fetch(f"{base}/{split}/metadata.jsonl")
        (run / f"{split}-metadata.jsonl").write_bytes(content)
        rows = metadata_rows(content, catalog)
        metadata[split] = rows
        counts[split] = len(rows)
        if selection[split] == "all":
            if not rows:
                raise ValueError(f"official {split} split is empty")
            cohort = sorted(rows, key=lambda row: row["file_name"])
        else:
            cohort = select_cohort(rows, selection[split], selection["seed"])
        selected.extend({**row, "split": split} for row in cohort)
        if split == "validation" and final_validation:
            chosen = {row["file_name"] for row in cohort}
            remaining = [row for row in rows if row["file_name"] not in chosen]
            selected.extend({**row, "split": "final_validation"} for row in
                            select_cohort(remaining, final_validation, selection["seed"] + 2))

    if policy:
        companion = fetch(f"{base}/{SUPERVISION_FILE}")
        active = supervision_rows(companion, dataset, lenses, metadata)
        (run / SUPERVISION_FILE).write_bytes(companion)

    def convert(row):
        source_split = "validation" if row["split"] == "final_validation" else row["split"]
        source = f"{source_split}/{row['file_name']}"
        data = fetch(f"{base}/{source}")
        if len(data) > 7_500_000:
            raise ValueError("source image exceeds the 7.5 MB preparation limit")
        with Image.open(io.BytesIO(data)) as img:
            size = list(img.size)
            img.verify()
        digest = hashlib.sha256(data).hexdigest()
        image_path = f"images/{hashlib.sha256(source.encode()).hexdigest()}.png"
        (run / image_path).write_bytes(data)
        gold = catalog.labels(row["labels"])
        rendered = (render_multilabel(renderer, data, gold, config, policy, lenses, active[source]) if policy else
                    renderer.render(data, gold.to_json(), max_tokens=config["training"]["max_context_tokens"], max_output=config["evaluation"]["max_tokens"]))
        result = {"id": source, "file_name": row["file_name"], "split": row["split"], "solution": row["solution"],
                "image_path": image_path, "image_sha256": digest, "image_size": size,
                "gold": gold.to_mapping(), "target": gold.to_json(), "render_sha256": rendered.fingerprint(),
                "training_tokens": rendered.training_tokens, "prompt_tokens": rendered.prompt_tokens,
                "image_tokens": rendered.image_tokens, "supervised_tokens": len(rendered.completion)}
        if policy:
            result.update(active_lenses=active[source], supervised_labels=sum(rendered.label_mask))
        return result

    with ThreadPoolExecutor(max_workers=8) as pool:
        examples = list(pool.map(convert, selected))
    train_hashes = {row["image_sha256"] for row in examples if row["split"] == "train"}
    validation_hashes = {row["image_sha256"] for row in examples if row["split"] in ("validation", "final_validation")}
    if train_hashes & validation_hashes:
        raise ValueError("identical image bytes cross selected official splits")
    if ({row["image_sha256"] for row in examples if row["split"] == "validation"} &
            {row["image_sha256"] for row in examples if row["split"] == "final_validation"}):
        raise ValueError("identical image bytes cross selection and final validation cohorts")
    train = [row for row in examples if row["split"] == "train"]
    validation = [row for row in examples if row["split"] == "validation"]
    diagnostic = (select_cohort(train, selection["train_diagnostic"], selection["seed"] + 1)
                  if selection["train_diagnostic"] else [])
    diagnostic_ids = {row["id"] for row in diagnostic}
    for row in examples:
        row["train_diagnostic"] = row["id"] in diagnostic_ids
    write_json(run / "examples.json", examples)
    final = [row for row in examples if row["split"] == "final_validation"]
    sampling = validation + diagnostic
    training_tokens = sum(row["training_tokens"] for row in train) * config["training"]["epochs"]
    evaluation_rounds = 1 + (config["training"]["epochs"] if config["evaluation"].get("every_epoch", False) else 1)
    prefill_tokens = evaluation_rounds * sum(row["prompt_tokens"] for row in sampling) + sum(row["prompt_tokens"] for row in final)
    output_tokens = (evaluation_rounds * len(sampling) + len(final)) * config["evaluation"]["max_tokens"]
    price = config["pricing"]
    cost = price["estimated_hours"] * (price["compute_hour_usd"] + price["disk_hour_usd"])
    if cost > config["estimated_cost_limit_usd"]:
        raise ValueError("prepared cost estimate exceeds recipe limit")
    manifest = {
        "run_id": config["run_id"], "code_commit": code_commit, "recipe": config,
        "runtime_versions": {name: version(name).split("+")[0] for name in runtime_packages},
        "uv_lock_sha256": file_sha256(root / "uv.lock"),
        "ontology_snapshot_sha256": catalog.snapshot_sha256, "capabilities_at_preparation": capabilities,
        "metadata_rows_validated": counts, "selected_images_validated": len(examples),
        "duplicate_image_counts": {split: sum(n - 1 for n in Counter(r["image_sha256"] for r in examples if r["split"] == split).values()) for split in ("train", "validation", "final_validation")},
        "training_data_conflicts": conflicting_duplicate_images(examples, lenses),
        "split_policy": "Official train/validation split preserved; byte overlap checked on selected images. Public metadata has no task-group identity; semantic independence is not established.",
        "selection_policy": _selection_policy(selection),
        "cohort_counts": {split: sum(r["split"] == split for r in examples) for split in ("train", "validation", "final_validation")},
        "optimizer_steps": math.ceil(len(train) / config["training"]["batch_size"]) * config["training"]["epochs"],
        "token_budget": {"train": training_tokens, "prefill": prefill_tokens, "sample": output_tokens},
        "estimated_run_cost_usd": cost, "estimate_is_not_provider_billing_cap": True,
        "quality_promotion": False, "prompt_role": "system", "thinking": False,
        "language_target_audit": target_audit,
        "template_export": "Portable Jinja template with the fixed classifier system message. Verify serving-runtime template support separately.",
        "files_sha256": {p.relative_to(run).as_posix(): file_sha256(p) for p in sorted(run.rglob("*")) if p.is_file()},
    }
    if policy:
        manifest.update(lens_catalog=lenses.identity, multilabel_policy=policy.to_mapping(),
                        supervision_policy="Released active lenses and unlensed labels are fully supervised. Inactive lenses have zero loss.",
                        train_lens_counts={name: sum(name in row["active_lenses"] for row in train)
                                           for name in lenses.lenses})
        manifest["template_export"] = "Encoder prompt provenance only; this checkpoint requires its multilabel head and cannot use a text-generation server."
        from .report_comparison import stage_lens_reference
        from .report_rules import stage_rule_evidence
        stage_rule_evidence(root, run, manifest, examples, lenses)
        stage_lens_reference(root, run, manifest)
    full_metadata = {k: v for k, v in metadata.items() if selection[k] == "all"}
    if full_metadata:
        _verify_full_cohorts(manifest, examples, full_metadata)
    write_json(run / "manifest.json", manifest)
    return manifest


def verify_supervision(run: Path, manifest: dict, ontology: OntologyCatalog, lenses: LensCatalog,
                       examples: list[dict]) -> dict[str, list[dict]]:
    """Check selected masks against the original split and gold, including reserved validation rows."""
    required = {SUPERVISION_FILE, "examples.json", "train-metadata.jsonl", "validation-metadata.jsonl"}
    if not required.issubset(manifest["files_sha256"]):
        raise ValueError("prepared supervision requires hashed examples, metadata and companion")
    metadata = {split: metadata_rows((run / f"{split}-metadata.jsonl").read_bytes(), ontology)
                for split in ("train", "validation")}
    active = supervision_rows((run / SUPERVISION_FILE).read_bytes(), manifest["recipe"]["dataset"], lenses, metadata)
    official = {f"{split}/{item['file_name']}": item for split, rows in metadata.items() for item in rows}
    for row in examples:
        split = "validation" if row["split"] == "final_validation" else row["split"]
        key = f"{split}/{row['file_name']}"
        source = official.get(key)
        if (source is None or row["id"] != key or row.get("active_lenses") != active[key]
                or row["solution"] != source["solution"]
                or row["gold"] != ontology.labels(source["labels"]).to_mapping()):
            raise ValueError("supervision differs from the prepared manifest")
    return metadata


def verify_prepared(path: Path, code_commit: str) -> tuple[dict, list[dict]]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    validate_supervision(manifest["recipe"])
    if (any(key in manifest for key in ("multilabel_policy", "lens_catalog")) or
            "multilabel.json" in manifest.get("files_sha256", {})) and not uses_multilabel(manifest["recipe"]):
        raise ValueError("a multilabel manifest cannot be downgraded to text generation")
    if manifest["code_commit"] != code_commit:
        raise ValueError("launch requires the same clean code commit as preparation")
    for name, digest in manifest["files_sha256"].items():
        location = path.parent / safe_relative(name)
        if not location.resolve().is_relative_to(path.parent.resolve()) or file_sha256(location) != digest:
            raise ValueError("prepared artifact hash changed or path escaped run directory")
    if manifest["recipe"] != json.loads((path.parent / "recipe.json").read_text(encoding="utf-8")):
        raise ValueError("manifest recipe differs from its hashed prepared copy")
    # Historical benchmark source manifests may only contain inference controls.
    selection = manifest["recipe"].get("selection")
    full_splits = [split for split in ("train", "validation")
                   if isinstance(selection, dict) and selection.get(split) == "all"]
    if full_splits:
        _validate_selection(selection)
    multilabel = uses_multilabel(manifest["recipe"])
    if full_splits or multilabel:
        ontology = OntologyCatalog.load(manifest["recipe"]["ontology_version"])
    if multilabel:
        lenses = load_prepared_lenses(path.parent, manifest, ontology)
        policy_path = path.parent / "multilabel.json"
        if "multilabel.json" not in manifest["files_sha256"]:
            raise ValueError("prepared multilabel output policy is not hashed")
        policy = OutputPolicy.from_mapping(json.loads(policy_path.read_text(encoding="utf-8")), ontology)
        if (policy.to_mapping() != manifest.get("multilabel_policy") or lenses is None or
                policy.lens_catalog_sha256 != lenses.sha256 or
                policy.threshold != manifest["recipe"]["evaluation"]["threshold"]):
            raise ValueError("prepared multilabel policy differs from its pinned inputs")
    examples = json.loads((path.parent / "examples.json").read_text(encoding="utf-8"))
    metadata = {}
    if multilabel:
        metadata = verify_supervision(path.parent, manifest, ontology, lenses, examples)
    if full_splits:
        required = {"recipe.json", "examples.json", *(f"{split}-metadata.jsonl" for split in full_splits)}
        if not required.issubset(manifest["files_sha256"]):
            raise ValueError("full-split selection must hash the recipe, examples and official metadata")
        if not multilabel:
            metadata = {split: metadata_rows((path.parent / f"{split}-metadata.jsonl").read_bytes(), ontology)
                        for split in full_splits}
        _verify_full_cohorts(manifest, examples, {split: metadata[split] for split in full_splits})
    return manifest, examples
