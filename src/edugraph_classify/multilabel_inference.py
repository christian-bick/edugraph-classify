"""Verified local, single-pass inference with no lens-selection input.

Control hashes come from the original prepared manifest. Trained adapter/head
bytes must additionally come from a trusted, hash-verified selected-model bundle.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .dataset import file_sha256
from .label_lenses import load_prepared_lenses
from .learning_data import safe_relative
from .multilabel import OutputPolicy, uses_multilabel
from .ontology import OntologyCatalog
from .qwen_rendering import QwenVisionRenderer

POLICY_FILE = "multilabel.json"
CONTROLS = ("prompt.json", "schema.json", "closed_schema.json", "chat_template.jinja", POLICY_FILE)


def _local_file(directory: Path, name: str) -> Path:
    path = directory / safe_relative(name)
    if not path.resolve().is_relative_to(directory.resolve()) or not path.is_file():
        raise ValueError(f"model export file is missing or escapes its directory: {name}")
    return path


def _json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"model export JSON is unreadable: {path.name}") from error


def _verify_controls(directory: Path, manifest: dict):
    files = manifest.get("files_sha256", {})
    if not isinstance(files, dict):
        raise ValueError("model export lacks original control hashes")
    processors = {name for name in files if name.startswith("processor/")}
    actual = {path.relative_to(directory).as_posix() for path in (directory / "processor").rglob("*") if path.is_file()}
    if not processors or processors != actual or "processor/config.json" not in processors:
        raise ValueError("exported processor file set differs from the original manifest")
    for name in (*CONTROLS, *sorted(processors)):
        path = _local_file(directory, name)
        if file_sha256(path) != files.get(name):
            raise ValueError(f"model export control differs from its original hash: {name}")


def _verify_adapter(directory: Path, policy: OutputPolicy, model: dict, hidden_size: int):
    from safetensors import SafetensorError, safe_open
    from .multilabel_training import HEAD_FILE, validate_saved_head

    for name in (HEAD_FILE, POLICY_FILE, "adapter_config.json", "adapter_model.safetensors"):
        _local_file(directory, name)
    config = _json(directory / "adapter_config.json")
    if (not isinstance(config, dict) or config.get("peft_type") != "LORA" or
            config.get("base_model_name_or_path") != model["hf_repository"] or
            config.get("revision") != model["hf_revision"]):
        raise ValueError("selected adapter differs from its pinned base model")
    validate_saved_head(directory, policy, hidden_size)
    try:
        with safe_open(str(directory / "adapter_model.safetensors"), framework="pt", device="cpu") as state:
            if not list(state.keys()):
                raise ValueError("selected adapter contains no tensors")
    except (OSError, SafetensorError) as error:
        raise ValueError("selected adapter weights are unreadable or corrupt") from error


class MultilabelPredictor:
    def __init__(self, engine, renderer, config: dict, policy: OutputPolicy, schema: dict):
        self.engine, self.renderer, self.config, self.policy, self.schema = engine, renderer, config, policy, schema

    def predict_record(self, image: bytes) -> dict:
        """Rich diagnostics preserve every score; no gold or supervision is read."""
        rendered = self.renderer.render(image, None, max_tokens=self.config["training"]["max_context_tokens"], max_output=0)
        record = self.engine.predict(rendered, self.config["evaluation"], self.schema)
        if (record.get("label_order") != list(self.policy.labels) or
                record.get("output_policy_sha256") != self.policy.sha256 or
                self.policy.decode(record.get("probabilities", ())).to_json() != record.get("text")):
            raise ValueError("prediction differs from the pinned output policy or scores")
        return record

    def predict(self, image: bytes) -> dict[str, list[str]]:
        """The public result remains exactly areas, scopes and abilities."""
        return json.loads(self.predict_record(image)["text"])


def verify_multilabel_export(directory: Path) -> tuple[dict, OutputPolicy, int]:
    """Verify the native export before inference or conversion to a serving format."""
    directory = Path(directory).resolve()
    manifest = _json(_local_file(directory, "manifest.json"))
    if not isinstance(manifest, dict) or not uses_multilabel(manifest.get("recipe", {})):
        raise ValueError("local multilabel inference requires a masked multilabel model export")
    config = manifest["recipe"]
    result = _json(_local_file(directory, "result.json"))
    if (not isinstance(result, dict) or result.get("status") != "completed" or
            result.get("run_id") != manifest.get("run_id") or
            type(result.get("selected_epoch")) is not int or result["selected_epoch"] < 1):
        raise ValueError("model export is not a completed selected checkpoint")
    _verify_controls(directory, manifest)
    ontology = OntologyCatalog.load(config["ontology_version"])
    if ontology.snapshot_sha256 != manifest.get("ontology_snapshot_sha256"):
        raise ValueError("model export ontology snapshot differs from the installed ontology")
    lenses = load_prepared_lenses(directory, manifest, ontology)
    policy = OutputPolicy.from_mapping(_json(directory / POLICY_FILE), ontology)
    if (lenses is None or policy.lens_catalog_sha256 != lenses.sha256 or
            policy.to_mapping() != manifest.get("multilabel_policy") or
            policy.threshold != config["evaluation"].get("threshold") or
            config["evaluation"].get("output_mode") != "multilabel" or config["evaluation"].get("max_tokens") != 0):
        raise ValueError("model export output policy differs from its pinned inputs")
    processor_config = _json(directory / "processor" / "config.json")
    hidden_size = processor_config.get("text_config", {}).get("hidden_size")
    if type(hidden_size) is not int or hidden_size < 1:
        raise ValueError("model export lacks the processor's text hidden size")
    model = config["model"]
    if (not isinstance(model.get("hf_revision"), str) or
            re.fullmatch(r"[a-f0-9]{40}", model["hf_revision"]) is None):
        raise ValueError("model export base revision must be an immutable commit")
    for name in ("classifier_head.safetensors", POLICY_FILE, "adapter_config.json", "adapter_model.safetensors"):
        _local_file(directory, "adapter/" + name)
    _verify_adapter(directory / "adapter", policy, model, hidden_size)
    return manifest, policy, hidden_size


def load_predictor(model_dir: Path, engine_factory=None,
                   renderer_factory=QwenVisionRenderer.load) -> MultilabelPredictor:
    """Verify a selected export before any model download or GPU allocation."""
    directory = Path(model_dir).resolve()
    manifest, policy, _ = verify_multilabel_export(directory)
    config = manifest["recipe"]
    prompt, schema = _json(directory / "prompt.json"), _json(directory / "closed_schema.json")
    renderer = renderer_factory(directory / "processor", prompt)
    if engine_factory is None:
        from .multilabel_training import load_multilabel
        # A selected adapter and head are standalone even after distributed training.
        engine = load_multilabel(manifest, renderer, inference=True)
    else:
        engine = engine_factory(manifest, renderer)
    engine.load_adapter(directory / "adapter")
    return MultilabelPredictor(engine, renderer, config, policy, schema)
