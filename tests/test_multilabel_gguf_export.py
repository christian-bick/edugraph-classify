"""Verify head preservation without downloading a base or running llama.cpp."""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from edugraph_classify import gguf_export as export
from edugraph_classify.multilabel_inference import verify_multilabel_export
from test_gguf_export import fake_commands, fake_llama, fake_loaders, source_bundle
from test_multilabel_inference import exported


def pinned_commands(calls, *revisions):
    remaining = iter(revisions)
    convert = fake_commands(calls)

    def run(command, **kwargs):
        if command[0] == "git":
            assert command[-2:] == ["rev-parse", "HEAD"]
            return SimpleNamespace(stdout=next(remaining) + "\n")
        return convert(command, **kwargs)

    return run


def test_multilabel_export_preserves_an_independently_loadable_source(exported, tmp_path, monkeypatch):
    source, output = exported.directory, tmp_path / "candidate"
    original = export.tree_sha256(source)
    (source / "adapter" / "optimizer.pt").write_bytes(b"training state")
    (source / "examples.json").write_bytes(b"training examples")
    (source / "reports").mkdir()
    (source / "reports" / "predictions.json").write_bytes(b"private predictions")
    calls, loaders = [], []
    _, load_adapter = fake_loaders(output / "source", loaders)
    load_base = Mock()
    monkeypatch.setattr(export, "_load_base", load_base)
    pin = export.MULTILABEL_LLAMA_COMMIT
    result = export.export_multilabel_gguf(
        source, output, llama_dir=fake_llama(tmp_path), adapter_loader=load_adapter,
        command_runner=pinned_commands(calls, pin, pin),
    )

    model = exported.config["model"]
    load_base.assert_called_once_with(model["hf_repository"], model["hf_revision"], local_files_only=True)
    assert loaders == [("adapter", output / "source" / "adapter")]
    assert len(calls) == 3 and "--no-mtp" in calls[0][0] and "--mmproj" in calls[1][0]
    assert calls[2][0][-1] == "Q4_K_M"
    assert result["gguf"]["llama_cpp_commit"] == pin
    assert result["gguf"]["mmproj_bf16"]["sha256"] == export.file_sha256(output / "mmproj-BF16.gguf")
    assert result["gguf"]["language_quantized"]["sha256"] == export.file_sha256(output / "model-Q4_K_M.gguf")
    assert result["status"] == "unvalidated"
    assert result["source_run_id"] == exported.manifest["run_id"]
    assert result["source_model"] == {"repository": model["hf_repository"], "revision": model["hf_revision"]}
    assert result["source_files_sha256"] == export.tree_sha256(output / "source") == original
    assert "adapter/classifier_head.safetensors" in result["source_files_sha256"]
    assert verify_multilabel_export(output / "source") == (exported.manifest, exported.policy, 2)
    assert result["output_policy_sha256"] == exported.policy.sha256 and result["hidden_size"] == 2
    assert json.loads((output / "export.json").read_text(encoding="utf-8")) == result


def test_export_routes_reject_incompatible_sources_before_loading(exported, tmp_path):
    loader = Mock()
    output = tmp_path / "out"
    model = exported.config["model"]
    with pytest.raises(ValueError, match="cannot preserve"):
        export.export_gguf(exported.directory, output, model_repo=model["hf_repository"],
                           model_revision=model["hf_revision"], llama_dir=tmp_path, model_loader=loader)
    with pytest.raises(ValueError, match="requires a masked multilabel"):
        export.export_multilabel_gguf(source_bundle(tmp_path), output, llama_dir=tmp_path, model_loader=loader)
    (exported.directory / "adapter" / "classifier_head.safetensors").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="corrupt"):
        export.export_multilabel_gguf(exported.directory, output, llama_dir=tmp_path, model_loader=loader)
    loader.assert_not_called()
    assert not output.exists()


@pytest.mark.parametrize("drift", [False, True])
def test_llama_pin_checked_before_merge_and_again_before_conversion(exported, tmp_path, drift):
    output = tmp_path / "candidate"
    calls, loaders = [], []
    model_loader, adapter_loader = fake_loaders(output / "source", loaders)
    revisions = [export.MULTILABEL_LLAMA_COMMIT, "f" * 40] if drift else ["f" * 40]
    with pytest.raises(ValueError, match="pinned commit"):
        export.export_multilabel_gguf(
            exported.directory, output, llama_dir=fake_llama(tmp_path), model_loader=model_loader,
            adapter_loader=adapter_loader, command_runner=pinned_commands(calls, *revisions),
        )
    assert bool(loaders) is drift and output.exists() is drift
    assert calls == [] and not (output / "export.json").exists()
