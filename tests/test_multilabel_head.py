"""Offline tests of the classifier head with an external backbone."""

import json
from dataclasses import replace

import pytest
import torch
from safetensors.torch import save_file

from edugraph_classify.learning_data import write_json
from edugraph_classify.multilabel import OutputPolicy
from edugraph_classify.multilabel_head import CpuClassifierHead


@pytest.fixture
def policy(tmp_path):
    policy = OutputPolicy(("Addition", "Counting", "Negative"), ("areas", "abilities", "scopes"),
                          0.5, "0.40.0", "a" * 64, "b" * 64)
    write_json(tmp_path / "multilabel.json", policy.to_mapping())
    save_file({"weight": torch.tensor([[2., 1.], [1., 1.], [0., -1.]]),
               "bias": torch.tensor([1., -2., 0.])}, str(tmp_path / "classifier_head.safetensors"))
    return policy


def test_head_uses_bias_full_scores_and_inclusive_threshold(tmp_path, policy):
    head = CpuClassifierHead(tmp_path, policy, 2)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = head.predict([1.5, -4])
    assert result["probabilities"] == torch.tensor([0., -4.5, 4.]).sigmoid().tolist()
    assert result["label_order"] == list(policy.labels)
    assert result["output_policy_sha256"] == policy.sha256
    assert json.loads(result["text"]) == {"areas": ["Addition"], "abilities": [], "scopes": ["Negative"]}


def test_head_requires_matching_saved_policy_and_hidden_size(tmp_path, policy):
    with pytest.raises(ValueError, match="output policy"):
        CpuClassifierHead(tmp_path, replace(policy, threshold=0.25), 2)
    with pytest.raises(ValueError, match="invalid tensors"):
        CpuClassifierHead(tmp_path, policy, 3)


@pytest.mark.parametrize("hidden", [
    None, [1.], [[1., 2.], [3., 4.]], [True, 1.], ["1", 1.], [float("inf"), 1.],
    [0., float("nan")], [1e100, 1.], [0., 0.], [1e-100, 0.],
])
def test_invalid_embedding_is_rejected(tmp_path, policy, hidden):
    with pytest.raises(ValueError, match="FP32 vector|all zeros"):
        CpuClassifierHead(tmp_path, policy, 2).predict(hidden)


def test_overflow_fails_before_sigmoid_can_hide_it(tmp_path, policy):
    with pytest.raises(ValueError, match="nonfinite multilabel"):
        CpuClassifierHead(tmp_path, policy, 2).predict([torch.finfo(torch.float32).max, 0.])
