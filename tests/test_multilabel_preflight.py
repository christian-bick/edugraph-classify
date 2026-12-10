"""Training-mode fit probes must leave the subsequent training run unchanged."""
from copy import deepcopy
from dataclasses import replace
import json
import random
from unittest.mock import Mock

import pytest
import torch

from edugraph_classify import checkpoint_storage, multilabel_training as module, self_hosted_run
from test_learning import renderer_factory
from test_multilabel_preparation import COMMIT, HeadEngine, prepare, replay
from test_multilabel_training import engine, example
from test_runpod import Store


def same_state(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            same_state(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            same_state(a, b)
    else:
        assert left == right


def state(trainer):
    return deepcopy((trainer.model.state_dict(), trainer.head.state_dict(), trainer.optimizer.state_dict()))


def test_preflight_has_real_finite_backward_and_preserves_weights_optimizer_rng_modes(monkeypatch):
    trainer = engine()
    trainer.train_batch([example()])  # Also prove preservation of already allocated optimizer state.
    trainer.optimizer.zero_grad(set_to_none=True)
    trainer.model.eval()
    trainer.backbone.visual.train()  # Preserve mixed per-module modes, not only the roots.
    trainer.head.train()
    modes = [(part, part.training) for root in (trainer.model, trainer.head) for part in root.modules()]
    before = state(trainer)
    python_rng, torch_rng = random.getstate(), torch.get_rng_state()
    forward = trainer.backbone.forward
    def stochastic_forward(**kwargs):
        assert trainer.model.training and trainer.head.training
        assert all(part.training for part in trainer.model.modules())
        random.random()
        result = forward(**kwargs)
        result.last_hidden_state = result.last_hidden_state * (torch.rand_like(result.last_hidden_state) + .5)
        return result
    monkeypatch.setattr(trainer.backbone, "forward", stochastic_forward)
    step = Mock(side_effect=AssertionError("preflight must never update the optimizer"))
    monkeypatch.setattr(trainer.optimizer, "step", step)
    result = trainer.preflight(example())
    assert result["status"] == "passed" and result["optimizer_steps"] == 0
    assert result["prompt_tokens"] == 5 and result["image_tokens"] == 1
    assert result["supervised_labels"] == 1 and result["gradient_tensors"] == len(trainer.parameters)
    assert result["loss"] > 0 and result["grad_norm"] > 0
    assert result["peak_vram_gib"] == result["peak_reserved_vram_gib"] == 0
    same_state(before, state(trainer))
    assert random.getstate() == python_rng and torch.equal(torch.get_rng_state(), torch_rng)
    assert all(part.training == mode for part, mode in modes)
    assert all(parameter.grad is None for parameter in trainer.parameters)
    step.assert_not_called()
    batch = trainer.backbone.calls[-1]
    assert "labels" not in batch and batch["input_ids"].tolist() == [[1, 10, 9, 11, 2]]


def test_preflight_preserves_the_next_stochastic_optimizer_update(monkeypatch):
    trainer = engine()
    control = deepcopy(trainer)
    for value in (trainer, control):
        forward = value.backbone.forward
        def stochastic_forward(_forward=forward, **kwargs):
            result = _forward(**kwargs)
            result.last_hidden_state = result.last_hidden_state * (torch.rand_like(result.last_hidden_state) + random.random())
            return result
        monkeypatch.setattr(value.backbone, "forward", stochastic_forward)
    python_rng, torch_rng = random.getstate(), torch.get_rng_state()
    trainer.preflight(example())
    trainer.train_batch([example()])
    expected_python, expected_torch = random.getstate(), torch.get_rng_state()
    random.setstate(python_rng)
    torch.set_rng_state(torch_rng)
    control.train_batch([example()])
    same_state(state(trainer), state(control))
    assert random.getstate() == expected_python and torch.equal(torch.get_rng_state(), expected_torch)


@pytest.mark.parametrize("failure", ["forward", "backward", "nonfinite_loss", "nonfinite_gradient", "no_gradients"])
def test_failed_preflight_restores_state_and_never_steps(monkeypatch, failure):
    trainer = engine()
    trainer.model.eval()
    trainer.head.eval()
    before = state(trainer)
    python_rng, torch_rng = random.getstate(), torch.get_rng_state()
    step = Mock()
    monkeypatch.setattr(trainer.optimizer, "step", step)
    original_logits = trainer.logits
    def logits(value):
        random.random()
        torch.rand(3)
        if failure == "forward":
            raise torch.cuda.OutOfMemoryError("simulated activation allocation")
        if failure == "no_gradients":
            return torch.zeros(3, requires_grad=True)
        result = original_logits(value)
        if failure == "backward":
            def fail_backward(gradient):
                raise RuntimeError("simulated backward allocation")
            result.register_hook(fail_backward)
        if failure == "nonfinite_gradient":
            result.register_hook(lambda gradient: torch.full_like(gradient, float("nan")))
        return result
    monkeypatch.setattr(trainer, "logits", logits)
    if failure == "nonfinite_loss":
        monkeypatch.setattr(module, "masked_bce_with_logits", lambda *a, **k: torch.tensor(float("inf")))
    with pytest.raises((ValueError, RuntimeError)):
        trainer.preflight(example())
    same_state(before, state(trainer))
    assert not trainer.model.training and not trainer.head.training
    assert all(parameter.grad is None for parameter in trainer.parameters)
    assert random.getstate() == python_rng and torch.equal(torch.get_rng_state(), torch_rng)
    step.assert_not_called()


def test_preflight_rejects_empty_supervision_and_existing_gradients_without_mutation():
    trainer = engine()
    with pytest.raises(ValueError, match="no supervised"):
        trainer.preflight(replace(example(), label_mask=(False, False, False)))
    original = torch.ones_like(trainer.parameters[0])
    trainer.parameters[0].grad = original
    with pytest.raises(ValueError, match="cleared training gradients"):
        trainer.preflight(example())
    assert trainer.parameters[0].grad is original
    assert not trainer.optimizer.state


@pytest.mark.parametrize("fail", [False, True])
def test_cuda_memory_observation_and_rng_restoration_without_a_gpu(monkeypatch, fail):
    trainer = engine()
    supervision = trainer._supervision(example())
    trainer.device = torch.device("cuda")
    monkeypatch.setattr(trainer, "_supervision", lambda _: supervision)
    def logits(_):
        if fail:
            raise torch.cuda.OutOfMemoryError("simulated")
        return trainer.head(torch.ones(2))
    monkeypatch.setattr(trainer, "logits", logits)
    cuda_rng = [torch.tensor([7, 9], dtype=torch.uint8)]
    get_rng, set_rng, sync, reset = Mock(return_value=cuda_rng), Mock(), Mock(), Mock()
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", get_rng)
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", set_rng)
    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 3 * 2**30)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: 4 * 2**30)
    if fail:
        with pytest.raises(torch.cuda.OutOfMemoryError):
            trainer.preflight(example())
    else:
        result = trainer.preflight(example())
        assert result["peak_vram_gib"] == 3 and result["peak_reserved_vram_gib"] == 4
    get_rng.assert_called_once()
    set_rng.assert_called_once_with(cuda_rng)
    reset.assert_called_once_with(torch.device("cuda"))
    assert sync.call_count == (1 if fail else 2)
    assert all(parameter.grad is None for parameter in trainer.parameters)


def execute(prepared, work, store, trainer, **kwargs):
    tracker = Mock()
    result = self_hosted_run.execute_self_hosted(prepared.path, COMMIT, work, lambda *args: trainer,
                                                lambda *args, **kw: tracker, store,
                                                renderer_factory=renderer_factory, **kwargs)
    return result, tracker


def test_fresh_head_preflights_only_longest_training_input_before_baseline_and_persists_report(prepare, tmp_path, monkeypatch):
    prepared = prepare()
    rendered = replay(prepared)
    train = [row for row in prepared.examples if row["split"] == "train"]
    validation = [row for row in prepared.examples if row["split"] == "validation"]
    chosen = train[-1]["id"]
    length = max(value.prompt_tokens for value in rendered.values())
    rendered[chosen] = replace(rendered[chosen], before_image=(1,) * (length + 100))
    rendered[validation[0]["id"]] = replace(rendered[validation[0]["id"]], before_image=(1,) * (length + 200))
    monkeypatch.setattr(self_hosted_run, "render_prepared", lambda *args: rendered)
    trainer = HeadEngine(prepared)
    store = Store(tmp_path / "store")
    calls = []
    def preflight(value):
        assert not store.references and not trainer.observed_inputs and trainer.steps == 0
        assert value is rendered[chosen]
        calls.append(value)
        return {"status": "passed", "prompt_tokens": value.prompt_tokens, "optimizer_steps": 0}
    monkeypatch.setattr(trainer, "preflight", preflight)
    result, tracker = execute(prepared, tmp_path / "work", store, trainer)
    report = json.loads((tmp_path / "work/reports/gpu-preflight.json").read_text())
    assert len(calls) == 1 and report["example_id"] == chosen
    assert report["selection"] == "longest_train_prompt" and report["optimizer_steps"] == 0
    assert json.loads((tmp_path / "work/export/reports/gpu-preflight.json").read_text()) == report
    assert tracker.log.call_args_list[0].args[0]["gpu_preflight"] == report
    assert result["status"] == "completed" and result["step"] == 4


def test_preflight_failure_stops_before_predictions_optimizer_or_checkpoint(prepare, tmp_path, monkeypatch):
    prepared = prepare()
    trainer = HeadEngine(prepared)
    monkeypatch.setattr(trainer, "preflight", Mock(side_effect=torch.cuda.OutOfMemoryError("simulated")))
    store = Store(tmp_path / "store")
    tracker = Mock()
    with pytest.raises(torch.cuda.OutOfMemoryError):
        self_hosted_run.execute_self_hosted(prepared.path, COMMIT, tmp_path / "work", lambda *a: trainer,
                                            lambda *a, **k: tracker, store, renderer_factory=renderer_factory)
    assert trainer.steps == 0 and not trainer.observed_inputs and not store.references
    tracker.finish.assert_called_once_with(False)
    assert not (tmp_path / "work/reports/gpu-preflight.json").exists()


def test_resumed_head_does_not_repeat_preflight(prepare, tmp_path, monkeypatch):
    prepared = prepare()
    store = Store(tmp_path / "store")
    first = HeadEngine(prepared)
    paused, _ = execute(prepared, tmp_path / "first", store, first, stop_requested=lambda: True)
    ref = paused["checkpoint"]
    checkpoint = tmp_path / "resume"
    checkpoint_storage.unpack_verified(store.root / (ref["sha256"] + ".tar"), ref["sha256"], checkpoint)
    second = HeadEngine(prepared)
    probe = Mock(side_effect=AssertionError("do not rerun fit check after restoring training state"))
    monkeypatch.setattr(second, "preflight", probe)
    completed, _ = execute(prepared, tmp_path / "second", store, second, resume=checkpoint)
    probe.assert_not_called()
    assert completed["step"] == 4
    assert (tmp_path / "second/reports/gpu-preflight.json").read_bytes() == (tmp_path / "first/reports/gpu-preflight.json").read_bytes()
