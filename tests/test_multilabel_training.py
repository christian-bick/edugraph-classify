"""CPU gradient, single-pass and persistence contracts for the multilabel engine."""
from __future__ import annotations

import json
import random
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file

from edugraph_classify import multilabel_training as module
from edugraph_classify.multilabel import OBJECTIVE, OutputPolicy
from edugraph_classify.multilabel_training import MultilabelTrainer, masked_bce_with_logits
from edugraph_classify.qwen_rendering import VisionExample
from test_learning import png


def policy():
    return OutputPolicy(('Addition', 'IntegerNumbers', 'NumbersSmaller10'),
                        ('areas', 'scopes', 'scopes'), .5, '0.37.0', 'a' * 64, 'b' * 64)


def training():
    return {'objective': OBJECTIVE, 'learning_rate': .01, 'beta1': .9, 'beta2': .999,
            'eps': 1e-8, 'weight_decay': 0.0, 'max_grad_norm': 1.0}


class Pixels:
    merge_size = 1

    def __call__(self, **kwargs):
        return {'image_grid_thw': torch.tensor([[1, 1, 1]]), 'pixel_values': torch.zeros((1, 12))}


def example(targets=(1., 0., 0.), mask=(True, False, False)):
    return VisionExample((1, 10), (11, 2), (), png(), 1, 9, targets, mask)


class FakeBackbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = torch.nn.Module()
        self.language_model.q_proj = torch.nn.Module()
        self.language_model.q_proj.lora_A = torch.nn.ModuleDict({'default': torch.nn.Linear(2, 2, bias=False)})
        self.visual = torch.nn.Linear(2, 2)
        self.visual.requires_grad_(False)
        self.calls = []

    def forward(self, **batch):
        self.calls.append(batch)
        ids = batch['input_ids'].float().unsqueeze(-1).expand(-1, -1, 2) / 10
        return NS(last_hidden_state=self.language_model.q_proj.lora_A['default'](ids))


class FakePeft(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.base_model = torch.nn.Module()
        self.base_model.model = torch.nn.Module()
        self.base_model.model.model = FakeBackbone()
        self.base_model.model.config = NS(text_config=NS(hidden_size=2))

    def get_base_model(self):
        return self.base_model.model

    def forward(self, **kwargs):
        raise AssertionError('The causal-LM wrapper must never be called')

    def save_pretrained(self, path, **kwargs):
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path / 'fake-adapter.pt')


def engine(**kwargs):
    return MultilabelTrainer(FakePeft(), NS(image_processor=Pixels()), training(), policy(), **kwargs)


def _check_data_parallel(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=4, init_method=rendezvous, timeout=timedelta(seconds=60))
    try:
        torch.manual_seed(17)
        serial = engine()
        # Deliberately different seeds expose missing initial broadcasts. The
        # fake's unused frozen vision block must remain untouched by DDP.
        torch.manual_seed(17 + rank)
        parallel = engine(world_size=4)
        assert parallel.audit["world_size"] == 4 and parallel.audit["rank"] == rank
        assert torch.equal(serial.backbone.visual.weight, parallel.backbone.visual.weight) == (rank == 0)
        rows = [example(), replace(example((0., 1., 1.), (True, True, True)), after_image=(11, 99)),
                replace(example(), label_mask=(False,) * 3),
                replace(example((0., 1., 0.), (False, True, True)), after_image=(11, 37))]
        expected, actual = serial.preflight(rows[1]), parallel.preflight(rows[1])
        for key in ("loss", "grad_norm", "gradient_tensors"):
            assert actual[key] == pytest.approx(expected[key])
        assert all(param.grad is None for param in parallel.parameters)
        for size in (4, 2, 1, 3):
            parallel.backbone.calls.clear()
            expected, actual = serial.train_batch(rows[:size]), parallel.train_batch(rows[:size])
            assert len(parallel.backbone.calls) == 1
            for key in ("loss", "grad_norm", "supervised_labels"):
                assert actual[key] == pytest.approx(expected[key], rel=1e-5)
            for left, right in zip(serial.parameters, parallel.parameters, strict=True):
                torch.testing.assert_close(left.grad, right.grad)
                torch.testing.assert_close(left, right)
            torch.testing.assert_close(serial.optimizer.state_dict(), parallel.optimizer.state_dict())
            # Only one rank predicts. Evaluation must not require collective calls.
            if rank == 0:
                assert parallel.predict(rows[0], {}, {})["probabilities"] == pytest.approx(
                    serial.predict(rows[0], {}, {})["probabilities"])
        with pytest.raises(ValueError, match="no supervised"):
            parallel.train_batch([rows[2]])
        with pytest.raises(ValueError, match="at most one"):
            parallel.train_batch(rows + rows[:1])
        # Only rank one sees the bad target, but all four must fail before stepping.
        before = [p.detach().clone() for p in parallel.parameters]
        rows[1] = replace(rows[1], label_targets=(float("nan"), 1., 1.))
        with pytest.raises(ValueError, match="invalid supervision"):
            parallel.train_batch(rows)
        for original, current in zip(before, parallel.parameters, strict=True):
            assert torch.equal(original, current)
    finally:
        dist.destroy_process_group()


def test_four_cpu_ranks_match_serial_updates_with_uneven_masks_and_short_batches(tmp_path):
    torch.multiprocessing.spawn(_check_data_parallel, args=((tmp_path / "rendezvous").as_uri(),), nprocs=4)


def test_ddp_skips_frozen_broadcasts_and_reports_global_maxima(monkeypatch):
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: 3)
    monkeypatch.setattr(dist, "get_world_size", lambda: 4)
    broadcast = Mock()
    monkeypatch.setattr(dist, "broadcast", broadcast)
    wrapper = Mock(side_effect=lambda model, **kwargs: model)
    monkeypatch.setattr(module, "DistributedDataParallel", wrapper)
    def reduce(tensor, op=dist.ReduceOp.SUM):
        if op == dist.ReduceOp.MAX:
            tensor.copy_(torch.tensor([7., 33.]))
        elif tensor.isfinite():
            # A padded rank contributes a connected zero and receives global loss.
            assert tensor == 0
            tensor.fill_(.25)
    monkeypatch.setattr(dist, "all_reduce", reduce)
    trainer = engine(world_size=4)
    wrapper.assert_called_once_with(trainer.classifier, init_sync=False, forward_sync_buffers=False, device_ids=None)
    assert [call.args[0].data_ptr() for call in broadcast.call_args_list] == [p.data_ptr() for p in trainer.parameters]
    metrics = trainer.train_batch([example()])
    assert metrics["loss"] == .25 and metrics["seconds"] == 7. and metrics["peak_vram_gib"] == 33.
    with pytest.raises(ValueError, match="at most one"):
        trainer.train_batch([example()] * 5)
    with pytest.raises(ValueError, match="invalid supervision"):
        trainer.train_batch([example()] * 3 + [example((.5, 0., 0.))])


@pytest.mark.parametrize("stage", ["input", "forward"])
def test_ddp_failure_before_forward_returns_never_enters_loss_reduction(monkeypatch, stage):
    trainer = engine()
    trainer.preflight(example())
    trainer.world_size = 4
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    reduce = Mock()
    monkeypatch.setattr(dist, "all_reduce", reduce)
    if stage == "input":
        monkeypatch.setattr(module, "model_batch", Mock(side_effect=ValueError("input failed")))
    else:
        monkeypatch.setattr(trainer.training_model, "forward", Mock(side_effect=RuntimeError("forward failed")))
    with pytest.raises((ValueError, RuntimeError), match=f"{stage} failed"):
        trainer.train_batch([example()] * 4)
    reduce.assert_not_called()
    assert not trainer.optimizer.state


def test_masked_loss_ignores_nonfinite_unobserved_values_and_has_exact_zero_gradients():
    logits = torch.tensor([.3, -.7, float('nan'), float('inf')], requires_grad=True)
    targets = torch.tensor([1., 0., float('nan'), float('inf')])
    mask = torch.tensor([True, True, False, False])
    loss = masked_bce_with_logits(logits, targets, mask)
    expected = torch.nn.functional.binary_cross_entropy_with_logits(logits[:2], targets[:2])
    assert loss.item() == pytest.approx(expected.item())
    loss.backward()
    assert logits.grad[0] < 0 and logits.grad[1] > 0
    assert torch.equal(logits.grad[2:], torch.zeros(2))
    changed = torch.tensor([.3, -.7, -10000., 10000.], requires_grad=True)
    again = masked_bce_with_logits(changed, targets, mask)
    again.backward()
    assert loss.item() == again.item()
    assert torch.equal(logits.grad, changed.grad)


def test_empty_mask_is_connected_zero_and_masking_precedes_bce():
    logits = torch.tensor([float('nan'), float('-inf')], requires_grad=True)
    loss = masked_bce_with_logits(logits, torch.tensor([float('nan'), 2.]), torch.tensor([False, False]))
    assert loss.item() == 0
    loss.backward()
    assert torch.equal(logits.grad, torch.zeros(2))


@pytest.mark.parametrize('logits,targets,mask,reason', [
    ([0.], [1., 0.], [True], 'matching'),
    ([0.], [1.], [1.], 'boolean'),
    ([float('nan')], [1.], [True], 'nonfinite'),
    ([0.], [float('inf')], [True], 'nonfinite'),
    ([0.], [.5], [True], 'binary'),
])
def test_invalid_supervision_fails(logits, targets, mask, reason):
    with pytest.raises(ValueError, match=reason):
        masked_bce_with_logits(torch.tensor(logits), torch.tensor(targets), torch.tensor(mask))
    with pytest.raises(ValueError, match='reduction'):
        masked_bce_with_logits(torch.zeros(1), torch.ones(1), torch.ones(1, dtype=torch.bool), reduction='none')


def test_training_normalizes_by_observed_labels_and_excludes_all_completion_tokens():
    trainer = engine()
    a = replace(example(), completion=(999, 998))
    b = example((0., 1., 0.), (True, True, False))
    expected = (masked_bce_with_logits(trainer.logits(a), torch.tensor(a.label_targets),
                                      torch.tensor(a.label_mask), reduction='sum') +
                masked_bce_with_logits(trainer.logits(b), torch.tensor(b.label_targets),
                                      torch.tensor(b.label_mask), reduction='sum')) / 3
    trainer.backbone.calls.clear()
    before = [parameter.detach().clone() for parameter in trainer.parameters]
    result = trainer.train_batch([a, b])
    assert result['loss'] == pytest.approx(expected.item())
    assert result['supervised_labels'] == 3
    assert len(trainer.backbone.calls) == 2
    for batch in trainer.backbone.calls:
        assert batch['input_ids'].tolist() == [[1, 10, 9, 11, 2]]
        assert 'labels' not in batch
        assert batch['output_hidden_states'] is False and batch['use_cache'] is False
    assert any(not torch.equal(old, new) for old, new in zip(before, trainer.parameters))
    assert trainer.head.weight.grad[2].eq(0).all() and trainer.head.bias.grad[2] == 0
    assert trainer.audit['vision_or_bridge_trainable_parameters'] == 0
    assert trainer.audit['head_parameters'] == 9
    assert trainer.audit['trainable_parameters'] == 13
    assert trainer.audit['head_dtype'] == 'float32'


def test_predictions_are_one_pass_over_all_labels_without_gold_or_lens_inputs():
    trainer = engine()
    with torch.no_grad():
        trainer.head.weight.zero_()
        trainer.head.bias.copy_(torch.tensor([0., -2., 2.]))
    a = trainer.predict(example(), {'threshold': .5}, {})
    b = trainer.predict(replace(example(), label_targets=(), label_mask=()), {'threshold': .5}, {})
    assert len(trainer.backbone.calls) == 2
    for key in ('text', 'probabilities', 'label_order', 'output_policy_sha256', 'usage'):
        assert a[key] == b[key]
    assert json.loads(a['text']) == {'areas': ['Addition'], 'scopes': ['NumbersSmaller10'], 'abilities': []}
    assert a['label_order'] == list(policy().labels)
    assert a['probabilities'][0] == .5 and a['probabilities'][2] > .5
    assert a['usage'] == {'prompt_tokens': 5, 'completion_tokens': 0}
    assert a['output_policy_sha256'] == policy().sha256
    with pytest.raises(ValueError, match='threshold'):
        trainer.predict(example(), {'threshold': .7}, {})


@pytest.mark.parametrize('bad_value', [float('nan'), float('inf'), float('-inf')])
def test_prediction_rejects_nonfinite_logits_even_when_sigmoid_would_be_finite(bad_value):
    trainer = engine()
    with torch.no_grad():
        trainer.head.bias[1] = bad_value
    with pytest.raises(ValueError, match='nonfinite multilabel prediction'):
        trainer.predict(example(), {}, {})


def test_nonfinite_aggregate_loss_never_updates_optimizer(monkeypatch):
    trainer = engine()
    step = Mock()
    monkeypatch.setattr(trainer.optimizer, 'step', step)
    monkeypatch.setattr(module, 'masked_bce_with_logits', lambda *args, **kwargs: torch.tensor(float('inf')))
    with pytest.raises(ValueError, match='nonfinite training loss'):
        trainer.train_batch([example()])
    step.assert_not_called()


def test_training_rejects_bad_shapes_empty_supervision_and_frozen_or_wrong_head():
    trainer = engine()
    for value in (replace(example(), label_mask=()), replace(example(), label_targets=(1.,)),
                  replace(example(), label_mask=(1, 0, 0))):
        with pytest.raises(ValueError, match='one target'):
            trainer.train_batch([value])
    with pytest.raises(ValueError, match='no supervised'):
        trainer.train_batch([replace(example(), label_mask=(False, False, False))])
    with pytest.raises(ValueError, match='no supervised'):
        trainer.train_batch([])
    for head in (torch.nn.Linear(3, 3), torch.nn.Linear(2, 2), torch.nn.Linear(2, 3, bias=False),
                 torch.nn.Linear(2, 3).requires_grad_(False), torch.nn.Identity()):
        with pytest.raises(ValueError, match='trainable linear'):
            engine(head=head)
    mixed = trainer.train_batch([replace(example(), label_mask=(False, False, False)), example()])
    assert mixed['supervised_labels'] == 1 and len(trainer.backbone.calls) == 1
    trainer.backbone.visual.weight.requires_grad_(True)
    with pytest.raises(ValueError, match='non-language'):
        MultilabelTrainer(trainer.model, trainer.renderer, training(), policy())


def patch_fake_persistence(monkeypatch):
    import peft
    import peft.utils.save_and_load
    monkeypatch.setattr(peft.utils.save_and_load, 'load_peft_weights',
                        lambda path, **kwargs: torch.load(path + '/fake-adapter.pt', weights_only=True))
    monkeypatch.setattr(peft, 'set_peft_model_state_dict', lambda model, state: model.load_state_dict(state))


def test_optimizer_head_adapter_and_rng_resume_match_uninterrupted(tmp_path, monkeypatch):
    patch_fake_persistence(monkeypatch)
    random.seed(17)
    torch.manual_seed(17)
    first = engine()
    first.train_batch([example()])
    first.save(tmp_path)
    expected_random, expected_torch = random.random(), torch.rand(3)
    first.train_batch([example((0., 1., 0.), (True, True, False))])
    saved_probabilities = first.predict(example(), {}, {})['probabilities']
    second = engine()
    second.restore(tmp_path)
    assert random.random() == expected_random and torch.equal(torch.rand(3), expected_torch)
    second.train_batch([example((0., 1., 0.), (True, True, False))])
    assert second.predict(example(), {}, {})['probabilities'] == saved_probabilities
    for old, resumed in zip(first.parameters, second.parameters):
        assert torch.equal(old, resumed)
    left, right = first.optimizer.state_dict(), second.optimizer.state_dict()
    assert left['param_groups'] == right['param_groups']
    for key in left['state']:
        for name in left['state'][key]:
            assert torch.equal(left['state'][key][name], right['state'][key][name])
    assert (tmp_path / 'adapter' / module.HEAD_FILE).is_file()
    assert json.loads((tmp_path / 'adapter' / module.POLICY_FILE).read_text()) == policy().to_mapping()


def test_cuda_rng_state_is_included_and_restored_without_gpu_work(tmp_path, monkeypatch):
    patch_fake_persistence(monkeypatch)
    trainer = engine()
    trainer.device = torch.device('cuda')
    state = [torch.tensor([5, 6], dtype=torch.uint8)]
    restored = Mock()
    monkeypatch.setattr(torch.cuda, 'get_rng_state_all', lambda: state)
    monkeypatch.setattr(torch.cuda, 'set_rng_state_all', restored)
    trainer.save(tmp_path)
    trainer.restore(tmp_path)
    assert torch.equal(restored.call_args.args[0][0], state[0])


def test_ddp_rng_only_touches_the_local_cuda_device(tmp_path, monkeypatch):
    patch_fake_persistence(monkeypatch)
    trainer = engine()
    trainer.device = torch.device("cuda", 2)
    trainer.world_size = 4
    state = torch.tensor([17, 3], dtype=torch.uint8)
    read, restore = Mock(return_value=state), Mock()
    monkeypatch.setattr(torch.cuda, "get_rng_state", read)
    monkeypatch.setattr(torch.cuda, "set_rng_state", restore)
    trainer.save(tmp_path)
    trainer.restore(tmp_path)
    read.assert_called_once_with(trainer.device)
    assert torch.equal(restore.call_args.args[0], state)
    assert restore.call_args.args[1] == trainer.device


def test_saved_policy_missing_head_and_bad_tensors_fail_before_adapter_load(tmp_path, monkeypatch):
    patch_fake_persistence(monkeypatch)
    trainer = engine()
    trainer.save_adapter(tmp_path)
    head = tmp_path / module.HEAD_FILE
    tensors = load_file(str(head))
    head.unlink()
    with pytest.raises(ValueError, match='lacks'):
        trainer.load_adapter(tmp_path)
    save_file(tensors, str(head))
    recorded = policy().to_mapping()
    recorded['threshold'] = .7
    (tmp_path / module.POLICY_FILE).write_text(json.dumps(recorded))
    with pytest.raises(ValueError, match='policy differs'):
        trainer.load_adapter(tmp_path)
    (tmp_path / module.POLICY_FILE).write_text(json.dumps(policy().to_mapping()))
    for bad in ({'weight': tensors['weight']}, {**tensors, 'bias': torch.zeros(4)},
                {**tensors, 'bias': tensors['bias'].double()}, {**tensors, 'bias': torch.full((3,), float('nan'))}):
        save_file(bad, str(head))
        with pytest.raises(ValueError, match='invalid tensors'):
            trainer.load_adapter(tmp_path)


def test_loader_validates_policy_before_loading_backbone(monkeypatch):
    manifest = {'recipe': {'training': training(), 'evaluation': {'threshold': .5}, 'ontology_version': '0.37.0'},
                'multilabel_policy': policy().to_mapping()}
    loader = Mock(return_value=(FakePeft(), {'gpu_name': 'fake'}))
    monkeypatch.setattr(module, 'load_language_qlora', loader)
    trainer = module.load_multilabel(manifest, NS(image_processor=Pixels()))
    assert trainer.audit['gpu_name'] == 'fake'
    manifest['recipe']['evaluation']['threshold'] = .7
    with pytest.raises(ValueError, match='differs'):
        module.load_multilabel(manifest, trainer.renderer)
    manifest['recipe']['training']['objective'] = 'causal_lm'
    with pytest.raises(ValueError, match='explicit'):
        module.load_multilabel(manifest, trainer.renderer)
    assert loader.call_count == 1


def test_ddp_export_loads_a_single_replica_for_inference(monkeypatch):
    manifest = {"recipe": {"training": training(), "evaluation": {"threshold": .5},
                           "execution": {"gpu_count": 4}, "ontology_version": "0.37.0"},
                "multilabel_policy": policy().to_mapping()}
    loader = Mock(return_value=(FakePeft(), {}))
    monkeypatch.setattr(module, "load_language_qlora", loader)
    trainer = module.load_multilabel(manifest, NS(image_processor=Pixels()), inference=True)
    assert trainer.world_size == 1
    loader.assert_called_once_with(manifest, gpu_count=1)
    with pytest.raises(ValueError, match="requires four ranks"):
        module.load_multilabel(manifest, trainer.renderer)
    loader.assert_called_with(manifest, gpu_count=4)


def test_legacy_loader_uses_shared_backbone_without_changing_trainer(monkeypatch):
    from edugraph_classify import self_hosted_training
    model, renderer, audit = object(), object(), {'test': True}
    monkeypatch.setattr(self_hosted_training, 'load_language_qlora', lambda manifest: (model, audit))
    constructor = Mock()
    monkeypatch.setattr(self_hosted_training, 'TorchTrainer', constructor)
    manifest = {'recipe': {'training': training()}}
    assert self_hosted_training.load_qlora(manifest, renderer) is constructor.return_value
    constructor.assert_called_once_with(model, renderer, training(), audit=audit)


def test_real_qwen_peft_last_token_forward_preserves_frozen_vision_and_skips_lm_head(tmp_path, monkeypatch):
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    config = Qwen3_5Config(image_token_id=9, vision_start_token_id=10, vision_end_token_id=11,
        text_config={'vocab_size': 32, 'hidden_size': 16, 'intermediate_size': 32,
                     'num_hidden_layers': 1, 'num_attention_heads': 2, 'num_key_value_heads': 2,
                     'head_dim': 8, 'layer_types': ['full_attention'],
                     'rope_parameters': {'rope_type': 'default', 'rope_theta': 10000.,
                                         'partial_rotary_factor': 1., 'mrope_section': [2, 1, 1]}},
        vision_config={'depth': 1, 'hidden_size': 16, 'intermediate_size': 32, 'num_heads': 2,
                       'patch_size': 2, 'temporal_patch_size': 1, 'spatial_merge_size': 1,
                       'out_hidden_size': 16, 'num_position_embeddings': 16})
    base = Qwen3_5ForConditionalGeneration(config)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    base.enable_input_require_grads()
    model = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, lora_dropout=0., bias='none',
        target_modules=['model.language_model.layers.0.self_attn.q_proj'], task_type='CAUSAL_LM'))
    monkeypatch.setattr(base.lm_head, 'forward', Mock(side_effect=AssertionError('LM logits are forbidden')))
    trainer = MultilabelTrainer(model, NS(image_processor=Pixels()), training(), policy())
    frozen = {name: parameter.detach().clone() for name, parameter in model.named_parameters()
              if '.visual.' in name or name.endswith('lm_head.weight')}
    result = trainer.train_batch([example((1., 1., 0.), (True, True, True))])
    assert result['supervised_labels'] == 3
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0
               for name, parameter in model.named_parameters() if '.lora_B.' in name)
    for name, parameter in model.named_parameters():
        if name in frozen:
            assert parameter.grad is None and torch.equal(parameter, frozen[name])
    trainer.save(tmp_path)
    expected = trainer.predict(example(), {}, {})['probabilities']
    with torch.no_grad():
        trainer.head.weight.zero_()
    trainer.restore(tmp_path)
    assert trainer.predict(example(), {}, {})['probabilities'] == expected
    base.lm_head.forward.assert_not_called()
