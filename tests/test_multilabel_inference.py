"""Verified exported-model loading and unchanged public prediction JSON."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file

from edugraph_classify import cli, multilabel_inference as inference
from edugraph_classify.dataset import file_sha256
from edugraph_classify.label_lenses import LensCatalog
from edugraph_classify.multilabel import OBJECTIVE, OutputPolicy
from test_label_lenses import configured, payload, tiny_ontology
from test_learning import png


def write_json(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


@pytest.fixture
def exported(tmp_path, monkeypatch):
    directory = tmp_path / 'model'
    directory.mkdir()
    (directory / 'processor').mkdir()
    (directory / 'adapter').mkdir()
    ontology = tiny_ontology()
    monkeypatch.setattr(inference.OntologyCatalog, 'load', lambda version: ontology)
    content = json.dumps(payload()).encode()
    dataset = configured(content)
    lenses = LensCatalog.from_bytes(content, ontology, dataset)
    policy = OutputPolicy.from_catalog(ontology, lenses)
    config = {'dataset': dataset, 'ontology_version': ontology.package_version,
              'model': {'hf_repository': 'Qwen/Qwen3.8-27B', 'hf_revision': 'a' * 40},
              'training': {'objective': OBJECTIVE, 'max_context_tokens': 100},
              'evaluation': {'output_mode': 'multilabel', 'max_tokens': 0, 'threshold': .5}}
    write_json(directory / 'prompt.json', {'system': 'Represent one task', 'user': 'Read image'})
    write_json(directory / 'schema.json', {'type': 'object'})
    write_json(directory / 'closed_schema.json', {'type': 'object'})
    (directory / 'chat_template.jinja').write_text('template', encoding='utf-8')
    write_json(directory / 'processor' / 'config.json', {'text_config': {'hidden_size': 2}})
    write_json(directory / 'processor' / 'tokenizer.json', {'version': '1'})
    write_json(directory / 'multilabel.json', policy.to_mapping())
    (directory / 'label-lenses.json').write_bytes(content)
    hashes = {path.relative_to(directory).as_posix(): file_sha256(path)
              for path in directory.rglob('*') if path.is_file()}
    # Prepared training rows/images are deliberately absent from a selected export.
    hashes['examples.json'] = 'e' * 64
    hashes['images/training.png'] = 'f' * 64
    manifest = {'run_id': 'selected-run', 'recipe': config, 'code_commit': 'c' * 40,
                'ontology_snapshot_sha256': ontology.snapshot_sha256, 'files_sha256': hashes,
                'lens_catalog': lenses.identity, 'multilabel_policy': policy.to_mapping()}
    write_json(directory / 'manifest.json', manifest)
    write_json(directory / 'result.json', {'status': 'completed', 'run_id': 'selected-run', 'selected_epoch': 2})
    write_json(directory / 'adapter' / 'adapter_config.json', {
        'peft_type': 'LORA', 'base_model_name_or_path': config['model']['hf_repository'],
        'revision': config['model']['hf_revision']})
    write_json(directory / 'adapter' / 'multilabel.json', policy.to_mapping())
    save_file({'weight': torch.zeros((len(policy.labels), 2)), 'bias': torch.zeros(len(policy.labels))},
              str(directory / 'adapter' / 'classifier_head.safetensors'))
    save_file({'lora.weight': torch.zeros((2, 2))}, str(directory / 'adapter' / 'adapter_model.safetensors'))
    scores = [float(name in ('Addition', 'Negative')) for name in policy.labels]
    result = {'text': policy.decode(scores).to_json(), 'label_order': list(policy.labels), 'probabilities': scores,
              'output_policy_sha256': policy.sha256, 'usage': {'prompt_tokens': 5, 'completion_tokens': 0}}
    engine = NS(load_adapter=Mock(), predict=Mock(return_value=result))
    engine_factory = Mock(return_value=engine)
    renderer = NS(render=Mock(return_value=object()))
    renderer_factory = Mock(return_value=renderer)
    return NS(directory=directory, config=config, manifest=manifest, policy=policy, engine=engine,
              engine_factory=engine_factory, renderer=renderer, renderer_factory=renderer_factory)


def load(case):
    return inference.load_predictor(case.directory, case.engine_factory, case.renderer_factory)


def test_verified_export_loads_once_and_predicts_all_labels_without_training_rows(exported):
    predictor = load(exported)
    image = png()
    assert predictor.predict(image) == {'areas': ['Addition'], 'scopes': ['Negative'], 'abilities': []}
    record = predictor.predict_record(image)
    assert record['label_order'] == list(exported.policy.labels)
    assert record['probabilities'] == exported.engine.predict.return_value['probabilities']
    exported.engine_factory.assert_called_once()
    exported.renderer_factory.assert_called_once_with(exported.directory / 'processor',
                                                      {'system': 'Represent one task', 'user': 'Read image'})
    exported.engine.load_adapter.assert_called_once_with(exported.directory / 'adapter')
    assert exported.renderer.render.call_count == 2 and exported.engine.predict.call_count == 2
    exported.renderer.render.assert_called_with(image, None, max_tokens=100, max_output=0)
    exported.engine.predict.assert_called_with(exported.renderer.render.return_value, exported.config['evaluation'],
                                               {'type': 'object'})
    with pytest.raises(TypeError):
        predictor.predict(image, lenses=[])


@pytest.mark.parametrize('name', [*inference.CONTROLS, 'processor/config.json', 'processor/tokenizer.json',
                                 'label-lenses.json', 'adapter/classifier_head.safetensors',
                                 'adapter/multilabel.json', 'adapter/adapter_config.json',
                                 'adapter/adapter_model.safetensors'])
def test_missing_required_artifact_fails_before_model_loading(exported, name):
    (exported.directory / name).unlink()
    with pytest.raises(ValueError):
        load(exported)
    exported.engine_factory.assert_not_called()
    exported.renderer_factory.assert_not_called()


@pytest.mark.parametrize('name', ['prompt.json', 'multilabel.json', 'processor/tokenizer.json', 'label-lenses.json'])
def test_modified_control_bytes_fail_before_model_loading(exported, name):
    with (exported.directory / name).open('ab') as stream:
        stream.write(b' ')
    with pytest.raises(ValueError):
        load(exported)
    exported.engine_factory.assert_not_called()


@pytest.mark.parametrize('mutation,reason', [
    (lambda m: m['recipe']['training'].update(objective='causal_lm'), 'requires a masked'),
    (lambda m: m['recipe']['evaluation'].update(threshold=.6), 'output policy'),
    (lambda m: m['recipe']['evaluation'].update(output_mode='json_schema'), 'output policy'),
    (lambda m: m['recipe']['evaluation'].update(max_tokens=512), 'output policy'),
    (lambda m: m.update(ontology_snapshot_sha256='0' * 64), 'ontology snapshot'),
    (lambda m: m['multilabel_policy'].update(threshold=.6), 'output policy'),
    (lambda m: m['files_sha256'].pop('multilabel.json'), 'original hash'),
    (lambda m: m.update(files_sha256=[]), 'control hashes'),
    (lambda m: m['recipe']['dataset'].pop('lens_catalog'), 'output policy'),
    (lambda m: m['recipe']['model'].update(hf_revision='main'), 'immutable commit'),
])
def test_manifest_mismatches_fail_before_model_loading(exported, mutation, reason):
    mutation(exported.manifest)
    write_json(exported.directory / 'manifest.json', exported.manifest)
    with pytest.raises(ValueError, match=reason):
        load(exported)
    exported.engine_factory.assert_not_called()


@pytest.mark.parametrize('value', [[], {'status': 'failed'}, {'status': 'completed', 'run_id': 'wrong', 'selected_epoch': 2},
                                  {'status': 'completed', 'run_id': 'selected-run', 'selected_epoch': True}])
def test_incomplete_or_wrong_checkpoint_cannot_load(exported, value):
    write_json(exported.directory / 'result.json', value)
    with pytest.raises(ValueError, match='completed selected'):
        load(exported)
    exported.engine_factory.assert_not_called()


def test_extra_processor_files_and_invalid_hidden_size_fail(exported):
    extra = exported.directory / 'processor' / 'unrecorded.json'
    extra.write_text('{}')
    with pytest.raises(ValueError, match='processor file set'):
        load(exported)
    extra.unlink()
    write_json(exported.directory / 'processor' / 'config.json', {'text_config': {'hidden_size': True}})
    exported.manifest['files_sha256']['processor/config.json'] = file_sha256(exported.directory / 'processor' / 'config.json')
    write_json(exported.directory / 'manifest.json', exported.manifest)
    with pytest.raises(ValueError, match='hidden size'):
        load(exported)
    exported.engine_factory.assert_not_called()


@pytest.mark.parametrize('name', ['adapter_config.json', 'multilabel.json'])
def test_inconsistent_adapter_controls_fail_before_loading(exported, name):
    path = exported.directory / 'adapter' / name
    data = json.loads(path.read_text())
    data['revision' if name == 'adapter_config.json' else 'threshold'] = 'b' * 40 if name == 'adapter_config.json' else .6
    write_json(path, data)
    with pytest.raises(ValueError, match='differs'):
        load(exported)
    exported.engine_factory.assert_not_called()


@pytest.mark.parametrize('name', ['classifier_head.safetensors', 'adapter_model.safetensors'])
def test_corrupt_weights_fail_before_base_download(exported, name):
    (exported.directory / 'adapter' / name).write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='corrupt'):
        load(exported)
    exported.engine_factory.assert_not_called()


def test_empty_adapter_and_nonfinite_head_fail_before_loading(exported):
    path = exported.directory / 'adapter' / 'adapter_model.safetensors'
    save_file({}, str(path))
    with pytest.raises(ValueError, match='no tensors'):
        load(exported)
    save_file({'lora.weight': torch.zeros((2, 2))}, str(path))
    save_file({'weight': torch.zeros((len(exported.policy.labels), 2)),
               'bias': torch.full((len(exported.policy.labels),), float('nan'))},
              str(exported.directory / 'adapter' / 'classifier_head.safetensors'))
    with pytest.raises(ValueError, match='invalid tensors'):
        load(exported)
    exported.engine_factory.assert_not_called()


def test_corrupt_json_and_escaping_control_path_fail_before_loading(exported):
    (exported.directory / 'manifest.json').write_bytes(b'not JSON')
    with pytest.raises(ValueError, match='unreadable'):
        load(exported)
    write_json(exported.directory / 'manifest.json', exported.manifest)
    with pytest.raises(ValueError, match='safe relative'):
        inference._local_file(exported.directory, '../outside.json')


@pytest.mark.parametrize('change', [
    lambda r: r.update(label_order=[]), lambda r: r.update(output_policy_sha256='0' * 64),
    lambda r: r.update(text='{}'), lambda r: r.update(probabilities=[]),
])
def test_public_prediction_checks_score_and_vocabulary_consistency(exported, change):
    predictor = load(exported)
    change(exported.engine.predict.return_value)
    with pytest.raises(ValueError):
        predictor.predict(png())


def test_default_engine_factory_is_lazy_and_can_be_replaced_without_gpu(exported, monkeypatch):
    from edugraph_classify import multilabel_training
    monkeypatch.setattr(multilabel_training, 'load_multilabel', exported.engine_factory)
    inference.load_predictor(exported.directory, renderer_factory=exported.renderer_factory)
    exported.engine_factory.assert_called_once_with(exported.manifest, exported.renderer, inference=True)


def test_cli_returns_only_existing_json_without_clean_commit_or_provider_actions(tmp_path, monkeypatch, capsys):
    image = tmp_path / 'task.png'
    image.write_bytes(png())
    public = {'areas': ['Addition'], 'scopes': [], 'abilities': []}
    predictor = NS(predict=Mock(return_value=public))
    loader = Mock(return_value=predictor)
    monkeypatch.setattr(inference, 'load_predictor', loader)
    monkeypatch.setattr(cli, '_code_commit', Mock(side_effect=AssertionError('No clean-commit gate for prediction')))
    assert cli.main(['multilabel', 'predict', '--model-directory', 'selected-model', '--image', str(image)]) == 0
    assert json.loads(capsys.readouterr().out) == public
    loader.assert_called_once_with(Path('selected-model'))
    predictor.predict.assert_called_once_with(image.read_bytes())
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(['multilabel', 'predict', '--model-directory', 'x', '--image', 'x', '--lenses', 'digits'])
