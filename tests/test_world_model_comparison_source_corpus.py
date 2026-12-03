"""Check native source-release routing without reading test rows or model weights."""

from copy import deepcopy
import hashlib
import json

import pytest

from scripts import world_model_comparison_data as data
from scripts import world_model_s0_zero3 as zero3


@pytest.fixture
def source_release(tmp_path, monkeypatch):
    monkeypatch.setattr(data, 'ROOT', tmp_path)
    monkeypatch.setattr(zero3, 'ROOT', tmp_path)
    corpus = {'root': 'corpus', 'manifest_schema_version': 'mentor-rl-s2-source-production-v1',
              'production_id': 'source-release', 'build_id': 'build', 'max_length': 91,
              'train_file': 'train.jsonl', 'train_sha256': 'train-sha', 'train_rows': 80,
              'validation_file': 'validation.jsonl', 'validation_sha256': 'val-sha', 'validation_rows': 9,
              'max_tokens': {'train': 90, 'validation': 89}, 'training_mix': {'S2': .8, 'S1': .15, 'S0': .05},
              'test_panel_id': 'unchanged-panel', 'truncation_allowed': False}
    manifest = {'schema_version': corpus['manifest_schema_version'], 'production_id': corpus['production_id'],
                'build_id': corpus['build_id'], 'max_length': corpus['max_length'],
                'files': {'train.jsonl': {'sha256': 'train-sha', 'row_count': 80},
                          'validation.jsonl': {'sha256': 'val-sha', 'row_count': 9}},
                'splits': {'train': {'rows': 80}, 'validation': {'rows': 9}}, 'max_tokens': corpus['max_tokens'],
                'training_mix': corpus['training_mix'], 'panel_id': corpus['test_panel_id'],
                'truncation_applied': False, 'test_bodies_decoded': False, 'corpus_data_ready': True}
    directory = tmp_path / 'corpus';directory.mkdir()
    path = directory / 'manifest.json';path.write_text(json.dumps(manifest))
    corpus['manifest_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    matrix = {'stage': 's2', 'shared_settings': {'max_length': 91}}
    return matrix, {'corpus': corpus}, manifest, path


def test_explicit_source_release_uses_native_fresh_validation(source_release):
    matrix, baseline, _, _ = source_release
    before = deepcopy(baseline)
    assert data.resolve_baseline(matrix, baseline) == baseline == before
    matrix['corpus_overrides'] = {'validation_file': 'legacy.jsonl', 'validation_sha256': 'legacy',
        'validation_rows': 10, 'validation_manifest': 'legacy-manifest.json', 'validation_manifest_sha256': 'legacy'}
    with pytest.raises(ValueError, match='native validation split'):
        data.resolve_baseline(matrix, baseline)


@pytest.mark.parametrize('change,reason', [
    ('build_id', 'identity'), ('max_length', 'context'), ('train_sha256', 'split'),
    ('validation_rows', 'split'), ('max_tokens', 'split'), ('test_panel_id', 'ready'),
    ('truncation_allowed', 'ready')])
def test_source_release_rejects_detached_contract_declarations(source_release, change, reason):
    matrix, baseline, _, _ = source_release
    corpus = baseline['corpus']
    if change == 'max_tokens':
        corpus[change]['validation'] -= 1
    elif change == 'truncation_allowed':
        corpus[change] = True
    elif isinstance(corpus[change], int):
        corpus[change] += 1
    else:
        corpus[change] = 'changed'
    with pytest.raises(ValueError, match=reason):
        data.resolve_baseline(matrix, baseline)


def test_source_release_uses_shared_config_driven_runtime_loader(source_release, monkeypatch):
    from runtime.world_model import s2_training_v4
    matrix, baseline, _, path = source_release
    calls = []
    def load_manifest(actual_path, *, corpus):
        calls.append((actual_path, corpus))
        return {'contract_routes': {'family': ['historical', 'current']}}
    monkeypatch.setattr(s2_training_v4, 'load_corpus_manifest', load_manifest)
    assert data.corpus_context(matrix, baseline) == {'contract_routes': {'family': ['historical', 'current']}}
    assert calls == [(path, baseline['corpus'])]


def test_source_release_cache_identity_pins_its_actual_loader(source_release, monkeypatch, tmp_path):
    matrix, baseline, _, _ = source_release
    (tmp_path / 'model').mkdir();(tmp_path / 'model/tokenizer.json').write_text('{}')
    matrix.update(models={'gpt': {'path': 'model', 'reasoning_field': 'thinking'}}, stage='s2')
    matrix['shared_settings']['loss_contract'] = 'multiplex_sft_v3'
    monkeypatch.setattr(zero3, 'file_sha256', lambda path: str(path))
    identity = zero3.cache_identity(matrix, baseline, 'gpt')
    assert 'runtime/world_model/s2_training_v4.py' in identity['s2_renderer_sha256']
    assert 'runtime/world_model/s2_training_v3.py' not in identity['s2_renderer_sha256']
    baseline['corpus'].pop('manifest_schema_version')
    old = zero3.cache_identity(matrix, baseline, 'gpt')
    assert 'runtime/world_model/s2_training_v3.py' in old['s2_renderer_sha256']


def test_source_release_rejects_changed_manifest_bytes(source_release):
    matrix, baseline, _, path = source_release
    path.write_text(path.read_text() + '\n')
    with pytest.raises(ValueError, match='manifest changed'):
        data.resolve_baseline(matrix, baseline)
