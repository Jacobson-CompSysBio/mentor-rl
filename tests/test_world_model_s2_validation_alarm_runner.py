"""Coordinate two CPU-mocked workers over real durable alarm files."""
from copy import deepcopy
import hashlib
import fcntl
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import run_world_model_s2_validation_alarm as runner


def prediction(row_id):
    return {'row_id': row_id, 'generated_messages': [{'role': 'assistant', 'thinking': 'Done.', 'content': {
        'status': 'resolved', 'provenance': {'registry': [], 'graph': []}, 'result': {'ok': True},
        'continuation_decision': 'stop', 'blocked_reason': None, 'summary': 'Complete.'}}],
        'generations': [], 'stop_reason': 'final', 'trajectory_error': None,
        'tool_call_count': 0, 'executed_tool_call_count': 0, 'network_used_false': True}


@pytest.fixture
def environment(tmp_path, monkeypatch):
    root, output, panel_root = tmp_path / 'training', tmp_path / 'alarm', tmp_path / 'panel'
    root.mkdir(); panel_root.mkdir()
    expected = {'corpus_manifest_sha256': 'a' * 64, 'model_identity_sha256': 'b' * 64,
                'tokenizer_artifacts_sha256': 'c' * 64}
    questions, fixtures, answers = [], [], []
    for i in range(8):
        row_id = f'validation-{i}'
        questions.append({'row_id': row_id, 'messages': [{'role': role, 'content': '{}'}
            for role in ('system', 'harness', 'user')], 'tools': [{}],
            'metadata': {'split': 'validation', 'question_family': 'S2.7',
                         'schema_version': runner.panel.SCHEMA_VERSION, 'tool_contract_version': 'toy-contract'}})
        fixtures.append({'schema_version': 'mentor-rl-world-model-s2-tool-fixtures-v1', 'row_id': row_id, 'steps': []})
        final = prediction(row_id)['generated_messages'][-1]['content']
        answers.append({'row_id': row_id, 'scoring_metadata': {'catalog_case_id': 'S2.7.13',
            'original_cohort': 'protected' if i % 2 else 'editable'}, 'target': {
            **{k: final[k] for k in ('status', 'provenance', 'result', 'continuation_decision')},
            'blocked_reason_required': False, 'expected_tool_calls': [], 'expected_tool_responses': []}})
    files = {}
    for name, rows in (('questions.jsonl', questions), ('tool_fixtures.jsonl', fixtures), ('answers.jsonl', answers)):
        runner.panel.write_rows(panel_root / name, rows)
        files[name] = {'sha256': runner.panel.sha256_file(panel_root / name)}
    manifest = {'schema_version': runner.panel.PANEL_SCHEMA, 'split': 'validation', 'rows': len(questions),
        'generation_settings': runner.panel.SETTINGS, 'row_ids_sha256': runner.panel.stable_sha256([q['row_id'] for q in questions]),
        'model': {'base_model_artifact_sha256': 'd' * 64}, 'tokenizer': {'artifacts': {}},
        'contract_routes': {'S2.7': {'contract_version': 'toy-contract',
            'system_prompt_sha256': hashlib.sha256(b'{}').hexdigest(), 'tools_sha256': runner.panel.tools_sha256([{}])}},
        'expected_identity': expected, 'cadence_steps': 200, 'files': files}
    manifest['panel_id'] = runner.panel.stable_sha256(manifest)
    runner.panel.atomic_json(panel_root / 'manifest.json', manifest)
    snapshots, calls, loads, reloads, scored = [], [], [], [], []
    now = [1000.0]
    faults = {'after_calls': None}

    def add_snapshot(step, final=False):
        path = root / 'diagnostic_snapshots' / f'step-{step:06d}'
        path.mkdir(parents=True)
        snapshot = {'path': str(path.resolve()), 'step': step, 'is_final': final,
                    'snapshot_sha256': f'{step:064x}', 'identity': {**expected, 'run_id': 'training-run'}}
        snapshots.append(snapshot)
        return snapshot

    def validate_snapshot(path, expected_identity=None):
        value = next(s for s in snapshots if s['path'] == str(path))
        assert not expected_identity or all(value['identity'].get(k) == v for k, v in expected_identity.items())
        return deepcopy(value)

    class Generator:
        def __init__(self, base, tokenizer, snapshot, settings):
            self.snapshot = snapshot
            loads.append(snapshot)

        def reload(self, snapshot):
            self.snapshot = snapshot
            reloads.append(snapshot)

        def generate(self, batch, fixtures, *, batch_size, shard_index):
            if faults['after_calls'] is not None and len(calls) >= faults['after_calls']:
                raise RuntimeError('simulated interrupted worker')
            calls.append((self.snapshot, shard_index, [q['row_id'] for q in batch]))
            return [prediction(q['row_id']) for q in batch]

    actual_answers = runner.panel.load_answers

    def load_answers(path, manifest):
        request = runner.checked(output / 'current_request.json', 'request_id')
        step = output / 'steps' / f"step-{request['snapshot']['step']:06d}-{request['snapshot']['snapshot_sha256'][:12]}"
        assert all((step / f'shard-{i:05d}' / 'complete.json').exists() for i in range(2))
        scored.append(request['snapshot']['step'])
        return actual_answers(path, manifest)

    monkeypatch.setattr(runner, 'discover_snapshots', lambda path, identity=None: [validate_snapshot(s['path'], identity) for s in snapshots])
    monkeypatch.setattr(runner, 'validated_snapshot', validate_snapshot)
    monkeypatch.setattr(runner, 'validate_artifacts', lambda *a: None)
    monkeypatch.setattr(runner, 'validate_tokenizer', lambda *a: None)
    monkeypatch.setattr(runner.panel, 'load_answers', load_answers)

    def args(index=0, **changes):
        values = dict(panel=panel_root, run_root=root, output=output, base_model_path=tmp_path / 'base',
            tokenizer_path=tmp_path / 'tokenizer', shard_index=index, shard_count=2,
            batch_size=2, poll_seconds=1, timeout_seconds=100, heartbeat_timeout=10,
            publish_wandb=False, wandb_entity='entity', wandb_project='project', dry_run=False)
        return SimpleNamespace(**{**values, **changes})

    def worker(index=0, **changes):
        return runner.AlarmWorker(args(index, **changes), generator_factory=Generator, clock=lambda: now[0])

    return SimpleNamespace(root=root, output=output, panel=panel_root, snapshots=snapshots, add=add_snapshot,
        worker=worker, args=args, calls=calls, loads=loads, reloads=reloads, scored=scored, faults=faults, now=now)


def test_two_shards_share_request_skip_backlog_and_stop_only_after_final(environment):
    e = environment
    e.add(200); e.add(400)
    zero, one = e.worker(), e.worker(1)
    assert not one.tick()  # Waits for rank zero's binding.
    zero.tick()
    assert e.scored == [] and not (e.output / 'metrics.jsonl').exists()
    e.add(600, final=True)
    one.tick()  # Still evaluates 200, although 600 is now available.
    assert all('step-000200' in call[0] for call in e.calls)
    zero.tick()
    assert e.scored == [200]
    request = runner.checked(e.output / 'current_request.json', 'request_id')
    assert request['snapshot']['step'] == 600 and request['skipped_steps'] == [400]
    one.tick(); zero.tick()
    assert zero.tick() and one.tick()
    assert e.scored == [200, 600] and len(e.loads) == len(e.reloads) == 2
    metrics = runner.read_rows(e.output / 'metrics.jsonl')
    assert [m['step'] for m in metrics] == [200, 600]
    assert metrics[0]['lag_steps'] == 400 and metrics[1]['skipped_steps'] == [400]
    assert metrics[-1]['groups']['overall']['structured_accuracy_rate'] == 1


def test_resume_uses_only_persisted_batches(environment):
    e = environment
    e.add(200, final=True)
    zero = e.worker()
    e.faults['after_calls'] = 1
    with pytest.raises(RuntimeError, match='interrupted'):
        zero.tick()
    assert e.scored == []
    e.faults['after_calls'] = None
    resumed, one = e.worker(), e.worker(1)
    resumed.tick(); one.tick(); resumed.tick()
    assert resumed.tick()
    assert sum(call[2] == ['validation-0', 'validation-2'] for call in e.calls) == 1
    assert e.scored == [200]


def test_mismatched_resume_binding_is_rejected_before_model_load(environment):
    e = environment
    assert e.worker().initialize()
    with pytest.raises(ValueError, match='resume execution binding changed'):
        e.worker(batch_size=4).initialize()
    assert e.loads == []


def test_missing_worker_never_yields_partial_score_and_stale_heartbeat_fails(environment):
    e = environment
    e.add(200)
    zero, one = e.worker(), e.worker(1)
    zero.tick(); one.initialize()
    e.now[0] += 11
    with pytest.raises(ValueError, match='heartbeat is stale'):
        zero.tick()
    assert e.scored == [] and not (e.output / 'metrics.jsonl').exists()


def test_changed_completed_predictions_and_partial_binding_are_rejected(environment):
    e = environment
    e.add(200)
    zero = e.worker(); zero.tick()
    request = runner.checked(e.output / 'current_request.json', 'request_id')
    path = zero.step_dir(request) / 'shard-00000' / 'predictions.jsonl'
    path.write_bytes(path.read_bytes() + b'\n')
    with pytest.raises(ValueError, match='predictions changed'):
        zero.completed_shard(request, 0)
    directory = zero.step_dir(request) / 'shard-00001'
    runner.panel.atomic_json(directory / 'partial.json', runner.sealed({
        **zero.request_binding(request, 1), 'request_id': 'stale', 'predictions': []}, 'partial_id'))
    with pytest.raises(ValueError, match='bound batch prefix'):
        e.worker(1).tick()
    assert e.scored == []


def test_worker_failure_is_visible_to_other_shards(environment):
    e = environment
    zero, one = e.worker(), e.worker(1)
    zero.initialize(); one.initialize()
    one.fail(RuntimeError('missing accelerator'))
    with pytest.raises(RuntimeError, match='missing accelerator'):
        zero.tick()


def test_dry_run_does_not_create_absent_training_root_or_output(environment):
    e = environment
    missing = e.root / 'not-yet-created'
    args = e.args(run_root=missing, output=missing / 'alarm', dry_run=True)
    result = runner.run(args)
    assert result['status'] == 'dry_run' and result['loads_model'] is False
    assert not missing.exists() and e.loads == []


def test_duplicate_worker_fails_locally_without_poisoning_running_monitor(environment):
    e = environment
    zero = e.worker(); zero.initialize()
    heartbeat = e.output / 'heartbeats' / 'shard-00000.json'
    before = heartbeat.read_bytes()
    with (e.output / 'worker-00000.lock').open('a') as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            runner.run(e.args())
    assert not (e.output / 'errors').exists()
    assert heartbeat.read_bytes() == before and e.loads == []


def test_fresh_duplicate_cannot_initialize_before_acquiring_worker_lock(environment):
    e = environment
    e.output.mkdir()
    with (e.output / 'worker-00000.lock').open('a') as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            runner.run(e.args(batch_size=4))
    assert not (e.output / 'execution.json').exists()
    assert not (e.output / 'heartbeats').exists()
    assert not (e.output / 'errors').exists() and e.loads == []


def test_dry_run_checks_tokenizer_before_any_directory_or_model(environment, monkeypatch):
    e = environment

    def bad_tokenizer(*args):
        raise ValueError('Alarm tokenizer artifacts differ from training')

    monkeypatch.setattr(runner, 'validate_tokenizer', bad_tokenizer)
    missing = e.root / 'not-created'
    with pytest.raises(ValueError, match='tokenizer artifacts differ'):
        runner.run(e.args(run_root=missing, output=missing / 'alarm', dry_run=True))
    assert not missing.exists() and e.loads == []


def test_upload_failure_preserves_complete_local_metrics(environment, monkeypatch):
    e = environment
    e.add(200, final=True)
    zero, one = e.worker(publish_wandb=True), e.worker(1)

    def upload(command, **kwargs):
        path = Path(command[command.index('--metrics') + 1])
        assert path.exists() and (path.parent / 'report_complete.json').exists()
        assert (e.output / 'latest.json').exists()
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(runner.subprocess, 'run', upload)
    zero.tick(); one.tick(); zero.tick()
    assert zero.tick()
    request = runner.checked(next((e.output / 'steps').glob('*/request.json')), 'request_id')
    assert runner.panel.read_json(zero.step_dir(request) / 'wandb_status.json')['status'] == 'warning'
    assert runner.panel.read_json(e.output / 'latest.json')['step'] == 200
