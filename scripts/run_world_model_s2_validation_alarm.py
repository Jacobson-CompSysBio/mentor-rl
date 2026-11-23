#!/usr/bin/env python3
"""Coordinate resident validation workers over immutable training snapshots."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.world_model.s2_alarm_checkpoints_v3 import discover_snapshots, validated_snapshot
from runtime.world_model.s2_alarm_inference_v3 import ResidentGenerator
from runtime.world_model import s2_validation_alarm_v3 as panel
from runtime.world_model_training import tokenizer_artifact_hashes
from scripts.run_world_model_s2_exact_generation import validate_base_model_artifact_binding, _validate_prediction

VERSION = 'mentor-rl-s2-validation-alarm-execution-v1'
CODE_FILES = ('scripts/run_world_model_s2_validation_alarm.py',
    'runtime/world_model/s2_alarm_inference_v3.py', 'runtime/world_model/s2_alarm_checkpoints_v3.py',
    'runtime/world_model/s2_validation_alarm_v3.py', 'scripts/run_world_model_s2_exact_generation.py',
    'scripts/run_world_model_s1_exact_generation.py', 'scripts/run_world_model_v2_s0_exact_generation.py',
    'scripts/evaluate_world_model_s2.py', 'scripts/world_model_s1_eval_common.py',
    'runtime/world_model/contract.py', 'runtime/world_model/contract.yaml', 'runtime/world_model_training.py')


def sealed(value, field):
    return {**value, field: panel.stable_sha256(value)}


def checked(path, field):
    value = panel.read_json(path)
    panel.require(value[field] == panel.stable_sha256({k: v for k, v in value.items() if k != field}),
                  f'Alarm receipt changed: {path}')
    return value


def read_rows(path):
    return [json.loads(line) for line in panel.safe_path(path).read_bytes().splitlines()]


def validate_artifacts(manifest, base_path, tokenizer_path):
    """Bind the staged, launcher-verified base and exact tokenizer before GPU use."""
    validate_base_model_artifact_binding(panel.safe_path(base_path), manifest['model']['base_model_artifact_sha256'])
    validate_tokenizer(manifest, tokenizer_path)


def validate_tokenizer(manifest, tokenizer_path):
    files = tokenizer_artifact_hashes(panel.safe_path(tokenizer_path))
    panel.require(files == manifest['tokenizer']['artifacts']
                  and panel.stable_sha256(files) == manifest['expected_identity']['tokenizer_artifacts_sha256'],
                  'Alarm tokenizer artifacts differ from training')


class AlarmWorker:
    """One process owns one shard; only shard zero advances the shared request."""

    def __init__(self, args, *, generator_factory=ResidentGenerator, clock=time.time):
        self.args, self.clock, self.factory = args, clock, generator_factory
        self.root, self.output = panel.safe_path(args.run_root), panel.safe_path(args.output)
        self.manifest, self.questions, self.fixtures = panel.load_panel(args.panel)
        panel.require(type(args.shard_count) is int and args.shard_count > 0
                      and 0 <= args.shard_index < args.shard_count
                      and args.batch_size > 0 and args.poll_seconds > 0
                      and args.timeout_seconds > 0 and args.heartbeat_timeout > args.poll_seconds,
                      'Invalid alarm worker settings')
        self.index = args.shard_index
        self.local = self.questions[self.index::args.shard_count]
        self.binding = sealed({'schema_version': VERSION, 'panel_id': self.manifest['panel_id'],
            'run_root': str(self.root), 'shard_count': args.shard_count, 'batch_size': args.batch_size,
            'generation_settings': self.manifest['generation_settings'],
            'expected_identity': self.manifest['expected_identity'],
            'base_model_artifact_sha256': self.manifest['model']['base_model_artifact_sha256'],
            'tokenizer_artifacts': self.manifest['tokenizer']['artifacts'],
            'code_sha256': {name: panel.sha256_file(ROOT / name) for name in CODE_FILES}}, 'execution_id')
        self.generator = None
        self.active_snapshot = None
        self.phase = 'waiting_for_run'
        self.step = None
        self.last_progress = self.clock()
        self.initialized = False
        self.heartbeat_lock = threading.Lock()

    def initialize(self):
        # In particular, output below run_root must never create the training
        # directory before the trainer does.
        if not self.root.exists():
            return False
        panel.require(self.root.is_dir(), 'Training run root is not a directory')
        binding_path = self.output / 'execution.json'
        if not binding_path.exists():
            if self.index:
                return False
            panel.require(not (self.output / 'current_request.json').exists()
                          and not (self.output / 'steps').exists(), 'Alarm artifacts lack their execution binding')
            panel.atomic_json(binding_path, self.binding)
        panel.require(checked(binding_path, 'execution_id') == self.binding, 'Alarm resume execution binding changed')
        self.initialized = True
        self.phase = 'waiting_for_snapshot'
        self.heartbeat()
        return True

    def heartbeat(self):
        if self.initialized:
            with self.heartbeat_lock:
                panel.atomic_json(self.output / 'heartbeats' / f'shard-{self.index:05d}.json',
                    {'execution_id': self.binding['execution_id'], 'shard_index': self.index,
                     'step': self.step, 'phase': self.phase, 'time': self.clock()})

    def fail(self, error):
        value = {'execution_id': self.binding['execution_id'], 'shard_index': self.index,
                 'step': self.step, 'phase': self.phase, 'time': self.clock(),
                 'error_type': type(error).__name__, 'message': str(error)}
        binding_path = self.output / 'execution.json'
        bound_here = not binding_path.exists() or panel.read_json(binding_path) == self.binding
        if self.root.is_dir() and bound_here:
            panel.atomic_json(self.output / 'errors' / f'shard-{self.index:05d}.json', value)
        print(json.dumps({'event': 'validation_alarm_error', **value}), flush=True)

    def check_errors(self):
        for path in sorted((self.output / 'errors').glob('shard-*.json')):
            error = panel.read_json(path)
            panel.require(error['execution_id'] == self.binding['execution_id'], 'Stale alarm error belongs to another execution')
            raise RuntimeError(f"Alarm shard {error['shard_index']} failed: {error['message']}")
        panel.require(self.clock() - self.last_progress <= self.args.timeout_seconds,
                      f'Alarm made no progress within {self.args.timeout_seconds} seconds ({self.phase})')

    def snapshots(self):
        identity_path = self.output / 'training_identity.json'
        expected = panel.read_json(identity_path) if identity_path.exists() else self.manifest['expected_identity']
        return [s for s in discover_snapshots(self.root, expected)
                if s['is_final'] or s['step'] % self.manifest.get('cadence_steps', 200) == 0]

    def issue(self, snapshots, previous_step=None):
        ready = [s for s in snapshots if previous_step is None or s['step'] > previous_step]
        if not ready:
            return
        selected = ready[0] if previous_step is None else ready[-1]
        identity_path = self.output / 'training_identity.json'
        if identity_path.exists():
            panel.require(panel.read_json(identity_path) == selected['identity'], 'Alarm training identity changed')
        else:
            panel.atomic_json(identity_path, selected['identity'])
        value = sealed({'kind': 'evaluate', 'execution_id': self.binding['execution_id'],
            'snapshot': {k: selected[k] for k in ('path', 'step', 'is_final', 'snapshot_sha256', 'identity')},
            'issued_at': self.clock(), 'newest_ready_step': ready[-1]['step'],
            'skipped_steps': [] if previous_step is None else [s['step'] for s in ready[:-1]]}, 'request_id')
        step_dir = self.step_dir(value)
        panel.atomic_json(step_dir / 'request.json', value)
        panel.atomic_json(self.output / 'current_request.json', value)
        self.last_progress = self.clock()

    def step_dir(self, request):
        snapshot = request['snapshot']
        return self.output / 'steps' / f"step-{snapshot['step']:06d}-{snapshot['snapshot_sha256'][:12]}"

    def request_binding(self, request, index):
        return {'execution_id': self.binding['execution_id'], 'request_id': request['request_id'],
                'snapshot_sha256': request['snapshot']['snapshot_sha256'], 'shard_index': index,
                'shard_count': self.args.shard_count}

    def completed_shard(self, request, index):
        directory = self.step_dir(request) / f'shard-{index:05d}'
        if not (directory / 'complete.json').exists():
            return None
        receipt = checked(directory / 'complete.json', 'receipt_id')
        expected = self.questions[index::self.args.shard_count]
        panel.require(all(receipt.get(k) == v for k, v in self.request_binding(request, index).items())
                      and receipt['rows'] == len(expected)
                      and receipt['predictions_sha256'] == panel.sha256_file(directory / 'predictions.jsonl'),
                      'Completed alarm shard binding or predictions changed')
        predictions = read_rows(directory / 'predictions.jsonl')
        panel.require([p['row_id'] for p in predictions] == [q['row_id'] for q in expected],
                      'Completed alarm shard coverage differs')
        for prediction in predictions:
            _validate_prediction(prediction)
        return predictions

    def generate_request(self, request):
        self.step, self.phase = request['snapshot']['step'], 'waiting_for_shards'
        if self.completed_shard(request, self.index) is not None:
            return
        self.phase = 'loading_snapshot'
        snapshot = validated_snapshot(request['snapshot']['path'], request['snapshot']['identity'])
        panel.require({k: snapshot[k] for k in request['snapshot']} == request['snapshot']
                      and Path(snapshot['path']).parent.parent == self.root
                      and snapshot['identity'] == panel.read_json(self.output / 'training_identity.json')
                      and all(snapshot['identity'].get(k) == v for k, v in self.manifest['expected_identity'].items()),
                      'Requested snapshot differs from the validation execution')
        directory = self.step_dir(request) / f'shard-{self.index:05d}'
        directory.mkdir(parents=True, exist_ok=True)
        binding = self.request_binding(request, self.index)
        partial_path = directory / 'partial.json'
        predictions = []
        if partial_path.exists():
            partial = checked(partial_path, 'partial_id')
            predictions = partial['predictions']
            panel.require(all(partial.get(k) == v for k, v in binding.items())
                          and [p['row_id'] for p in predictions] == [q['row_id'] for q in self.local[:len(predictions)]]
                          and len(predictions) <= len(self.local)
                          and (len(predictions) == len(self.local) or len(predictions) % self.args.batch_size == 0),
                          'Partial alarm shard is not a bound batch prefix')
            for prediction in predictions:
                _validate_prediction(prediction)
        if len(predictions) < len(self.local):
            if self.generator is None:
                validate_artifacts(self.manifest, self.args.base_model_path, self.args.tokenizer_path)
                self.generator = self.factory(self.args.base_model_path, self.args.tokenizer_path,
                                               snapshot['path'], self.manifest['generation_settings'])
            elif self.active_snapshot != snapshot['snapshot_sha256']:
                self.generator.reload(snapshot['path'])
            self.active_snapshot = snapshot['snapshot_sha256']
        self.phase = 'generating'
        for start in range(len(predictions), len(self.local), self.args.batch_size):
            self.check_errors()
            batch = self.local[start:start + self.args.batch_size]
            result = self.generator.generate(batch, self.fixtures, batch_size=self.args.batch_size, shard_index=self.index)
            panel.require([p['row_id'] for p in result] == [q['row_id'] for q in batch], 'Generated shard order changed')
            for prediction in result:
                _validate_prediction(prediction)
            predictions.extend(result)
            panel.atomic_json(partial_path, sealed({**binding, 'predictions': predictions}, 'partial_id'))
            self.last_progress = self.clock()
            self.heartbeat()
        panel.write_rows(directory / 'predictions.jsonl', predictions)
        panel.atomic_json(directory / 'complete.json', sealed({**binding, 'rows': len(predictions),
            'predictions_sha256': panel.sha256_file(directory / 'predictions.jsonl')}, 'receipt_id'))
        self.phase = 'waiting_for_shards'
        self.last_progress = self.clock()

    def reports(self):
        result = []
        for path in sorted((self.output / 'steps').glob('*/report_complete.json')):
            receipt = checked(path, 'receipt_id')
            panel.require(receipt['execution_id'] == self.binding['execution_id'], 'Alarm report belongs to another execution')
            for name, sha in receipt['files'].items():
                panel.require(name in ('metrics.json', 'records.jsonl') and panel.sha256_file(path.parent / name) == sha,
                              'Completed alarm report changed')
            panel.require(set(receipt['files']) == {'metrics.json', 'records.jsonl'}, 'Incomplete alarm report inventory')
            report = panel.read_json(path.parent / 'metrics.json')
            panel.require(report['request_id'] == receipt['request_id'], 'Alarm report request changed')
            result.append({**report, 'records': read_rows(path.parent / 'records.jsonl')})
        return sorted(result, key=lambda r: r['step'])

    def publish_report(self, request, shards):
        directory = self.step_dir(request)
        existing = [r for r in self.reports() if r['request_id'] == request['request_id']]
        if not existing:
            combined = {p['row_id']: p for shard in shards for p in shard}
            panel.require(len(combined) == len(self.questions), 'Incomplete or duplicate alarm merge')
            predictions = [combined[q['row_id']] for q in self.questions]
            # Only the coordinator opens targets, after every shard has finished.
            scored = panel.score_panel(self.questions, panel.load_answers(self.args.panel, self.manifest), predictions)
            snapshots = self.snapshots()
            newest = max(s['step'] for s in snapshots)
            report = {'schema_version': 'mentor-rl-s2-validation-alarm-metrics-v1',
                'execution_id': self.binding['execution_id'], 'request_id': request['request_id'],
                'panel_id': self.manifest['panel_id'], 'run_id': request['snapshot']['identity']['run_id'],
                'step': request['snapshot']['step'], 'snapshot_sha256': request['snapshot']['snapshot_sha256'],
                'is_final': request['snapshot']['is_final'], 'groups': scored['groups'],
                'lag_steps': newest - request['snapshot']['step'], 'newest_ready_step': newest,
                'skipped_steps': request['skipped_steps'], 'elapsed_seconds': self.clock() - request['issued_at'],
                'completed_at': self.clock(), 'test_gate': False}
            report['alerts'] = panel.regression_alerts({**report, 'records': scored['records']}, self.reports())
            panel.write_rows(directory / 'records.jsonl', scored['records'])
            panel.atomic_json(directory / 'metrics.json', report)
            panel.atomic_json(directory / 'report_complete.json', sealed({
                'execution_id': self.binding['execution_id'], 'request_id': request['request_id'],
                'files': {name: panel.sha256_file(directory / name) for name in ('metrics.json', 'records.jsonl')}}, 'receipt_id'))
            self.last_progress = self.clock()
        reports = self.reports()
        metrics = [{k: v for k, v in r.items() if k != 'records'} for r in reports]
        panel.write_rows(self.output / 'metrics.jsonl', metrics)
        panel.atomic_json(self.output / 'latest.json', metrics[-1])
        if self.args.publish_wandb:
            status_path = directory / 'wandb_status.json'
            if not status_path.exists() or panel.read_json(status_path).get('status') != 'complete':
                command = [sys.executable, str(ROOT / 'scripts/publish_world_model_s2_validation_alarm.py'),
                           '--metrics', str(directory / 'metrics.json'), '--entity', self.args.wandb_entity,
                           '--project', self.args.wandb_project]
                try:
                    completed = subprocess.run(command, check=False, timeout=120)
                    status = {'status': 'complete' if completed.returncode == 0 else 'warning', 'returncode': completed.returncode}
                except (OSError, subprocess.TimeoutExpired) as error:
                    status = {'status': 'warning', 'error': str(error)}
                panel.atomic_json(status_path, status)
                if status['status'] == 'warning': print(json.dumps({'event': 'validation_alarm_upload_warning', **status}), flush=True)

    def coordinate(self, request):
        shards = [self.completed_shard(request, i) for i in range(self.args.shard_count)]
        if any(shard is None for shard in shards):
            for index, shard in enumerate(shards):
                heartbeat = self.output / 'heartbeats' / f'shard-{index:05d}.json'
                if shard is None and heartbeat.exists():
                    status = panel.read_json(heartbeat)
                    panel.require(status['execution_id'] == self.binding['execution_id']
                                  and self.clock() - status['time'] <= self.args.heartbeat_timeout,
                                  f'Alarm shard {index} heartbeat is stale')
            return
        self.publish_report(request, shards)
        self.phase = 'waiting_for_snapshot'
        if request['snapshot']['is_final']:
            panel.atomic_json(self.output / 'current_request.json', sealed({'kind': 'stop',
                'execution_id': self.binding['execution_id'], 'final_request_id': request['request_id'],
                'step': request['snapshot']['step']}, 'request_id'))
        else:
            self.issue(self.snapshots(), request['snapshot']['step'])

    def tick(self):
        self.check_errors()
        if not self.initialized and not self.initialize():
            return False
        self.heartbeat()
        path = self.output / 'current_request.json'
        if not path.exists() and self.index == 0:
            self.issue(self.snapshots())
        if not path.exists():
            return False
        request = checked(path, 'request_id')
        panel.require(request['execution_id'] == self.binding['execution_id'], 'Alarm request execution changed')
        if request['kind'] == 'stop':
            self.phase = 'complete'
            self.heartbeat()
            return True
        panel.require(request['kind'] == 'evaluate', 'Unknown alarm request')
        panel.require(checked(self.step_dir(request) / 'request.json', 'request_id') == request, 'Alarm request changed in place')
        if self.step != request['snapshot']['step']:
            self.last_progress = self.clock()
        self.generate_request(request)
        if self.index == 0:
            self.coordinate(request)
        return False


def run(args):
    worker = AlarmWorker(args)
    if args.dry_run:
        validate_tokenizer(worker.manifest, args.tokenizer_path)
        return {'status': 'dry_run', 'binding': worker.binding, 'local_rows': len(worker.local),
                'run_root_exists': worker.root.is_dir(), 'creates_directories': False, 'loads_model': False,
                'tokenizer_verified': True}
    stop = threading.Event()

    def heartbeat_loop():
        while not stop.wait(args.poll_seconds):
            try:
                worker.heartbeat()
            except Exception as error:
                worker.fail(error)
                return

    thread = threading.Thread(target=heartbeat_loop, daemon=True)
    lock = None
    duplicate = False

    def acquire_lock():
        nonlocal lock, duplicate
        lock = (worker.output / f'worker-{worker.index:05d}.lock').open('a')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            duplicate = True
            print(json.dumps({'event': 'validation_alarm_duplicate_worker', 'shard_index': worker.index}), flush=True)
            raise

    try:
        # A duplicate must not overwrite the running worker's heartbeat or
        # publish a shared error that would poison the healthy monitor.
        # Wait without creating a not-yet-published training run root.
        while not worker.root.exists():
            worker.check_errors()
            time.sleep(args.poll_seconds)
        panel.require(worker.root.is_dir(), 'Training run root is not a directory')
        worker.output.mkdir(parents=True, exist_ok=True)
        acquire_lock()
        while not worker.initialize():
            worker.check_errors()
            time.sleep(args.poll_seconds)
        thread.start()
        while not worker.tick():
            time.sleep(args.poll_seconds)
        return {'status': 'complete', 'execution_id': worker.binding['execution_id'], 'shard_index': worker.index}
    except Exception as error:
        if not duplicate:
            worker.fail(error)
        raise
    finally:
        stop.set()
        if thread.is_alive(): thread.join(timeout=args.poll_seconds + 1)
        if lock is not None: lock.close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('panel', 'run-root', 'output', 'base-model-path', 'tokenizer-path'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--shard-count', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--poll-seconds', type=float, default=30)
    parser.add_argument('--timeout-seconds', type=float, default=7200)
    parser.add_argument('--heartbeat-timeout', type=float, default=600)
    parser.add_argument('--publish-wandb', action='store_true')
    parser.add_argument('--wandb-entity', default='jail-ai')
    parser.add_argument('--wandb-project', default='mentor-sft')
    parser.add_argument('--dry-run', action='store_true')
    return parser.parse_args(argv)


if __name__ == '__main__':
    print(json.dumps(run(parse_args())), flush=True)
