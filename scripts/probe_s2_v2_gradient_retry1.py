#!/usr/bin/env python3
"""Exercise the S2 DTensor clipping and AdamW path on eight GPUs.

This synthetic probe reads no corpus or model checkpoint. Launch baseline and
fixed modes as separate processes: fixed deliberately avoids the raw GPU
reciprocal and original clipping path whose failure it is intended to bypass.
"""
from __future__ import annotations

import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import traceback


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('baseline', 'fixed'), required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--iterations', type=int, default=3)
    parser.add_argument('--tp-size', type=int, default=8,
                        help='Eight matches production TP; four also exercises two DP replicas.')
    args = parser.parse_args()
    if args.iterations < 1 or args.tp_size not in (4, 8):
        parser.error('iterations must be positive and tp-size must be four or eight')
    return args


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f'.tmp-{os.getpid()}')
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    temporary.replace(path)


def main():
    args = parse_args()
    # Import only in the actual GPU process; --help remains safe on login nodes.
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor
    from torch.distributed._tensor.experimental import implicit_replication

    rank = int(os.environ.get('RANK', os.environ.get('SLURM_PROCID', '0')))
    world = int(os.environ.get('WORLD_SIZE', os.environ.get('SLURM_NTASKS', '1')))
    local_rank = int(os.environ.get('LOCAL_RANK', os.environ.get('SLURM_LOCALID', '0')))
    if world != 8:
        raise ValueError('This probe requires exactly eight GPU ranks')
    if not torch.cuda.is_available():
        raise RuntimeError('The probe requires the pinned ROCm GPU environment')
    visible = torch.cuda.device_count()
    device_index = 0 if visible == 1 else local_rank
    torch.cuda.set_device(device_index)
    device = torch.device('cuda', device_index)
    props = torch.cuda.get_device_properties(device_index)
    output = args.output_dir.resolve()
    rank_path = output / f'rank-{rank:05d}.json'
    report = {
        'schema_version': 'mentor-rl-s2-gradient-retry1-probe-v1',
        'mode': args.mode, 'status': 'running', 'rank': rank, 'world_size': world,
        'tp_size': args.tp_size, 'dp_size': world // args.tp_size,
        'host': socket.gethostname(), 'local_rank': local_rank,
        'device_index': device_index, 'visible_device_count': visible,
        'device_name': props.name, 'gcn_arch_name': getattr(props, 'gcnArchName', None),
        'torch_version': torch.__version__, 'torch_git_version': torch.version.git_version,
        'hip_version': torch.version.hip,
        'probe_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'environment': {key: os.environ.get(key) for key in (
            'ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES',
            'AMD_SERIALIZE_KERNEL', 'PYTORCH_KERNEL_CACHE_PATH', 'USE_PYTORCH_KERNEL_CACHE',
            'PYTORCH_ROCM_ARCH', 'HSA_XNACK')},
        'phases': [], 'comparisons': [],
    }

    def phase(name):
        torch.cuda.synchronize()
        report['current_phase'] = name
        report['phases'].append(name)
        write_json(rank_path, report)
        print(json.dumps({'event': 'probe_phase', 'mode': args.mode, 'rank': rank,
                          'host': report['host'], 'phase': name}), flush=True)

    def compare(name, actual, expected, *, rtol, atol):
        actual_cpu = actual.detach().cpu()
        expected_cpu = expected.detach().cpu()
        delta = (actual_cpu.double() - expected_cpu.double()).abs()
        entry = {'name': name, 'shape': list(actual_cpu.shape), 'dtype': str(actual_cpu.dtype),
                 'max_absolute_error': delta.max().item() if delta.numel() else 0,
                 'rtol': rtol, 'atol': atol}
        report['comparisons'].append(entry)
        torch.testing.assert_close(actual_cpu, expected_cpu, rtol=rtol, atol=atol,
                                   check_dtype=True, msg=name)

    try:
        phase('initialize_process_group')
        dist.init_process_group('nccl', rank=rank, world_size=world, timeout=timedelta(minutes=5))
        mesh = init_device_mesh('cuda', (world // args.tp_size, args.tp_size),
                                mesh_dim_names=('dp', 'tp'))
        tp_mesh = mesh['tp']
        dp_group = mesh['dp'].get_group()
        dp_rank = rank // args.tp_size
        fixed = None
        scratch_context = None
        if args.mode == 'fixed':
            from scripts.s2_retry1_optimization import clip_grad_norm_host_coefficient_, scratch_optimizer
            fixed = clip_grad_norm_host_coefficient_
            scratch_context = scratch_optimizer
            helper = ROOT / 'scripts/s2_retry1_optimization.py'
            report['helper_sha256'] = hashlib.sha256(helper.read_bytes()).hexdigest()

        if args.mode == 'baseline':
            for dtype in (torch.bfloat16, torch.float32, torch.float64):
                phase(f'raw_scalar_reciprocal:{dtype}')
                value = torch.tensor(3.25, dtype=dtype, device=device)
                actual = value.reciprocal()
                torch.cuda.synchronize()
                compare(f'raw_reciprocal:{dtype}', actual, torch.tensor(3.25, dtype=dtype).reciprocal(),
                        rtol=0.01 if dtype == torch.bfloat16 else 1e-6, atol=1e-8)
                phase(f'dtensor_scalar_reciprocal:{dtype}')
                distributed = distribute_tensor(value, tp_mesh, [Replicate()])
                with implicit_replication():
                    actual = (1.0 / (distributed + 1e-6)).full_tensor()
                torch.cuda.synchronize()
                compare(f'dtensor_reciprocal:{dtype}', actual,
                        1.0 / (torch.tensor(3.25, dtype=dtype) + 1e-6),
                        rtol=0.01 if dtype == torch.bfloat16 else 1e-6, atol=1e-8)
        else:
            report['raw_gpu_reciprocal_skipped'] = 'fixed mode bypasses the failing original GPU coefficient path'

        layouts = [((32, 64), Replicate()), ((64, 32), Shard(0)),
                   ((32, 64), Shard(1)), ((64, 32), Replicate())]
        for dtype in (torch.bfloat16, torch.float32):
            phase(f'construct_mixed_lora_placements:{dtype}')
            parameters, dense_parameters = [], []
            for index, (shape, placement) in enumerate(layouts):
                size = shape[0] * shape[1]
                initial = (((torch.arange(size, dtype=torch.float32) % 31) - 15)
                           .reshape(shape) * 0.001).to(dtype)
                dense_parameters.append(torch.nn.Parameter(initial.clone()))
                parameters.append(torch.nn.Parameter(distribute_tensor(initial.to(device), tp_mesh, [placement])))
            optimizer = torch.optim.AdamW(parameters, lr=1e-4, betas=(0.9, 0.999), eps=1e-8,
                                          weight_decay=0, foreach=False, fused=False)
            dense_optimizer = torch.optim.AdamW(dense_parameters, lr=1e-4, betas=(0.9, 0.999), eps=1e-8,
                                                weight_decay=0, foreach=False, fused=False)
            for iteration in range(args.iterations):
                # Cover clipping, an already-small norm, and zero current grads
                # while AdamW's prior moving moments remain present.
                scale = (0.1, 0.00001, 0.0)[iteration % 3]
                phase(f'assign_and_average_dp_gradients:{dtype}:{iteration}')
                for index, ((shape, placement), parameter, dense) in enumerate(
                        zip(layouts, parameters, dense_parameters)):
                    size = shape[0] * shape[1]
                    raw = (((torch.arange(size, dtype=torch.float32) % (17 + index)) - 8)
                           .reshape(shape) * scale).to(dtype)
                    local_full = (raw * (dp_rank + 1)).to(dtype)
                    parameter.grad = distribute_tensor(local_full.to(device), tp_mesh, [placement])
                    if world // args.tp_size > 1:
                        dist.all_reduce(parameter.grad.to_local(), group=dp_group)
                        parameter.grad.to_local().div_(world // args.tp_size)
                    # Perform matching low-precision DP arithmetic on CPU.
                    averaged = sum((raw * (replica + 1)).to(dtype)
                                   for replica in range(world // args.tp_size))
                    dense.grad = (averaged / (world // args.tp_size)).to(dtype)
                phase(f'{args.mode}_clip_grad_norm:{dtype}:{iteration}')
                with implicit_replication():
                    norm = (fixed(parameters, 1.0) if fixed is not None
                            else torch.nn.utils.clip_grad_norm_(parameters, 1.0))
                torch.cuda.synchronize()
                dense_norm = torch.nn.utils.clip_grad_norm_(dense_parameters, 1.0)
                tolerance = 0.02 if dtype == torch.bfloat16 else 1e-5
                compare(f'norm:{dtype}:{iteration}', norm.full_tensor(), dense_norm,
                        rtol=tolerance, atol=1e-6)
                for index, (parameter, dense) in enumerate(zip(parameters, dense_parameters)):
                    compare(f'clipped_gradient:{dtype}:{iteration}:{index}', parameter.grad.full_tensor(), dense.grad,
                            rtol=tolerance, atol=2e-4 if dtype == torch.bfloat16 else 1e-7)
                phase(f'adamw_step:{dtype}:{iteration}')
                with implicit_replication():
                    optimizer.step()
                torch.cuda.synchronize()
                dense_optimizer.step()
                for index, (parameter, dense) in enumerate(zip(parameters, dense_parameters)):
                    compare(f'adamw_parameter:{dtype}:{iteration}:{index}', parameter.full_tensor(), dense,
                            rtol=tolerance, atol=2e-4 if dtype == torch.bfloat16 else 2e-7)
                    for state_key in ('exp_avg', 'exp_avg_sq'):
                        compare(f'adamw_{state_key}:{dtype}:{iteration}:{index}',
                                optimizer.state[parameter][state_key].full_tensor(),
                                dense_optimizer.state[dense][state_key], rtol=tolerance,
                                atol=2e-5 if dtype == torch.bfloat16 else 1e-8)
                optimizer.zero_grad(set_to_none=True)
                dense_optimizer.zero_grad(set_to_none=True)
            if scratch_context is not None:
                phase(f'scratch_optimizer_exact_restore:{dtype}')

                def snapshot(value):
                    if isinstance(value, torch.Tensor):
                        return (value.to_local() if isinstance(value, DTensor) else value).detach().clone()
                    if isinstance(value, dict):
                        return {key: snapshot(item) for key, item in value.items()}
                    if isinstance(value, list):
                        return [snapshot(item) for item in value]
                    if isinstance(value, tuple):
                        return tuple(snapshot(item) for item in value)
                    return value

                def assert_exact(actual, expected, label):
                    if isinstance(expected, torch.Tensor):
                        local = actual.to_local() if isinstance(actual, DTensor) else actual
                        if local.dtype != expected.dtype or not torch.equal(local, expected):
                            raise AssertionError(f'{label} changed during scratch optimizer preflight')
                    elif isinstance(expected, dict):
                        if actual.keys() != expected.keys():
                            raise AssertionError(f'{label} state keys changed')
                        for key in expected:
                            assert_exact(actual[key], expected[key], f'{label}.{key}')
                    elif isinstance(expected, (list, tuple)):
                        if len(actual) != len(expected):
                            raise AssertionError(f'{label} sequence length changed')
                        for index, (left, right) in enumerate(zip(actual, expected)):
                            assert_exact(left, right, f'{label}[{index}]')
                    elif actual != expected:
                        raise AssertionError(f'{label} changed')

                for (shape, placement), parameter in zip(layouts, parameters):
                    gradient = torch.full(shape, 0.125, dtype=dtype, device=device)
                    parameter.grad = distribute_tensor(gradient, tp_mesh, [placement])
                saved_parameters = snapshot(parameters)
                saved_optimizer = snapshot(optimizer.state_dict())
                cpu_rng = torch.get_rng_state().clone()
                gpu_rng = torch.cuda.get_rng_state(device_index).clone()
                with torch.random.fork_rng(devices=[device_index]):
                    # Ensure the check would detect failure to restore either RNG.
                    torch.rand(4)
                    torch.rand(4, device=device)
                    with scratch_context(optimizer) as scratch, implicit_replication():
                        fixed(parameters, 1.0)
                        scratch.step()
                        torch.cuda.synchronize()
                        if all(torch.equal(parameter.to_local(), saved)
                               for parameter, saved in zip(parameters, saved_parameters)):
                            raise AssertionError('Scratch AdamW did not actually change any parameter')
                assert_exact(parameters, saved_parameters, 'parameters')
                assert_exact(optimizer.state_dict(), saved_optimizer, 'optimizer')
                if not torch.equal(torch.get_rng_state(), cpu_rng) or not torch.equal(
                        torch.cuda.get_rng_state(device_index), gpu_rng):
                    raise AssertionError('Scratch preflight changed the CPU or GPU RNG state')
                report['comparisons'].append({'name': f'scratch_exact_restore:{dtype}',
                    'parameters_unchanged': True, 'optimizer_state_unchanged': True,
                    'cpu_rng_unchanged': True, 'gpu_rng_unchanged': True,
                    'existing_adamw_moments': True})
                optimizer.zero_grad(set_to_none=True)
        phase('complete')
        report['status'] = 'passed'
        write_json(rank_path, report)
        summaries = [None] * world
        dist.all_gather_object(summaries, {'rank': rank, 'host': report['host'],
            'status': report['status'], 'comparisons': len(report['comparisons']),
            'gcn_arch_name': report['gcn_arch_name'],
            'scratch_exact_restore_checks': sum(item['name'].startswith('scratch_exact_restore:')
                                               for item in report['comparisons'])})
        if rank == 0:
            write_json(output / 'summary.json', {'mode': args.mode, 'status': 'passed',
                'probe_sha256': report['probe_sha256'], 'tp_size': args.tp_size,
                'helper_sha256': report.get('helper_sha256'),
                'dp_size': world // args.tp_size, 'ranks': summaries})
        dist.barrier()
        dist.destroy_process_group()
    except BaseException as exc:
        report.update(status='failed', error_type=type(exc).__name__, error=str(exc),
                      traceback=traceback.format_exc())
        write_json(rank_path, report)
        raise


if __name__ == '__main__':
    main()
