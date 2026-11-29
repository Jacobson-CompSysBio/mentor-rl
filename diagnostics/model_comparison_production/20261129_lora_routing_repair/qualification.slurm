#!/bin/bash
# Inkling-only TP8/DP2 checkpoint replay, optimizer resume, and gradient parity.
# Uses tiny models and local telemetry; native 184-node qualification follows.
#SBATCH -A SYB114
#SBATCH -p batch
#SBATCH -C nvme
#SBATCH -N 2
#SBATCH --ntasks=16
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH -t 00:45:00
#SBATCH --job-name=inkling_lora_route_qualification
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export COMPARISON_PYTHON=/lustre/orion/syb111/proj-shared/Personal/krusepi/environments/mentor-hf-moe/bin/python
export QUALIFICATION_OUTPUT_ROOT="${QUALIFICATION_OUTPUT_ROOT:?}"
export OUTPUT_DIR="${QUALIFICATION_OUTPUT_ROOT}/job-${SLURM_JOB_ID}/training"
[[ ! -e "${OUTPUT_DIR}" ]] || { echo "Qualification output already exists" >&2; exit 2; }
export RUN_CONFIG="${PWD}/config/world_model_s0_model_comparison.json"
export MATRIX_SHA256
MATRIX_SHA256="$(sha256sum "${RUN_CONFIG}" | awk '{print $1}')"
export METHOD_ID=inkling-s0-lora-r32 MODE=smoke SMOKE_TP_SIZE=8 WANDB_MODE=disabled
"${COMPARISON_PYTHON}" -B - <<'PY'
import hashlib,json
from pathlib import Path
identity=json.loads(Path('snapshot_identity.json').read_text())
for name,digest in identity['file_sha256'].items():
    if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:
        raise ValueError(f'Frozen source changed: {name}')
PY
# Reuse the production launcher's node checks, ROCm environment, and srun setup.
source world_model_comparison.slurm

srun --kill-on-bad-exit=1 --nodes=1 --ntasks=1 --ntasks-per-node=1 --cpu-bind=cores \
  --gpu-bind=none --accel-bind=none \
  "${COMPARISON_PYTHON}" scripts/world_model_comparison_runtime.py -- \
  "${COMPARISON_PYTHON}" -B - <<'PY'
import sys,torch,unittest
sys.path.insert(0,'tests')
torch.cuda.set_device(0)
torch.set_default_device('cuda')
torch.backends.cuda.matmul.allow_tf32=False
suite=unittest.defaultTestLoader.loadTestsFromNames([
    'test_moe_reentrant_checkpointing',
    'test_world_model_s0_zero3.Zero3ComparisonTests.test_inkling_lora_checkpoint_replay_matches_uncheckpointed_gradients'])
result=unittest.TextTestRunner(verbosity=2).run(suite)
if not result.wasSuccessful(): raise SystemExit(1)
PY

srun --kill-on-bad-exit=1 --cpu-bind=cores --gpu-bind=none --accel-bind=none \
  "${COMPARISON_PYTHON}" scripts/world_model_comparison_runtime.py -- \
  "${COMPARISON_PYTHON}" scripts/train_sft_s0_zero3.py \
  --config "${RUN_CONFIG}" --expected-config-sha256 "${MATRIX_SHA256}" \
  --method-id "${METHOD_ID}" --output-dir "${OUTPUT_DIR}" \
  --tiny-model --tensor-parallel-size 8 --max-updates 6 \
  --resume-from-checkpoint "${OUTPUT_DIR}/checkpoint-step-000002"

"${COMPARISON_PYTHON}" -B - <<'PY'
import json,math,os
from pathlib import Path
from scripts.train_sft_s0_zero3 import code_identity
from scripts.world_model_s0_comparison import file_sha256
directory=Path(os.environ['OUTPUT_DIR'])
summary=json.loads((directory/'training_summary.json').read_text())
assert (summary['step'],summary['invocation_updates'],summary['world_size'])==(6,4,16)
assert (summary['parallelism']['tp_size'],summary['parallelism']['dp_size'])==(8,2)
assert summary['completed_training'] and summary['tiny_model'] and not summary['sealed_test_opened']
assert summary['code_sha256']==code_identity()
assert summary['activation_offload']['offloaded_tensors']>0
assert summary['activation_offload']['unpacked_tensors']>0
assert summary['activation_offload']['live_host_bytes']==0
checkpoint=directory/summary['final_checkpoint']
assert (checkpoint/'CHECKPOINT_COMPLETE').is_file()
assert len(list(checkpoint.glob('zero_pp_rank_*_mp_rank_*_model_states.pt')))==16
assert len(list(checkpoint.glob('*zero_pp_rank_*_mp_rank_*_optim_states.pt')))==16
export=directory/f"export-{summary['final_checkpoint']}"
assert (export/'adapter_model.safetensors').is_file()
metrics=[json.loads(line) for line in (directory/'metrics.jsonl').read_text().splitlines()]
assert [row['step'] for row in metrics if 'train/loss' in row]==list(range(1,7))
assert all(math.isfinite(row['train/loss']) for row in metrics if 'train/loss' in row)
report={'passed':True,'diagnostic_only':True,'promotion_eligible':False,'sealed_test_opened':False,
        'job_id':os.environ['SLURM_JOB_ID'],'method_id':summary['method_id'],
        'training_steps':6,'resumed_updates':4,'tp_size':8,'dp_size':2,
        'gpu_route_drift_and_gradient_checks_passed':True,
        'code_sha256':code_identity(),'summary_sha256':file_sha256(directory/'training_summary.json')}
(directory.parent/'qualification.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report),flush=True)
PY
