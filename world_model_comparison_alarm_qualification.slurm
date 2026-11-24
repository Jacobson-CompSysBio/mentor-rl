#!/bin/bash
# Immutable GPU qualification: eight-rank reload plus concurrent trainer/alarm flows.
#SBATCH -A SYB114
#SBATCH -p batch
#SBATCH -C nvme
#SBATCH --cpus-per-task=7
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
#SBATCH --job-name=comparison_alarm_gpu_qualification
#SBATCH -N 2
#SBATCH --ntasks=16
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH -t 00:45:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
if [[ -f .env ]]; then
  set -a
  source .env
  set +a
fi
unset WANDB_SERVICE WANDB_SERVICE_TRANSPORT
module load PrgEnv-gnu/8.6.0 rocm/6.3.1 craype-accel-amd-gfx90a gcc/12.2.0
export COMPARISON_PYTHON=/lustre/orion/syb111/proj-shared/Personal/krusepi/environments/mentor-hf-moe/bin/python
export ROCM_PATH=/opt/rocm-6.3.1 ROCM_HOME=/opt/rocm-6.3.1 PYTORCH_ROCM_ARCH=gfx90a
export HSA_XNACK=0 DS_ACCELERATOR=cuda
export AWS_OFI_RCCL_ROOT=/lustre/orion/syb111/proj-shared/Personal/krusepi/packages/aws-ofi-rccl
export LD_LIBRARY_PATH="${AWS_OFI_RCCL_ROOT}/lib:${ROCM_PATH}/lib:${LD_LIBRARY_PATH:-}"
export FI_PROVIDER=cxi FI_MR_CACHE_MONITOR=kdreg2 FI_CXI_DEFAULT_CQ_SIZE=131072 FI_CXI_DEFAULT_TX_SIZE=2048 FI_CXI_RX_MATCH_MODE=hybrid
export NCCL_NET_GDR_LEVEL=3 NCCL_CROSS_NIC=1 NCCL_OFI_USE_NICLIST=hsn0
export NCCL_SOCKET_IFNAME=hsn0 GLOO_SOCKET_IFNAME=hsn0 NCCL_SOCKET_FAMILY=AF_INET GLOO_SOCKET_FAMILY=AF_INET
export NCCL_DEBUG=WARN TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-7}" MAX_JOBS=1
export TORCH_EXTENSIONS_DIR="/mnt/bb/${USER}/mentor-zero3-extensions"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export WANDB_MODE="${WANDB_MODE:-online}"
export http_proxy="${http_proxy:-${HTTP_PROXY:-http://proxy.ccs.ornl.gov:3128}}"
export https_proxy="${https_proxy:-${HTTPS_PROXY:-${http_proxy}}}"
export HTTP_PROXY="${http_proxy}" HTTPS_PROXY="${https_proxy}"
export no_proxy="${no_proxy:-${NO_PROXY:-localhost,127.0.0.1,::1}}"
export NO_PROXY="${no_proxy}"
unset USE_TORCH USE_TF USE_FLAX RANK WORLD_SIZE LOCAL_RANK
export MASTER_ADDR
MASTER_ADDR="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
export MASTER_PORT="$((20000 + SLURM_JOB_ID % 20000))"
ulimit -c 0

unset WANDB_SERVICE WANDB_SERVICE_TRANSPORT
export WANDB_MODE=online COMPARISON_ALARM_TINY=1
export ALARM_QUALIFICATION_DIR="/lustre/orion/syb111/proj-shared/Personal/krusepi/projects/llms/mentor-rl/diagnostics/model_comparison_production/alarm_rerun/gpu_qualification/job-${SLURM_JOB_ID}"
[[ ! -e "${ALARM_QUALIFICATION_DIR}" ]] || { echo "Qualification path already exists" >&2; exit 2; }
mkdir -p "${ALARM_QUALIFICATION_DIR}"
srun --exclusive --exact --nodes=1 --ntasks=8 --ntasks-per-node=8 --gpus-per-node=8 --nodelist="${MASTER_ADDR}" --kill-on-bad-exit=1 --cpu-bind=cores --gpu-bind=none --accel-bind=none "${COMPARISON_PYTHON}" scripts/world_model_comparison_runtime.py -- "${COMPARISON_PYTHON}" tests/test_world_model_comparison_inference.py --tp-reload-dir "${ALARM_QUALIFICATION_DIR}/tp_reload" --device cuda
"${COMPARISON_PYTHON}" - <<'PYQUALIFY'
from pathlib import Path
import json,math,os,time
from scripts.world_model_s0_zero3 import ROOT
from scripts.world_model_comparison_alarm_allocation import run_alarm_allocation
from scripts.world_model_comparison_tracking import ALARM_METRICS, COHORT_METRICS, GENERATION_STEP, METRIC_NAMES, STEP
root=Path(os.environ['ALARM_QUALIFICATION_DIR'])
reload=json.loads((root/'tp_reload/tp_equivalence.json').read_text())
assert reload['device']=='cuda' and reload['world_size']==8
assert len(reload['checks'])==8 and len(reload['reload_checks'])==4
assert all(row['resident_parameter_storage_preserved'] and row['backend_identity_advanced_on_all_ranks'] and row['deadline_stopped_all_ranks_before_forward'] and row['generation_succeeded_after_deadline'] for row in reload['reload_checks'])
results=[]
for method in ['oss120b-s0-full','inkling-s0-full']:
 run=root/method;training=run/'training';alarms=run/'alarms'
 command=[os.environ['COMPARISON_PYTHON'],str(ROOT/'scripts/train_sft_s0_zero3.py'),'--config',str(ROOT/'config/world_model_s0_model_comparison.json'),'--method-id',method,'--tiny-model','--max-updates','6','--output-dir',str(training),'--alarm-root',str(alarms),'--alarm-every-updates','1']
 result=run_alarm_allocation(matrix_path=ROOT/'config/world_model_s0_model_comparison.json',method_id=method,training_command=command,alarm_root=alarms,nodes_per_replica=1,replicas=1,training_nodes=1,run_seconds=900)
 assert result['complete'] and result['final_complete']
 summary=json.loads((training/'training_summary.json').read_text());identity=json.loads((alarms/'run.json').read_text());requests=[json.loads(p.read_text()) for p in sorted((alarms/'requests').glob('step-*.json'))]
 assert summary['completed_training'] and summary['step']==6 and summary['world_size']==8
 assert summary['logical_rows_seen']==93 and summary['physical_row_exposures']==96 and summary['padding_rows_seen']==3
 assert [row['step'] for row in requests]==list(range(1,7)) and [row['step'] for row in requests if row['is_final']]==[6]
 assert all(row['run_id']==summary['run_id'] and row['wandb']['run_id']==summary['run_id'] for row in requests)
 assert identity['run_id']==summary['run_id'] and identity['tracking']['mode']=='online'
 final=json.loads((alarms/'results/step-000006/report.json').read_text());published=json.loads((alarms/'results/step-000006/published.json').read_text());finalized=json.loads((alarms/'finalized.json').read_text())
 assert final['is_final'] and final['run_id']==summary['run_id'] and final['overall']['row_count']==2
 assert final['diagnostic_only'] and not final['promotion_eligible'] and set(final['metrics'])==set(ALARM_METRICS)
 assert all(math.isfinite(value) for value in final['metrics'].values())
 assert published['wandb']['run_id']==summary['run_id'] and finalized['step']==6
 results.append({'method_id':method,'run_id':summary['run_id'],'tracking':summary['tracking'],'training_completed':True,'training_steps':6,'alarm_request_steps':list(range(1,7)),'final_alarm_rows':2,'final_alarm_metric_names':sorted(final['generation_metrics']),'absent_cohort_metrics':[key for key in COHORT_METRICS if final['generation_metrics'][key] is None],'controller_result':result})
 print(json.dumps({'method_id':method,'training_and_final_alarm_passed':True,'run_id':summary['run_id']}),flush=True)
import wandb
for row in results:
 path='/'.join([row['tracking']['entity'],row['tracking']['project'],row['run_id']])
 for attempt in range(12):
  remote=wandb.Api(timeout=20).run(path);history=list(remote.scan_history(page_size=100));names={key for record in history for key in record if key.startswith(('train/','eval/','generation/','validation/','alarm/'))}
  train_steps={record[STEP] for record in history if 'train/loss' in record};alarm_steps={record[GENERATION_STEP] for record in history if 'generation/structured_accuracy' in record}
  if names==set(METRIC_NAMES)-set(row['absent_cohort_metrics']) and train_steps==set(range(1,7)) and 6 in alarm_steps and remote.state=='finished':break
  time.sleep(5)
 else:raise AssertionError('GPU training/alarm shared W&B run lacks complete metrics, final alarm, or finalized state')
 row.update(wandb_run_url=remote.url,wandb_remote_state=remote.state,wandb_metric_names=sorted(names),wandb_training_steps=sorted(train_steps),wandb_alarm_steps=sorted(alarm_steps))
(root/'qualification.json').write_text(json.dumps({'passed':True,'diagnostic_only':True,'sealed_test_opened':False,'tp_equivalence_checks':8,'resident_reload_checks':4,'shared_training_alarm_runs':results},indent=2)+'\n')
print('Eight-rank reload and both concurrent training/alarm GPU qualifications passed',flush=True)
PYQUALIFY
