#!/bin/bash
# Exercise the failed clipping/optimizer path on all eight GPUs before retrying S2.
# This uses synthetic tensors only; no corpus, evaluator, or model weights are read.
#SBATCH --job-name=s2_v2_retry1_probe
#SBATCH -A SYB114
#SBATCH -p batch
#SBATCH -N 1
#SBATCH -t 00:15:00
#SBATCH -C nvme
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
unset USE_TORCH USE_TF USE_FLAX
module load PrgEnv-gnu/8.6.0
module load rocm/6.3.1
module load craype-accel-amd-gfx90a
module load gcc/12.2.0
source /lustre/orion/syb111/proj-shared/Environments/source_miniconda_frontier.sh
source activate /lustre/orion/syb111/world-shared/environments/pytorch-rocm
export ROCM_PATH=/opt/rocm-6.3.1 ROCM_HOME=/opt/rocm-6.3.1
export PYTORCH_ROCM_ARCH=gfx90a HSA_XNACK=0
export ROCM_SMI_DISABLE=1 AMD_SMI_DISABLE=1 RSMI_LOGGING=0
export AMDSMI_GPU_METRICS_CACHE_MS=0
export AWS_OFI_RCCL_ROOT="/lustre/orion/syb111/proj-shared/Personal/krusepi/packages/aws-ofi-rccl"
export LD_LIBRARY_PATH="${AWS_OFI_RCCL_ROOT}/lib:${LD_LIBRARY_PATH:-}"
export FI_PROVIDER=cxi FI_MR_CACHE_MONITOR=kdreg2
export NCCL_SOCKET_IFNAME=hsn0 NCCL_SOCKET_FAMILY=AF_INET
export GLOO_SOCKET_IFNAME=hsn0 GLOO_SOCKET_FAMILY=AF_INET
export NCCL_DEBUG=WARN TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False"
export MASTER_ADDR="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
export MASTER_PORT="$((20000 + SLURM_JOB_ID % 20000))"
export S2_PROBE_OUTPUT="${PWD}/diagnostics/s2_v2_retry1_training_preparation/gpu_probe-${SLURM_JOB_ID}"
mkdir -p "${S2_PROBE_OUTPUT}"
sha256sum scripts/probe_s2_v2_gradient_retry1.py scripts/s2_retry1_optimization.py \
  world_model_s2_v2_retry1_probe.slurm > "${S2_PROBE_OUTPUT}/source_sha256.txt"

run_probe() {
  srun --nodes=1 --ntasks=8 --ntasks-per-node=8 --gpus-per-task=1 \
    --cpus-per-task=7 --cpu-bind=none --gpu-bind=closest --kill-on-bad-exit=1 \
    bash -c '
      set -euo pipefail
      export RANK="${SLURM_PROCID}" WORLD_SIZE="${SLURM_NTASKS}"
      export LOCAL_RANK="${SLURM_LOCALID}" LOCAL_WORLD_SIZE=8
      python scripts/probe_s2_v2_gradient_retry1.py --mode "$1" \
        --iterations 3 --output-dir "${S2_PROBE_OUTPUT}/$1"
    ' bash "$1"
}

# Separate processes allow the repair probe to run even if the old HIP path fails.
baseline_status=0
run_probe baseline || baseline_status=$?
export MASTER_PORT="$((MASTER_PORT + 1))"
fixed_status=0
run_probe fixed || fixed_status=$?
python - "${S2_PROBE_OUTPUT}" "${baseline_status}" "${fixed_status}" <<'PY'
from pathlib import Path
import json,sys
root=Path(sys.argv[1])
payload={"schema_version":"mentor-rl-s2-retry1-gpu-probe-launch-v1",
         "baseline_exit_code":int(sys.argv[2]),"fixed_exit_code":int(sys.argv[3]),
         "fixed_passed":sys.argv[3]=="0"}
(root/"launcher_result.json").write_text(json.dumps(payload,indent=2)+"\n")
print(json.dumps(payload))
PY
exit "${fixed_status}"
