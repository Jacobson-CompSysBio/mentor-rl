#!/bin/bash
#SBATCH -A SYB114
#SBATCH -p batch
#SBATCH -C nvme
#SBATCH --cpus-per-task=7
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source scripts/check_comparison_nodes.sh
if [[ -f .env ]]; then
  set -a
  source .env
  set +a
fi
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
unset USE_TORCH USE_TF USE_FLAX RANK WORLD_SIZE LOCAL_RANK
export MASTER_ADDR
MASTER_ADDR="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
export MASTER_PORT="$((20000 + SLURM_JOB_ID % 20000))"
ulimit -c 0

export WANDB_MODE=disabled
mkdir -p "$(dirname -- "${DIAGNOSTIC_OUTPUT:?}")"
exec srun --kill-on-bad-exit=1 --cpu-bind=cores --gpu-bind=none --accel-bind=none \
  "${COMPARISON_PYTHON}" scripts/world_model_comparison_runtime.py -- \
  "${COMPARISON_PYTHON}" scripts/world_model_comparison_inference.py \
  --config config/world_model_s0_model_comparison.json \
  --method-id "${DIAGNOSTIC_METHOD_ID:?}" --export-dir "${DIAGNOSTIC_EXPORT_DIR:?}" \
  --prompt-file "${DIAGNOSTIC_PROMPT_FILE:?}" --output "${DIAGNOSTIC_OUTPUT}" \
  --diagnostic --max-new-tokens 8
