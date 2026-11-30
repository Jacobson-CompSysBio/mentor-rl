#!/bin/bash
# Common ZeRO-3 launcher. Defaults are for a small architectural smoke run.
# Use scripts/submit_world_model_s0_comparison.sh for correctly sized jobs.
# Prepare CPU caches with world_model_s0_comparison_check.slurm first.
#SBATCH --job-name=s0_zero3_smoke
#SBATCH -A SYB114
#SBATCH -N 1
#SBATCH --ntasks-per-node=2
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=7
#SBATCH -C nvme
#SBATCH -t 00:30:00
#SBATCH -p batch
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -euo pipefail
die() { echo "[ERROR] $*" >&2; exit 2; }
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
[[ -f scripts/train_sft_s0_zero3.py ]] || die "Submit from the mentor-rl root."
MODE="${MODE:-smoke}"
[[ "${MODE}" == smoke || "${MODE}" == train ]] || die "MODE must be smoke or train."
export METHOD_ID="${METHOD_ID:?METHOD_ID is required}"
export RUN_CONFIG="${RUN_CONFIG:-config/world_model_s0_model_comparison.json}"
export MATRIX_SHA256="${MATRIX_SHA256:?Use the submission helper to pin the config.}"
COMPARISON_PYTHON="${COMPARISON_PYTHON:-/lustre/orion/syb111/proj-shared/Personal/krusepi/environments/mentor-hf-moe/bin/python}"
[[ "$(sha256sum "${RUN_CONFIG}" | awk '{print $1}')" == "${MATRIX_SHA256}" ]] || die "The queued matrix changed."
export COMPARISON_PYTHON MODE
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
unset USE_TORCH USE_TF USE_FLAX

# Explicit CPU modes are useful for checking this launcher without an allocation.
if [[ "${CONTRACT_ONLY:-0}" == 1 ]]; then
  exec "${COMPARISON_PYTHON}" scripts/train_sft_s0_zero3.py \
    --config "${RUN_CONFIG}" --expected-config-sha256 "${MATRIX_SHA256}" \
    --method-id "${METHOD_ID}" --describe
fi
[[ -n "${SLURM_JOB_ID:-}" && -n "${SLURM_NTASKS:-}" ]] || die "Training requires a Slurm allocation."
module load PrgEnv-gnu/8.6.0 rocm/6.3.1 craype-accel-amd-gfx90a gcc/12.2.0
export ROCM_PATH=/opt/rocm-6.3.1 ROCM_HOME=/opt/rocm-6.3.1 PYTORCH_ROCM_ARCH=gfx90a
export HSA_XNACK=0 DS_ACCELERATOR=cuda
export AWS_OFI_RCCL_ROOT="${AWS_OFI_RCCL_ROOT:-/lustre/orion/syb111/proj-shared/Personal/krusepi/packages/aws-ofi-rccl}"
[[ -d "${AWS_OFI_RCCL_ROOT}/lib" ]] || die "aws-ofi-rccl is absent."
export LD_LIBRARY_PATH="${AWS_OFI_RCCL_ROOT}/lib:${ROCM_PATH}/lib:${LD_LIBRARY_PATH:-}"
export FI_PROVIDER=cxi FI_MR_CACHE_MONITOR=kdreg2
export FI_CXI_DEFAULT_CQ_SIZE="${FI_CXI_DEFAULT_CQ_SIZE:-131072}"
export FI_CXI_DEFAULT_TX_SIZE="${FI_CXI_DEFAULT_TX_SIZE:-2048}"
export FI_CXI_RX_MATCH_MODE="${FI_CXI_RX_MATCH_MODE:-hybrid}"
export NCCL_NET_GDR_LEVEL="${NCCL_NET_GDR_LEVEL:-3}" NCCL_CROSS_NIC="${NCCL_CROSS_NIC:-1}"
export NCCL_OFI_USE_NICLIST=hsn0
export NCCL_SOCKET_IFNAME=hsn0 GLOO_SOCKET_IFNAME=hsn0
export NCCL_SOCKET_FAMILY=AF_INET GLOO_SOCKET_FAMILY=AF_INET
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}" TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-7}"
export MAX_JOBS=1
export TORCH_EXTENSIONS_DIR="/mnt/bb/${USER}/mentor-zero3-extensions"
ulimit -c 0
if [[ -f .env ]]; then
  set -a
  source .env
  set +a
fi
if [[ "${MODE}" == smoke ]]; then
  export WANDB_MODE="${WANDB_MODE:-disabled}"
else
  export WANDB_MODE="${WANDB_MODE:-online}"
fi
export RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-}" EXPORT_ONLY="${EXPORT_ONLY:-0}"
if [[ -n "${RESUME_CHECKPOINT}" && -z "${OUTPUT_DIR:-}" ]]; then
  OUTPUT_DIR="$(dirname -- "${RESUME_CHECKPOINT}")"
fi
export OUTPUT_DIR="${OUTPUT_DIR:-data/world_model_v4/checkpoints/s0_model_comparison_zero3/${METHOD_ID}/${MODE}-${SLURM_JOB_ID}}"
export MASTER_ADDR
MASTER_ADDR="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
export MASTER_PORT="$((20000 + SLURM_JOB_ID % 20000))"

srun --kill-on-bad-exit=1 --cpu-bind=cores --gpu-bind=none --accel-bind=none bash -c '
  set -euo pipefail
  export RANK="${SLURM_PROCID}" WORLD_SIZE="${SLURM_NTASKS}" LOCAL_RANK="${SLURM_LOCALID}"
  mkdir -p "${TORCH_EXTENSIONS_DIR}"
  args=(--config "${RUN_CONFIG}" --expected-config-sha256 "${MATRIX_SHA256}"
        --method-id "${METHOD_ID}" --output-dir "${OUTPUT_DIR}")
  [[ "${MODE}" != smoke ]] || args+=(--tiny-model --max-updates 2)
  [[ -z "${RESUME_CHECKPOINT}" ]] || args+=(--resume-from-checkpoint "${RESUME_CHECKPOINT}")
  [[ "${EXPORT_ONLY}" != 1 ]] || args+=(--export-only)
  exec "${COMPARISON_PYTHON}" scripts/train_sft_s0_zero3.py "${args[@]}"
'
