#!/bin/bash
# Generic S0/S1/S2 comparison launcher. Use the submission helper to size and pin it.
#SBATCH --job-name=curriculum_zero3_smoke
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
if [[ -f .env ]]; then
  set -a
  source .env
  set +a
fi
export MODE="${MODE:-smoke}" STAGE="${STAGE:-s0}"
[[ "${MODE}" == smoke || "${MODE}" == pilot || "${MODE}" == train ]] || die "MODE must be smoke, pilot, or train."
[[ "${STAGE}" == s0 || "${STAGE}" == s1 || "${STAGE}" == s2 || "${STAGE}" == s3 || "${STAGE}" == s4 ]] || die "STAGE must be s0, s1, s2, s3, or s4."
export METHOD_ID="${METHOD_ID:?METHOD_ID is required}"
export RUN_CONFIG="${RUN_CONFIG:-config/world_model_${STAGE}_model_comparison.json}"
export MATRIX_SHA256="${MATRIX_SHA256:?Use the submission helper to pin the config.}"
export COMPARISON_PYTHON="${COMPARISON_PYTHON:-/lustre/orion/syb111/proj-shared/Personal/krusepi/environments/mentor-hf-moe/bin/python}"
[[ "$(sha256sum "${RUN_CONFIG}" | awk '{print $1}')" == "${MATRIX_SHA256}" ]] || die "The queued matrix changed."
export PARENT_EXPORT="${PARENT_EXPORT:-}" PARENT_VALIDATION_REPORT="${PARENT_VALIDATION_REPORT:-}"
export RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-}" EXPORT_ONLY="${EXPORT_ONLY:-0}" EXPORT_DIR="${EXPORT_DIR:-}"
[[ "${EXPORT_ONLY}" == 0 || "${EXPORT_ONLY}" == 1 ]] || die "EXPORT_ONLY must be 0 or 1."
[[ "${EXPORT_ONLY}" != 1 || -n "${RESUME_CHECKPOINT}" ]] || die "EXPORT_ONLY requires RESUME_CHECKPOINT."
if [[ -n "${RESUME_CHECKPOINT}" ]]; then
  [[ -z "${PARENT_EXPORT}${PARENT_VALIDATION_REPORT}" ]] || die "Resume uses the existing run; omit its curriculum parent arguments."
  [[ -f "${RESUME_CHECKPOINT}/CHECKPOINT_COMPLETE" ]] || die "Resume checkpoint is incomplete."
  [[ -n "${RESUME_STATE_SHA256:-}" && -n "${RESUME_COMPLETE_SHA256:-}" ]] || die "Use the submission helper to pin the resume checkpoint."
  [[ "$(sha256sum "${RESUME_CHECKPOINT}/comparison_state.json" | awk '{print $1}')" == "${RESUME_STATE_SHA256}" ]] || die "The queued resume state changed."
  [[ "$(sha256sum "${RESUME_CHECKPOINT}/CHECKPOINT_COMPLETE" | awk '{print $1}')" == "${RESUME_COMPLETE_SHA256}" ]] || die "The queued resume completion marker changed."
  resume_output="$(cd -- "${RESUME_CHECKPOINT}/.." && pwd -P)"
  if [[ -n "${OUTPUT_DIR:-}" ]]; then
    [[ "$(cd -- "${OUTPUT_DIR}" && pwd -P)" == "${resume_output}" ]] || die "Resume OUTPUT_DIR must be the checkpoint's existing run directory."
  fi
  export OUTPUT_DIR="${resume_output}"
elif [[ "${MODE}" != smoke && "${STAGE}" != s0 ]]; then
  [[ -n "${PARENT_EXPORT}" && -n "${PARENT_VALIDATION_REPORT}" ]] || die "This stage requires its validated parent export."
  [[ -n "${PARENT_EXPORT_SHA256:-}" && -n "${PARENT_VALIDATION_SHA256:-}" ]] || die "Use the submission helper to pin the parent."
  [[ "$(sha256sum "${PARENT_EXPORT}/comparison_export.json" | awk '{print $1}')" == "${PARENT_EXPORT_SHA256}" ]] || die "The queued parent export identity changed."
  [[ "$(sha256sum "${PARENT_VALIDATION_REPORT}" | awk '{print $1}')" == "${PARENT_VALIDATION_SHA256}" ]] || die "The queued parent validation report changed."
else
  [[ -z "${PARENT_EXPORT}${PARENT_VALIDATION_REPORT}" ]] || die "S0 and tiny smoke runs do not take a curriculum parent."
fi
export PILOT_UPDATES="${PILOT_UPDATES:-2}"
export QUALIFY_LONGEST_BATCH="${QUALIFY_LONGEST_BATCH:-0}"
[[ "${PILOT_UPDATES}" =~ ^[1-9][0-9]*$ ]] || die "PILOT_UPDATES must be positive."
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
unset USE_TORCH USE_TF USE_FLAX

# Inspect contracts without reserving GPUs or loading model weights.
if [[ "${CONTRACT_ONLY:-0}" == 1 ]]; then
  args=(--config "${RUN_CONFIG}" --expected-config-sha256 "${MATRIX_SHA256}" --method-id "${METHOD_ID}" --describe)
  [[ "${MODE}" != smoke ]] || args+=(--tiny-model)
  [[ -z "${PARENT_EXPORT}" ]] || args+=(--parent-export "${PARENT_EXPORT}" --parent-validation-report "${PARENT_VALIDATION_REPORT}")
  [[ -z "${RESUME_CHECKPOINT}" ]] || args+=(--resume-from-checkpoint "${RESUME_CHECKPOINT}" --output-dir "${OUTPUT_DIR}")
  [[ "${EXPORT_ONLY}" != 1 ]] || args+=(--export-only)
  [[ -z "${EXPORT_DIR}" ]] || args+=(--export-dir "${EXPORT_DIR}")
  exec "${COMPARISON_PYTHON}" scripts/train_sft_s0_zero3.py "${args[@]}"
fi
[[ -n "${SLURM_JOB_ID:-}" && -n "${SLURM_NTASKS:-}" ]] || die "Training requires a Slurm allocation."
source scripts/check_comparison_nodes.sh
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
# RCCL 2.21.5 + aws-ofi-rccl returns wrong data from LL/LL128 collectives over the
# 184-rank DP groups (diagnostics/s2_v6_lora_tp_divergence); only Simple is exact.
export NCCL_PROTO="${NCCL_PROTO:-Simple}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-7}" MAX_JOBS=1
export TORCH_EXTENSIONS_DIR="/mnt/bb/${USER}/mentor-zero3-extensions"
ulimit -c 0
if [[ "${MODE}" == train ]]; then
  export WANDB_MODE="${WANDB_MODE:-online}"
else
  export WANDB_MODE="${WANDB_MODE:-disabled}"
fi
export OUTPUT_DIR="${OUTPUT_DIR:-${COMPARISON_OUTPUT_ROOT:-data/world_model_v4/checkpoints/${STAGE}_model_comparison_zero3}/${METHOD_ID}/${MODE}-${SLURM_JOB_ID}}"
export MASTER_ADDR
MASTER_ADDR="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
export MASTER_PORT="$((20000 + SLURM_JOB_ID % 20000))"

if [[ "${ROUTER_PARITY_ONLY:-0}" == 1 ]]; then
  [[ "${MODE}" == pilot && "${WANDB_MODE}" == disabled ]] || die "Router parity requires a local-only pilot."
  exec srun --kill-on-bad-exit=1 --cpu-bind=cores --gpu-bind=none --accel-bind=none \
    "${COMPARISON_PYTHON}" tests/test_moe_consistent_routing.py --distributed \
    --tp-size 8 --output "${ROUTER_PARITY_OUTPUT:?}"
fi

srun --kill-on-bad-exit=1 --cpu-bind=cores --gpu-bind=none --accel-bind=none bash -c '
  set -euo pipefail
  export RANK="${SLURM_PROCID}" WORLD_SIZE="${SLURM_NTASKS}" LOCAL_RANK="${SLURM_LOCALID}"
  mkdir -p "${TORCH_EXTENSIONS_DIR}"
  args=(--config "${RUN_CONFIG}" --expected-config-sha256 "${MATRIX_SHA256}"
        --method-id "${METHOD_ID}" --output-dir "${OUTPUT_DIR}")
  [[ "${MODE}" != smoke ]] || args+=(--tiny-model --max-updates "${PILOT_UPDATES}")
  [[ "${MODE}" != smoke || -z "${SMOKE_TP_SIZE:-}" ]] || args+=(--tensor-parallel-size "${SMOKE_TP_SIZE}")
  [[ "${MODE}" != pilot ]] || args+=(--max-updates "${PILOT_UPDATES}")
  [[ "${QUALIFY_LONGEST_BATCH}" != 1 ]] || args+=(--qualify-longest-batch)
  [[ -z "${PARENT_EXPORT}" ]] || args+=(--parent-export "${PARENT_EXPORT}" --parent-validation-report "${PARENT_VALIDATION_REPORT}")
  [[ -z "${RESUME_CHECKPOINT}" ]] || args+=(--resume-from-checkpoint "${RESUME_CHECKPOINT}")
  [[ "${EXPORT_ONLY}" != 1 ]] || args+=(--export-only)
  exec "${COMPARISON_PYTHON}" scripts/world_model_comparison_runtime.py -- \
    "${COMPARISON_PYTHON}" scripts/train_sft_s0_zero3.py "${args[@]}"
'
