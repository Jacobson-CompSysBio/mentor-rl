#!/bin/bash
# Prepare train/validation token caches for both models, without training.
# Example: STAGE=s1 sbatch world_model_comparison_check.slurm
#SBATCH --job-name=curriculum_model_check
#SBATCH -A SYB114
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH -t 02:00:00
#SBATCH -p batch
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -euo pipefail
die() { echo "[ERROR] $*" >&2; exit 2; }
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
[[ -f scripts/train_sft_s0_zero3.py ]] || die "Submit from the mentor-rl root."
STAGE="${STAGE:-s0}"
[[ "${STAGE}" == s0 || "${STAGE}" == s1 || "${STAGE}" == s2 || "${STAGE}" == s3 || "${STAGE}" == s4 ]] || die "STAGE must be s0, s1, s2, s3, or s4."
RUN_CONFIG="${RUN_CONFIG:-config/world_model_${STAGE}_model_comparison.json}"
args=(--config "${RUN_CONFIG}" --prepare-only)
args+=(--cache-workers "${CACHE_WORKERS:-${SLURM_CPUS_PER_TASK:-1}}")
[[ -z "${METHOD_ID:-}" ]] || args+=(--method-id "${METHOD_ID}")
if [[ -n "${MATRIX_SHA256:-}" ]]; then
  [[ "$(sha256sum "${RUN_CONFIG}" | awk '{print $1}')" == "${MATRIX_SHA256}" ]] || die "The queued matrix changed."
  args+=(--expected-config-sha256 "${MATRIX_SHA256}")
fi
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1
export ROCM_PATH="${ROCM_PATH:-/opt/rocm-6.3.1}"
export LD_LIBRARY_PATH="${ROCM_PATH}/lib:${LD_LIBRARY_PATH:-}"
unset USE_TORCH USE_TF USE_FLAX
COMPARISON_PYTHON="${COMPARISON_PYTHON:-/lustre/orion/syb111/proj-shared/Personal/krusepi/environments/mentor-hf-moe/bin/python}"
exec "${COMPARISON_PYTHON}" scripts/train_sft_s0_zero3.py "${args[@]}"
