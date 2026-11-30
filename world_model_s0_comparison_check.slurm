#!/bin/bash
# CPU preflight only. This file does not train or promote any checkpoint.
# Submit from the repository root after creating logs/.
#SBATCH --job-name=s0_model_check
#SBATCH -A SYB114
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH -t 00:30:00
#SBATCH -p batch
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
[[ -f scripts/plan_world_model_s0_comparison.py ]] || {
  echo "Submit from the mentor-rl repository root." >&2
  exit 2
}
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1
export ROCM_PATH="${ROCM_PATH:-/opt/rocm-6.3.1}"
export LD_LIBRARY_PATH="${ROCM_PATH}/lib:${LD_LIBRARY_PATH:-}"
COMPARISON_PYTHON="${COMPARISON_PYTHON:-/lustre/orion/syb111/proj-shared/Personal/krusepi/environments/mentor-hf-moe/bin/python}"
RUN_CONFIG="${RUN_CONFIG:-config/world_model_s0_model_comparison.json}"
"${COMPARISON_PYTHON}" scripts/plan_world_model_s0_comparison.py \
  --config "${RUN_CONFIG}" --check-model-api \
  --output "diagnostics/s0_model_comparison/check-${SLURM_JOB_ID:-local}.json"
# Cache preparation validates reasoning retention on every train/validation row.
exec "${COMPARISON_PYTHON}" scripts/train_sft_s0_zero3.py --config "${RUN_CONFIG}" --prepare-only
