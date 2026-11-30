#!/bin/bash
# Three native optimizer updates; no job submission or curriculum promotion.
#SBATCH -A SYB114
#SBATCH -p batch
#SBATCH -C nvme
#SBATCH --job-name=comparison_native_tp184
#SBATCH -N 184
#SBATCH --ntasks=1472
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH -t 12:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
[[ -f snapshot_identity.json ]] || { echo "Submit from the frozen TP184 snapshot" >&2; exit 2; }
source scripts/check_comparison_nodes.sh
export METHOD_ID="${METHOD_ID:?}" MATRIX_SHA256="${MATRIX_SHA256:?}"
export SNAPSHOT_IDENTITY_SHA256="${SNAPSHOT_IDENTITY_SHA256:?}"
export NATIVE_OUTPUT_ROOT="${NATIVE_OUTPUT_ROOT:?}"
export STAGE="${STAGE:-s0}"
export RUN_CONFIG="${RUN_CONFIG:-config/world_model_${STAGE}_model_comparison.json}"
export COMPARISON_PYTHON="${COMPARISON_PYTHON:-/lustre/orion/syb111/proj-shared/Personal/krusepi/environments/mentor-hf-moe/bin/python}"
case "${METHOD_ID}" in oss120b-s0-full|oss120b-s1-full|inkling-s0-lora-r32|inkling-s0-full) ;; *) echo "Unsupported native pilot arm" >&2; exit 2;; esac
export MODE=pilot PILOT_UPDATES=3 WANDB_MODE=disabled
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OUTPUT_DIR="${NATIVE_OUTPUT_ROOT}/${METHOD_ID}/job-${SLURM_JOB_ID}/training"
pilot_directory="${NATIVE_OUTPUT_ROOT}/${METHOD_ID}/job-${SLURM_JOB_ID}"
[[ ! -e "${pilot_directory}" ]] || { echo "Native pilot output already exists" >&2; exit 2; }
unset RANK WORLD_SIZE LOCAL_RANK WANDB_SERVICE WANDB_SERVICE_TRANSPORT
unset RESUME_CHECKPOINT EXPORT_DIR
export EXPORT_ONLY=0
arguments=(--config "${RUN_CONFIG}" --method-id "${METHOD_ID}" --snapshot-sha256 "${SNAPSHOT_IDENTITY_SHA256}"
           --matrix-sha256 "${MATRIX_SHA256}" --training-dir "${OUTPUT_DIR}")
if [[ "${STAGE}" == s1 ]]; then
  arguments+=(--parent-export "${PARENT_EXPORT:?}" --parent-validation-report "${PARENT_VALIDATION_REPORT:?}")
  export QUALIFY_LONGEST_BATCH=1
else
  unset PARENT_EXPORT PARENT_VALIDATION_REPORT
fi
"${COMPARISON_PYTHON}" scripts/qualify_world_model_comparison_native.py "${arguments[@]}" \
  --preflight-only --output "${pilot_directory}/preflight.json"
# Reuse the frozen ROCm, network, allocator, and trainer launch contract.
bash world_model_comparison.slurm
if [[ "${STAGE}" == s1 ]]; then
  export RESUME_CHECKPOINT="${OUTPUT_DIR}/checkpoint-step-000003"
  [[ -f "${RESUME_CHECKPOINT}/CHECKPOINT_COMPLETE" ]] || exit 2
  cp "${RESUME_CHECKPOINT}/comparison_state.json" "${pilot_directory}/resume_source.json"
  export RESUME_STATE_SHA256 RESUME_COMPLETE_SHA256
  RESUME_STATE_SHA256="$(sha256sum "${RESUME_CHECKPOINT}/comparison_state.json" | awk '{print $1}')"
  RESUME_COMPLETE_SHA256="$(sha256sum "${RESUME_CHECKPOINT}/CHECKPOINT_COMPLETE" | awk '{print $1}')"
  unset PARENT_EXPORT PARENT_VALIDATION_REPORT
  export PILOT_UPDATES=4
  bash world_model_comparison.slurm
fi
"${COMPARISON_PYTHON}" scripts/qualify_world_model_comparison_native.py "${arguments[@]}" \
  --preflight-report "${pilot_directory}/preflight.json" --output "${pilot_directory}/qualification.json"
