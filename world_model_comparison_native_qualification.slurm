#!/bin/bash
# Qualify native capacity and resume; no submissions or promotion-eligible weights.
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
die() { echo "[ERROR] $*" >&2; exit 2; }
cd "${SLURM_SUBMIT_DIR:?Submit from the canonical checkout}"
[[ -f world_model_comparison.slurm && -f scripts/qualify_world_model_comparison_native.py ]] || die "The common trainer and qualifier are missing."
export METHOD_ID="${METHOD_ID:?}" STAGE="${STAGE:?}"
export RUN_CONFIG="${RUN_CONFIG:?}" MATRIX_SHA256="${MATRIX_SHA256:?}"
export SOURCE_RECEIPT="${SOURCE_RECEIPT:?}" SOURCE_RECEIPT_SHA256="${SOURCE_RECEIPT_SHA256:?}"
export NATIVE_OUTPUT_ROOT="${NATIVE_OUTPUT_ROOT:?}"
[[ "${SLURM_JOB_ID:?}" =~ ^[1-9][0-9]*$ ]] || die "A native qualification requires an actual Slurm job."
# The default is the TP8/DP184 recipe; sbatch -N/--ntasks select a larger layout.
# The preflight below checks the node count against the arm's DP size.
[[ "${SLURM_NTASKS:-0}" == "$(( 8 * ${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-0}} ))" ]] || die "Native qualification requires eight ranks per node."
case "${STAGE}:${METHOD_ID}" in
  s0:oss120b-s0-full|s0:inkling-s0-lora-r32|s0:inkling-s0-full|s1:oss120b-s1-full|s2:oss120b-s2-full|s2:oss120b-s2-lora-r32|s3:oss120b-s3-full|s4:oss120b-s4-full) ;;
  *) die "Unsupported native qualification stage/arm." ;;
esac
export COMPARISON_PYTHON="${COMPARISON_PYTHON:-/lustre/orion/syb111/proj-shared/Personal/krusepi/environments/mentor-hf-moe/bin/python}"
planner_python="${PLANNER_PYTHON:-/usr/bin/python3.11}"
export QUALIFICATION_EVIDENCE_DIR="${QUALIFICATION_EVIDENCE_DIR:-diagnostics/model_comparison_production/native_qualification/${METHOD_ID}/job-${SLURM_JOB_ID}}"

# Resolve only metadata paths and small pins before any node or model work.
resolved_paths="$("${planner_python}" - "${SOURCE_RECEIPT}" "${SOURCE_RECEIPT_SHA256}" \
  "${NATIVE_OUTPUT_ROOT}" "${RUN_CONFIG}" "${MATRIX_SHA256}" "${QUALIFICATION_EVIDENCE_DIR}" <<'PY'
import hashlib
from pathlib import Path
import sys

root = Path.cwd().resolve()
source, output, config, evidence = (Path(sys.argv[i]).resolve() for i in (1, 3, 4, 6))
if (not source.is_relative_to(root / 'launch_reports') or not source.is_file()
        or Path(sys.argv[1]).is_symlink()):
    raise SystemExit('SOURCE_RECEIPT must be explicit metadata under launch_reports')
if (not output.is_relative_to(root / 'data/world_model_v4/checkpoints/diagnostic_runs')
        or output == root / 'data/world_model_v4/checkpoints/diagnostic_runs'):
    raise SystemExit('NATIVE_OUTPUT_ROOT must name one run under diagnostic_runs')
if (not config.is_relative_to(root) or not config.is_file() or Path(sys.argv[4]).is_symlink()):
    raise SystemExit('RUN_CONFIG must be one pinned file in the canonical checkout')
if not any(evidence.is_relative_to(root / name) for name in ('diagnostics', 'launch_reports')):
    raise SystemExit('Qualification evidence belongs under diagnostics or launch_reports')
for location, expected in ((source, sys.argv[2]), (config, sys.argv[5])):
    if hashlib.sha256(location.read_bytes()).hexdigest() != expected:
        raise SystemExit('Pinned source metadata or matrix changed: ' + str(location))
for location in (source, output, config, evidence):
    if '\n' in str(location) or '\r' in str(location):
        raise SystemExit('Qualification paths cannot contain line breaks')
    print(location)
PY
)"
mapfile -t native_paths <<< "${resolved_paths}"
[[ ${#native_paths[@]} == 4 ]] || die "Invalid qualification path plan."
export SOURCE_RECEIPT="${native_paths[0]}" NATIVE_OUTPUT_ROOT="${native_paths[1]}"
export RUN_CONFIG="${native_paths[2]}" QUALIFICATION_EVIDENCE_DIR="${native_paths[3]}"
export ROUTER_PARITY_OUTPUT="${QUALIFICATION_EVIDENCE_DIR}/router_parity.json"
pilot_directory="${NATIVE_OUTPUT_ROOT}/${METHOD_ID}/job-${SLURM_JOB_ID}"
[[ ! -e "${pilot_directory}" ]] || die "Native qualification output already exists."
[[ ! -e "${QUALIFICATION_EVIDENCE_DIR}/preflight.json" && ! -e "${QUALIFICATION_EVIDENCE_DIR}/qualification.json" ]] || die "Qualification evidence already exists."
export OUTPUT_DIR="${pilot_directory}/training"
export NATIVE_PILOT_UPDATES="${NATIVE_PILOT_UPDATES:-3}"
[[ "${NATIVE_PILOT_UPDATES}" =~ ^[1-9][0-9]*$ && "${NATIVE_PILOT_UPDATES}" -ge 3 ]] || die "Native pilot requires at least three updates."
export MODE=pilot PILOT_UPDATES="${NATIVE_PILOT_UPDATES}" WANDB_MODE=disabled EXPORT_ONLY=0
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset RANK WORLD_SIZE LOCAL_RANK WANDB_SERVICE WANDB_SERVICE_TRANSPORT
unset RESUME_CHECKPOINT EXPORT_DIR RESUME_STATE_SHA256 RESUME_COMPLETE_SHA256

arguments=(--config "${RUN_CONFIG}" --method-id "${METHOD_ID}"
  --source-receipt "${SOURCE_RECEIPT}" --snapshot-sha256 "${SOURCE_RECEIPT_SHA256}"
  --matrix-sha256 "${MATRIX_SHA256}" --training-dir "${OUTPUT_DIR}")
if [[ "${STAGE}" == s1 || "${STAGE}" == s2 || "${STAGE}" == s3 || "${STAGE}" == s4 ]]; then
  arguments+=(--parent-export "${PARENT_EXPORT:?}" --parent-validation-report "${PARENT_VALIDATION_REPORT:?}")
  [[ "$(sha256sum "${PARENT_EXPORT}/comparison_export.json" | awk '{print $1}')" == "${PARENT_EXPORT_SHA256:?}" ]] || die "Parent export identity changed."
  [[ "$(sha256sum "${PARENT_VALIDATION_REPORT}" | awk '{print $1}')" == "${PARENT_VALIDATION_SHA256:?}" ]] || die "Parent validation identity changed."
  export QUALIFY_LONGEST_BATCH=1
else
  unset PARENT_EXPORT PARENT_VALIDATION_REPORT PARENT_EXPORT_SHA256 PARENT_VALIDATION_SHA256
  export QUALIFY_LONGEST_BATCH=0
fi
source scripts/check_comparison_nodes.sh
"${COMPARISON_PYTHON}" scripts/qualify_world_model_comparison_native.py "${arguments[@]}" \
  --preflight-only --output "${QUALIFICATION_EVIDENCE_DIR}/preflight.json"
if [[ "${NATIVE_ROUTER_PARITY:-0}" == 1 ]]; then
  ROUTER_PARITY_ONLY=1 bash world_model_comparison.slurm > "${QUALIFICATION_EVIDENCE_DIR}/router_parity.log" 2>&1
fi
bash world_model_comparison.slurm
if [[ "${STAGE}" == s1 || "${STAGE}" == s2 || "${STAGE}" == s3 || "${STAGE}" == s4 ]]; then
  printf -v pilot_tag 'checkpoint-step-%06d' "${NATIVE_PILOT_UPDATES}"
  export RESUME_CHECKPOINT="${OUTPUT_DIR}/${pilot_tag}"
  [[ -f "${RESUME_CHECKPOINT}/CHECKPOINT_COMPLETE" ]] || die "The pilot checkpoint is incomplete."
  cp "${RESUME_CHECKPOINT}/comparison_state.json" "${pilot_directory}/resume_source.json"
  export RESUME_STATE_SHA256 RESUME_COMPLETE_SHA256
  RESUME_STATE_SHA256="$(sha256sum "${RESUME_CHECKPOINT}/comparison_state.json" | awk '{print $1}')"
  RESUME_COMPLETE_SHA256="$(sha256sum "${RESUME_CHECKPOINT}/CHECKPOINT_COMPLETE" | awk '{print $1}')"
  unset PARENT_EXPORT PARENT_VALIDATION_REPORT
  export PILOT_UPDATES="$(( NATIVE_PILOT_UPDATES + 1 ))"
  bash world_model_comparison.slurm
fi
"${COMPARISON_PYTHON}" scripts/qualify_world_model_comparison_native.py "${arguments[@]}" \
  --preflight-report "${QUALIFICATION_EVIDENCE_DIR}/preflight.json" --output "${QUALIFICATION_EVIDENCE_DIR}/qualification.json"
# Keep receipts independently of the diagnostic weights, which can be removed
# after qualification and any dependent readers finish.
cp "${OUTPUT_DIR}/training_summary.json" "${QUALIFICATION_EVIDENCE_DIR}/training_summary.json"
cp "${OUTPUT_DIR}/metrics.jsonl" "${QUALIFICATION_EVIDENCE_DIR}/metrics.jsonl"
if [[ -f "${pilot_directory}/resume_source.json" ]]; then
  cp "${pilot_directory}/resume_source.json" "${QUALIFICATION_EVIDENCE_DIR}/resume_source.json"
fi
# Production initializes from its curriculum parent; it never reads these
# diagnostic weights. Keep the verdict and metrics, then reclaim the weights.
"${planner_python}" - "${OUTPUT_DIR}" "${QUALIFICATION_EVIDENCE_DIR}/qualification.json" <<'PY'
import json
from pathlib import Path
import shutil
import sys

training = Path(sys.argv[1]).resolve()
root = Path.cwd().resolve() / 'data/world_model_v4/checkpoints/diagnostic_runs'
if not training.is_relative_to(root) or json.loads(Path(sys.argv[2]).read_text()).get('passed') is not True:
    raise SystemExit('Diagnostic cleanup requires a passed verdict and diagnostic weight directory')
for candidate in training.iterdir():
    if candidate.is_dir() and not candidate.is_symlink() and (
        candidate.name.startswith('checkpoint-step-') or candidate.name.startswith('export-checkpoint-step-')
    ):
        shutil.rmtree(candidate)
PY
