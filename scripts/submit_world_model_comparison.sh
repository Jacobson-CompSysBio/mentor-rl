#!/bin/bash
# Submit one curriculum comparison arm. --dry-run validates and prints only.
# Usage: bash scripts/submit_world_model_comparison.sh smoke|pilot|train s0|s1|s2|s3|s4 METHOD_ID [--dry-run]
# S1/S2 pilot/train require PARENT_EXPORT and PARENT_VALIDATION_REPORT for that arm.
# RESUME_CHECKPOINT instead resumes the existing run; EXPORT_ONLY=1 exports it.
set -euo pipefail
die() { echo "[ERROR] $*" >&2; exit 2; }
[[ $# -ge 3 ]] || die "Usage: $0 smoke|pilot|train s0|s1|s2|s3|s4 METHOD_ID [--dry-run]"
mode="$1"
stage="$2"
method="$3"
shift 3
[[ "${mode}" == smoke || "${mode}" == pilot || "${mode}" == train ]] || die "Choose smoke, pilot, or train."
[[ "${stage}" == s0 || "${stage}" == s1 || "${stage}" == s2 || "${stage}" == s3 || "${stage}" == s4 ]] || die "Choose s0, s1, s2, s3, or s4."
dry_run=0
if [[ $# -eq 1 && "$1" == --dry-run ]]; then dry_run=1
elif [[ $# -ne 0 ]]; then die "Unexpected arguments: $*"
fi
[[ -f world_model_comparison.slurm ]] || die "Run from the mentor-rl root."
export PYTHONDONTWRITEBYTECODE=1
RUN_CONFIG="${RUN_CONFIG:-config/world_model_${stage}_model_comparison.json}"
planner_python="${PLANNER_PYTHON:-/usr/bin/python3.11}"
parent_export="${PARENT_EXPORT:-}"
parent_report="${PARENT_VALIDATION_REPORT:-}"
resume_checkpoint="${RESUME_CHECKPOINT:-}"
export_only="${EXPORT_ONLY:-0}"
[[ "${export_only}" == 0 || "${export_only}" == 1 ]] || die "EXPORT_ONLY must be 0 or 1."
[[ "${export_only}" != 1 || -n "${resume_checkpoint}" ]] || die "EXPORT_ONLY requires RESUME_CHECKPOINT."
max_updates="${PILOT_UPDATES:-2}"
[[ "${max_updates}" =~ ^[1-9][0-9]*$ ]] || die "PILOT_UPDATES must be positive."
if [[ -n "${resume_checkpoint}" ]]; then
  [[ -z "${parent_export}${parent_report}" ]] || die "Resume uses the existing run; omit PARENT_EXPORT and PARENT_VALIDATION_REPORT."
elif [[ "${mode}" == smoke || "${stage}" == s0 ]]; then
  [[ -z "${parent_export}${parent_report}" ]] || die "S0 and tiny smoke runs do not take a curriculum parent."
else
  [[ -n "${parent_export}" && -n "${parent_report}" ]] || die "${stage} ${mode} requires PARENT_EXPORT and PARENT_VALIDATION_REPORT."
fi
description="$(mktemp "${TMPDIR:-/tmp}/curriculum-zero3-launch.XXXXXX")"
trap 'rm -f -- "${description}"' EXIT
"${planner_python}" - "${RUN_CONFIG}" "${stage}" "${method}" "${parent_export}" "${parent_report}" \
  "${resume_checkpoint}" "${mode}" "${OUTPUT_DIR:-}" > "${description}" <<'PY'
import hashlib
import sys
from pathlib import Path
from scripts.world_model_s0_zero3 import load_matrix, select_arm

path = Path(sys.argv[1])
matrix, _ = load_matrix(path)
if matrix.get("stage", "s0") != sys.argv[2]:
    raise SystemExit("The selected config belongs to a different stage")
arm = select_arm(matrix, sys.argv[3])
digest = hashlib.sha256(path.read_bytes()).hexdigest()
parent_digest = report_digest = "none"
resume_digest = complete_digest = "none"
resume_output = ""
if sys.argv[4]:
    from scripts.world_model_comparison_handoff import validate_parent_export
    parent, report = Path(sys.argv[4]), Path(sys.argv[5])
    validate_parent_export(parent, matrix, arm, parent_validation_report=report)
    parent_digest = hashlib.sha256((parent / "comparison_export.json").read_bytes()).hexdigest()
    report_digest = hashlib.sha256(report.read_bytes()).hexdigest()
if sys.argv[6]:
    import json
    checkpoint = Path(sys.argv[6]).resolve()
    marker = checkpoint / "CHECKPOINT_COMPLETE"
    state = checkpoint / "comparison_state.json"
    if not marker.is_file() or not state.is_file():
        raise SystemExit("Resume checkpoint is incomplete")
    saved = json.loads(state.read_text())
    tiny = sys.argv[7] == "smoke"
    expected = {"matrix_sha256": digest, "method_id": arm["method_id"],
                "tiny_model": tiny, "world_size": 2 if tiny else arm["proposed_topology"]["dp"] * arm["proposed_topology"]["tp"],
                "execution_device": "rocm"}
    if any(saved.get(key) != value for key, value in expected.items()):
        raise SystemExit("Resume checkpoint does not match the selected config, method, mode, or ranks")
    if saved.get("stage", "s0") != sys.argv[2]:
        raise SystemExit("Resume checkpoint belongs to a different stage")
    if sys.argv[8] and Path(sys.argv[8]).resolve() != checkpoint.parent:
        raise SystemExit("Resume OUTPUT_DIR must be the checkpoint's existing run directory")
    resume_digest = hashlib.sha256(state.read_bytes()).hexdigest()
    complete_digest = hashlib.sha256(marker.read_bytes()).hexdigest()
    resume_output = str(checkpoint.parent)
print(arm["proposed_topology"]["dp"] * arm["proposed_topology"]["tp"] // 8)
print(digest)
print(matrix["output_root"])
print(parent_digest)
print(report_digest)
print(resume_digest)
print(complete_digest)
print(resume_output)
PY
mapfile -t plan < "${description}"
[[ ${#plan[@]} -eq 8 ]] || die "Invalid launch plan."
nodes="${plan[0]}"
ranks_per_node=8
walltime=02:00:00
if [[ "${nodes}" -ge 128 ]]; then walltime=06:00:00; fi
if [[ "${mode}" == smoke ]]; then
  nodes=1
  ranks_per_node=2
  walltime=00:30:00
elif [[ "${mode}" == pilot ]]; then
  if [[ "${nodes}" -lt 128 ]]; then walltime=02:00:00; fi
fi
walltime="${WALLTIME:-${walltime}}"
environment=("MODE=${mode}" "STAGE=${stage}" "METHOD_ID=${method}"
  "RUN_CONFIG=${RUN_CONFIG}" "MATRIX_SHA256=${plan[1]}" "COMPARISON_OUTPUT_ROOT=${plan[2]}"
  "PARENT_EXPORT=${parent_export}" "PARENT_VALIDATION_REPORT=${parent_report}"
  "PARENT_EXPORT_SHA256=${plan[3]}" "PARENT_VALIDATION_SHA256=${plan[4]}"
  "PILOT_UPDATES=${max_updates}" "RESUME_CHECKPOINT=${resume_checkpoint}" "EXPORT_ONLY=${export_only}"
  "RESUME_STATE_SHA256=${plan[5]}" "RESUME_COMPLETE_SHA256=${plan[6]}")
[[ -z "${resume_checkpoint}" ]] || environment+=("OUTPUT_DIR=${plan[7]}")
command=(sbatch --parsable --nodes="${nodes}" --ntasks="$((nodes * ranks_per_node))"
  --ntasks-per-node="${ranks_per_node}" --gpus-per-node="${ranks_per_node}" --time="${walltime}"
  --job-name="${method}_${mode}" world_model_comparison.slurm)
if [[ "${dry_run}" == 1 ]]; then
  printf 'env '
  printf '%q ' "${environment[@]}" "${command[@]}"
  printf '\n'
else
  mkdir -p logs
  job_id="$(env "${environment[@]}" "${command[@]}")"
  echo "${stage} ${method} ${mode}: ${job_id}"
fi
