#!/bin/bash
# Submit all four matched ZeRO-3 arms, or one METHOD_ID. No jobs are submitted
# by --dry-run. CPU caches are prepared separately by the check Slurm file.
# Usage: bash scripts/submit_world_model_s0_comparison.sh smoke|train [METHOD_ID] [--dry-run]
set -euo pipefail
mode="${1:?Usage: $0 smoke|train [METHOD_ID] [--dry-run]}"
shift
[[ "${mode}" == smoke || "${mode}" == train ]] || { echo "Choose smoke or train." >&2; exit 2; }
method=""
dry_run=0
for argument in "$@"; do
  if [[ "${argument}" == --dry-run ]]; then dry_run=1
  elif [[ -z "${method}" ]]; then method="${argument}"
  else echo "Unexpected argument: ${argument}" >&2; exit 2
  fi
done
[[ -f world_model_s0_comparison.slurm ]] || { echo "Run from the mentor-rl root." >&2; exit 2; }
RUN_CONFIG="${RUN_CONFIG:-config/world_model_s0_model_comparison.json}"
planner_python="${PLANNER_PYTHON:-/usr/bin/python3.11}"
descriptions="$(mktemp "${TMPDIR:-/tmp}/s0-zero3-launches.XXXXXX")"
trap 'rm -f -- "${descriptions}"' EXIT
"${planner_python}" - "${RUN_CONFIG}" "${method}" > "${descriptions}" <<'PY'
import hashlib,json,sys
from pathlib import Path
from scripts.world_model_s0_zero3 import load_matrix,select_arm
path=Path(sys.argv[1]); matrix,_=load_matrix(path)
arms=[select_arm(matrix,sys.argv[2])] if sys.argv[2] else matrix['arms']
digest=hashlib.sha256(path.read_bytes()).hexdigest()
for arm in arms:
    arm=select_arm(matrix,arm['method_id'])
    print(arm['method_id'],arm['proposed_topology']['dp']//8,digest,sep='\t')
PY
mkdir -p logs
while IFS=$'\t' read -r selected nodes digest; do
  ranks_per_node=8
  walltime=12:00:00
  if [[ "${mode}" == smoke ]]; then nodes=1; ranks_per_node=2; walltime=00:30:00; fi
  command=(sbatch --parsable --nodes="${nodes}" --ntasks="$((nodes * ranks_per_node))" --ntasks-per-node="${ranks_per_node}"
           --gpus-per-node="${ranks_per_node}" --time="${walltime}"
           --job-name="s0_${selected}_${mode}" world_model_s0_comparison.slurm)
  if [[ "${dry_run}" == 1 ]]; then
    printf 'MODE=%q METHOD_ID=%q RUN_CONFIG=%q MATRIX_SHA256=%q ' "${mode}" "${selected}" "${RUN_CONFIG}" "${digest}"
    printf '%q ' "${command[@]}"
    printf '\n'
  else
    job_id="$(MODE="${mode}" METHOD_ID="${selected}" RUN_CONFIG="${RUN_CONFIG}" MATRIX_SHA256="${digest}" "${command[@]}")"
    echo "${selected}: ${job_id}"
  fi
done < "${descriptions}"
