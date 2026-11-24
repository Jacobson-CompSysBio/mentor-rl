#!/bin/bash
# Check home access on every allocated node before Python or model loading.
set -euo pipefail
if [[ "${COMPARISON_NODE_PREFLIGHT_JOB:-}" != "${SLURM_JOB_ID:?}" ]]; then
  comparison_check_nodes="${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:?}}"
  echo "Checking home-directory access on ${comparison_check_nodes} nodes: $(date -Is)"
  if ! srun --kill-on-bad-exit=1 --nodes="${comparison_check_nodes}" \
      --ntasks="${comparison_check_nodes}" --ntasks-per-node=1 --cpus-per-task=1 --cpu-bind=none \
      /usr/bin/timeout -k 5s 30s /bin/ls -A -U -- "${HOME:?}" >/dev/null; then
    echo "A compute node failed the home-directory access check; stopping before model initialization." >&2
    exit 1
  fi
  export COMPARISON_NODE_PREFLIGHT_JOB="${SLURM_JOB_ID}"
  unset comparison_check_nodes
  echo "Home-directory access passed on every node: $(date -Is)"
fi
