#!/bin/bash
#SBATCH -A SYB114
#SBATCH -J mentor_s3_dendrograms
#SBATCH -p batch
#SBATCH -N 1
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%A_%a.out
#SBATCH -e logs/%x-%A_%a.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module load cray-mpich craype-accel-amd-gfx90a rocm/7.0.2
export MPICH_GPU_SUPPORT_ENABLED=1 OMP_NUM_THREADS=7

plan="${1:?Pass the dendrogram plan path}"
shift
scratch_parent="/mnt/bb/${USER}"
if ! mkdir -p "$scratch_parent" || [[ ! -w "$scratch_parent" ]]; then
  scratch_parent="$(dirname "$plan")/scratch"
  mkdir -p "$scratch_parent"
fi
scratch="$(mktemp -d "${scratch_parent}/mentor-s3-${SLURM_JOB_ID}.XXXXXXXX")"
trap 'rmdir "$scratch" 2>/dev/null || true' EXIT
python="${S3_PYTHON:-/lustre/orion/syb111/world-shared/environments/pytorch-rocm/bin/python}"
"$python" scripts/build_context_dendrograms.py run-shard "$plan" "$SLURM_ARRAY_TASK_ID" "$scratch" "$@"
