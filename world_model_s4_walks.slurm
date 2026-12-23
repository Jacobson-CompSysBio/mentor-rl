#!/bin/bash
#SBATCH -A SYB114
#SBATCH -J mentor_s4_walks
#SBATCH -p batch
#SBATCH -N 1
#SBATCH -C nvme
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

# Run an S4 walk script on one node. The script launches rwr_wrapper as srun
# steps, and its flists go to node-local NVMe (S4_SCRATCH).
# Usage: sbatch world_model_s4_walks.slurm scripts/build_world_model_s4_seeds.py generate <config> <plan> <staging> --shard <n>

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module load cray-mpich craype-accel-amd-gfx90a rocm/7.0.2
export MPICH_GPU_SUPPORT_ENABLED=1 OMP_NUM_THREADS=7

scratch_parent="/mnt/bb/${USER}"
if ! mkdir -p "$scratch_parent" || [[ ! -w "$scratch_parent" ]]; then
  scratch_parent="data/world_model_v4/diagnostics/s4_walks_scratch"
  mkdir -p "$scratch_parent"
fi
export S4_SCRATCH="$(mktemp -d "${scratch_parent}/mentor-s4-${SLURM_JOB_ID}.XXXXXXXX")"
trap 'rm -rf "$S4_SCRATCH"' EXIT
python="${S4_PYTHON:-/lustre/orion/syb111/world-shared/environments/pytorch-rocm/bin/python}"
"$python" "$@"
