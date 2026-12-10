#!/bin/bash
#SBATCH -A SYB114
#SBATCH -J mentor_s3_corpus
#SBATCH -p batch
#SBATCH -N 1
#SBATCH -c 8
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%A_%a.out
#SBATCH -e logs/%x-%A_%a.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export ROCM_PATH=/opt/rocm-6.4.2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python="${S3_PYTHON:-/lustre/orion/syb111/proj-shared/Personal/krusepi/environments/mentor-hf-moe/bin/python}"
config="${1:?Pass the corpus config}"
staging="${2:?Pass the case staging directory}"
trees="${3:?Pass the dendrogram directory}"
receipt="${4:?Pass the SHA-256 receipt for the committed inputs}"
shift 4
sha256sum --quiet -c "$receipt"
case "${1:-generate}" in
  index)
    "$python" scripts/build_context_dendrograms.py index "$trees/plan.json"
    ;;
  assemble)
    "$python" scripts/build_world_model_s3_corpus.py assemble "$config" "$staging" "${2:?Pass the corpus output directory}"
    ;;
  paths|bridges)
    mode="$1"
    srun --ntasks="${SLURM_NTASKS:?}" --cpus-per-task="${SLURM_CPUS_PER_TASK:?}" --kill-on-bad-exit=0 \
      bash -c '
        python="$1" config="$2" staging="$3" trees="$4" mode="$5"
        extra=()
        if [[ "$mode" == bridges ]]; then extra=(--bridges); fi
        exec "$python" scripts/build_world_model_s3_corpus.py generate "$config" "$staging" "$trees" \
          "$SLURM_PROCID" --workers "$SLURM_NTASKS" "${extra[@]}"
      ' sh "$python" "$config" "$staging" "$trees" "$mode"
    ;;
  *)
    "$python" scripts/build_world_model_s3_corpus.py generate "$config" "$staging" "$trees" "$SLURM_ARRAY_TASK_ID" "$@"
    ;;
esac
