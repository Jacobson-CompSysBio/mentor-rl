#!/bin/bash
# Persistent validation generation on separate nodes; never submits training.
# Required: S2_ALARM_RUN_ROOT points to the trainer's run directory.
# Defaults: 32 evaluator nodes, one resident Transformers/PEFT worker per node.
# Override the allocation with -N16, or select an explicit allocated subset with
# S2_ALARM_WORKER_NODELIST and S2_ALARM_NODES=16 (or 32).
# S2_ALARM_DRY_RUN=1 checks the worker plan on CPU without staging or srun.
# The combined 184-training + 32-evaluator launch belongs to the v3 handoff.
#SBATCH --job-name=s2_validation_alarm
#SBATCH -A SYB114
#SBATCH -N 32
#SBATCH -t 24:00:00
#SBATCH -p extended
#SBATCH -C nvme
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
#SBATCH --open-mode=append

set -euo pipefail
die() { echo "[ERROR] $*" >&2; exit 2; }
positive_integer() { [[ "$2" =~ ^[1-9][0-9]*$ ]] || die "$1 must be a positive integer."; }

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "${REPO_ROOT}"
REPO_ROOT="$(pwd -P)"
SCRIPT="${REPO_ROOT}/world_model_s2_validation_alarm.slurm"
RUNNER="${REPO_ROOT}/scripts/run_world_model_s2_validation_alarm.py"
BASE_MODEL_VALIDATOR="${REPO_ROOT}/scripts/validate_world_model_v2_s0_train_contract.py"
[[ -f "${SCRIPT}" && -f "${RUNNER}" ]] || die "Run this recipe from the repository root."
[[ $# -eq 0 || ( $# -eq 1 && "$1" == --worker ) ]] || die "Unexpected launcher argument."
S2_PYTHON="${S2_PYTHON:-/lustre/orion/syb111/world-shared/environments/pytorch-rocm/bin/python}"
[[ -x "${S2_PYTHON}" ]] || die "The pinned Python environment is absent."
S2_ALARM_PANEL="$(realpath -m "${S2_ALARM_PANEL:-data/world_model_v4/diagnostics/s2_v3_validation_alarm}")"
[[ -n "${S2_ALARM_RUN_ROOT:-}" ]] || die "S2_ALARM_RUN_ROOT is required."
S2_ALARM_RUN_ROOT="$(realpath -m "${S2_ALARM_RUN_ROOT}")"
S2_ALARM_OUTPUT="$(realpath -m "${S2_ALARM_OUTPUT:-${S2_ALARM_RUN_ROOT}/validation_alarm}")"
S2_ALARM_TOKENIZER_PATH="$(realpath -m "${S2_ALARM_TOKENIZER_PATH:-data/world_model_v2/sft/s0_human_identifier_tokenizers_v4/plain_base_tokenizer/tokenizer}")"
S2_ALARM_MODEL_PATH="$(realpath -m "${S2_ALARM_MODEL_PATH:-../models/gpt-oss-120b-bf16}")"
S2_ALARM_NODES="${S2_ALARM_NODES:-${SLURM_NNODES:-32}}"
S2_ALARM_BATCH_SIZE="${S2_ALARM_BATCH_SIZE:-4}"
S2_ALARM_POLL_SECONDS="${S2_ALARM_POLL_SECONDS:-30}"
S2_ALARM_DRY_RUN="${S2_ALARM_DRY_RUN:-0}"
S2_ALARM_PUBLISH_WANDB="${S2_ALARM_PUBLISH_WANDB:-1}"
S2_ALARM_WANDB_ENTITY="${S2_ALARM_WANDB_ENTITY:-jail-ai}"
S2_ALARM_WANDB_PROJECT="${S2_ALARM_WANDB_PROJECT:-mentor-sft}"
[[ "${S2_ALARM_NODES}" == 16 || "${S2_ALARM_NODES}" == 32 ]] || die "Select 16 or 32 evaluator nodes."
[[ "${S2_ALARM_DRY_RUN}" =~ ^[01]$ ]] || die "S2_ALARM_DRY_RUN must be zero or one."
[[ "${S2_ALARM_PUBLISH_WANDB}" =~ ^[01]$ ]] || die "S2_ALARM_PUBLISH_WANDB must be zero or one."
positive_integer S2_ALARM_BATCH_SIZE "${S2_ALARM_BATCH_SIZE}"
positive_integer S2_ALARM_POLL_SECONDS "${S2_ALARM_POLL_SECONDS}"
[[ -d "${S2_ALARM_PANEL}" && -d "${S2_ALARM_TOKENIZER_PATH}" && -d "${S2_ALARM_MODEL_PATH}" ]] || \
  die "The validation panel, tokenizer or base-model directory is absent."
for input_path in "${S2_ALARM_PANEL}" "${S2_ALARM_RUN_ROOT}" "${S2_ALARM_OUTPUT}"; do
  [[ "${input_path}/" != "${REPO_ROOT}/data/world_model_v4/eval/"* ]] || die "The evaluator tree is sealed."
done

worker_args=(--panel "${S2_ALARM_PANEL}" --run-root "${S2_ALARM_RUN_ROOT}"
  --output "${S2_ALARM_OUTPUT}" --tokenizer-path "${S2_ALARM_TOKENIZER_PATH}"
  --shard-count "${S2_ALARM_NODES}" --batch-size "${S2_ALARM_BATCH_SIZE}"
  --poll-seconds "${S2_ALARM_POLL_SECONDS}")
if [[ "${S2_ALARM_PUBLISH_WANDB}" == 1 ]]; then
  worker_args+=(--publish-wandb --wandb-entity "${S2_ALARM_WANDB_ENTITY}" --wandb-project "${S2_ALARM_WANDB_PROJECT}")
fi
if [[ "${S2_ALARM_DRY_RUN}" == 1 ]]; then
  exec "${S2_PYTHON}" "${RUNNER}" "${worker_args[@]}" \
    --base-model-path "${S2_ALARM_MODEL_PATH}" --shard-index 0 --dry-run
fi
positive_integer SLURM_JOB_ID "${SLURM_JOB_ID:-}"
export REPO_ROOT S2_PYTHON S2_ALARM_PANEL S2_ALARM_RUN_ROOT S2_ALARM_OUTPUT
export S2_ALARM_TOKENIZER_PATH S2_ALARM_MODEL_PATH S2_ALARM_NODES
export S2_ALARM_BATCH_SIZE S2_ALARM_POLL_SECONDS S2_ALARM_DRY_RUN
export S2_ALARM_PUBLISH_WANDB S2_ALARM_WANDB_ENTITY S2_ALARM_WANDB_PROJECT
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

if [[ "${1:-}" == --worker ]]; then
  # The unchanged artifact verifier hashes all 36 shards before a cache is used.
  model_id=gpt-oss-120b-bf16
  artifact_sha=b1713d10cbba7c69498037d7712c5988db95804dc62c614111e1f470d16449bc
  cache_root="/mnt/bb/${USER}/mentor_model_cache"
  local_model="${cache_root}/${model_id}-${artifact_sha:0:16}"
  marker="${local_model}/.mentor_model_identity_sha256"
  receipt="${local_model}/.mentor_base_model_artifact.json"
  staging=""
  cleanup_stage() { [[ -z "${staging}" || ! -d "${staging}" ]] || rm -rf -- "${staging}"; }
  trap cleanup_stage EXIT
  mkdir -p "${cache_root}"
  exec 9>"${cache_root}/.${model_id}.stage.lock"
  flock 9
  if [[ -e "${local_model}" ]]; then
    [[ -f "${marker}" && "$(<"${marker}")" == "${artifact_sha}" ]] || die "Unverified model cache: ${local_model}"
    "${S2_PYTHON}" "${BASE_MODEL_VALIDATOR}" --validate-base-model \
      "${local_model}" "${artifact_sha}" 36 "${receipt}"
    echo "[$(hostname)] Reusing the verified node-local base model."
  else
    staging="$(mktemp -d "${cache_root}/.${model_id}.alarm.${SLURM_JOB_ID}.XXXXXX")"
    rsync -a "${S2_ALARM_MODEL_PATH}/" "${staging}/"
    "${S2_PYTHON}" "${BASE_MODEL_VALIDATOR}" --validate-base-model \
      "${staging}" "${artifact_sha}" 36 "${staging}/.mentor_base_model_artifact.json"
    printf '%s\n' "${artifact_sha}" > "${staging}/.mentor_model_identity_sha256"
    mv "${staging}" "${local_model}"
    staging=""
    echo "[$(hostname)] Staged and verified the node-local base model."
  fi
  flock -u 9
  exec 9>&-
  # Do not create the trainer's run directory before its launcher initializes it.
  if [[ ! -d "${S2_ALARM_RUN_ROOT}" ]]; then
    echo "[$(hostname)] Waiting for the trainer to create ${S2_ALARM_RUN_ROOT}."
    until [[ -d "${S2_ALARM_RUN_ROOT}" ]]; do sleep "${S2_ALARM_POLL_SECONDS}"; done
  fi
  [[ "${SLURM_PROCID:-}" =~ ^[0-9]+$ ]] && (( SLURM_PROCID < S2_ALARM_NODES )) || die "Invalid alarm shard rank."
  unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
  exec "${S2_PYTHON}" "${RUNNER}" "${worker_args[@]}" \
    --base-model-path "${local_model}" --shard-index "${SLURM_PROCID}"
fi

mapfile -t allocated_nodes < <(scontrol show hostnames "${SLURM_JOB_NODELIST}")
mapfile -t worker_nodes < <(scontrol show hostnames "${S2_ALARM_WORKER_NODELIST:-${SLURM_JOB_NODELIST}}")
[[ "${#worker_nodes[@]}" -eq "${S2_ALARM_NODES}" ]] || die "Worker node count differs from shard count."
declare -A allocated=() selected=()
for node in "${allocated_nodes[@]}"; do allocated["${node}"]=1; done
for node in "${worker_nodes[@]}"; do
  [[ -n "${allocated[${node}]:-}" && -z "${selected[${node}]:-}" ]] || die "Worker node is unallocated or repeated: ${node}"
  selected["${node}"]=1
done
worker_hosts="$(IFS=,; echo "${worker_nodes[*]}")"

module load PrgEnv-gnu/8.6.0 rocm/6.3.1 craype-accel-amd-gfx90a gcc/12.2.0
export ROCM_PATH=/opt/rocm-6.3.1 ROCM_HOME=/opt/rocm-6.3.1 PYTORCH_ROCM_ARCH=gfx90a HSA_XNACK=0
export ROCM_SMI_DISABLE=1 AMD_SMI_DISABLE=1 RSMI_LOGGING=0 AMDSMI_GPU_METRICS_CACHE_MS=0
export CC=cc CXX=CC CMAKE_C_COMPILER=cc CMAKE_CXX_COMPILER=CC
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=56
export HF_HOME="/mnt/bb/${USER}/mentor_hf/${SLURM_JOB_ID}/s2-validation-alarm"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TORCH_EXTENSIONS_DIR="/mnt/bb/${USER}/mentor_torch_extensions/torch280_rocm631"
export TRITON_CACHE_DIR="/mnt/bb/${USER}/mentor_triton/${SLURM_JOB_ID}/s2-validation-alarm"
unset USE_TORCH USE_TF USE_FLAX
ulimit -c 0
echo "Validation alarm: ${S2_ALARM_NODES} resident workers; batch ${S2_ALARM_BATCH_SIZE}; output ${S2_ALARM_OUTPUT}."
# A failed evaluator step ends this separate alarm job, never the training job.
# Stage only once per worker lifetime; subsequent snapshots reuse resident weights.
exec srun --exact --nodes="${S2_ALARM_NODES}" --ntasks="${S2_ALARM_NODES}" \
  --nodelist="${worker_hosts}" --ntasks-per-node=1 --gpus-per-task=8 --cpus-per-task=56 \
  --cpu-bind=none --accel-bind=none --kill-on-bad-exit=1 bash "${SCRIPT}" --worker
