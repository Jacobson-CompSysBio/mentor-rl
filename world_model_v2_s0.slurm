#!/bin/bash
# Run one S0 method from one exact run contract.
#
# Set RUN_CONFIG and S0_METHOD_ID for each submission.
# Use a method-level run_settings object for a run-specific value.
# Slurm adds its job ID to the run ID and output path.
# Create logs/ before submission.
# Slurm uses these defaults for the canonical LoRA trajectory run.

#SBATCH --job-name=wm2_s0
#SBATCH -A SYB114
#SBATCH -N 16
#SBATCH -t 16:00:00
#SBATCH -p extended
#SBATCH -C nvme
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
#SBATCH --open-mode=truncate

set -euo pipefail

die() {
  echo "[ERROR] $*" >&2
  exit 2
}

require_positive_integer() {
  local name="$1"
  local value="$2"
  [[ "${value}" =~ ^[1-9][0-9]*$ ]] || \
    die "${name} must be a positive integer."
}

# Find the repository from the Slurm submission directory.
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${REPO_ROOT}"
[[ -f "${REPO_ROOT}/world_model_v2_s0.slurm" ]] || \
  die "Submit this file from the repository root."
export REPO_ROOT PYTHONDONTWRITEBYTECODE=1

# Read one mode, one config, and one method from the submission.
JOB_MODE="${JOB_MODE:-train}"
export JOB_MODE
RUN_CONFIG="${RUN_CONFIG:?RUN_CONFIG is required}"
S0_METHOD_ID="${S0_METHOD_ID:?S0_METHOD_ID is required}"
CONTRACT_ONLY="${CONTRACT_ONLY:-0}"
S0_RESUME_SHARDS_ROOT="${S0_RESUME_SHARDS_ROOT:-}"
S0_GENERATION_ATTEMPTS="${S0_GENERATION_ATTEMPTS:-2}"
SEGMENT_LOSS_TELEMETRY="${SEGMENT_LOSS_TELEMETRY:-1}"
DIAGNOSTIC_SNAPSHOT_STEPS="${DIAGNOSTIC_SNAPSHOT_STEPS:-}"
[[ "${SEGMENT_LOSS_TELEMETRY}" == "0" || "${SEGMENT_LOSS_TELEMETRY}" == "1" ]] ||
  die "SEGMENT_LOSS_TELEMETRY must be zero or one."
# Extra allocated nodes that run the S1 generation alarm while training runs.
GENERATION_ALARM_NODES="${GENERATION_ALARM_NODES:-0}"
[[ "${GENERATION_ALARM_NODES}" =~ ^[0-9]+$ ]] || \
  die "GENERATION_ALARM_NODES must be a whole number."

# Train mode includes teacher-forced validation loss.
# Test mode generates answers and then measures exact mapping accuracy.
case "${JOB_MODE}" in
  train|test) ;;
  validation)
    die "Validation loss runs during train. Use JOB_MODE=test for exact evaluation."
    ;;
  *) die "JOB_MODE must be train or test." ;;
esac
[[ "${JOB_MODE}" == "train" || "${GENERATION_ALARM_NODES}" == "0" ]] || \
  die "The generation alarm runs only beside training."
[[ "${CONTRACT_ONLY}" == "0" || "${CONTRACT_ONLY}" == "1" ]] || \
  die "CONTRACT_ONLY must be zero or one."

# A production S1 submission can require proof from its completed alarm smoke.
if [[ -n "${S1_ALARM_SMOKE_LAUNCH:-}" ]]; then
  [[ "${JOB_MODE}" == train && "${CONTRACT_ONLY}" == 0 && "${GENERATION_ALARM_NODES}" -gt 0 ]] || \
    die "An alarm smoke receipt requires a production training allocation with alarm nodes."
  /usr/bin/python3.11 - "${S1_ALARM_SMOKE_LAUNCH}" "${S1_ALARM_SMOKE_LAUNCH_SHA256:?}" \
    "${RUN_CONFIG}" "${GENERATION_ALARM_MATRIX:?}" "${GENERATION_ALARM_NODES}" <<'PYVERIFY'
import hashlib
import json
import math
from pathlib import Path
import sys

def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def require(condition, message):
    if not condition:
        raise SystemExit(message)

path, digest, run_config, matrix, alarm_nodes = sys.argv[1:]
path = Path(path).resolve()
root = Path.cwd().resolve()
require(path.is_relative_to(root / "launch_reports") and sha256(path) == digest,
        "The pinned S1 alarm launch receipt changed")
launch = json.loads(path.read_text())
require(launch["repository"] == str(root)
        and Path(run_config).resolve() == root / launch["training_config"]
        and Path(matrix).resolve() == root / launch["alarm_matrix"]
        and int(alarm_nodes) == launch["alarm_nodes"], "The S1 training or alarm configuration changed")
for name, expected in launch["source_sha256"].items():
    source = (root / name).resolve()
    require(source.is_relative_to(root) and sha256(source) == expected, f"Frozen source changed: {name}")
smoke = launch["smoke"]
result = root / smoke["output"]
panel = json.loads((result / "panel.json").read_text())
servers = json.loads((result / "servers_exited.json").read_text())
require(panel["panel_id"] == smoke["panel_id"] and panel["runner_sha256"] == smoke["runner_sha256"]
        and servers["exit_code"] == 0, "The S1 alarm smoke did not finish on its pinned panel")
for step in smoke["steps"]:
    report = json.loads((result / f"step-{step:06d}" / "report.json").read_text())
    accuracy = report["generation_metrics"]["generation/structured_accuracy"]
    require(report["step"] == step and report["run_id"] == smoke["run_id"]
            and report["is_final"] is (step == smoke["final_step"])
            and report["panel_identity"]["panel_id"] == smoke["panel_id"]
            and report["runner_sha256"] == smoke["runner_sha256"]
            and math.isfinite(accuracy) and 0 <= accuracy <= 1,
            f"The S1 alarm smoke report for step {step} is missing or invalid")
print(f"Verified S1 alarm smoke job {smoke['job_id']} on panel {smoke['panel_id']}")
PYVERIFY
fi

contract_env="$(mktemp "${TMPDIR:-/tmp}/wm2-s0-contract.XXXXXX")"
TEST_MODEL_STAGING_DIR=""
ALARM_DIR=""
ALARM_DIR_DONE=""
ALARM_COORDINATOR_PID=""

# Remove the temporary contract file after either mode exits.
# Remove an incomplete test model copy only from the default cache root.
cleanup_launcher() {
  rm -f -- "${contract_env}"
  if [[ -n "${TEST_MODEL_STAGING_DIR}" && \
        "${TEST_MODEL_STAGING_DIR}" == "/mnt/bb/${USER}/mentor_model_cache/"* ]]; then
    rm -rf -- "${TEST_MODEL_STAGING_DIR}"
  fi
  # A train job that exits early still completes its shared W&B run.
  if [[ -n "${ALARM_DIR}" ]]; then
    finish_generation_alarm failed 600 || true
  fi
}
trap cleanup_launcher EXIT

# Test flow:
# 1. Validate the config, data, tokenizer, model, and checkpoint identities.
# 2. Copy the verified base model to the node-local cache.
# 3. Build an answer-free bundle and generate the required test turns.
# 4. Score the answers and append metrics to the original W&B train run.
# Test mode exits before the distributed train path.
if [[ "${JOB_MODE}" == "test" ]]; then
  CHECKPOINT_PATH="${CHECKPOINT_PATH:?CHECKPOINT_PATH is required}"
  CONTRACT_CHECKER="${REPO_ROOT}/scripts/validate_world_model_v2_s0_eval_contract.py"
  BASE_MODEL_VALIDATOR="${REPO_ROOT}/scripts/validate_world_model_v2_s0_train_contract.py"
  [[ -f "${CONTRACT_CHECKER}" ]] || die "The test contract checker is absent."
  [[ -f "${BASE_MODEL_VALIDATOR}" ]] || \
    die "The base-model checker is absent."
  python "${CONTRACT_CHECKER}" "${REPO_ROOT}" "${RUN_CONFIG}" \
    "${S0_METHOD_ID}" "${CHECKPOINT_PATH}" > "${contract_env}"

  # Load only shell-safe values that the validated test contract owns.
  # shellcheck disable=SC1090
  source "${contract_env}"
  export S0_EVAL_CONFIG S0_EVAL_CONFIG_SHA256 S0_EVALUATION_ID
  export S0_EVALUATION_CONTRACT S0_ENABLE_THINKING
  export S0_METHOD_ID S0_TOKENIZER_METHOD TOKENIZER_PATH TOKENIZER_MANIFEST
  export S0_TOKENIZER_MANIFEST_SHA256 MODEL_ID MODEL_PATH
  export MODEL_IDENTITY_SHA256 BASE_MODEL_ARTIFACT_SHA256
  export BASE_MODEL_WEIGHT_SHARD_COUNT S0_CORPUS_MANIFEST_SHA256
  export S0_EVALUATOR_MANIFEST S0_EVALUATOR_MANIFEST_SHA256
  export S0_TEST_QUESTIONS S0_TEST_QUESTIONS_SHA256
  export S0_TEST_ANSWER_KEY S0_TEST_ANSWER_KEY_SHA256 S0_TEST_PANEL_ID
  export S0_TEST_ROWS CHECKPOINT_PATH S0_TRAIN_RUN_ID
  export S0_EVAL_OUTPUT_ROOT S0_EVAL_NUM_NODES S0_EVAL_TASKS_PER_NODE
  export S0_EVAL_WORLD_SIZE S0_EVAL_GPUS_PER_NODE
  export S0_MAX_NEW_TOKENS S0_MAX_TOTAL_TOKENS
  export S0_MAX_TOOL_CALL_TOKENS S0_MAX_FINAL_PROMPT_TOKENS
  export S0_REASONING_EFFORT S0_EVAL_SEED S0_EVAL_BATCH_SIZE
  export S0_MINIMUM_VALID_TOOL_TRAJECTORY
  export S0_MINIMUM_REASONING_PRESENT S0_MINIMUM_EXACT_REASONING
  export S0_MINIMUM_VALID_SINGLE_TOOL_CALL
  export S0_MINIMUM_EXACT_TOOL_ARGUMENT
  export S0_MINIMUM_FAMILY_PAYLOAD_ACCURACY
  export S0_MINIMUM_FAMILY_FINAL_ANSWER_ACCURACY
  export S0_MINIMUM_AMBIGUOUS_DEFER_ACCURACY
  export S0_MAXIMUM_DIRECT_ANSWER_RATE
  export S0_MINIMUM_STRUCTURED_JSON_VALID S0_MINIMUM_STATUS_EXACT
  export S0_MINIMUM_RESULT_EXACT S0_MINIMUM_CONTINUATION_DECISION_EXACT
  export S0_MINIMUM_NOT_FOUND_DEFER_ACCURACY
  export S0_MINIMUM_UNNAMED_ID_RESOLVED_ACCURACY
  export S0_IDENTIFIER_REGISTRY S0_IDENTIFIER_REGISTRY_SHA256
  export S0_WANDB_ENTITY S0_WANDB_PROJECT
  : "${S0_WANDB_METRIC_PREFIX:=test}"
  export S0_WANDB_METRIC_PREFIX
  require_positive_integer S0_GENERATION_ATTEMPTS \
    "${S0_GENERATION_ATTEMPTS}"
  export S0_GENERATION_ATTEMPTS

  # Use the Slurm job ID for one unique and immutable result path.
  if [[ "${CONTRACT_ONLY}" == "1" ]]; then
    execution_id="${SLURM_JOB_ID:-JOB-ID}"
  else
    [[ -n "${SLURM_JOB_ID:-}" ]] || die "Run test mode as a Slurm job."
    require_positive_integer SLURM_JOB_ID "${SLURM_JOB_ID}"
    execution_id="${SLURM_JOB_ID}"
  fi
  S0_EVAL_RUN_ID="${S0_METHOD_ID}-${JOB_MODE}-slurm-${execution_id}"
  OUTPUT_DIR="${S0_EVAL_OUTPUT_ROOT}/slurm-${execution_id}"
  if [[ -n "${S0_RESUME_SHARDS_ROOT}" ]]; then
    [[ -d "${S0_RESUME_SHARDS_ROOT}" ]] || \
      die "The resume shards root is absent: ${S0_RESUME_SHARDS_ROOT}"
    S0_RESUME_SHARDS_ROOT="$(realpath "${S0_RESUME_SHARDS_ROOT}")"
    [[ "${S0_RESUME_SHARDS_ROOT}" == "${S0_EVAL_OUTPUT_ROOT}/"* ]] || \
      die "The resume shards root must belong to this evaluation output root."
  fi
  export S0_EVAL_RUN_ID OUTPUT_DIR S0_RESUME_SHARDS_ROOT

  # Print the selected identities before any costly work starts.
  echo "Test: ${S0_EVAL_RUN_ID}"
  echo "Method: ${S0_METHOD_ID}"
  echo "Checkpoint: ${CHECKPOINT_PATH}"
  echo "Resources: nodes=${S0_EVAL_NUM_NODES} tasks_per_node=${S0_EVAL_TASKS_PER_NODE} gpus_per_node=${S0_EVAL_GPUS_PER_NODE}"
  echo "W&B entity: ${S0_WANDB_ENTITY}"
  echo "W&B project: ${S0_WANDB_PROJECT}"

  # One process on each node can use all eight GPUs.
  # Reject a job if its allocation differs from this topology.
  if [[ "${CONTRACT_ONLY}" == "0" ]]; then
    [[ "${SLURM_NNODES:-}" == "${S0_EVAL_NUM_NODES}" ]] || \
      die "The allocated node count differs from the test contract."
    [[ "${SLURM_NTASKS:-}" == "${S0_EVAL_WORLD_SIZE}" ]] || \
      die "The allocated task count differs from the test contract."
    allocated_tasks_per_node="${SLURM_NTASKS_PER_NODE:-${SLURM_TASKS_PER_NODE:-}}"
    allocated_tasks_per_node="${allocated_tasks_per_node%%(*}"
    [[ "${allocated_tasks_per_node}" == "${S0_EVAL_TASKS_PER_NODE}" ]] || \
      die "The allocated local task count differs from the test contract."
  fi

  # This hash identifies all code that can affect prompts, output, or scores.
  evaluation_code_files=(
    runtime/tools.py
    runtime/world_model_training.py
    runtime/world_model/contract.py
    runtime/world_model/source_index.py
    runtime/world_model/sources.py
    runtime/world_model/tools.py
    scripts/build_world_model_v2_s0_generation_bundle.py
    scripts/evaluate_world_model_v2_s0.py
    scripts/merge_world_model_v2_s0_generation_shards.py
    scripts/run_world_model_v2_s0_exact_generation.py
    scripts/validate_world_model_v2_s0_eval_contract.py
    scripts/validate_world_model_v2_s0_train_contract.py
    world_model_v2_s0.slurm
  )
  S0_EVALUATION_CODE_SHA256="$({
    for path in "${evaluation_code_files[@]}"; do
      [[ -f "${path}" ]] || die "A test code file is absent: ${path}"
      printf '%s  %s\n' "$(sha256sum "${path}" | awk '{print $1}')" "${path}"
    done
  } | sha256sum | awk '{print $1}')"
  export S0_EVALUATION_CODE_SHA256

  # Contract-only mode stops before it creates output or loads the model.
  if [[ "${CONTRACT_ONLY}" == "1" ]]; then
    echo "The selected test inputs and config are valid. No Slurm job ran."
    exit 0
  fi

  # Do not reuse an output path because that can mix two test results.
  # Copy the immutable inputs so that each result has a local audit trail.
  [[ ! -e "${OUTPUT_DIR}" ]] || die "The test output already exists: ${OUTPUT_DIR}"
  umask 077
  mkdir -p "${OUTPUT_DIR}/run_contract" "${OUTPUT_DIR}/wandb"
  RUN_CONTRACT_DIR="${OUTPUT_DIR}/run_contract"
  GENERATION_BUNDLE_DIR="${OUTPUT_DIR}/generation_bundle"
  GENERATION_OUTPUT_DIR="${OUTPUT_DIR}/generation"
  REPORT_OUTPUT_DIR="${OUTPUT_DIR}/report"
  export RUN_CONTRACT_DIR GENERATION_BUNDLE_DIR
  export GENERATION_OUTPUT_DIR REPORT_OUTPUT_DIR
  cp "${S0_EVAL_CONFIG}" "${RUN_CONTRACT_DIR}/test_config.json"
  cp "${S0_EVALUATOR_MANIFEST}" \
    "${RUN_CONTRACT_DIR}/evaluator_manifest.json"
  cp "${TOKENIZER_MANIFEST}" \
    "${RUN_CONTRACT_DIR}/tokenizer_manifest.json"
  cp "${CHECKPOINT_PATH}/run_contract/training_exposure.json" \
    "${RUN_CONTRACT_DIR}/training_exposure.json"
  printf '%s\n' \
    "job_id=${SLURM_JOB_ID}" \
    "evaluation_id=${S0_EVALUATION_ID}" \
    "evaluation_run_id=${S0_EVAL_RUN_ID}" \
    "method_id=${S0_METHOD_ID}" \
    "train_run_id=${S0_TRAIN_RUN_ID}" \
    "checkpoint_path=${CHECKPOINT_PATH}" \
    "test_config_sha256=${S0_EVAL_CONFIG_SHA256}" \
    "test_panel_id=${S0_TEST_PANEL_ID}" \
    "test_questions_sha256=${S0_TEST_QUESTIONS_SHA256}" \
    "test_answer_key_sha256=${S0_TEST_ANSWER_KEY_SHA256}" \
    "tokenizer_manifest_sha256=${S0_TOKENIZER_MANIFEST_SHA256}" \
    "model_identity_sha256=${MODEL_IDENTITY_SHA256}" \
    "base_model_artifact_sha256=${BASE_MODEL_ARTIFACT_SHA256}" \
    "evaluation_code_sha256=${S0_EVALUATION_CODE_SHA256}" \
    "nodes=${S0_EVAL_NUM_NODES}" \
    "tasks_per_node=${S0_EVAL_TASKS_PER_NODE}" \
    "world_size=${S0_EVAL_WORLD_SIZE}" \
    "generation_attempts=${S0_GENERATION_ATTEMPTS}" \
    "resume_shards_root=${S0_RESUME_SHARDS_ROOT:-none}" \
    "wandb_entity=${S0_WANDB_ENTITY:-disabled}" \
    "wandb_project=${S0_WANDB_PROJECT:-disabled}" \
    "output_dir=${OUTPUT_DIR}" \
    > "${RUN_CONTRACT_DIR}/launch.env"

  # Use the same pinned Frontier stack as the train job.
  module load PrgEnv-gnu/8.6.0
  module load rocm/6.3.1
  module load craype-accel-amd-gfx90a
  module load gcc/12.2.0
  source /lustre/orion/syb111/proj-shared/Environments/source_miniconda_frontier.sh
  source activate /lustre/orion/syb111/world-shared/environments/pytorch-rocm

  export ROCM_SMI_DISABLE=1 AMD_SMI_DISABLE=1 RSMI_LOGGING=0
  export AMDSMI_GPU_METRICS_CACHE_MS=0
  ulimit -c 0

  # Remove only ROCm-SMI state that the current user owns.
  # This step prevents a stale state error at the first torch import.
  echo "Clear user-owned ROCm-SMI state before the first torch import."
  srun --nodes="${S0_EVAL_NUM_NODES}" \
    --ntasks="${S0_EVAL_NUM_NODES}" --ntasks-per-node=1 \
    --cpu-bind=none bash -c '
    set -euo pipefail
    shopt -s nullglob
    for path in /dev/shm/rocm_smi* /dev/shm/amd_smi*; do
      [[ ! -O "${path}" ]] || rm -f -- "${path}"
    done
  '

  # Load optional project credentials before the costly model copy.
  # W&B can also use the saved login from the user account.
  if [[ -f "${REPO_ROOT}/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/.env"
    set +a
  fi

  # The test contract owns the W&B destination.
  # The scorer uses S0_TRAIN_RUN_ID to resume the original train run.
  # Remove inherited run values so that they cannot select another run.
  unset WANDB_RUN_ID WANDB_NAME WANDB_RUN_GROUP WANDB_RESUME
  export WANDB_MODE=online
  export WANDB_ENTITY="${S0_WANDB_ENTITY}"
  export WANDB_PROJECT="${S0_WANDB_PROJECT}"
  export WANDB_DIR="${OUTPUT_DIR}/wandb"
  export WANDB_HTTP_TIMEOUT="${WANDB_HTTP_TIMEOUT:-180}"
  export http_proxy="${http_proxy:-http://proxy.ccs.ornl.gov:3128}"
  export https_proxy="${https_proxy:-${http_proxy}}"

  # Keep all model libraries offline and use node-local caches.
  export CC=cc CXX=CC CMAKE_C_COMPILER=cc CMAKE_CXX_COMPILER=CC
  export ROCM_HOME=/opt/rocm-6.3.1 PYTORCH_ROCM_ARCH=gfx90a HSA_XNACK=0
  export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  export TOKENIZERS_PARALLELISM=false
  export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-56}"
  export HF_HOME="/mnt/bb/${USER}/mentor_hf/${SLURM_JOB_ID}/test"
  export HF_DATASETS_CACHE="${HF_HOME}/datasets"
  export TORCH_EXTENSIONS_DIR="/mnt/bb/${USER}/mentor_torch_extensions/torch280_rocm631"
  export TRITON_CACHE_DIR="/mnt/bb/${USER}/mentor_triton/${SLURM_JOB_ID}/test"

  # The base-model hash covers its metadata and all weight shards.
  # Reuse only node-local caches that pass the complete check.
  LOCAL_MODEL_CACHE_ROOT="${LOCAL_MODEL_CACHE_ROOT:-/mnt/bb/${USER}/mentor_model_cache}"
  LOCAL_MODEL_DIR="${LOCAL_MODEL_CACHE_ROOT}/${MODEL_ID}-${BASE_MODEL_ARTIFACT_SHA256:0:16}"
  [[ "${LOCAL_MODEL_CACHE_ROOT}" == "/mnt/bb/${USER}/"* ]] || \
    die "The local model root must stay below the user burst buffer."
  [[ "${LOCAL_MODEL_DIR}" == "${LOCAL_MODEL_CACHE_ROOT}/"* ]] || \
    die "The local model path must stay below its root."
  export LOCAL_MODEL_CACHE_ROOT LOCAL_MODEL_DIR BASE_MODEL_VALIDATOR

  mapfile -t EVAL_NODELIST < <(
    scontrol show hostnames "${SLURM_JOB_NODELIST}"
  )
  [[ "${#EVAL_NODELIST[@]}" -eq "${S0_EVAL_NUM_NODES}" ]] || \
    die "The allocated test node list is incomplete."

  # Stage one verified model copy on each node in bounded waves.
  stage_eval_model_wave() {
    local first="$1"
    local count="$2"
    local hosts
    hosts="$(IFS=,; echo "${EVAL_NODELIST[*]:first:count}")"
    echo "Stage the test model on nodes $((first + 1))-$((first + count))."
    srun --overlap --nodes="${count}" --ntasks="${count}" \
      --ntasks-per-node=1 -w "${hosts}" --cpu-bind=none bash -c '
      set -euo pipefail
      marker="${LOCAL_MODEL_DIR}/.mentor_model_identity_sha256"
      receipt="${LOCAL_MODEL_DIR}/.mentor_base_model_artifact.json"
      mkdir -p "${LOCAL_MODEL_CACHE_ROOT}"
      exec 9>"${LOCAL_MODEL_CACHE_ROOT}/.${MODEL_ID}.stage.lock"
      flock 9
      if [[ -e "${LOCAL_MODEL_DIR}" ]]; then
        [[ -s "${marker}" ]] || {
          echo "[ERROR] The model cache has no identity marker." >&2
          exit 2
        }
        [[ "$(<"${marker}")" == "${BASE_MODEL_ARTIFACT_SHA256}" ]] || {
          echo "[ERROR] The model cache marker changed." >&2
          exit 2
        }
        python "${BASE_MODEL_VALIDATOR}" --validate-base-model \
          "${LOCAL_MODEL_DIR}" "${BASE_MODEL_ARTIFACT_SHA256}" \
          "${BASE_MODEL_WEIGHT_SHARD_COUNT}" "${receipt}"
        echo "[$(hostname)] Use the verified model cache."
        exit 0
      fi
      staging="$(
        mktemp -d \
          "${LOCAL_MODEL_CACHE_ROOT}/.${MODEL_ID}.test.${SLURM_JOB_ID}.XXXXXX"
      )"
      cleanup_staging() {
        [[ -z "${staging:-}" || ! -e "${staging}" ]] || \
          rm -rf -- "${staging}"
      }
      trap cleanup_staging EXIT
      rsync -a "${MODEL_PATH}/" "${staging}/"
      python "${BASE_MODEL_VALIDATOR}" --validate-base-model \
        "${staging}" "${BASE_MODEL_ARTIFACT_SHA256}" \
        "${BASE_MODEL_WEIGHT_SHARD_COUNT}" \
        "${staging}/.mentor_base_model_artifact.json"
      printf "%s\n" "${BASE_MODEL_ARTIFACT_SHA256}" \
        > "${staging}/.mentor_model_identity_sha256"
      mv "${staging}" "${LOCAL_MODEL_DIR}"
      staging=""
      echo "[$(hostname)] The model cache is ready."
    '
  }

  if [[ -z "${EVAL_MODEL_STAGE_WAVE_SIZE:-}" ]]; then
    EVAL_MODEL_STAGE_WAVE_SIZE=8
    if (( S0_EVAL_NUM_NODES < EVAL_MODEL_STAGE_WAVE_SIZE )); then
      EVAL_MODEL_STAGE_WAVE_SIZE="${S0_EVAL_NUM_NODES}"
    fi
  fi
  require_positive_integer EVAL_MODEL_STAGE_WAVE_SIZE \
    "${EVAL_MODEL_STAGE_WAVE_SIZE}"
  (( EVAL_MODEL_STAGE_WAVE_SIZE <= S0_EVAL_NUM_NODES )) || \
    die "EVAL_MODEL_STAGE_WAVE_SIZE exceeds the test node count."
  for ((first = 0; first < S0_EVAL_NUM_NODES; first += EVAL_MODEL_STAGE_WAVE_SIZE)); do
    count="${EVAL_MODEL_STAGE_WAVE_SIZE}"
    remaining="$((S0_EVAL_NUM_NODES - first))"
    (( remaining >= count )) || count="${remaining}"
    stage_eval_model_wave "${first}" "${count}"
  done

  # Confirm that each task can use all eight GPUs and required packages.
  srun --nodes="${S0_EVAL_NUM_NODES}" \
    --ntasks="${S0_EVAL_WORLD_SIZE}" --ntasks-per-node=1 \
    --gpus-per-task="${S0_EVAL_GPUS_PER_NODE}" --cpu-bind=none \
    --accel-bind=none python -c '
import os
import socket
from pathlib import Path

import accelerate
import peft
import torch
import transformers
import wandb

for name in ("HF_HOME", "HF_DATASETS_CACHE", "TRITON_CACHE_DIR"):
    Path(os.environ[name]).mkdir(parents=True, exist_ok=True)
assert torch.cuda.is_available()
assert torch.cuda.device_count() == 8
print(
    "test_python_rocm_ready host={}".format(socket.gethostname()),
    flush=True,
)
'

  # The bundle builder reads public questions and writes only safe prompt fields.
  # It does not copy the private answer key into the bundle.
  python scripts/build_world_model_v2_s0_generation_bundle.py \
    --evaluator-manifest "${S0_EVALUATOR_MANIFEST}" \
    --evaluator-manifest-sha256 "${S0_EVALUATOR_MANIFEST_SHA256}" \
    --output-dir "${GENERATION_BUNDLE_DIR}"

  GENERATION_SHARDS_DIR="${OUTPUT_DIR}/generation_shards"
  mkdir -p "${GENERATION_SHARDS_DIR}"
  export GENERATION_SHARDS_DIR

  # Give each model process only the public bundle and verified model inputs.
  # Remove the answer-key path and W&B key from its environment. A failed
  # process reloads the model in a clean HIP context and resumes its own last
  # batch-complete checkpoint; successful shards do not rerun.
  srun --label --kill-on-bad-exit=0 \
    --nodes="${S0_EVAL_NUM_NODES}" \
    --ntasks="${S0_EVAL_WORLD_SIZE}" --ntasks-per-node=1 \
    --gpus-per-task="${S0_EVAL_GPUS_PER_NODE}" --cpu-bind=none \
    --accel-bind=none bash -c '
    set -euo pipefail
    shard_name="$(printf "shard-%05d" "${SLURM_PROCID}")"
    thinking_args=()
    [[ "${S0_ENABLE_THINKING}" != "1" ]] || \
      thinking_args+=(--enable-thinking)
    shard_dir="${GENERATION_SHARDS_DIR}/${shard_name}"
    for ((attempt = 1; attempt <= S0_GENERATION_ATTEMPTS; attempt++)); do
      resume_args=()
      if (( attempt > 1 )) && [[ -d "${shard_dir}" ]]; then
        resume_args+=(--resume-shard-dir "${shard_dir}")
      elif [[ -n "${S0_RESUME_SHARDS_ROOT}" && \
              -d "${S0_RESUME_SHARDS_ROOT}/${shard_name}" ]]; then
        resume_args+=(
          --resume-shard-dir "${S0_RESUME_SHARDS_ROOT}/${shard_name}"
        )
      fi
      if env \
        -u WANDB_API_KEY \
        -u S0_TEST_ANSWER_KEY \
        -u S0_TEST_ANSWER_KEY_SHA256 \
        -u S0_EVALUATOR_MANIFEST \
        -u S0_IDENTIFIER_REGISTRY \
        -u S0_IDENTIFIER_REGISTRY_SHA256 \
        WANDB_MODE=disabled \
        python scripts/run_world_model_v2_s0_exact_generation.py \
          --generation-bundle "${GENERATION_BUNDLE_DIR}" \
          --base-model-path "${LOCAL_MODEL_DIR}" \
          --checkpoint-path "${CHECKPOINT_PATH}" \
          --tokenizer-path "${TOKENIZER_PATH}" \
          --tokenizer-manifest "${TOKENIZER_MANIFEST}" \
          --output-dir "${shard_dir}" \
          --method-id "${S0_METHOD_ID}" \
          --corpus-manifest-sha256 "${S0_CORPUS_MANIFEST_SHA256}" \
          --tokenizer-manifest-sha256 \
            "${S0_TOKENIZER_MANIFEST_SHA256}" \
          --model-identity-sha256 "${MODEL_IDENTITY_SHA256}" \
          --max-new-tokens "${S0_MAX_NEW_TOKENS}" \
          --max-total-tokens "${S0_MAX_TOTAL_TOKENS}" \
          --max-tool-call-tokens "${S0_MAX_TOOL_CALL_TOKENS}" \
          --max-final-prompt-tokens "${S0_MAX_FINAL_PROMPT_TOKENS}" \
          --reasoning-effort "${S0_REASONING_EFFORT}" \
          --seed "${S0_EVAL_SEED}" \
          --batch-size "${S0_EVAL_BATCH_SIZE}" \
          --shard-index "${SLURM_PROCID}" \
          --shard-count "${S0_EVAL_WORLD_SIZE}" \
          --shard-output \
          "${resume_args[@]}" \
          "${thinking_args[@]}"; then
        exit 0
      else
        status=$?
      fi
      if (( attempt == S0_GENERATION_ATTEMPTS )); then
        exit "${status}"
      fi
      echo "Retry ${shard_name} after generation attempt ${attempt} failed."
    done
  '

  # After all model processes produce complete shards, merge them.
  env \
    -u WANDB_API_KEY \
    -u S0_TEST_ANSWER_KEY \
    -u S0_TEST_ANSWER_KEY_SHA256 \
    python scripts/merge_world_model_v2_s0_generation_shards.py \
      --generation-bundle "${GENERATION_BUNDLE_DIR}" \
      --shards-root "${GENERATION_SHARDS_DIR}" \
      --output-dir "${GENERATION_OUTPUT_DIR}" \
      --expected-shard-count "${S0_EVAL_WORLD_SIZE}"

  # The model processes exit before a scorer reads the private answer key.
  # The scorer appends its metrics to the W&B run of the training job.
  python scripts/evaluate_world_model_v2_s0.py \
    --evaluator-manifest "${S0_EVALUATOR_MANIFEST}" \
    --evaluator-manifest-sha256 "${S0_EVALUATOR_MANIFEST_SHA256}" \
    --predictions "${GENERATION_OUTPUT_DIR}/predictions.jsonl" \
    --generation-manifest "${GENERATION_OUTPUT_DIR}/generation_manifest.json" \
    --tokenizer-manifest "${TOKENIZER_MANIFEST}" \
    --output-dir "${REPORT_OUTPUT_DIR}" \
    --minimum-valid-tool-trajectory \
      "${S0_MINIMUM_VALID_TOOL_TRAJECTORY}" \
    --minimum-reasoning-present \
      "${S0_MINIMUM_REASONING_PRESENT}" \
    --minimum-exact-reasoning \
      "${S0_MINIMUM_EXACT_REASONING}" \
    --minimum-valid-single-tool-call \
      "${S0_MINIMUM_VALID_SINGLE_TOOL_CALL}" \
    --minimum-exact-tool-argument \
      "${S0_MINIMUM_EXACT_TOOL_ARGUMENT}" \
    --minimum-family-payload-accuracy \
      "${S0_MINIMUM_FAMILY_PAYLOAD_ACCURACY}" \
    --minimum-family-final-answer-accuracy \
      "${S0_MINIMUM_FAMILY_FINAL_ANSWER_ACCURACY}" \
    --minimum-ambiguous-defer-accuracy \
      "${S0_MINIMUM_AMBIGUOUS_DEFER_ACCURACY}" \
    --maximum-direct-answer-rate \
      "${S0_MAXIMUM_DIRECT_ANSWER_RATE}" \
    --minimum-structured-json-valid \
      "${S0_MINIMUM_STRUCTURED_JSON_VALID}" \
    --minimum-status-exact "${S0_MINIMUM_STATUS_EXACT}" \
    --minimum-result-exact "${S0_MINIMUM_RESULT_EXACT}" \
    --minimum-continuation-decision-exact \
      "${S0_MINIMUM_CONTINUATION_DECISION_EXACT}" \
    --minimum-not-found-defer-accuracy \
      "${S0_MINIMUM_NOT_FOUND_DEFER_ACCURACY}" \
    --minimum-unnamed-id-resolved-accuracy \
      "${S0_MINIMUM_UNNAMED_ID_RESOLVED_ACCURACY}" \
    --wandb-metric-prefix "${S0_WANDB_METRIC_PREFIX}" \
    --publish-wandb

  # Require the answer-free bundle, raw outputs, exact report, and W&B receipt.
  completed_files=(
    "${GENERATION_BUNDLE_DIR}/manifest.json"
    "${GENERATION_BUNDLE_DIR}/questions.jsonl"
    "${GENERATION_OUTPUT_DIR}/generation_plan.json"
    "${GENERATION_OUTPUT_DIR}/predictions.jsonl"
    "${GENERATION_OUTPUT_DIR}/generation_manifest.json"
    "${REPORT_OUTPUT_DIR}/exact_tool_report.json"
    "${REPORT_OUTPUT_DIR}/test_metrics.json"
    "${REPORT_OUTPUT_DIR}/wandb_test_run.json"
  )
  for completed in "${completed_files[@]}"; do
    [[ -s "${completed}" ]] || die "The completed test lacks ${completed}."
  done
  echo "The exact S0 test is complete: ${OUTPUT_DIR}"
  exit 0
fi

# Resolve one method. The run contract owns all train values.
S0_PREFLIGHT_ATTEMPTS="${S0_PREFLIGHT_ATTEMPTS:-3}"
require_positive_integer S0_PREFLIGHT_ATTEMPTS "${S0_PREFLIGHT_ATTEMPTS}"
CONTRACT_CHECKER="${REPO_ROOT}/scripts/validate_world_model_v2_s0_train_contract.py"
[[ -f "${CONTRACT_CHECKER}" ]] || die "The train contract checker is absent."
python "${CONTRACT_CHECKER}" "${REPO_ROOT}" "${RUN_CONFIG}" "${S0_METHOD_ID}" > "${contract_env}"

# shellcheck disable=SC1090
source "${contract_env}"
: "${INIT_ADAPTER_DIR:=}"
: "${INIT_ADAPTER_SHA256:=}"
: "${INIT_ADAPTER_RUN_ID:=}"
export S0_RUN_CONFIG S0_RUN_CONFIG_SHA256 S0_CONFIG_ID S0_RUN_SCOPE
export INIT_ADAPTER_DIR INIT_ADAPTER_SHA256 INIT_ADAPTER_RUN_ID
export S0_DATASET_ID
export S0_METHOD_ID S0_TRAIN_MODE S0_TOKENIZER_METHOD
export S0_TOKENIZER_ARM_ROOT S0_TOKENIZER_ARM_MANIFEST_SHA256
export S0_TOKENIZER_MANIFEST_SHA256 TOKENIZER_PATH
export MODEL_ID MODEL_PATH MODEL_IDENTITY_SHA256
export BASE_MODEL_ARTIFACT_SCHEMA BASE_MODEL_ARTIFACT_SHA256
export BASE_MODEL_WEIGHT_SHARD_COUNT S0_CORPUS_ROOT
export S0_CORPUS_MANIFEST_SHA256 S0_TRAIN_PATH S0_TRAIN_SHA256
export S0_TRAIN_ROWS S0_VALIDATION_PATH S0_VALIDATION_SHA256
export S0_VALIDATION_ROWS S0_VALIDATION_ANSWER_KEY_PATH
export S0_VALIDATION_ANSWER_KEY_SHA256 S0_EVALUATOR_MANIFEST
export S0_EVALUATOR_MANIFEST_SHA256
export TRAINER_PATH OUTPUT_ROOT
export NUM_NODES GPUS_PER_NODE RANKS_PER_NODE WORLD_SIZE_EXPECTED
export TP_SIZE EP_SIZE DATA_PARALLEL_SIZE MAX_LENGTH
export TRAIN_NUM_EPOCHS TRAIN_UPDATES_PER_EPOCH TRAIN_TOTAL_STEPS
export S0_TRAINING_CODE_SHA256=""
S0_TRACKING_MODE=online
S0_WANDB_ENTITY=jail-ai
export S0_TRACKING_MODE S0_WANDB_ENTITY
[[ "${S0_TRAIN_MODE}" == "lora" ]] || \
  die "The canonical S0 train mode must be LoRA."

# The alarm panel comes from a pinned S1 comparison matrix. The matrix pins
# this run config, so the config cannot pin the matrix; the submission does.
ALLOCATED_NODES="$((NUM_NODES + GENERATION_ALARM_NODES))"
ALARM_RUNNER="${REPO_ROOT}/scripts/run_world_model_s1_validation_alarm.py"
GENERATION_ALARM_RUNNER_SHA256=none
if (( GENERATION_ALARM_NODES > 0 )); then
  : "${GENERATION_ALARM_MATRIX:?GENERATION_ALARM_MATRIX is required with alarm nodes}"
  : "${GENERATION_ALARM_MATRIX_SHA256:?GENERATION_ALARM_MATRIX_SHA256 is required with alarm nodes}"
  [[ -f "${GENERATION_ALARM_MATRIX}" && \
     "$(sha256sum "${GENERATION_ALARM_MATRIX}" | awk '{print $1}')" == \
     "${GENERATION_ALARM_MATRIX_SHA256}" ]] || \
    die "The generation alarm matrix differs from its pin."
  [[ -f "${ALARM_RUNNER}" ]] || die "The generation alarm runner is absent."
  GENERATION_ALARM_RUNNER_SHA256="$(sha256sum "${ALARM_RUNNER}" | awk '{print $1}')"
  GENERATION_ALARM_FINISH_SECONDS="${GENERATION_ALARM_FINISH_SECONDS:-7200}"
  require_positive_integer GENERATION_ALARM_FINISH_SECONDS \
    "${GENERATION_ALARM_FINISH_SECONDS}"
fi

# Add the scheduler identity to this execution and its output path.
if [[ "${CONTRACT_ONLY}" == "1" ]]; then
  execution_id="${SLURM_JOB_ID:-JOB-ID}"
else
  [[ -n "${SLURM_JOB_ID:-}" ]] || die "Run this mode as a Slurm job."
  require_positive_integer SLURM_JOB_ID "${SLURM_JOB_ID}"
  execution_id="${SLURM_JOB_ID}"
fi
S0_RUN_ID="${S0_METHOD_ID}-slurm-${execution_id}"
OUTPUT_DIR="${OUTPUT_ROOT}/slurm-${execution_id}"
export S0_RUN_ID OUTPUT_DIR

echo "Run: ${S0_RUN_ID}"
echo "Method: ${S0_METHOD_ID}"
echo "Trainer: ${S0_TRAIN_MODE}"
echo "Resources: nodes=${NUM_NODES} ranks_per_node=${RANKS_PER_NODE}"
echo "Train values: epochs=${TRAIN_NUM_EPOCHS}" \
  "calculated_steps=${TRAIN_TOTAL_STEPS}" \
  "global_batch=${GLOBAL_BATCH_SIZE} learning_rate=${LEARNING_RATE}"
echo "W&B mode: ${S0_TRACKING_MODE}"
echo "W&B entity: ${S0_WANDB_ENTITY}"

# Require an allocation that matches the selected topology.
if [[ "${CONTRACT_ONLY}" == "0" ]]; then
  [[ "${SLURM_NNODES:-}" == "${ALLOCATED_NODES}" ]] || \
    die "The allocated node count differs from the run contract and alarm nodes."
  [[ "${SLURM_NTASKS:-}" == \
     "$((WORLD_SIZE_EXPECTED + GENERATION_ALARM_NODES * RANKS_PER_NODE))" ]] || \
    die "The allocated rank count differs from the run contract and alarm nodes."
  allocated_ranks_per_node="${SLURM_NTASKS_PER_NODE:-${SLURM_TASKS_PER_NODE:-}}"
  allocated_ranks_per_node="${allocated_ranks_per_node%%(*}"
  [[ "${allocated_ranks_per_node}" == "${RANKS_PER_NODE}" ]] || \
    die "The allocated local rank count differs from the run contract."
fi

# Require each file that the selected method uses.
required_files=(
  "${S0_RUN_CONFIG}"
  "${S0_TRAIN_PATH}"
  "${S0_VALIDATION_PATH}"
  "${S0_VALIDATION_ANSWER_KEY_PATH}"
  "${S0_EVALUATOR_MANIFEST}"
  "${TOKENIZER_PATH}/tokenizer.json"
  "${MODEL_PATH}/config.json"
  "${MODEL_PATH}/model.safetensors.index.json"
  "${TRAINER_PATH}"
)
for required in "${required_files[@]}"; do
  [[ -f "${required}" ]] || die "A required file is absent: ${required}"
done

# Verify the config and model metadata before the model stage.
[[ "$(sha256sum "${S0_RUN_CONFIG}" | awk '{print $1}')" == \
  "${S0_RUN_CONFIG_SHA256}" ]] || die "The run config identity changed."
model_identity_inputs=(
  "${MODEL_PATH}/config.json"
  "${MODEL_PATH}/model.safetensors.index.json"
)
[[ ! -f "${MODEL_PATH}/generation_config.json" ]] || \
  model_identity_inputs+=("${MODEL_PATH}/generation_config.json")
actual_model_identity="$({
  for path in "${model_identity_inputs[@]}"; do
    printf '%s  %s\n' \
      "$(sha256sum "${path}" | awk '{print $1}')" \
      "$(basename "${path}")"
  done
} | sha256sum | awk '{print $1}')"
[[ "${actual_model_identity}" == "${MODEL_IDENTITY_SHA256}" ]] || \
  die "The model metadata identity changed."

# Hash the direct code inputs for this method.
training_code_files=(
  runtime/world_model_training.py
  runtime/world_model_loss_metrics.py
  runtime/world_model/contract.py
  scripts/validate_world_model_v2_s0_train_contract.py
  scripts/train_sft_dp_tp_ep.py
  scripts/world_model_dp_tp_ep.py
  scripts/tp_ep_autograd.py
  world_model_v2_s0.slurm
)
if [[ -n "${DIAGNOSTIC_SNAPSHOT_STEPS}" ]]; then
  training_code_files+=(runtime/world_model_checkpoint_diagnostics.py)
fi
S0_TRAINING_CODE_SHA256="$({
  for path in "${training_code_files[@]}"; do
    [[ -f "${path}" ]] || die "A train code file is absent: ${path}"
    printf '%s  %s\n' "$(sha256sum "${path}" | awk '{print $1}')" "${path}"
  done
} | sha256sum | awk '{print $1}')"
export S0_TRAINING_CODE_SHA256

if [[ "${CONTRACT_ONLY}" == "1" ]]; then
  echo "The selected inputs and config are valid. No Slurm job ran."
  exit 0
fi

# Create a new output and copy the selected config.
[[ ! -e "${OUTPUT_DIR}" ]] || die "The output already exists: ${OUTPUT_DIR}"
mkdir -p "${OUTPUT_DIR}/run_contract" "${OUTPUT_DIR}/wandb"
RUN_CONTRACT_DIR="${OUTPUT_DIR}/run_contract"
export RUN_CONTRACT_DIR
cp "${S0_RUN_CONFIG}" "${RUN_CONTRACT_DIR}/run_config.json"

BASE_MODEL_VALIDATOR="${CONTRACT_CHECKER}"
export BASE_MODEL_VALIDATOR

# Record the selected run values before the job starts.
printf '%s\n' \
  "job_id=${SLURM_JOB_ID}" \
  "config_id=${S0_CONFIG_ID}" \
  "run_id=${S0_RUN_ID}" \
  "method_id=${S0_METHOD_ID}" \
  "train_mode=${S0_TRAIN_MODE}" \
  "run_config_sha256=${S0_RUN_CONFIG_SHA256}" \
  "dataset_id=${S0_DATASET_ID}" \
  "corpus_manifest_sha256=${S0_CORPUS_MANIFEST_SHA256}" \
  "train_sha256=${S0_TRAIN_SHA256}" \
  "validation_sha256=${S0_VALIDATION_SHA256}" \
  "validation_rows=${S0_VALIDATION_ROWS}" \
  "validation_answer_key_sha256=${S0_VALIDATION_ANSWER_KEY_SHA256}" \
  "tokenizer_arm_manifest_sha256=${S0_TOKENIZER_ARM_MANIFEST_SHA256}" \
  "tokenizer_manifest_sha256=${S0_TOKENIZER_MANIFEST_SHA256}" \
  "model_identity_sha256=${MODEL_IDENTITY_SHA256}" \
  "base_model_artifact_sha256=${BASE_MODEL_ARTIFACT_SHA256}" \
  "training_code_sha256=${S0_TRAINING_CODE_SHA256}" \
  "segment_loss_telemetry=${SEGMENT_LOSS_TELEMETRY}" \
  "diagnostic_snapshot_steps=${DIAGNOSTIC_SNAPSHOT_STEPS}" \
  "generation_alarm_nodes=${GENERATION_ALARM_NODES}" \
  "generation_alarm_matrix=${GENERATION_ALARM_MATRIX:-none}" \
  "generation_alarm_matrix_sha256=${GENERATION_ALARM_MATRIX_SHA256:-none}" \
  "generation_alarm_runner_sha256=${GENERATION_ALARM_RUNNER_SHA256}" \
  "nodes=${NUM_NODES}" \
  "ranks_per_node=${RANKS_PER_NODE}" \
  "world_size=${WORLD_SIZE_EXPECTED}" \
  "epochs=${TRAIN_NUM_EPOCHS}" \
  "updates_per_epoch=${TRAIN_UPDATES_PER_EPOCH}" \
  "total_steps=${TRAIN_TOTAL_STEPS}" \
  "global_batch_size=${GLOBAL_BATCH_SIZE}" \
  "learning_rate=${LEARNING_RATE}" \
  "eval_strategy=${EVAL_STRATEGY}" \
  "eval_on_start=${EVAL_ON_START}" \
  "per_device_eval_batch_size=${EVAL_BATCH_SIZE}" \
  "rank_preflight_attempts=${S0_PREFLIGHT_ATTEMPTS}" \
  "wandb_mode=${S0_TRACKING_MODE}" \
  "wandb_entity=${S0_WANDB_ENTITY}" \
  "init_adapter_run_id=${INIT_ADAPTER_RUN_ID:-none}" \
  "init_adapter_sha256=${INIT_ADAPTER_SHA256:-none}" \
  "output_dir=${OUTPUT_DIR}" \
  > "${RUN_CONTRACT_DIR}/launch.env"

# Load the pinned Frontier software stack.
module load PrgEnv-gnu/8.6.0
module load rocm/6.3.1
module load craype-accel-amd-gfx90a
module load gcc/12.2.0
source /lustre/orion/syb111/proj-shared/Environments/source_miniconda_frontier.sh
source activate /lustre/orion/syb111/world-shared/environments/pytorch-rocm

export ROCM_SMI_DISABLE=1 AMD_SMI_DISABLE=1 RSMI_LOGGING=0
export AMDSMI_GPU_METRICS_CACHE_MS=0
ulimit -c 0

# Remove only ROCm-SMI state that the current user owns.
echo "Clear user-owned ROCm-SMI state before the first torch import."
srun --nodes="${ALLOCATED_NODES}" --ntasks="${ALLOCATED_NODES}" --ntasks-per-node=1 \
  --cpu-bind=none bash -c '
  set -euo pipefail
  shopt -s nullglob
  removed=0
  skipped=0
  for path in /dev/shm/rocm_smi* /dev/shm/amd_smi*; do
    if [[ ! -O "${path}" ]]; then
      ((skipped += 1))
      continue
    fi
    if rm -f -- "${path}"; then
      ((removed += 1))
    else
      echo "[$(hostname)] Could not remove owned ROCm-SMI state: ${path}" >&2
    fi
  done
  echo "[$(hostname)] ROCm-SMI state removed=${removed} skipped=${skipped}"
'

# Load W&B credentials after the ROCm-SMI cleanup.
if [[ -f "${REPO_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/.env"
  set +a
fi
# Set the Frontier network, cache, and train environment.
export CC=cc CXX=CC CMAKE_C_COMPILER=cc CMAKE_CXX_COMPILER=CC
export ROCM_HOME=/opt/rocm-6.3.1 PYTORCH_ROCM_ARCH=gfx90a HSA_XNACK=0
export DS_ACCELERATOR=cuda PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False"
export AWS_OFI_RCCL_ROOT="${AWS_OFI_RCCL_ROOT:-/lustre/orion/syb111/proj-shared/Personal/krusepi/packages/aws-ofi-rccl}"
[[ -d "${AWS_OFI_RCCL_ROOT}/lib" ]] || die "aws-ofi-rccl is absent."
export LD_LIBRARY_PATH="${AWS_OFI_RCCL_ROOT}/lib:${LD_LIBRARY_PATH:-}"
export FI_PROVIDER=cxi FI_MR_CACHE_MONITOR=kdreg2
export FI_CXI_DEFAULT_CQ_SIZE="${FI_CXI_DEFAULT_CQ_SIZE:-131072}"
export FI_CXI_DEFAULT_TX_SIZE="${FI_CXI_DEFAULT_TX_SIZE:-2048}"
export FI_CXI_RX_MATCH_MODE="${FI_CXI_RX_MATCH_MODE:-hybrid}"
export NCCL_NET_GDR_LEVEL="${NCCL_NET_GDR_LEVEL:-3}"
export NCCL_CROSS_NIC="${NCCL_CROSS_NIC:-1}"
export NCCL_SOCKET_IFNAME=hsn0 NCCL_OFI_USE_NICLIST=hsn0
export NCCL_SOCKET_FAMILY=AF_INET
export GLOO_SOCKET_IFNAME=hsn0 GLOO_SOCKET_FAMILY=AF_INET
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export ACCELERATE_USE_DEEPSPEED=true
export ACCELERATE_DEEPSPEED_MOE_LAYER_CLS_NAMES=GptOssMLP
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-7}"
export WANDB_MODE="${S0_TRACKING_MODE}"
# The run contract owns the W&B workspace. Credentials only authenticate the user.
export WANDB_ENTITY="${S0_WANDB_ENTITY}"
export WANDB_PROJECT="${WANDB_PROJECT:-mentor-sft}"
export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-${S0_CONFIG_ID}}"
export WANDB_NAME="${WANDB_NAME:-${S0_RUN_ID}}"
export WANDB_RUN_ID="${WANDB_RUN_ID:-${S0_RUN_ID}}"
export WANDB_RESUME=allow WANDB_DIR="${OUTPUT_DIR}/wandb"
export WANDB_HTTP_TIMEOUT="${WANDB_HTTP_TIMEOUT:-180}"
export http_proxy="${http_proxy:-http://proxy.ccs.ornl.gov:3128}"
export https_proxy="${https_proxy:-${http_proxy}}"
# The generation alarm writes into this run, so both use W&B shared mode.
WANDB_SHARED_RUN="$(( GENERATION_ALARM_NODES > 0 ? 1 : 0 ))"
export WANDB_SHARED_RUN

# Train on the first NUM_NODES hosts; any remaining hosts run the alarm.
mapfile -t ALLOCATED_NODELIST < <(scontrol show hostnames "${SLURM_JOB_NODELIST}")
[[ "${#ALLOCATED_NODELIST[@]}" -eq "${ALLOCATED_NODES}" ]] || \
  die "The allocated node list is incomplete."
NODELIST=("${ALLOCATED_NODELIST[@]:0:NUM_NODES}")
ALARM_NODELIST=("${ALLOCATED_NODELIST[@]:NUM_NODES}")
TRAIN_HOSTS="$(IFS=,; echo "${NODELIST[*]}")"
ALARM_HOSTS="$(IFS=,; echo "${ALARM_NODELIST[*]}")"

# Select the head node and one deterministic first port.
HEAD_NODE="${NODELIST[0]}"
MASTER_ADDR="$(getent hosts "${HEAD_NODE}-hsn0" | awk 'NR == 1 {print $1}')"
if [[ -z "${MASTER_ADDR}" ]]; then
  MASTER_ADDR="$(
    srun --nodes=1 --ntasks=1 -w "${HEAD_NODE}" hostname -I | awk '{print $1}'
  )"
fi
[[ -n "${MASTER_ADDR}" ]] || die "The distributed master address is absent."
MASTER_PORT="${MASTER_PORT:-$((20000 + SLURM_JOB_ID % 20000))}"
export MASTER_ADDR MASTER_PORT
export MENTOR_DIST_INIT_TIMEOUT_SECONDS="${MENTOR_DIST_INIT_TIMEOUT_SECONDS:-600}"
export MENTOR_DISTRIBUTED_READY_MARKER="${RUN_CONTRACT_DIR}/DISTRIBUTED_READY"

# Keep each verified base model in the user burst buffer.
LOCAL_MODEL_CACHE_ROOT="${LOCAL_MODEL_CACHE_ROOT:-/mnt/bb/${USER}/mentor_model_cache}"
LOCAL_MODEL_DIR="${LOCAL_MODEL_CACHE_ROOT}/${MODEL_ID}-${BASE_MODEL_ARTIFACT_SHA256:0:16}"
[[ "${LOCAL_MODEL_CACHE_ROOT}" == "/mnt/bb/${USER}/"* ]] || \
  die "The local model root must stay below the user burst buffer."
[[ "${LOCAL_MODEL_DIR}" == "${LOCAL_MODEL_CACHE_ROOT}/"* ]] || \
  die "The local model path must stay below its root."
export LOCAL_MODEL_CACHE_ROOT LOCAL_MODEL_DIR MODEL_PATH MODEL_ID

# Stage one model copy on each node in bounded waves.
stage_model_wave() {
  local first="$1"
  local count="$2"
  local hosts
  hosts="$(IFS=,; echo "${NODELIST[*]:first:count}")"
  echo "Stage the model on nodes $((first + 1))-$((first + count))."
  srun --overlap --nodes="${count}" --ntasks="${count}" \
    --ntasks-per-node=1 -w "${hosts}" --cpu-bind=none bash -c '
    set -euo pipefail
    marker="${LOCAL_MODEL_DIR}/.mentor_model_identity_sha256"
    receipt="${LOCAL_MODEL_DIR}/.mentor_base_model_artifact.json"
    mkdir -p "${LOCAL_MODEL_CACHE_ROOT}"
    exec 9>"${LOCAL_MODEL_CACHE_ROOT}/.${MODEL_ID}.stage.lock"
    flock 9
    # Reuse a cache only after its full artifact check passes.
    if [[ -e "${LOCAL_MODEL_DIR}" ]]; then
      [[ -s "${marker}" ]] || {
        echo "[ERROR] The model cache has no identity marker." >&2
        exit 2
      }
      [[ "$(<"${marker}")" == "${BASE_MODEL_ARTIFACT_SHA256}" ]] || {
        echo "[ERROR] The model cache marker changed." >&2
        exit 2
      }
      [[ -s "${LOCAL_MODEL_DIR}/config.json" ]] || {
        echo "[ERROR] The model cache has no config.json." >&2
        exit 2
      }
      python "${BASE_MODEL_VALIDATOR}" --validate-base-model \
        "${LOCAL_MODEL_DIR}" \
        "${BASE_MODEL_ARTIFACT_SHA256}" \
        "${BASE_MODEL_WEIGHT_SHARD_COUNT}" "${receipt}"
      echo "[$(hostname)] Use the verified model cache."
      exit 0
    fi
    # Copy into a temporary path before the final atomic move.
    staging="$(
      mktemp -d \
        "${LOCAL_MODEL_CACHE_ROOT}/.${MODEL_ID}.stage.${SLURM_JOB_ID}.XXXXXX"
    )"
    cleanup_staging() {
      [[ -z "${staging:-}" || ! -e "${staging}" ]] || rm -rf -- "${staging}"
    }
    trap cleanup_staging EXIT
    rsync -a "${MODEL_PATH}/" "${staging}/"
    python "${BASE_MODEL_VALIDATOR}" --validate-base-model "${staging}" \
      "${BASE_MODEL_ARTIFACT_SHA256}" \
      "${BASE_MODEL_WEIGHT_SHARD_COUNT}" \
      "${staging}/.mentor_base_model_artifact.json"
    printf "%s\n" "${BASE_MODEL_ARTIFACT_SHA256}" \
      > "${staging}/.mentor_model_identity_sha256"
    mv "${staging}" "${LOCAL_MODEL_DIR}"
    staging=""
    echo "[$(hostname)] The model cache is ready."
  '
}

if [[ -z "${MODEL_STAGE_WAVE_SIZE:-}" ]]; then
  MODEL_STAGE_WAVE_SIZE=4
  if (( NUM_NODES < MODEL_STAGE_WAVE_SIZE )); then
    MODEL_STAGE_WAVE_SIZE="${NUM_NODES}"
  fi
fi
require_positive_integer MODEL_STAGE_WAVE_SIZE "${MODEL_STAGE_WAVE_SIZE}"
(( MODEL_STAGE_WAVE_SIZE <= NUM_NODES )) || \
  die "MODEL_STAGE_WAVE_SIZE exceeds the node count."
for ((first = 0; first < NUM_NODES; first += MODEL_STAGE_WAVE_SIZE)); do
  count="${MODEL_STAGE_WAVE_SIZE}"
  remaining="$((NUM_NODES - first))"
  (( remaining >= count )) || count="${remaining}"
  stage_model_wave "${first}" "${count}"
done
TRAIN_MODEL_PATH="${LOCAL_MODEL_DIR}"
export TRAIN_MODEL_PATH

# Use separate caches for each job and rank.
export HF_HOME="/mnt/bb/${USER}/mentor_hf/${SLURM_JOB_ID}"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TORCH_EXTENSIONS_DIR="/mnt/bb/${USER}/mentor_torch_extensions/torch280_rocm631"
export TRITON_CACHE_DIR="/mnt/bb/${USER}/mentor_triton/${SLURM_JOB_ID}"

# Import torch once on each node after the cleanup.
echo "Check the Python and ROCm stack on each node."
srun --nodes="${ALLOCATED_NODES}" --ntasks="${ALLOCATED_NODES}" --ntasks-per-node=1 \
  --gpus-per-task=1 --cpu-bind=none --gpu-bind=closest \
  python -c 'import socket, torch, transformers, peft, accelerate, datasets, trl; assert torch.cuda.is_available(); print("python_rocm_ready host={} torch={} gpu_count={}".format(socket.gethostname(), torch.__version__, torch.cuda.device_count()), flush=True)'

# Write and check one receipt for every allocated rank.
rank_receipt_dir="${RUN_CONTRACT_DIR}/rank_preflight"
mkdir -p "${rank_receipt_dir}"
export rank_receipt_dir
echo "Check all allocated ranks."
run_rank_preflight() {
  srun --nodelist="${TRAIN_HOSTS}" --nodes="${NUM_NODES}" --ntasks="${WORLD_SIZE_EXPECTED}" \
    --ntasks-per-node="${RANKS_PER_NODE}" --gpus-per-task=1 \
    --cpu-bind=none --gpu-bind=closest --kill-on-bad-exit=1 bash -c '
    set -euo pipefail
    gpu_count="$(python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.device_count())")"
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
      "${SLURM_PROCID}" "${SLURM_LOCALID}" "$(hostname)" "${gpu_count}" \
      "${ROCR_VISIBLE_DEVICES:-<unset>}" \
      "${HIP_VISIBLE_DEVICES:-<unset>}" \
      "${CUDA_VISIBLE_DEVICES:-<unset>}" \
      > "${rank_receipt_dir}/rank-${SLURM_PROCID}.tsv"
  '
}

# A Slurm controller timeout can reject a step before any rank starts. Retry
# this read-only check and discard partial receipts between attempts.
preflight_status=1
for ((preflight_attempt = 1; \
      preflight_attempt <= S0_PREFLIGHT_ATTEMPTS; \
      preflight_attempt++)); do
  rm -f -- "${rank_receipt_dir}"/rank-*.tsv
  if run_rank_preflight; then
    preflight_status=0
    break
  else
    preflight_status=$?
  fi
  if (( preflight_attempt < S0_PREFLIGHT_ATTEMPTS )); then
    echo "[WARN] Rank preflight attempt ${preflight_attempt} failed with status ${preflight_status}; retrying." >&2
    sleep "$((5 * preflight_attempt))"
  fi
done
[[ "${preflight_status}" -eq 0 ]] || \
  die "The rank preflight failed with status ${preflight_status}."
python - "${rank_receipt_dir}" "${WORLD_SIZE_EXPECTED}" \
  "${RANKS_PER_NODE}" "${NUM_NODES}" <<'PY'
from collections import defaultdict
from pathlib import Path
import sys

root = Path(sys.argv[1])
world_size = int(sys.argv[2])
local_world_size = int(sys.argv[3])
node_count = int(sys.argv[4])
receipts = []
for path in root.glob("rank-*.tsv"):
    fields = path.read_text(encoding="utf-8").strip().split("\t")
    if len(fields) != 7:
        raise SystemExit("A rank GPU receipt is invalid")
    rank, local_rank, host, gpu_count, rocr, hip, cuda = fields
    receipts.append(
        (int(rank), int(local_rank), host, int(gpu_count), rocr, hip, cuda)
    )
if sorted(rank for rank, *_ in receipts) != list(range(world_size)):
    raise SystemExit("The rank receipt set is incomplete or duplicated")
by_host = defaultdict(set)
by_host_gpu = defaultdict(set)
by_host_device_counts = defaultdict(set)
for _, local_rank, host, gpu_count, rocr, _, _ in receipts:
    if gpu_count not in {1, local_world_size}:
        raise SystemExit(
            "Each train rank must see one GPU or all local GPUs"
        )
    by_host[host].add(local_rank)
    by_host_gpu[host].add(rocr)
    by_host_device_counts[host].add(gpu_count)
if len(by_host) != node_count:
    raise SystemExit("The rank receipts have the wrong node count")
expected_local = set(range(local_world_size))
if any(local_ranks != expected_local for local_ranks in by_host.values()):
    raise SystemExit("The local rank receipt set is incomplete or duplicated")
if any(len(counts) != 1 for counts in by_host_device_counts.values()):
    raise SystemExit("The visible GPU count differs across local ranks")
for host, counts in by_host_device_counts.items():
    if next(iter(counts)) == 1 and (
        "<unset>" in by_host_gpu[host]
        or len(by_host_gpu[host]) != local_world_size
    ):
        raise SystemExit(
            "The one-GPU rank bindings are incomplete or duplicated"
        )
PY

# Build the canonical LoRA trainer arguments.
train_args=(
  --model_path "${TRAIN_MODEL_PATH}"
  --tokenizer_path "${TOKENIZER_PATH}"
  --dataset_path "${S0_TRAIN_PATH}"
  --validation_dataset_path "${S0_VALIDATION_PATH}"
  --validation_answer_key_path "${S0_VALIDATION_ANSWER_KEY_PATH}"
  --output_dir "${OUTPUT_DIR}"
  --num_train_epochs "${TRAIN_NUM_EPOCHS}"
  --per_device_train_batch_size "${TRAIN_BATCH_SIZE}"
  --gradient_accumulation_steps "${GRAD_ACCUM_STEPS}"
  --learning_rate "${LEARNING_RATE}"
  --lr_scheduler_type "${LR_SCHEDULER_TYPE}"
  --warmup_ratio "${WARMUP_RATIO}"
  --loss_contract "${LOSS_CONTRACT}"
  --weight_decay "${WEIGHT_DECAY}"
  --max_grad_norm "${MAX_GRAD_NORM}"
  --logging_steps "${LOGGING_STEPS}"
  --per_device_eval_batch_size "${EVAL_BATCH_SIZE}"
  --save_strategy "${SAVE_STRATEGY}"
  --max_length "${MAX_LENGTH}"
  --seed "${SEED}"
)
if [[ "${SEGMENT_LOSS_TELEMETRY}" == "1" ]]; then
  train_args+=(--segment_loss_telemetry)
fi
if [[ -n "${DIAGNOSTIC_SNAPSHOT_STEPS}" ]]; then
  train_args+=(--diagnostic_snapshot_steps "${DIAGNOSTIC_SNAPSHOT_STEPS}")
fi
# Start from the validated parent adapter when the contract names one.
if [[ -n "${INIT_ADAPTER_DIR}" ]]; then
  train_args+=(
    --init_adapter_dir "${INIT_ADAPTER_DIR}"
    --init_adapter_sha256 "${INIT_ADAPTER_SHA256}"
    --init_adapter_run_id "${INIT_ADAPTER_RUN_ID}"
  )
fi
# Add the method values.
train_args+=(
  --tp_size "${TP_SIZE}"
  --ep_size "${EP_SIZE}"
  --save_steps "${SAVE_STEPS}"
  --save_total_limit "${SAVE_TOTAL_LIMIT}"
  --eval_strategy "${EVAL_STRATEGY}"
  --lora_r "${LORA_R}"
  --lora_alpha "${LORA_ALPHA}"
  --lora_dropout "${LORA_DROPOUT}"
)
if [[ "${EVAL_ON_START}" == "1" ]]; then
  train_args+=(--eval_on_start)
else
  train_args+=(--no-eval_on_start)
fi
if [[ "${PRESERVE_DATASET_ORDER}" == "1" ]]; then
  train_args+=(--preserve_dataset_order)
else
  train_args+=(--no-preserve_dataset_order)
fi
if [[ "${AUTOGRAD_MULTITHREADING}" == "1" ]]; then
  train_args+=(--autograd-multithreading)
else
  train_args+=(--no-autograd-multithreading)
fi
if [[ "${LOCAL_FILES_ONLY}" == "1" ]]; then
  train_args+=(--local_files_only)
else
  train_args+=(--no-local_files_only)
fi
if [[ "${STRICT_TESTED_STACK}" == "1" ]]; then
  train_args+=(--strict_tested_stack)
else
  train_args+=(--no-strict_tested_stack)
fi
[[ "${BF16}" != "1" ]] || train_args+=(--bf16)

# The S1 generation alarm runs on the extra nodes while training runs. One
# server per alarm node loads the base model once from its verified source
# path, so the alarm nodes skip the burst-buffer stage, and swaps in each
# diagnostic snapshot, then the final adapter. A coordinator on this host scores each step
# and logs the ten generation/* metrics into this run's W&B record. An alarm
# failure never stops training; a missing final report fails the job at the end.
start_generation_alarm() {
  ALARM_DIR="${OUTPUT_DIR}/generation_alarm"
  mkdir -p "${ALARM_DIR}"
  local common=(
    --run-root "${OUTPUT_DIR}" --output "${ALARM_DIR}" --run-id "${S0_RUN_ID}"
    --matrix "${GENERATION_ALARM_MATRIX}"
    --matrix-sha256 "${GENERATION_ALARM_MATRIX_SHA256}"
    --baseline-config-sha256 "${S0_RUN_CONFIG_SHA256}"
    --tokenizer-path "${TOKENIZER_PATH}" --shard-count "${GENERATION_ALARM_NODES}"
  )
  (
    status=0
    srun --nodelist="${ALARM_HOSTS}" --nodes="${GENERATION_ALARM_NODES}" \
      --ntasks="${GENERATION_ALARM_NODES}" --ntasks-per-node=1 \
      --gpus-per-task="${GPUS_PER_NODE}" \
      --cpus-per-task="$((RANKS_PER_NODE * ${SLURM_CPUS_PER_TASK:-7}))" \
      --cpu-bind=none --accel-bind=none --kill-on-bad-exit=1 bash -c '
      set -euo pipefail
      export HF_HOME="${HF_HOME}/alarm" TRITON_CACHE_DIR="${TRITON_CACHE_DIR}/alarm"
      export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
      export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
      mkdir -p "${HF_HOME}" "${TRITON_CACHE_DIR}"
      exec env -u WANDB_API_KEY WANDB_MODE=disabled \
        python "$@" --shard-index "${SLURM_PROCID}"
    ' bash "${ALARM_RUNNER}" serve "${common[@]}" \
      --base-model-path "${MODEL_PATH}" \
      > "${ALARM_DIR}/servers.log" 2>&1 || status=$?
    printf '{"exit_code": %d}\n' "${status}" > "${ALARM_DIR}/servers_exited.json"
  ) &
  python "${ALARM_RUNNER}" coordinate "${common[@]}" --publish-wandb \
    --wandb-entity "${S0_WANDB_ENTITY}" --wandb-project "${WANDB_PROJECT}" \
    > "${ALARM_DIR}/coordinator.log" 2>&1 &
  ALARM_COORDINATOR_PID=$!
  # Let a cancelled job reach the exit hook, which completes the W&B run.
  trap 'exit 143' TERM HUP
  echo "Generation alarm: ${GENERATION_ALARM_NODES} nodes (${ALARM_HOSTS}); logs in ${ALARM_DIR}"
}

# Tell the alarm how training ended and wait for its coordinator. Complete the
# shared W&B run here if the coordinator could not.
finish_generation_alarm() {
  local status="$1"
  local limit="$2"
  local marker="${ALARM_DIR}/training_finished.json"
  local waited=0
  local exit_code=1
  if [[ "${status}" == "complete" ]]; then
    exit_code=0
    printf '{"status": "complete", "final_step": %d}\n' "${TRAIN_TOTAL_STEPS}" > "${marker}.tmp"
  else
    printf '{"status": "failed"}\n' > "${marker}.tmp"
  fi
  mv -f "${marker}.tmp" "${marker}"
  echo "Wait up to ${limit} s for the generation alarm after ${status} training."
  while kill -0 "${ALARM_COORDINATOR_PID}" 2>/dev/null && (( waited < limit )); do
    sleep 30
    waited=$((waited + 30))
  done
  if kill -0 "${ALARM_COORDINATOR_PID}" 2>/dev/null; then
    echo "[WARN] The generation alarm coordinator did not finish; stop it." >&2
    kill "${ALARM_COORDINATOR_PID}" 2>/dev/null || true
  fi
  wait "${ALARM_COORDINATOR_PID}" 2>/dev/null || true
  if [[ ! -f "${ALARM_DIR}/wandb_finalized.json" ]]; then
    timeout --kill-after=60 900 python "${ALARM_RUNNER}" finalize \
      --output "${ALARM_DIR}" --run-id "${S0_RUN_ID}" --exit-code "${exit_code}" \
      --wandb-entity "${S0_WANDB_ENTITY}" --wandb-project "${WANDB_PROJECT}" || \
      echo "[WARN] Could not complete the shared W&B run ${S0_RUN_ID}." >&2
  fi
  ALARM_DIR_DONE="${ALARM_DIR}"
  ALARM_DIR=""
}

# Launch one process for each selected rank.
launch_training() {
  srun --nodelist="${TRAIN_HOSTS}" --nodes="${NUM_NODES}" --ntasks="${WORLD_SIZE_EXPECTED}" \
    --ntasks-per-node="${RANKS_PER_NODE}" --gpus-per-task=1 \
    --cpus-per-task="${SLURM_CPUS_PER_TASK:-7}" --cpu-bind=none \
    --gpu-bind=closest --kill-on-bad-exit=1 bash -c '
    set -euo pipefail
    trainer="$1"
    shift
    export RANK="${SLURM_PROCID}"
    export WORLD_SIZE="${SLURM_NTASKS}"
    export LOCAL_RANK="${SLURM_LOCALID}"
    export LOCAL_WORLD_SIZE="${RANKS_PER_NODE}"
    [[ "${WORLD_SIZE}" == "${WORLD_SIZE_EXPECTED}" ]] || {
      echo "[ERROR] The world rank count changed." >&2
      exit 2
    }
    [[ "${LOCAL_WORLD_SIZE}" == "${RANKS_PER_NODE}" ]] || {
      echo "[ERROR] The local rank count changed." >&2
      exit 2
    }
    export TP_GROUP_INDEX="$((RANK / TP_SIZE))"
    export TP_GROUP_RANK="$((RANK % TP_SIZE))"
    export EP_GROUP_INDEX="${TP_GROUP_INDEX}"
    export EP_GROUP_RANK="${TP_GROUP_RANK}"
    export HF_HOME="${HF_HOME}/rank_${RANK}"
    export HF_DATASETS_CACHE="${HF_HOME}/datasets"
    export TRITON_CACHE_DIR="${TRITON_CACHE_DIR}/rank_${RANK}"
    mkdir -p "${HF_HOME}" "${HF_DATASETS_CACHE}" "${TRITON_CACHE_DIR}"
    if [[ "${RANK}" != "0" ]]; then
      export WANDB_MODE=disabled
    fi
    echo "rank_start rank=${RANK} local_rank=${LOCAL_RANK} host=$(hostname) attempt=${MENTOR_LAUNCH_ATTEMPT}" >&2
    python "${trainer}" "$@"
  ' bash "${TRAINER_PATH}" "${train_args[@]}"
}

if (( GENERATION_ALARM_NODES > 0 )); then
  start_generation_alarm
fi

# Retry once on a new port only before distributed readiness.
echo "Start ${S0_METHOD_ID}."
train_status=1
for launch_attempt in 1 2; do
  export MENTOR_LAUNCH_ATTEMPT="${launch_attempt}"
  if launch_training; then
    train_status=0
    break
  else
    train_status=$?
  fi
  if [[ -e "${MENTOR_DISTRIBUTED_READY_MARKER}" || \
        "${launch_attempt}" -eq 2 ]]; then
    break
  fi
  MASTER_PORT="$((MASTER_PORT + 1))"
  export MASTER_PORT
  echo "[WARN] The distributed start failed before readiness. Retry once on port ${MASTER_PORT}." >&2
done
[[ "${train_status}" -eq 0 ]] || \
  die "The train launch failed with status ${train_status}."

# Require the final model files and the completed exposure receipt.
completed_files=(
  "${OUTPUT_DIR}/adapter_config.json"
  "${OUTPUT_DIR}/adapter_model.safetensors"
  "${OUTPUT_DIR}/tp_adapter_manifest.json"
  "${OUTPUT_DIR}/validation_metrics.jsonl"
  "${RUN_CONTRACT_DIR}/training_exposure.json"
)
for completed in "${completed_files[@]}"; do
  [[ -s "${completed}" ]] || \
    die "The completed output lacks ${completed}."
done

python - "${RUN_CONTRACT_DIR}/training_exposure.json" <<'PY'
import json
from pathlib import Path
import sys

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if payload.get("status") != "complete":
    raise SystemExit("The train exposure receipt is not complete")
PY

if (( GENERATION_ALARM_NODES > 0 )); then
  finish_generation_alarm complete "${GENERATION_ALARM_FINISH_SECONDS}"
  final_alarm="${ALARM_DIR_DONE}/step-$(printf '%06d' "${TRAIN_TOTAL_STEPS}")"
  python - "${final_alarm}" "${TRAIN_TOTAL_STEPS}" "${S0_RUN_ID}" <<'PY' || \
    die "Training completed, but the final generation alarm did not reach W&B. See ${ALARM_DIR_DONE}."
import json
from pathlib import Path
import sys

step_dir, step, run_id = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
report = json.loads((step_dir / "report.json").read_text())
published = json.loads((step_dir / "wandb_status.json").read_text())
if (report.get("step"), report.get("is_final"), report.get("run_id")) != (step, True, run_id):
    raise SystemExit("The final generation alarm report belongs to another step or run")
if published.get("status") != "complete":
    raise SystemExit("The final generation alarm metrics were not logged")
PY
  echo "Final generation alarm logged at step ${TRAIN_TOTAL_STEPS}: ${final_alarm}"
fi
echo "The S0 train run is complete: ${OUTPUT_DIR}"
