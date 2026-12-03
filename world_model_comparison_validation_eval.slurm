#!/bin/bash
# Score one comparison export on a validation or gated test panel in a single
# allocation. Each replica (NODES_PER_REPLICA nodes, 8 ranks per node) runs as
# its own concurrent srun step on a slice of the panel; the complete panel is
# scored after every step exits. Unlike the pipeline's evaluate/merge actions,
# a passing gate here does not submit another evaluation or training stage.
# TRAINING_DIR resolves the completed run's validation-selected export at job
# start, allowing evaluation to be queued with afterok:TRAIN_JOB. For sealed
# tests set SPLIT=test, EVALUATED_STAGE, and the current checkpoint stage's
# VALIDATION_REPORT; its export-bound gate is checked before starting replicas.
#
# GPT-OSS (one node per replica, the production plan's 64 replicas):
#   sbatch -N64 -t 2:00:00 --job-name=cmp_oss120b-s0-full_validation \
#     --export=ALL,METHOD_ID=oss120b-s0-full,EXPORT_DIR=/abs/export,OUTPUT_DIR=/abs/validation-s0 \
#     world_model_comparison_validation_eval.slurm
# Inkling uses NODES_PER_REPLICA=16.
#SBATCH -A SYB114
#SBATCH -p batch
#SBATCH -C nvme
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source scripts/check_comparison_nodes.sh
if [[ -f .env ]]; then
  set -a
  source .env
  set +a
fi
module load PrgEnv-gnu/8.6.0 rocm/6.3.1 craype-accel-amd-gfx90a gcc/12.2.0
export COMPARISON_PYTHON=/lustre/orion/syb111/proj-shared/Personal/krusepi/environments/mentor-hf-moe/bin/python
export ROCM_PATH=/opt/rocm-6.3.1 ROCM_HOME=/opt/rocm-6.3.1 PYTORCH_ROCM_ARCH=gfx90a
export HSA_XNACK=0 DS_ACCELERATOR=cuda
export AWS_OFI_RCCL_ROOT=/lustre/orion/syb111/proj-shared/Personal/krusepi/packages/aws-ofi-rccl
export LD_LIBRARY_PATH="${AWS_OFI_RCCL_ROOT}/lib:${ROCM_PATH}/lib:${LD_LIBRARY_PATH:-}"
export FI_PROVIDER=cxi FI_MR_CACHE_MONITOR=kdreg2 FI_CXI_DEFAULT_CQ_SIZE=131072 FI_CXI_DEFAULT_TX_SIZE=2048 FI_CXI_RX_MATCH_MODE=hybrid
export NCCL_NET_GDR_LEVEL=3 NCCL_CROSS_NIC=1 NCCL_OFI_USE_NICLIST=hsn0
export NCCL_SOCKET_IFNAME=hsn0 GLOO_SOCKET_IFNAME=hsn0 NCCL_SOCKET_FAMILY=AF_INET GLOO_SOCKET_FAMILY=AF_INET
export NCCL_DEBUG=WARN TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-7}" MAX_JOBS=1
export TORCH_EXTENSIONS_DIR="/mnt/bb/${USER}/mentor-zero3-extensions"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
unset USE_TORCH USE_TF USE_FLAX RANK WORLD_SIZE LOCAL_RANK WANDB_SERVICE WANDB_SERVICE_TRANSPORT
ulimit -c 0

stage="${STAGE:-s0}"
split="${SPLIT:-validation}"
evaluated_stage="${EVALUATED_STAGE:-${stage}}"
case "${stage}:${evaluated_stage}:${split}" in
  s[012]:s[012]:validation|s[012]:s[012]:test) ;;
  *) echo "Expected supported STAGE, EVALUATED_STAGE, and SPLIT" >&2; exit 2 ;;
esac
export RUN_CONFIG="${RUN_CONFIG:-config/world_model_${stage}_model_comparison.json}"
if [[ -n "${MATRIX_SHA256:-}" ]]; then
  [[ "$(sha256sum "${RUN_CONFIG}" | awk '{print $1}')" == "${MATRIX_SHA256}" ]] || { echo "The queued evaluation matrix changed" >&2; exit 2; }
fi
# Resolve only metadata here. Each inference replica subsequently verifies the
# complete export inventory and hashes before constructing its model.
EXPORT_DIR="$("${COMPARISON_PYTHON}" - "${TRAINING_DIR:-}" "${EXPORT_DIR:-}" \
  "${stage}" "${METHOD_ID:?}" "${split}" "${VALIDATION_REPORT:-}" <<'PY'
import json
import os
from pathlib import Path
import sys
from scripts.world_model_comparison_pipeline import completed_training_export, verify_plan, stage_config, stage_method
from scripts.world_model_comparison_handoff import _validate_gate
from scripts.world_model_s0_comparison import file_sha256

training, explicit, stage, method, split, report = sys.argv[1:]
plan_path, plan_sha = os.environ.get('COMPARISON_PLAN'), os.environ.get('COMPARISON_PLAN_SHA256')
if plan_path or plan_sha:
    if not plan_path or not plan_sha:
        raise ValueError('Evaluation source plan requires both path and SHA256')
    plan = verify_plan(Path(plan_path), plan_sha)
    arm = os.environ.get('COMPARISON_ARM')
    matrix = stage_config(plan, stage)
    if (arm not in plan['arms'] or stage_method(arm, stage) != method
            or os.environ.get('COMPARISON_STAGE') != stage
            or os.environ.get('COMPARISON_SPLIT') != split
            or os.environ.get('COMPARISON_EVALUATED_STAGE') != os.environ.get('EVALUATED_STAGE', stage)
            or Path(os.environ['RUN_CONFIG']).resolve() != matrix.resolve()
            or os.environ.get('MATRIX_SHA256') != file_sha256(matrix)):
        raise ValueError('Evaluation allocation differs from its pinned source plan')
if training:
    export = completed_training_export(training, stage, method)
    if explicit and Path(explicit).resolve() != export:
        raise ValueError("Explicit export differs from the completed run's selected checkpoint")
elif explicit:
    export = Path(explicit).resolve()
else:
    raise ValueError("Set TRAINING_DIR or EXPORT_DIR")
if split == "test":
    if not report:
        raise ValueError("Sealed test evaluation requires VALIDATION_REPORT")
    receipt = export / "comparison_export.json"
    identity = json.loads(receipt.read_text())
    if identity.get("stage") != stage or identity.get("method_id") != method:
        raise ValueError("Test export differs from the requested checkpoint stage or method")
    _validate_gate(Path(report), identity, file_sha256(receipt))
print(export)
PY
)"
per_replica="${NODES_PER_REPLICA:-1}"
mapfile -t nodes < <(scontrol show hostnames "${SLURM_JOB_NODELIST}")
(( ${#nodes[@]} % per_replica == 0 )) || { echo "Node count must be a multiple of NODES_PER_REPLICA" >&2; exit 2; }
# REPLICAS and REPLICA_LIST rerun chosen shards of an existing layout (say,
# one replica whose node failed) on a smaller allocation; the layout is part of
# each shard's identity, so REPLICAS must match it. By default every node runs.
replicas="${REPLICAS:-$(( ${#nodes[@]} / per_replica ))}"
if [[ -n "${REPLICA_LIST:-}" ]]; then
  IFS=, read -ra selected <<< "${REPLICA_LIST}"
else
  mapfile -t selected < <(seq 0 $(( replicas - 1 )))
fi
for replica in "${selected[@]}"; do
  [[ "${replica}" =~ ^[0-9]+$ ]] && (( replica < replicas )) || { echo "Replica ${replica} is outside 0..$(( replicas - 1 ))" >&2; exit 2; }
done
(( ${#selected[@]} * per_replica <= ${#nodes[@]} )) || { echo "Too few nodes for ${#selected[@]} replicas" >&2; exit 2; }
arguments=(--config "${RUN_CONFIG}" --method-id "${METHOD_ID:?}"
           --export-dir "${EXPORT_DIR}" --evaluated-stage "${evaluated_stage}" --split "${split}"
           --output-dir "${OUTPUT_DIR:?}" --replicas "${replicas}")
[[ "${split}" != test ]] || arguments+=(--validation-report "${VALIDATION_REPORT}")
# SAMPLE_ROWS/SAMPLE_SEED score a stratified sample of a sealed test panel.
[[ -z "${SAMPLE_ROWS:-}" ]] || arguments+=(--sample-rows "${SAMPLE_ROWS}" --sample-seed "${SAMPLE_SEED:-0}")
mkdir -p "${OUTPUT_DIR}"

# One concurrent step per replica. Each step rendezvouses on its own first
# node and port; a failed step ends only that replica (KillOnBadExit is per step).
pids=()
for index in "${!selected[@]}"; do
  replica="${selected[${index}]}"
  slice=("${nodes[@]:$(( index * per_replica )):${per_replica}}")
  log="logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}-replica-$(printf %04d "${replica}").log"
  MASTER_ADDR="${slice[0]}" MASTER_PORT="$(( 20000 + (SLURM_JOB_ID % 200) * 100 + replica ))" \
    srun --exclusive --kill-on-bad-exit=1 --nodes="${per_replica}" --ntasks="$(( 8 * per_replica ))" \
      --ntasks-per-node=8 --gpus-per-node=8 --cpus-per-task="${SLURM_CPUS_PER_TASK:-7}" \
      --nodelist="$(IFS=,; echo "${slice[*]}")" --cpu-bind=cores --gpu-bind=none --accel-bind=none \
      "${COMPARISON_PYTHON}" scripts/world_model_comparison_runtime.py -- \
      "${COMPARISON_PYTHON}" scripts/run_world_model_comparison_eval.py "${arguments[@]}" \
      --replica "${replica}" --run-seconds "${RUN_SECONDS:-5400}" > "${log}" 2>&1 &
  pids+=($!)
done
failed=0
for index in "${!pids[@]}"; do
  wait "${pids[$index]}" || { echo "Replica ${selected[$index]} exited with status $?" >&2; failed=1; }
done

# Scores the panel when every shard is complete; otherwise merge_status.json
# lists the replicas to rerun (completed rows resume from their shards).
"${COMPARISON_PYTHON}" scripts/run_world_model_comparison_eval.py "${arguments[@]}" --merge
cat "${OUTPUT_DIR}/merge_status.json"

# A complete panel's headline scores join the training run's W&B record under
# final_eval/<stage>_<split>/. W&B being unreachable does not fail the
# evaluation, so jobs queued afterok on it still start; rerun the publisher by
# hand then. PUBLISH_FINAL_EVAL=0 skips it (tiny or diagnostic runs).
# Compute nodes reach W&B only through the OLCF proxy; without it the client
# retries a ConnectTimeout until the walltime, so the publish is also bounded.
if [[ "${PUBLISH_FINAL_EVAL:-1}" == 1 && -f "${OUTPUT_DIR}/metrics.json" ]] \
   && grep -q '"complete": true' "${OUTPUT_DIR}/merge_status.json"; then
  export http_proxy="${http_proxy:-${HTTP_PROXY:-http://proxy.ccs.ornl.gov:3128}}"
  export https_proxy="${https_proxy:-${HTTPS_PROXY:-${http_proxy}}}"
  export HTTP_PROXY="${http_proxy}" HTTPS_PROXY="${https_proxy}"
  export no_proxy="${no_proxy:-${NO_PROXY:-localhost,127.0.0.1,::1}}"
  export NO_PROXY="${no_proxy}"
  timeout --kill-after=60 "${FINAL_EVAL_PUBLISH_TIMEOUT:-900}" \
    env -u WANDB_MODE "${COMPARISON_PYTHON}" scripts/publish_comparison_final_eval.py \
    --metrics "${OUTPUT_DIR}/metrics.json" --export-dir "${EXPORT_DIR}" \
    || echo "W&B final-eval publish failed; rerun scripts/publish_comparison_final_eval.py" >&2
fi
exit "${failed}"
