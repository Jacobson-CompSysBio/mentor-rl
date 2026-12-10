#!/bin/bash
# Frozen curriculum: disjoint training/alarm steps, then validated continuation.
#SBATCH -A SYB114
#SBATCH -p batch
#SBATCH -C nvme
#SBATCH --cpus-per-task=7
#SBATCH -o logs/%x-%A_%a.out
#SBATCH -e logs/%x-%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source scripts/check_comparison_nodes.sh
if [[ -f .env ]]; then
  set -a
  source .env
  set +a
fi
unset WANDB_SERVICE WANDB_SERVICE_TRANSPORT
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
# RCCL 2.21.5 + aws-ofi-rccl returns wrong data from LL/LL128 collectives over the
# 184-rank DP groups (diagnostics/s2_v6_lora_tp_divergence); only Simple is exact.
export NCCL_PROTO="${NCCL_PROTO:-Simple}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-7}" MAX_JOBS=1
export TORCH_EXTENSIONS_DIR="/mnt/bb/${USER}/mentor-zero3-extensions"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export WANDB_MODE="${WANDB_MODE:-online}"
export http_proxy="${http_proxy:-${HTTP_PROXY:-http://proxy.ccs.ornl.gov:3128}}"
export https_proxy="${https_proxy:-${HTTPS_PROXY:-${http_proxy}}}"
export HTTP_PROXY="${http_proxy}" HTTPS_PROXY="${https_proxy}"
export no_proxy="${no_proxy:-${NO_PROXY:-localhost,127.0.0.1,::1}}"
export NO_PROXY="${no_proxy}"
unset USE_TORCH USE_TF USE_FLAX RANK WORLD_SIZE LOCAL_RANK
export MASTER_ADDR
MASTER_ADDR="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
export MASTER_PORT="$((20000 + SLURM_JOB_ID % 20000))"
ulimit -c 0
# If the trainer cannot reach W&B when it starts, it trains on an offline W&B
# run instead of exiting (scripts/wandb_offline_fallback/sitecustomize.py), and
# the saved metrics are published after the training step below. A W&B that
# answers but is slow gets 10 minutes to start the run instead of the default 90 s.
export WANDB_OFFLINE_FALLBACK="${WANDB_OFFLINE_FALLBACK:-1}"
export WANDB_INIT_TIMEOUT="${WANDB_INIT_TIMEOUT:-600}"
export PYTHONPATH="${SLURM_SUBMIT_DIR}/scripts/wandb_offline_fallback${PYTHONPATH:+:${PYTHONPATH}}"
status=0
"${COMPARISON_PYTHON}" scripts/world_model_comparison_runtime.py -- \
  "${COMPARISON_PYTHON}" scripts/world_model_comparison_pipeline.py \
  --plan "${COMPARISON_PLAN:?}" --arm "${COMPARISON_ARM:?}" \
  --expected-plan-sha256 "${COMPARISON_PLAN_SHA256:?}" \
  --stage "${COMPARISON_STAGE:?}" --action "${COMPARISON_ACTION:?}" || status=$?
if [[ "${COMPARISON_ACTION}" == train ]]; then
  training_dir="$("${COMPARISON_PYTHON}" -c 'import json, sys; plan = json.load(open(sys.argv[1])); print("/".join([plan["output_root"], *sys.argv[2:], "training"]))' \
    "${COMPARISON_PLAN}" "${COMPARISON_ARM}" "${COMPARISON_STAGE}")"
  timeout --kill-after=60 "${OFFLINE_SYNC_TIMEOUT:-900}" \
    "${COMPARISON_PYTHON}" scripts/sync_offline_training_metrics.py --training-dir "${training_dir}" \
    || echo "Offline W&B sync failed; rerun scripts/sync_offline_training_metrics.py --training-dir ${training_dir}" >&2
fi
exit "${status}"
