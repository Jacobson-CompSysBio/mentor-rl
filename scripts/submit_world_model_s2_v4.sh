#!/bin/bash
# Validate v4 inputs or queue CPU preparation and training with the alarm.
set -euo pipefail
unset USE_TORCH USE_TF USE_FLAX

die() { echo "[ERROR] $*" >&2; exit 2; }
if [[ -n "${S2_EXCLUDE_NODES:-}" ]]; then
  # A leading closing/opening bracket in the class keeps Slurm ranges literal.
  exclude_pattern='^[][A-Za-z0-9_,-]+$'
  [[ "${S2_EXCLUDE_NODES}" =~ ${exclude_pattern} ]] || die "S2_EXCLUDE_NODES contains invalid host-list characters."
fi
usage() {
  echo "Usage: scripts/submit_world_model_s2_v4.sh [--check|--prepare|--submit|--submit-pipeline] [--config CONFIG] [--resume CHECKPOINT] [--resume-submission RECEIPT]"
}
mode=--check
resume_checkpoint=""
resume_submission=""
if [[ $# -gt 0 && "$1" =~ ^--(check|prepare|submit|submit-pipeline)$ ]]; then
  mode="$1"
  shift
fi
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      [[ $# -ge 2 ]] || { usage >&2; exit 2; }
      export RUN_CONFIG="$2"
      ;;
    --resume)
      [[ $# -ge 2 && -z "${resume_checkpoint}" ]] || { usage >&2; exit 2; }
      resume_checkpoint="$2"
      ;;
    --resume-submission)
      [[ $# -ge 2 && -z "${resume_submission}" && "${mode}" =~ ^--submit(-pipeline)?$ ]] || { usage >&2; exit 2; }
      resume_submission="$2"
      ;;
    *) usage >&2; exit 2 ;;
  esac
  shift 2
done
[[ "${mode}" != --prepare || -z "${resume_checkpoint}" ]] || die "Prepare does not resume training."
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
export RUN_CONFIG="${RUN_CONFIG:-config/world_model_s2_120b_training_v4_184n.json}"
export S2_PYTHON="${S2_PYTHON:-/lustre/orion/syb111/world-shared/environments/pytorch-rocm/bin/python}"
export EXPECTED_RUN_CONFIG_SHA256="$(sha256sum "${RUN_CONFIG}" | awk '{print $1}')"
mapfile -t config_paths < <("${S2_PYTHON}" - "${RUN_CONFIG}" <<'PYCONFIG'
import json
from pathlib import Path
import sys
config=json.loads(Path(sys.argv[1]).read_text())
print(config.get('evaluation_config','config/world_model_s2_120b_test_v4_512n.json'))
print(config.get('evaluation_backend','native'))
cache=config.get('data_preparation',{}).get('cache_root','data/world_model_v4/cache/'+config['training_id'].removeprefix('world_model_').replace('_120b_','_'))
print(str(Path(cache)/'preparation/data_preparation.json'))
print(str(Path(config['method']['output_root'])/'slurm-1'))
PYCONFIG
)
[[ "${#config_paths[@]}" == 4 ]] || die "The selected configuration paths are incomplete."
export S2_EVAL_RUN_CONFIG="${config_paths[0]}"
evaluation_backend="${config_paths[1]}"
preparation_receipt="${config_paths[2]}"
export EXPECTED_EVAL_CONFIG_SHA256="$(sha256sum "${S2_EVAL_RUN_CONFIG}" | awk '{print $1}')"
export S2_RESUME_CHECKPOINT="${resume_checkpoint}"
CONTRACT_ONLY=1 PREPARE_DATA_ONLY=0 bash world_model_s2_v4.slurm
# This checks public metadata and pins, without opening evaluator or checkpoint bodies.
if [[ "${evaluation_backend}" != comparison ]]; then
  "${S2_PYTHON}" scripts/validate_world_model_s2_eval_contract_v4.py \
  "${REPO_ROOT}" "${S2_EVAL_RUN_CONFIG}" oss120b-plain-base-tokenizer-lora-r32 \
  "${config_paths[3]}" \
  --prepare-only > /dev/null
fi
if [[ "${mode}" == --check ]]; then
  echo "CPU contract checks passed. No job submitted."
  echo "Prepare: bash scripts/submit_world_model_s2_v4.sh --prepare"
  echo "Submit:  bash scripts/submit_world_model_s2_v4.sh --submit"
  echo "Queue check, prepare, and training with alarm: bash scripts/submit_world_model_s2_v4.sh --submit-pipeline"
  exit 0
fi
if [[ "${mode}" == --prepare ]]; then
  CONTRACT_ONLY=0 PREPARE_DATA_ONLY=1 bash world_model_s2_v4.slurm
  exit 0
fi
# Load the established repository credentials without printing their values.
if [[ -z "${WANDB_API_KEY:-}" && -f .env ]]; then
  set -a
  source .env
  set +a
fi
[[ -n "${WANDB_API_KEY:-}" ]] || \
  die "Export WANDB_API_KEY before submitting the training pipeline."

if [[ "${mode}" == --submit ]]; then
  [[ -s "${preparation_receipt}" ]] || \
    die "Run --prepare first, or use --submit-pipeline to schedule CPU preparation."
  "${S2_PYTHON}" - "${preparation_receipt}" "${EXPECTED_RUN_CONFIG_SHA256}" <<'PYCACHE'
import json
from pathlib import Path
import sys
receipt=json.loads(Path(sys.argv[1]).read_text())
if (receipt.get('status')!='complete' or receipt.get('run_config_sha256')!=sys.argv[2]
        or not receipt.get('cache_files') or any(not Path(p).is_file() for p in receipt['cache_files'])):
    raise SystemExit('Prepared S2 cache is stale or incomplete; run --prepare again')
PYCACHE
fi
mkdir -p logs
# Preserve exactly the queued config/code bytes; the job also verifies their pins.
receipt_dir="$("${S2_PYTHON}" - "${REPO_ROOT}" "${RUN_CONFIG}" "${EXPECTED_RUN_CONFIG_SHA256}" "${resume_checkpoint}" "${mode}" "${resume_submission}" "${S2_EVAL_RUN_CONFIG}" "${EXPECTED_EVAL_CONFIG_SHA256}" <<'PY'
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
root=Path(sys.argv[1])
config_path=Path(sys.argv[2])
config=json.loads((root/config_path).read_text())
eval_config_path=Path(sys.argv[7])
eval_config=json.loads((root/eval_config_path).read_text())
receipt_root=root/config.get('submission',{}).get('receipts_root','data/world_model_v4/launch_reports/'+Path(config['method']['output_root']).parent.name)
if sys.argv[6]:
    previous=Path(sys.argv[6]).resolve()
    if (previous.name!='preparation.json'
            or previous.parent.parent!=receipt_root):
        raise SystemExit('Resume must name a submission preparation receipt for this config')
    receipt=json.loads(previous.read_text())
    if (receipt.get('run_config_sha256')!=sys.argv[3]
            or receipt.get('submission_mode')!=sys.argv[5]
            or receipt.get('resume_checkpoint')!=(sys.argv[4] or None)
            or receipt.get('evaluation_config')!={'path':sys.argv[7],'sha256':sys.argv[8]}
            or receipt.get('excluded_nodes')!=(os.environ.get('S2_EXCLUDE_NODES') or None)):
        raise SystemExit('Existing submission identity differs from this request')
    print(previous.parent)
    raise SystemExit(0)
stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
directory=receipt_root/f'prepared-{stamp}-{os.getpid()}'
directory.mkdir(parents=True,exist_ok=False)
entries=config['implementation_files']+eval_config['implementation_files']
files=[config_path,eval_config_path]+[Path(item['path']) for item in entries]
expected={item['path']:item['sha256'] for item in entries}
expected[str(config_path)]=sys.argv[3]
expected[str(eval_config_path)]=sys.argv[8]
active_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
source_commit=os.environ.get('S2_SOURCE_GIT_COMMIT',active_head)
source_commit=subprocess.check_output(['git','rev-parse','--verify',source_commit+'^{commit}'],cwd=root,text=True).strip()
copies=[]
for relative in dict.fromkeys(files):
    if relative.is_absolute() or '..' in relative.parts:
        raise SystemExit('A snapshot input leaves the repository')
    source=root/relative
    target=directory/'sources'/relative
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source,target)
    digest=hashlib.sha256(target.read_bytes()).hexdigest()
    if hashlib.sha256(source.read_bytes()).hexdigest()!=digest:
        raise SystemExit('An input changed while preparing submission')
    if str(relative) in expected and digest!=expected[str(relative)]:
        raise SystemExit('An implementation input differs from its config pin')
    committed=subprocess.check_output(['git','show',source_commit+':'+str(relative)],cwd=root)
    if hashlib.sha256(committed).hexdigest()!=digest:
        raise SystemExit('Pinned launch input is not preserved in its source commit: '+str(relative))
    copies.append({'path':str(relative),'sha256':digest,'snapshot':str(target.relative_to(directory))})
if copies[0]['sha256']!=sys.argv[3]:
    raise SystemExit('The config changed while preparing submission')
receipt={'schema_version':'mentor-rl-s2-submission-preparation-v1','created_utc':stamp,'run_config_sha256':sys.argv[3],'nodes':216,'training_nodes':184,'alarm_nodes':32,'ranks_per_node':8,'world_size':1472,'partition':'batch','walltime':'12:00:00','resume_checkpoint':sys.argv[4] or None,'files':copies,'submission_mode':sys.argv[5],'jobs':[],'submitted':False}
receipt['evaluation_config']={'path':sys.argv[7],'sha256':sys.argv[8]}
receipt['source_git_commit']=source_commit
receipt['active_git_head_at_submission']=active_head
receipt['excluded_nodes']=os.environ.get('S2_EXCLUDE_NODES') or None
(directory/'preparation.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(directory)
PY
)"
export S2_SUBMISSION_RECEIPT="${receipt_dir}/preparation.json"
echo "S2 submission receipt: ${S2_SUBMISSION_RECEIPT}"
# Serialize attempts against the same receipt, including partial resubmissions.
exec {submission_lock_fd}>"${receipt_dir}/.submit.lock"
flock -n "${submission_lock_fd}" || die "This submission receipt is already in use."
# A submitted allocation must train even when the caller used a CPU-only mode.
export CONTRACT_ONLY=0 PREPARE_DATA_ONLY=0

queue_job() {
  local response
  local exclusion_args=()
  [[ -z "${S2_EXCLUDE_NODES:-}" ]] || exclusion_args=(--exclude="${S2_EXCLUDE_NODES}")
  response="$(sbatch --parsable --export=ALL "${exclusion_args[@]}" "$@")" || return
  [[ "${response}" =~ ^[0-9]+(\;[A-Za-z0-9_.-]+)?$ ]] || die "Unexpected sbatch response: ${response}"
  printf '%s\n' "${response%%;*}"
}

record_job() {
  "${S2_PYTHON}" - "${S2_SUBMISSION_RECEIPT}" "$1" "$2" "${3:-}" <<'PY'
import json
import os
from pathlib import Path
import sys
path=Path(sys.argv[1])
data=json.loads(path.read_text())
if data.get('pending_job') != {'role':sys.argv[2], 'dependency':sys.argv[4] or None}:
    raise SystemExit('The pending submission intent differs from the scheduler response')
data['jobs'].append({'role':sys.argv[2],'job_id':sys.argv[3],'dependency':sys.argv[4] or None})
data.pop('pending_job')
data['submitted']=True
if sys.argv[2]=='train':
    data['job_id']=sys.argv[3]
temporary=path.with_suffix('.json.tmp')
with temporary.open('w') as handle:
    handle.write(json.dumps(data,indent=2)+'\n')
    handle.flush()
    os.fsync(handle.fileno())
temporary.replace(path)
PY
}

queue_role() {
  local role="$1" dependency="$2" existing job
  shift 2
  existing="$("${S2_PYTHON}" - "${S2_SUBMISSION_RECEIPT}" "${role}" "${dependency}" <<'PY'
import json
import os
from pathlib import Path
import sys
path=Path(sys.argv[1])
receipt=json.loads(path.read_text())
if receipt.get('pending_job'):
    raise SystemExit('An earlier submission has an unresolved scheduler response. Reconcile the receipt with Slurm before retrying; no duplicate job was queued.')
matches=[job for job in receipt['jobs'] if job['role']==sys.argv[2]]
if len(matches)>1:
    raise SystemExit('Submission receipt repeats a job role')
if matches:
    job=matches[0]
    if job['dependency']!=(sys.argv[3] or None) or not str(job['job_id']).isdigit():
        raise SystemExit('Existing submission dependency or job identity changed')
    print(job['job_id'])
else:
    # Persist intent before contacting Slurm. An interruption after acceptance
    # must never turn a resume into a second allocation for the same role.
    receipt['pending_job']={'role':sys.argv[2], 'dependency':sys.argv[3] or None}
    temporary=path.with_suffix('.json.tmp')
    with temporary.open('w') as handle:
        handle.write(json.dumps(receipt,indent=2)+'\n')
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
PY
)" || return
  if [[ -n "${existing}" ]]; then
    printf '%s\n' "${existing}"
    return
  fi
  job="$(queue_job "$@")" || {
    echo "[ERROR] Submission response is unresolved; retained the pending role in ${S2_SUBMISSION_RECEIPT}. Reconcile with Slurm before retrying." >&2
    return 1
  }
  record_job "${role}" "${job}" "${dependency}" || return
  printf '%s\n' "${job}"
}

training_dependency=()
training_dependency_value=""
if [[ "${mode}" == --submit-pipeline ]]; then
  # The check job validates large inputs; preparation runs only after it passes.
  check_job="$(queue_role check "" world_model_s2_v4_check.slurm)"
  prepare_job="$(queue_role prepare "afterok:${check_job}" --dependency="afterok:${check_job}" --kill-on-invalid-dep=yes world_model_s2_v4_prepare.slurm)"
  training_dependency_value="afterok:${prepare_job}"
  training_dependency=(--dependency="${training_dependency_value}" --kill-on-invalid-dep=yes)
  echo "Queued S2 check ${check_job} and CPU preparation ${prepare_job}."
fi
job_id="$(queue_role train "${training_dependency_value}" "${training_dependency[@]}" --nodes=216 --ntasks=1728 \
  --ntasks-per-node=8 --gpus-per-node=8 --partition=batch --time=12:00:00 \
  world_model_s2_v4.slurm)"
printf '%s\n' "${job_id}" > "${receipt_dir}/job_id.txt"
echo "Queued S2 training + validation alarm job ${job_id}; config: ${RUN_CONFIG}; receipt: ${receipt_dir}"
echo "Final test evaluation is a separate step: world_model_s2_v4_eval.slurm. No test job was submitted."
