#!/usr/bin/env bash
# Packaged in immutable source/launch. Resumes only this exact LU GT-MHA experiment.
set -euo pipefail
SOURCE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
TASK=/scratch/shahils/lgma_jobs/fineweb_1p3b_gt_mha_lu_20b_h200x4_20261129
RUN=/scratch/shahils/lgma_runs/fineweb_1p3b_gt_mha_lu_c4_seed0_h200x4_20b_20261129
PYTHON=/scratch/shahils/.venvs/fineweb-pretrain-20261106/bin/python
CONFIG=${SOURCE}/config/gt_mha_lu_seed0.json
PREFLIGHT=${TASK}/preflight/$(basename -- "${SOURCE}")
export PYTHONPATH="${SOURCE}/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false WANDB_MODE=online
unset PYTHONHOME
cd "${SOURCE}"
"${PYTHON}" launch/verify_launch.py --source "${SOURCE}" --task "${TASK}" --gpu
mkdir -p "${PREFLIGHT}"
# Never use a disposable preflight checkpoint as the production initialization.
if [[ ! -f "${PREFLIGHT}/preflight_result.json" ]]; then
  "${PYTHON}" launch/gpu_validate.py --output "${TASK}/gpu_correctness_$(basename -- "${SOURCE}").json"
  "${PYTHON}" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 \
    experiments/pretrain_fineweb.py --config "${CONFIG}" --mode preflight --output-dir "${PREFLIGHT}"
fi
"${PYTHON}" - "${PREFLIGHT}/preflight_result.json" "${CONFIG}" <<'PY'
import json,sys
from pathlib import Path
from experiments.pretrain_fineweb import load_config
receipt=json.loads(Path(sys.argv[1]).read_text())
assert receipt['success'] and receipt['world_size']==4
assert receipt['identity']['config']==load_config(sys.argv[2])
assert receipt['completed_updates']==5 and receipt['consumed_targets']==5*524288
assert receipt['targets_per_second']>0
print(json.dumps({'stage':'gpu_preflight_passed','targets_per_second':receipt['targets_per_second'],
                  'peak_memory_GiB':receipt['peak_memory_allocated_bytes']/2**30}),flush=True)
PY
# A preflight-only allocation (PREFLIGHT_ONLY=1) stops here and never starts production.
if [[ "${PREFLIGHT_ONLY:-0}" == 1 ]]; then exit 0; fi
if [[ -f "${RUN}/COMPLETED_20B.json" ]]; then
  "${PYTHON}" launch/check_run_status.py --run "${RUN}" --require-complete
  exit 0
fi
resume_args=()
if [[ -f "${RUN}/checkpoints/latest.json" ]]; then resume_args=(--resume latest); fi
# The trainer requires an empty output directory for its fresh initialization.
mkdir -p "$(dirname -- "${RUN}")"
STOP_FILE=${TASK}/stop_${SLURM_JOB_ID}.requested
rm -f -- "${STOP_FILE}"
request_checkpoint() { touch "${STOP_FILE}"; }
trap request_checkpoint USR1
export GT_MHA_LAUNCH_ID=$("${PYTHON}" -c 'import uuid;print(uuid.uuid4())')
remaining_seconds=$("${PYTHON}" - "$SECONDS" <<'PY'
import os,sys,time
end=os.environ.get('SLURM_JOB_END_TIME','')
remaining=int(end)-int(time.time())-900 if end.isdigit() else 259200-int(sys.argv[1])-900
if remaining<300: raise SystemExit('Too little allocation remains after preflight')
print(remaining)
PY
)
"${PYTHON}" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 \
  experiments/pretrain_fineweb.py --config "${CONFIG}" --mode train --output-dir "${RUN}" \
  --max-updates 38147 --deadline-seconds "${remaining_seconds}" --stop-request-file "${STOP_FILE}" \
  --wandb-project lgma-fineweb-edu --wandb-entity i2rLAB \
  --wandb-name fineweb_1p3b_gt_mha_lu_c4_seed0_h200x4_20b_20261129 "${resume_args[@]}" &
TRAIN_PID=$!
status=0
while true; do
  set +e
  wait "${TRAIN_PID}"
  status=$?
  set -e
  if kill -0 "${TRAIN_PID}" 2>/dev/null; then continue; fi
  break
done
trap - USR1
# Require an allocation-specific committed receipt, not torchrun's exit code.
if "${PYTHON}" launch/check_run_status.py --run "${RUN}" --require-complete; then exit 0; fi
if "${PYTHON}" launch/check_run_status.py --run "${RUN}" --require-checkpointed-stop; then
  # Palmetto currently disallows user scontrol modifications, including requeue.
  # Queue a successor only after the synchronized stop checkpoint is committed.
  successor=$(sbatch --parsable --dependency="afterany:${SLURM_JOB_ID}" "${TASK}/train.slurm")
  "${PYTHON}" - "${TASK}" "${SLURM_JOB_ID}" "${successor}" "${GT_MHA_LAUNCH_ID}" <<'PY'
import json,sys
from pathlib import Path
task=Path(sys.argv[1]); path=task/'continuations'/('after_'+sys.argv[2]+'_'+sys.argv[4]+'.json')
path.parent.mkdir(exist_ok=True)
path.write_text(json.dumps({'parent_job_id':sys.argv[2],'successor_job_id':sys.argv[3],
                           'parent_launch_id':sys.argv[4],'reason':'authenticated_checkpointed_stop'},indent=2)+'\n')
print('Checkpoint continuation submitted as job '+sys.argv[3],flush=True)
PY
  exit 0
fi
if [[ "${status}" == 0 ]]; then status=2; fi
exit "${status}"
