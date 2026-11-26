#!/bin/bash -l
# distill_job.sh OUT_NAME LOSS STEPS
set -euo pipefail
W=/scratch/shahils/xvla_lu
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
cd $W
$W/envs/xvla/bin/python -u scripts/distill.py --converted $W/converted/lu_h4_k100.pt --record_dir $W/records/baseline --out $W/converted/$1.pt --loss $2 --steps $3 --batch_size ${BATCH:-16} --grad_steps ${GRAD_STEPS:-0} --bf16
echo "DISTILL JOB DONE"
