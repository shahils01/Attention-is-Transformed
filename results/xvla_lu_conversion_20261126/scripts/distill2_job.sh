#!/bin/bash -l
# On-policy round: distill2_job.sh INIT_PT OUT_NAME EXTRA_RECORD_DIRS STEPS
set -euo pipefail
W=/scratch/shahils/xvla_lu
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
cd $W
$W/envs/xvla/bin/python -u scripts/distill.py --converted $1 --record_dir $W/records/baseline --extra_record_dirs $3 --out $W/converted/$2.pt --loss xvla --steps $4 --batch_size ${BATCH:-16} --grad_steps ${GRAD_STEPS:-0} --bf16
echo "DISTILL2 JOB DONE"
