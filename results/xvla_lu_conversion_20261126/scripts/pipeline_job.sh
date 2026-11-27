#!/bin/bash -l
# Convert at a given heads-per-base, then distill with X-VLA loss: pipeline_job.sh TAG HEADS_PER_BASE [STEPS]
set -euo pipefail
W=/scratch/shahils/xvla_lu
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
PY=$W/envs/xvla/bin/python
cd $W
(cd $W/lgma && $PY -m pytest -q -p no:cacheprovider tests/test_xvla_conversion.py 2>&1 | tail -1)
echo "[$(date)] convert $1 heads_per_base=$2"
$PY -u scripts/convert.py --record_dir $W/records/baseline --out $W/converted/$1.pt --heads_per_base $2 --max_core_condition 100
echo "[$(date)] distill"
$PY -u scripts/distill.py --converted $W/converted/$1.pt --record_dir $W/records/baseline --out $W/converted/$1_distill_xvla.pt --loss xvla --steps ${3:-4000} --batch_size 16 --grad_steps ${GRAD_STEPS:-0} --bf16
echo "[$(date)] PIPELINE DONE"
