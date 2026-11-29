#!/bin/bash -l
# RoboTwin pilot: convert X-VLA-RoboTwin2 to LU, then distill with X-VLA loss on the original model's
# recorded RoboTwin Easy observations. Usage: rt2_pipeline_job.sh TAG HEADS_PER_BASE [STEPS]
set -euo pipefail
W=/scratch/shahils/xvla_lu; R=/scratch/shahils/vla_research
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
PY=$W/envs/xvla/bin/python
MODEL=$R/checkpoints/X-VLA-RoboTwin2
REC=$W/records/robotwin_easy
cd $W
# Read-only view of the original model's Easy recordings (four eval runs), one flat shard list.
if [ ! -d $REC ]; then
  mkdir -p $REC
  for d in $R/records/xvla_rt2_demo_clean_ep20_*; do
    for f in $d/shard_*.pt; do ln -s $f $REC/shard_$(basename $d | sed 's/.*_//')_$(basename $f .pt | sed 's/shard_//').pt; done
  done
fi
echo "$(ls $REC | wc -l) record shards"
(cd $W/lgma && $PY -m pytest -q -p no:cacheprovider tests/test_xvla_conversion.py 2>&1 | tail -1)
echo "[$(date)] convert $1 heads_per_base=$2"
$PY -u scripts/convert.py --model_path $MODEL --record_dir $REC --out $W/converted/$1.pt --heads_per_base $2 --max_core_condition 100
echo "[$(date)] distill"
$PY -u scripts/distill.py --model_path $MODEL --converted $W/converted/$1.pt --record_dir $REC --out $W/converted/$1_distill_xvla.pt --loss xvla --steps ${3:-4000} --batch_size 16 --grad_steps ${GRAD_STEPS:-3} --bf16
echo "[$(date)] PIPELINE DONE"
