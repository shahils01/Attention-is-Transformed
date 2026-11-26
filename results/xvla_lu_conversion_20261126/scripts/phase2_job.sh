#!/bin/bash -l
# On the allocated compute node: convert -> benchmark -> screen -> distill -> screen.
set -euo pipefail
W=/scratch/shahils/xvla_lu
TAG=${TAG:-lu_h4_k100}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
PY=$W/envs/xvla/bin/python
mkdir -p $W/converted
cd $W
echo "[$(date)] tests on $(hostname)"
(cd $W/lgma && $PY -m pytest -q -p no:cacheprovider tests/test_mha_conversion.py tests/test_xvla_conversion.py 2>&1 | tail -2)
echo "[$(date)] convert"
$PY -u scripts/convert.py --record_dir $W/records/baseline --out $W/converted/$TAG.pt --max_core_condition 100
echo "[$(date)] bench"
$PY -u scripts/bench.py --converted $W/converted/$TAG.pt --record_dir $W/records/baseline --out $W/converted/$TAG.bench.json
echo "[$(date)] screen converted"
./scripts/eval_screen.sh ${TAG}_screen10 10 $W/converted/$TAG.pt || echo "screen of converted model failed"
echo "[$(date)] distill"
$PY -u scripts/distill.py --converted $W/converted/$TAG.pt --record_dir $W/records/baseline --out $W/converted/${TAG}_distill.pt --steps 2000 --bf16
echo "[$(date)] screen distilled"
./scripts/eval_screen.sh ${TAG}_distill_screen10 10 $W/converted/${TAG}_distill.pt || echo "screen of distilled model failed"
echo "[$(date)] PHASE2 DONE"
