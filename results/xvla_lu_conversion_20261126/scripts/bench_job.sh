#!/bin/bash -l
set -euo pipefail
W=/scratch/shahils/xvla_lu
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
cd $W/lgma && $W/envs/xvla/bin/python -m pytest -q -p no:cacheprovider tests/test_xvla_conversion.py 2>&1 | tail -1
cd $W && $W/envs/xvla/bin/python -u scripts/bench.py --converted $W/converted/lu_h4_k100.pt --record_dir $W/records/baseline --out $W/converted/lu_h4_k100.bench_variants.json
echo BENCH DONE
