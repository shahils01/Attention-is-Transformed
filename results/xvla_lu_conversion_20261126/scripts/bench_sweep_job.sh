#!/bin/bash -l
set -euo pipefail
W=/scratch/shahils/xvla_lu
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
cd $W
for T in lu_h8_k100_distill_xvla lu_h16_k100_distill_xvla; do
  $W/envs/xvla/bin/python -u scripts/bench_compile.py --converted $W/converted/$T.pt --record_dir $W/records/baseline --out $W/converted/$T.bench_compiled.json
  $W/envs/xvla/bin/python -u scripts/bench.py --converted $W/converted/$T.pt --record_dir $W/records/baseline --out $W/converted/$T.bench_eager.json
done
echo "BENCH SWEEP DONE"
