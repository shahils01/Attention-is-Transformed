#!/bin/bash -l
# bench_baselines_job.sh TAG [TAG ...]: compiled latency (original vs converted) + eager parameter counts.
set -euo pipefail
W=/scratch/shahils/xvla_lu
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
cd $W
for T in "$@"; do
  $W/envs/xvla/bin/python -u scripts/bench_compile.py --plain --converted $W/converted/${T}_distill_xvla.pt --record_dir $W/records/baseline --out $W/converted/${T}_distill_xvla.bench_compiled.json
done
echo "BENCH BASELINES DONE"
