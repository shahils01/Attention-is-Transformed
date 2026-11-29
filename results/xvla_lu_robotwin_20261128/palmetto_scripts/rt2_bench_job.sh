#!/bin/bash -l
#SBATCH -A cuuser_yue6_imitation_learning_shahil
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 3:00:00
# Parameter counts and latency for the RoboTwin LU models (same scripts and GPU type as the LIBERO benchmarks).
set -euo pipefail
W=/scratch/shahils/xvla_lu; M=/scratch/shahils/vla_research/checkpoints/X-VLA-RoboTwin2
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
cd $W
for T in rt2_lu_h16_k100_distill_xvla rt2_lu_h4_k100_lr5e6_distill_xvla; do
  $W/envs/xvla/bin/python -u scripts/bench_compile.py --model_path $M --converted $W/converted/$T.pt --record_dir $W/records/robotwin_easy --out $W/converted/$T.bench_compiled.json
  $W/envs/xvla/bin/python -u scripts/bench.py --model_path $M --converted $W/converted/$T.pt --record_dir $W/records/robotwin_easy --out $W/converted/$T.bench_eager.json
done
echo "RT2 BENCH DONE"
