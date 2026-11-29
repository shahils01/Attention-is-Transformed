#!/bin/bash -l
#SBATCH -A cuuser_yue6_imitation_learning_shahil
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 12:00:00
# RoboTwin Easy (demo_clean), 20 episodes per task, seed 0: the fork's baseline protocol.
# Usage: rt2_eval_job.sh NAME HALF(a|b) CONVERTED_PT     (a = first 25 tasks, b = last 25)
set -euo pipefail
NAME=$1; HALF=$2; CKPT=$3
R=/scratch/shahils/vla_research; X=/scratch/shahils/xvla_lu
mapfile -t ALL < <(sed -n '/^ALL_TASKS = \[/,/^\]/p' $R/scripts/robotwin_client.py | grep -o '"[a-z0-9_]*"' | tr -d '"')
if [ $HALF = a ]; then TASKS=("${ALL[@]:0:25}"); else TASKS=("${ALL[@]:25}"); fi
export SERVE_ARGS="--converted $CKPT --fast"
$X/scripts/rt2_eval.sh ${NAME}_$HALF demo_clean 20 8 "${TASKS[@]}"
echo "ROBOTWIN EVAL DONE"
