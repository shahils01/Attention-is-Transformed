#!/bin/bash -l
#SBATCH -A cuuser_yue6_imitation_learning_shahil
#SBATCH -c 8
#SBATCH --mem=56G
#SBATCH -t 16:00:00
# RoboTwin Easy (demo_clean), 20 episodes per task, at an evaluation seed other than the one whose
# rollouts were recorded for distillation (seed 0), so the evaluated scenes are unseen.
# Usage: rt2_eval_seed_job.sh NAME HALF(a|b) SEED [CONVERTED_PT]   (no CONVERTED_PT = original X-VLA)
set -euo pipefail
NAME=$1; HALF=$2; export EVAL_SEED=$3; CKPT=${4:-}
R=/scratch/shahils/vla_research; X=/scratch/shahils/xvla_lu
mapfile -t ALL < <(sed -n '/^ALL_TASKS = \[/,/^\]/p' $R/scripts/robotwin_client.py | grep -o '"[a-z0-9_]*"' | tr -d '"')
if [ $HALF = a ]; then TASKS=("${ALL[@]:0:25}"); elif [ $HALF = b ]; then TASKS=("${ALL[@]:25}"); else IFS=, read -ra TASKS <<< "$HALF"; HALF=sel; fi
if [ -n "$CKPT" ]; then export SERVE_ARGS="--converted $CKPT --fast"; else export SERVE_ARGS=""; fi
$X/scripts/rt2_eval_seed.sh ${NAME}_seed${EVAL_SEED}_$HALF demo_clean 20 5 "${TASKS[@]}"
echo "ROBOTWIN EVAL DONE"
