#!/bin/bash -l
# Full LIBERO evaluation (50 trials per task): full_eval_job.sh NAME [CONVERTED_PT]
set -euo pipefail
W=/scratch/shahils/xvla_lu
FAST=1 $W/scripts/eval_screen.sh "$1" 50 "${2:-}"
echo "FULL EVAL DONE"
