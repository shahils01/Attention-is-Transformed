#!/bin/bash -l
# Screen one converted checkpoint: screen_job.sh NAME CONVERTED_PT [TRIALS]
set -euo pipefail
W=/scratch/shahils/xvla_lu
FAST=${FAST:-1} $W/scripts/eval_screen.sh "$1" "${3:-10}" "$2"
echo "SCREEN JOB DONE"
