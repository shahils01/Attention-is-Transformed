#!/bin/bash -l
# Screen a converted checkpoint while recording the observations it visits: NAME CONVERTED RECORD_DIR [TRIALS]
set -euo pipefail
W=/scratch/shahils/xvla_lu
FAST=1 $W/scripts/eval_screen.sh "$1" "${4:-10}" "$2" "$3"
echo "RECORD SCREEN DONE"
