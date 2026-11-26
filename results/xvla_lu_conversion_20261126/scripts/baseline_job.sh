#!/bin/bash -l
# Runs entirely on the allocated compute node: setup, preflight, baseline screen.
set -euo pipefail
W=/scratch/shahils/xvla_lu
LOG=$W/logs/setup_${SLURM_JOB_ID:-local}.log
mkdir -p $W/logs
cd $W
echo "[$(date)] setup on $(hostname) -> $LOG"
if ! ./setup.sh > $LOG 2>&1; then echo "setup failed"; tail -30 $LOG; exit 1; fi
grep -E "pip check|SETUP DONE|^xvla |^libero " $LOG || true
echo "[$(date)] preflight"
./scripts/preflight.sh
echo "[$(date)] baseline screen"
./scripts/eval_screen.sh baseline_screen10 10 "" $W/records/baseline
echo "[$(date)] BASELINE JOB DONE"
