#!/bin/bash
#SBATCH --job-name=bert-lu-wandb-backfill
#SBATCH --account=cuuser_yue6_imitation_learning_shahil
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=/scratch/shahils/bert_lu_wandb_backfill/logs/%x_%j.out
# CPU-only: uploads the mirrored BERT LU training history to W&B (see bert_lu_wandb_backfill.py).
set -euo pipefail
B=/scratch/shahils/bert_lu_wandb_backfill
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export WANDB_DIR=$B WANDB_CACHE_DIR=$B/cache WANDB_DATA_DIR=$B/data WANDB_CONFIG_DIR=$B/config WANDB_SILENT=true
exec 9>"$B/backfill.lock"
flock -n 9 || { echo "A backfill job is already running."; exit 1; }
/scratch/shahils/.venvs/fineweb-pretrain-20261106/bin/python "$B/bert_lu_wandb_backfill.py" --once --runs "$B/runs" --state-dir "$B/state"
