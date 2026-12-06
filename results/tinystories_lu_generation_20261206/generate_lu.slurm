#!/bin/bash
#SBATCH --job-name=ts-lu-gen
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
# TinyStories GPT-Eval generations (frozen v1 protocol) for the LU GT-MHA seed-0 checkpoint.
# MODE=smoke: rebuild and check prompts, engineering gate, 2 prompts x 1 sample x 64 characters.
# MODE=main: the same checks, then 200 prompts x 5 samples, cap 3,000 characters.
set -euo pipefail
module load python/miniforge3_pytorch/2.12.0
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
JOB=/work/hdd/bicn/sshaik4/lgma_jobs/tinystories_lu_generation_20261206
SOURCES=/work/hdd/bicn/sshaik4/lgma_runs/tinystories_lu_gqa4_v2_h500k/sources/src
echo "$(date -Is) job=$SLURM_JOB_ID node=$SLURM_JOB_NODELIST mode=$MODE"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
cd "$JOB/code"
PYTHONPATH="$SOURCES/src" python -u generate_lu.py "$MODE" "$JOB/output"
echo "$(date -Is) JOB_DONE"
