#!/usr/bin/env bash
#SBATCH --job-name=fw13b-gtmha-lu-cpu-gate
#SBATCH --account=cuuser_yue6_imitation_learning_shahil
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/shahils/lgma_jobs/fineweb_1p3b_gt_mha_lu_20b_h200x4_20261129/logs/%x_%j.out
#SBATCH --error=/scratch/shahils/lgma_jobs/fineweb_1p3b_gt_mha_lu_20b_h200x4_20261129/logs/%x_%j.err
set -euo pipefail
TASK=/scratch/shahils/lgma_jobs/fineweb_1p3b_gt_mha_lu_20b_h200x4_20261129
SOURCE=$(cat "${TASK}/source_path.txt")
export PYTHONPATH="${SOURCE}/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
cd "${SOURCE}"
/scratch/shahils/.venvs/fineweb-pretrain-20261106/bin/python launch/cpu_validate.py "${SOURCE}" "${TASK}"
