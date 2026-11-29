#!/usr/bin/env bash
#SBATCH --job-name=fw13b-gtmha-lu-s0
#SBATCH --account=cuuser_yue6_imitation_learning_shahil
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=72:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@900
#SBATCH --output=/scratch/shahils/lgma_jobs/fineweb_1p3b_gt_mha_lu_20b_h200x4_20261129/logs/%x_%j.out
#SBATCH --error=/scratch/shahils/lgma_jobs/fineweb_1p3b_gt_mha_lu_20b_h200x4_20261129/logs/%x_%j.err
set -euo pipefail
TASK=/scratch/shahils/lgma_jobs/fineweb_1p3b_gt_mha_lu_20b_h200x4_20261129
SOURCE=$(cat "${TASK}/source_path.txt")
exec bash "${SOURCE}/launch/run_gt_mha_lu.sh"
