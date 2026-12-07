#!/bin/bash
#SBATCH --job-name=glue-base-collabcheck
#SBATCH --account=cuuser_yue6_imitation_learning_shahil
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/shahils/bert_baseline_glue_palmetto_20261206/logs/%x-%j.log
# CPU-only check that the Collaborative encoder folders load the pretrained weights (check_collab_state.py).
set -euo pipefail
source /scratch/shahils/bert_lu_glue_palmetto_20261206/code_launch/env.sh
G2=/scratch/shahils/bert_baseline_glue_palmetto_20261206
python "$G2/code_launch/check_collab_state.py" "$G/code" "$G2/models"
