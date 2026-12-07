#!/bin/bash
#SBATCH --job-name=glue-gqamqa-enccheck
#SBATCH --account=cuuser_yue6_imitation_learning_shahil
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/shahils/bert_gqa_mqa_glue_palmetto_20261207/logs/%x-%j.log
# CPU-only: check each encoder in ENCODERS ("method:seed ...") loads its pretrained weights.
set -euo pipefail
source /scratch/shahils/bert_lu_glue_palmetto_20261206/code_launch/env.sh
G3=/scratch/shahils/bert_gqa_mqa_glue_palmetto_20261207
for e in $ENCODERS; do python "$G3/code_launch/check_encoder.py" "$G/code" "$G3/models/${e%%:*}_s${e#*:}" "${e%%:*}"; done
