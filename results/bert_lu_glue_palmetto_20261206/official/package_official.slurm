#!/bin/bash
#SBATCH --job-name=glue-lu-official
#SBATCH --account=cuuser_yue6_imitation_learning_shahil
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu_a100_40gb|gpu_a100_80gb
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/shahils/bert_lu_glue_palmetto_20261206/logs/%x-%j.log
# Official GLUE test predictions for the paper encoder (LU, pretraining seed 42), built exactly as the
# baseline packages were: per task, the best-validation run among fine-tuning seeds 42-46 at the
# selected learning rate; WNLI from the fixed run; MNLI's checkpoint also predicts AX. The prediction
# script is the baselines' generate_official_glue_submission.py with only the method name changed.
# Unlabeled public test examples only; the zip is uploaded to gluebenchmark.com by hand.
set -euo pipefail
source /scratch/shahils/bert_lu_glue_palmetto_20261206/code_launch/env.sh
O=$G/official
test ! -e "$O/predictions" || { echo "Refusing to overwrite $O/predictions"; exit 1; }
nvidia-smi --query-gpu=name --format=csv,noheader
python "$O/resolve_lu_checkpoints.py" "$G/runs" "$G/code_launch/finals.txt" 42 "$O/selected_checkpoints.json"
python "$O/verify_validation.py" "$G/code" "$O/selected_checkpoints.json"
python "$O/generate_official_glue_submission.py" --method gt_mha_lu \
    --checkpoint-manifest "$O/selected_checkpoints.json" --repo-dir "$G/code" \
    --output-root "$O/predictions" --batch-size 128
sha256sum "$O"/predictions/*.zip
echo "$(date '+%Y-%m-%dT%H:%M:%S') OFFICIAL_PACKAGE_DONE"
