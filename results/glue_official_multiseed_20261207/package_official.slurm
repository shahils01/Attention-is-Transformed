#!/bin/bash
#SBATCH --account=cuuser_yue6_imitation_learning_shahil
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu_a100_40gb|gpu_a100_80gb
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/shahils/glue_official_multiseed_20261207/logs/%x-%j.log
# Official GLUE test predictions for one encoder, by the procedure used for every earlier submission:
# per task, the best-validation run among fine-tuning seeds 42-46 at the selected learning rate; WNLI
# from the fixed run; MNLI's checkpoint also predicts AX. Exported: METHOD PSEED RUNS FINALS PREFIX.
# Unlabeled public test examples only; each zip is uploaded to gluebenchmark.com by hand.
set -euo pipefail
source /scratch/shahils/bert_lu_glue_palmetto_20261206/code_launch/env.sh
M=/scratch/shahils/glue_official_multiseed_20261207
O=$M/out/${METHOD}_s${PSEED}
test ! -e "$O" || { echo "Refusing to overwrite $O"; exit 1; }
mkdir -p "$O"
nvidia-smi --query-gpu=name --format=csv,noheader
python "$M/code/resolve_checkpoints.py" "$RUNS" "$FINALS" "$PREFIX" "$METHOD" "$PSEED" "$O/selected_checkpoints.json"
python "$M/code/verify_validation.py" "$G/code" "$O/selected_checkpoints.json" "$METHOD"
python "$M/code/generate_official_glue_submission.py" --method "$METHOD" \
    --checkpoint-manifest "$O/selected_checkpoints.json" --repo-dir "$G/code" \
    --output-root "$O/predictions" --batch-size 128
sha256sum "$O"/predictions/*.zip
echo "$(date '+%Y-%m-%dT%H:%M:%S') OFFICIAL_PACKAGE_DONE ${METHOD}_s${PSEED}"
