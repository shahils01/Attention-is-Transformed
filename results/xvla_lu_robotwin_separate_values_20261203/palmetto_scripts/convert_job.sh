#!/bin/bash -l
#SBATCH --job-name=xvla-sepval-convert
#SBATCH --account=cuuser_yue6_imitation_learning_shahil
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gpus=h100:1
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/shahils/xvla_lu/sepval_20261203/convert-%j.log
# Convert X-VLA-RoboTwin2 to LU with separate value groups and measure conversion and held-out action error.
# Same recipe as rt2_pipeline_job.sh (kappa 100, 256 calibration and 256 held-out observations), conversion only.
# Usage: sbatch convert_job.sh "HEADS_PER_BASE:VALUE_HEADS_PER_BASE ..."
set -euo pipefail
W=/scratch/shahils/xvla_lu; R=/scratch/shahils/vla_research; T=$W/sepval_20261203
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
PY=$W/envs/xvla/bin/python
cd $W
# The installed converter must be the tested one.
for f in src/lgma/mha_conversion.py src/lgma/xvla_conversion.py; do cmp "$T/stage/$f" "$W/lgma/$f"; done
cmp "$T/stage/scripts/convert.py" "$W/scripts/convert.py"
nvidia-smi --query-gpu=name --format=csv,noheader
for config in ${1:?configs}; do
  h=${config%%:*}; v=${config##*:}
  tag=rt2_lu_h${h}_v${v}_k100
  echo "[$(date)] convert $tag heads_per_base=$h value_heads_per_base=$v"
  $PY -u scripts/convert.py --model_path $R/checkpoints/X-VLA-RoboTwin2 --record_dir $W/records/robotwin_easy \
      --out $W/converted/$tag.pt --heads_per_base $h --value_heads_per_base $v --max_core_condition 100
done
echo "[$(date)] CONVERT DONE"
