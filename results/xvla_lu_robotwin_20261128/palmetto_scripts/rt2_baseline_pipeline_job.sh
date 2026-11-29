#!/bin/bash -l
#SBATCH -A cuuser_yue6_imitation_learning_shahil
#SBATCH --gpus=h100:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 06:00:00
# RoboTwin: convert X-VLA-RoboTwin2 to TARGET (lu | gqa | collaborative) at HEADS_PER_BASE, distill with
# the X-VLA loss at lr 2e-5 and lr 5e-6 on the original model's recorded Easy observations (the LU recipe),
# then point ${TAG}_best_distill_xvla.pt at the learning rate with the lower held-out action error.
# Steps whose output already exists are skipped, so an existing LU conversion only gets the missing lr.
# Usage: rt2_baseline_pipeline_job.sh TAG TARGET HEADS_PER_BASE
set -euo pipefail
TAG=$1; TARGET=$2; HEADS=$3
W=/scratch/shahils/xvla_lu; R=/scratch/shahils/vla_research; C=$R/cache
export XDG_CACHE_HOME=$C/xdg HF_HOME=$C/hf TORCH_EXTENSIONS_DIR=$C/torch_extensions TRITON_CACHE_DIR=$C/triton \
       MPLCONFIGDIR=$C/mpl PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR=${SLURM_TMPDIR:-/tmp}/rt2base_$SLURM_JOB_ID; mkdir -p $TMPDIR
PY=$W/envs/xvla/bin/python
MODEL=$R/checkpoints/X-VLA-RoboTwin2
REC=$W/records/robotwin_easy
cd $W
echo "[$(date)] $TAG target=$TARGET heads_per_base=$HEADS node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "$(ls $REC | wc -l) record shards"
(cd $W/lgma && $PY -m pytest -q -p no:cacheprovider tests/test_xvla_conversion.py 2>&1 | tail -1)
if [ ! -f converted/$TAG.pt ]; then
  echo "[$(date)] convert"
  $PY -u scripts/convert.py --model_path $MODEL --record_dir $REC --out $W/converted/$TAG.pt \
      --heads_per_base $HEADS --target $TARGET --max_core_condition 100
fi
for LR in 2e-5 5e-6; do
  OUT=converted/${TAG}_distill_xvla.pt; [ $LR = 5e-6 ] && OUT=converted/${TAG}_lr5e6_distill_xvla.pt
  if [ -f $OUT ]; then echo "[$(date)] $OUT exists"; continue; fi
  echo "[$(date)] distill lr=$LR"
  $PY -u scripts/distill.py --model_path $MODEL --converted $W/converted/$TAG.pt --record_dir $REC --out $W/$OUT \
      --loss xvla --steps 4000 --batch_size 16 --grad_steps 3 --bf16 --lr $LR
done
$PY - $TAG <<'PY'
import json, os, sys
tag = sys.argv[1]
runs = {"2e-5": f"{tag}_distill_xvla", "5e-6": f"{tag}_lr5e6_distill_xvla"}
error = {lr: json.load(open(f"converted/{name}.json"))["history"][-1]["relative_l2"] for lr, name in runs.items()}
best = min(error, key=error.get)
link = f"converted/{tag}_best_distill_xvla.pt"
if os.path.lexists(link):
    os.remove(link)
os.symlink(runs[best] + ".pt", link)
record = {"heldout_relative_l2_at_step_4000": error, "selected_lr": best, "selected": runs[best] + ".pt"}
json.dump(record, open(f"converted/{tag}_best_distill_xvla.json", "w"), indent=1)
print("SELECTED", json.dumps(record), flush=True)
PY
echo "[$(date)] BASELINE PIPELINE DONE"
