#!/bin/bash -l
#SBATCH -A cuuser_yue6_imitation_learning_shahil
#SBATCH --gpus=h100:1
#SBATCH -c 10
#SBATCH --mem=128G
#SBATCH -t 03:00:00
# Fine-tune on the RoboTwin 2.0 expert demonstrations with X-VLA's training loss.
# Usage: rt2_expert_ft_job.sh TAG CONVERTED_PT|none LR [extra finetune_expert.py args...]
#   CONVERTED_PT: an LU conversion (e.g. converted/rt2_lu_h4_k100.pt); none = the original model (control)
set -euo pipefail
TAG=$1; CONV=$2; LR=$3; shift 3
W=/scratch/shahils/xvla_lu; C=/scratch/shahils/vla_research/cache
export XDG_CACHE_HOME=$C/xdg HF_HOME=$C/hf TORCH_EXTENSIONS_DIR=$C/torch_extensions TRITON_CACHE_DIR=$C/triton \
       MPLCONFIGDIR=$C/mpl TMPDIR=$C/tmp PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
cd $W
# Worker temp files on the node-local disk: multiprocessing cannot clean them up on NFS.
export TMPDIR=${SLURM_TMPDIR:-/tmp}/rt2ft_$SLURM_JOB_ID; mkdir -p $TMPDIR
CONV_ARGS=(); [ "$CONV" != none ] && CONV_ARGS=(--converted $CONV)
echo "[$(date)] $TAG converted=$CONV lr=$LR node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
envs/xvla/bin/python -u scripts/finetune_expert.py --data_root $W/data/robotwin2/aloha-agilex_clean_50 \
    --out $W/converted/$TAG.pt "${CONV_ARGS[@]}" --lr $LR --bf16 "$@"
echo "[$(date)] EXPERT FT DONE"
