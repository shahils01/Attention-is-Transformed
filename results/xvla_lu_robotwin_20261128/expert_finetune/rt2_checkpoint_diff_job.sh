#!/bin/bash -l
#SBATCH -A cuuser_yue6_imitation_learning_shahil
#SBATCH -p work1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 01:00:00
# CPU-only: compare fine-tuned checkpoints with the untouched original and write the zero-step control.
set -euo pipefail
W=/scratch/shahils/xvla_lu; C=/scratch/shahils/vla_research/cache
export XDG_CACHE_HOME=$C/xdg HF_HOME=$C/hf MPLCONFIGDIR=$C/mpl PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR=${SLURM_TMPDIR:-/tmp}/rt2diff_$SLURM_JOB_ID CUDA_VISIBLE_DEVICES=""; mkdir -p $TMPDIR
cd $W
envs/xvla/bin/python -u scripts/checkpoint_diff.py --out converted/rt2_ft_orig_checkpoint_diff.json \
    --save_original converted/rt2_ft_orig_steps0.pt \
    converted/rt2_ft_orig_lr1e6.pt converted/rt2_ft_orig_lr5e6.pt converted/rt2_ft_orig_lr5e6_text.pt
echo "[$(date)] CHECKPOINT DIFF DONE"
