#!/bin/bash -l
#SBATCH -A cuuser_yue6_imitation_learning_shahil
#SBATCH -p work1
#SBATCH -J rt2-expert-dl
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 06:00:00
#SBATCH -o /scratch/shahils/xvla_lu/logs/rt2_expert_download_%j.log
# CPU-only: download the RoboTwin 2.0 expert demonstrations that X-VLA-RoboTwin2 was trained on
# (aloha-agilex, clean, 50 demos per task; 50 zips, 23.8 GB) and unzip them, one folder per task.
set -euo pipefail
C=/scratch/shahils/vla_research/cache
export XDG_CACHE_HOME=$C/xdg HF_HOME=$C/hf HF_XET_CACHE=$C/hf/xet TMPDIR=$C/tmp PYTHONNOUSERSITE=1
mkdir -p $XDG_CACHE_HOME $HF_HOME $HF_XET_CACHE $TMPDIR
D=/scratch/shahils/xvla_lu/data/robotwin2
mkdir -p $D/zips $D/aloha-agilex_clean_50
/scratch/shahils/xvla_lu/envs/xvla/bin/hf download TianxingChen/RoboTwin2.0 --repo-type dataset \
    --include "dataset/*/aloha-agilex_clean_50.zip" --local-dir $D/zips
n=0
for z in $D/zips/dataset/*/aloha-agilex_clean_50.zip; do
  task=$(basename $(dirname $z))
  out=$D/aloha-agilex_clean_50/$task
  if [ ! -f $out/.unzipped ]; then
    rm -rf $out; mkdir -p $out
    unzip -q $z -d $out && touch $out/.unzipped
  fi
  n=$((n+1))
done
echo "$n tasks unzipped"
du -sh $D/zips $D/aloha-agilex_clean_50
t=$(ls $D/aloha-agilex_clean_50 | head -1)
find $D/aloha-agilex_clean_50/$t -maxdepth 4 | head -20
echo "hdf5 files: $(find $D/aloha-agilex_clean_50 -name '*.hdf5' | wc -l)"
echo "RT2 EXPERT DOWNLOAD DONE"
