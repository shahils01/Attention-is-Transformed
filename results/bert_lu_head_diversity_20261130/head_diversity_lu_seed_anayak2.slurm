#!/usr/bin/env bash
#SBATCH --job-name=bert-lu-head-div
#SBATCH --account=bicn-dtai-gh
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --chdir=/work/hdd/bicn/anayak2/lgma_jobs/bert_lu_head_diversity_20261130
#SBATCH --output=/work/hdd/bicn/anayak2/lgma_jobs/bert_lu_head_diversity_20261130/%j.out
# Head diversity of one finished LU GT-MHA seed at its final checkpoint. Usage: sbatch --export=ALL,SEED=43 <this file>
# The MHA and GQA references are in head_diversity_anayak2.slurm and are not repeated here.
set -eo pipefail
module load python/miniforge3_pytorch/2.12.0
source /work/hdd/bicn/anayak2/venvs/lgma-clean/bin/activate
export HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export HF_HOME=/work/hdd/bicn/anayak2/lgma_data/.hf_cache
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

J=/work/hdd/bicn/anayak2/lgma_jobs/bert_lu_head_diversity_20261130
SRC=/work/hdd/bicn/anayak2/lgma_jobs/bert_base_lu_wikitext103_seed42_v1/cohort-source
VAL=/work/hdd/bicn/anayak2/lgma_data/.hf_cache/datasets/wikitext/wikitext-103-raw-v1/0.0.0/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-validation.arrow
RUN=bert_base_lu_wikitext103_seed${SEED:?set SEED}_v1
LU=/work/hdd/bicn/anayak2/lgma_runs/$RUN

# Only a finished run: its final checkpoint is no longer rotated away by the trainer.
test -s "$LU/bert_lu_finished.json"
test -f "$LU/checkpoint-100000/bert_lu_complete.json"
python "$J/head_diversity.py" --kind gt_mha_lu --label "lu_$RUN" --checkpoint-dir "$LU/checkpoint-100000" \
  --source-root "$SRC" --validation-file "$VAL" --output "$J/results/lu_$RUN.json"
