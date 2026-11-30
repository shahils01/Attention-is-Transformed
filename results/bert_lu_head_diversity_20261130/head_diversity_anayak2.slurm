#!/usr/bin/env bash
#SBATCH --job-name=bert-lu-head-div
#SBATCH --account=bicn-dtai-gh
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --chdir=/work/hdd/bicn/anayak2/lgma_jobs/bert_lu_head_diversity_20261130
#SBATCH --output=/work/hdd/bicn/anayak2/lgma_jobs/bert_lu_head_diversity_20261130/%j.out
# Reads checkpoints only; the LU weights are copied to node-local storage first because the running
# training job keeps only its three newest checkpoints.
set -eo pipefail
module load python/miniforge3_pytorch/2.12.0
source /work/hdd/bicn/anayak2/venvs/lgma-clean/bin/activate
export HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export HF_HOME=/work/hdd/bicn/anayak2/lgma_data/.hf_cache
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

J=/work/hdd/bicn/anayak2/lgma_jobs/bert_lu_head_diversity_20261130
R=/work/hdd/bicn/anayak2/lgma_runs
SRC=/work/hdd/bicn/anayak2/lgma_jobs/bert_base_lu_wikitext103_seed42_v1/cohort-source
VAL=/work/hdd/bicn/anayak2/lgma_data/.hf_cache/datasets/wikitext/wikitext-103-raw-v1/0.0.0/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-validation.arrow
LU=${LU_RUN:-$R/bert_base_lu_wikitext103_seed42_v1}

local_dir=$(mktemp -d /tmp/bert-lu-head-div.XXXXXX)
trap 'rm -rf "$local_dir"' EXIT
newest=""
for d in $(ls -d "$LU"/checkpoint-* | sort -t- -k2 -n); do
  [ -f "$d/bert_lu_complete.json" ] && newest=$d
done
[ -n "$newest" ]
cp "$newest"/{model.safetensors,config.json,tokenizer.json,tokenizer_config.json,vocab.txt,special_tokens_map.json,trainer_state.json} "$local_dir"/
echo "LU checkpoint: $newest"

run() {  # kind label checkpoint_dir
  python "$J/head_diversity.py" --kind "$1" --label "$2" --checkpoint-dir "$3" --source-root "$SRC" \
    --validation-file "$VAL" --output "$J/results/$2.json"
}
run gt_mha_lu "lu_$(basename "$LU")" "$local_dir"
run mha bert_base_mha_random_seed42_fixedval_v2 "$R/bert_base_mha_random_seed42_fixedval_v2/checkpoint-100000"
run gqa bert_base_gqa_kv4_random_seed42_v1 "$R/bert_base_gqa_kv4_random_seed42_v1/checkpoint-100000"
