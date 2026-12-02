# Shared by the preflight and training launchers of the BERT LU value-pathway pilot (sourced, not run).
# LU query maps as in bert_base_lu_wikitext103_seed{42,43,44}_v1, plus the residual value pathway of the
# earlier GT-MHA BERT recipe: 8 shared value generators, softmax mixing, coordinates on a sphere of radius 0.02.
module load python/miniforge3_pytorch/2.12.0
project=/work/hdd/bicn/anayak2
source "$project/venvs/lgma-clean/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export HF_HOME="$project/lgma_data/.hf_cache"
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
job_dir="$project/lgma_jobs/bert_lu_value_pathway_seed42_20261201"
# Inputs are the files staged and checksummed for the plain LU cohort.
inputs_dir="$project/lgma_jobs/bert_base_lu_wikitext103_seed42_v1"
export TRITON_CACHE_DIR="$job_dir/triton"
cd "$job_dir/source"
test "$(git rev-parse HEAD)" = "$(cat "$job_dir/source_revision.txt")"
test -z "$(git status --porcelain)"
sha256sum -c "$inputs_dir/inputs-staged.sha256"
model_dir="$HF_HUB_CACHE/models--google-bert--bert-base-uncased/snapshots/86b5e0934494bd15c9632b12f734a8a67f723594"
wiki_dir="$inputs_dir/wikitext-103-raw-v1"
launch=(python -m torch.distributed.run --standalone --nproc_per_node=4 experiments/train_bert_mlm.py
        --model-name-or-path "$model_dir" --initialization random --attention-type gt_mha_lu
        --num-base-heads 4 --num-generators 0 --gt-qk-base-dim 64 --gt-value-head-dim 64
        --num-value-generators 8 --generator-mixing softmax
        --theta-init random_sphere --theta-init-scale 0.02 --generator-init-scale 0.02
        --no-enforce-paper-gt-mha --use-sdpa --fuse-base-qkv --sdpa-gqa-mode native
        --train-split train --validation-split validation --max-sequence-length 128
        --mlm-probability 0.15 --validation-mask-seed 17029
        --per-device-train-batch-size 32 --per-device-eval-batch-size 32 --gradient-accumulation-steps 2
        --learning-rate 5e-5 --weight-decay 0.01 --num-workers 0
        --bf16 --gradient-checkpointing --report-to none --save-total-limit 3)
