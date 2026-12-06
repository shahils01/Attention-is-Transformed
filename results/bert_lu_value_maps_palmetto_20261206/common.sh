# Palmetto copy of deltaai/bert_lu_value_maps_common.sh (snapshot 9b72635), sourced, not run.
# Same trainer flags as the DeltaAI job (anayak2 3727478); only paths and the environment differ:
# a venv with the DeltaAI package versions (code/requirements.txt) and inputs copied with unchanged sha256.
B=/scratch/shahils/bert_lu_value_maps_palmetto_20261206
source "$B/venv/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export HF_HOME="$B/hf"
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled
job_dir="$B"
inputs_dir="$B/inputs"
export TRITON_CACHE_DIR="$job_dir/triton"
cd "$job_dir/source"
test "$(git rev-parse HEAD)" = 9b72635ce53073e2c988baff6e9b68e3e94d3dc9
test -z "$(git status --porcelain)"
sha256sum -c "$inputs_dir/inputs-staged.sha256"
model_dir="$HF_HUB_CACHE/models--google-bert--bert-base-uncased/snapshots/86b5e0934494bd15c9632b12f734a8a67f723594"
wiki_dir="$inputs_dir/wikitext-103-raw-v1"
launch=(python -m torch.distributed.run --standalone --nproc_per_node=4 experiments/train_bert_mlm.py
        --model-name-or-path "$model_dir" --initialization random --attention-type gt_mha_lu
        --num-base-heads 4 --num-generators 0 --gt-qk-base-dim 64 --gt-value-head-dim 64
        --theta-init balanced_simplex --theta-init-scale 4.0 --generator-init-scale 0.02 --lu-value-maps
        --no-enforce-paper-gt-mha --use-sdpa --fuse-base-qkv --sdpa-gqa-mode native
        --train-split train --validation-split validation --max-sequence-length 128
        --mlm-probability 0.15 --validation-mask-seed 17029
        --per-device-train-batch-size 32 --per-device-eval-batch-size 32 --gradient-accumulation-steps 2
        --learning-rate 5e-5 --weight-decay 0.01 --num-workers 0
        --bf16 --gradient-checkpointing --report-to none --save-total-limit 3)
