#!/bin/bash
#SBATCH --account=cuuser_yue6_imitation_learning_shahil
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --constraint=gpu_a100_40gb|gpu_a100_80gb|gpu_l40s|gpu_h100|gpu_h200
#SBATCH --exclude=nodeai07
#SBATCH --cpus-per-task=24
#SBATCH --mem=200G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/scratch/shahils/bert_gqa_mqa_pretrain_palmetto_20261207/logs/%x-%j.log
# Pretrain one missing BERT-base GQA or MQA encoder on Palmetto with the arguments of the existing
# encoders (deltaai/train_bert_mlm_gh200x4.slurm; saved manifests in refs/): 4 GPUs x 32 per device x
# accumulation 2 = global batch 256, lr 5e-5, warmup 10k, 100k steps, seq 128, bf16, gradient
# checkpointing, eager attention, fixed validation masking (seed 17029). Exported: ATTN (gqa|mqa), SEED.
# Before training, the first 1,000 steps of an existing encoder (GQA seed 44 or MQA seed 42) are rerun and
# must match its logged losses; after training, check_run.py final compares the saved arguments.
# Code, venv, WikiText-103 copy and BERT config: the Palmetto BERT setup (source 9b72635, sha-checked).
set -euo pipefail
source /scratch/shahils/bert_lu_value_maps_palmetto_20261206/code/common.sh   # cds to the source tree
W=/scratch/shahils/bert_gqa_mqa_pretrain_palmetto_20261207
echo "$(date -Is) job=$SLURM_JOB_ID node=$SLURM_JOB_NODELIST restart=${SLURM_RESTART_COUNT:-0} attn=$ATTN seed=$SEED"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
case "$ATTN" in
    gqa) attn_args=(--attention-type gqa --num-kv-heads 4); name=bert_base_gqa_kv4_random_seed${SEED}_v1; ref=gqa_s44; ref_seed=44 ;;
    mqa) attn_args=(--attention-type mqa); name=bert_base_mqa_kv1h12_random_seed${SEED}_v1; ref=mqa_s42; ref_seed=42 ;;
    *) echo "ATTN must be gqa or mqa"; exit 2 ;;
esac
launch=(python -m torch.distributed.run --standalone --nproc_per_node=4 experiments/train_bert_mlm.py
        --model-name-or-path "$model_dir" --initialization random "${attn_args[@]}"
        --num-base-heads 4 --num-generators 8 --generator-mixing softmax
        --no-use-sdpa --no-fuse-base-qkv --sdpa-gqa-mode auto --enforce-paper-gt-mha
        --dataset-name "$wiki_dir" --dataset-config '' --train-split train --validation-split validation
        --text-column text --max-sequence-length 128 --mlm-probability 0.15 --validation-mask-seed 17029
        --per-device-train-batch-size 32 --per-device-eval-batch-size 32 --gradient-accumulation-steps 2
        --learning-rate 5e-5 --weight-decay 0.01 --warmup-steps 10000
        --logging-steps 100 --eval-steps 1000 --save-steps 1000 --save-total-limit 3
        --num-workers 4 --bf16 --gradient-checkpointing --report-to none)

marker="$W/refcheck/${ATTN}.ok"
if [[ ! -s "$marker" ]]; then
    probe="$W/refcheck/${ref}-job${SLURM_JOB_ID}-r${SLURM_RESTART_COUNT:-0}"
    "${launch[@]}" --seed "$ref_seed" --max-steps 1000 --output-dir "$probe" --run-name "refcheck_${ref}"
    python "$W/code/check_run.py" reference "$probe" "$W/code/refs/${ref}_first1000.json"
    echo "Reference $ref reproduced in job $SLURM_JOB_ID on $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)" > "$marker.tmp"
    mv "$marker.tmp" "$marker"
fi

run="$W/runs/$name"
mkdir -p "$run"
if [[ ! -s "$run/train_results.json" ]]; then
    step=$(python "$W/code/check_run.py" latest "$run")
    resume=(); (( step > 0 )) && resume=(--resume-from-checkpoint "$run/checkpoint-$step")
    echo "$(date -Is) training $name from step $step"
    "${launch[@]}" --seed "$SEED" --max-steps 100000 --output-dir "$run" --run-name "$name" "${resume[@]}"
fi
python "$W/code/check_run.py" final "$run" "$W/code/refs/${ref}_manifest.json"
echo "$(date -Is) PRETRAIN_DONE $name"
