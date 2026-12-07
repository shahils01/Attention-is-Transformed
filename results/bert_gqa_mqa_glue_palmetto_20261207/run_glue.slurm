#!/bin/bash
#SBATCH --account=cuuser_yue6_imitation_learning_shahil
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu_a100_40gb|gpu_a100_80gb
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --requeue
#SBATCH --output=/scratch/shahils/bert_gqa_mqa_glue_palmetto_20261207/logs/%x-%A_%a.log
# One GLUE fine-tuning run per array task for the GQA and MQA encoders (copy of ../bert_baseline_glue_palmetto_20261206/run_glue.slurm
# with gqa/mqa added; flags from the paper GQA sweep manifest: --attention-type gqa --num-kv-heads 4, eager).
# SPECS (exported) holds lines "METHOD PRETRAIN_SEED TASK LR FT_SEED STAGE EPOCHS METRIC GRAD_ACCUM".
# Attention flags are the baselines' own (from their runs' bert_glue_manifest.json and
# deltaai/finetune_bert_all_attention_glue_hivar_adaptive_sweep_arai3.slurm): eager attention, no SDPA,
# paper GT-MHA checks left at their default. Code, venv and HF caches are those of the LU GLUE job.
set -euo pipefail
source /scratch/shahils/bert_lu_glue_palmetto_20261206/code_launch/env.sh
G2=/scratch/shahils/bert_gqa_mqa_glue_palmetto_20261207
read -r method pseed task lr fseed stage epochs metric accum < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$SPECS")
case "$method" in
    mha) attention_args=(--attention-type mha) ;;
    collaborative) attention_args=(--attention-type collaborative --num-base-heads 4 --num-generators 8) ;;
    gqa) attention_args=(--attention-type gqa --num-kv-heads 4) ;;
    mqa) attention_args=(--attention-type mqa) ;;
    *) echo "unknown method $method"; exit 1 ;;
esac
name=glue_base_papersweep_v1_${task}_${method}_s${pseed}_lr${lr//e-/em}_seed${fseed}_${stage}
out=$G2/runs/$name
echo "$(date '+%Y-%m-%dT%H:%M:%S') job=$SLURM_JOB_ID task=$SLURM_ARRAY_TASK_ID node=$SLURM_JOB_NODELIST restart=${SLURM_RESTART_COUNT:-0} run=$name"
nvidia-smi --query-gpu=name --format=csv,noheader
if [[ -s "$out/eval_results.json" ]]; then echo "already complete"; exit 0; fi
rm -rf "$out"   # a requeued attempt restarts from scratch (same seed)
python -u experiments/finetune_bert_glue.py \
    --model-name-or-path "$G2/models/${method}_s${pseed}" --task "$task" "${attention_args[@]}" \
    --max-sequence-length 128 --per-device-train-batch-size 32 --per-device-eval-batch-size 64 \
    --gradient-accumulation-steps "$accum" --learning-rate "$lr" \
    --weight-decay 0.01 --warmup-ratio 0.1 --num-train-epochs "$epochs" \
    --save-total-limit 1 --metric-for-best-model "$metric" --greater-is-better \
    --seed "$fseed" --bf16 --num-workers 2 \
    --output-dir "$out" --report-to none --run-name "$name"
test -s "$out/eval_results.json"
echo "$(date '+%Y-%m-%dT%H:%M:%S') done $name $(grep -o "\"eval_$metric\": [-0-9.e]*" "$out/eval_results.json")"
