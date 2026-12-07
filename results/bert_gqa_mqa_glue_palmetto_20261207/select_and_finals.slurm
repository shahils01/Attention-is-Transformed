#!/bin/bash
#SBATCH --job-name=glue-gqamqa-select
#SBATCH --account=cuuser_yue6_imitation_learning_shahil
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/shahils/bert_gqa_mqa_glue_palmetto_20261207/logs/%x-%j.log
# Copy of ../bert_baseline_glue_palmetto_20261206/select_and_finals.slurm for the GQA/MQA encoders.
# After the grid: per encoder and task, select the learning rate with the highest mean over fine-tuning
# seeds 42-44 (ties to the smaller rate; select_glue_learning_rates.py, unchanged), then submit seeds 45
# and 46 at that rate. Tasks with an incomplete grid are reported and skipped.
set -euo pipefail
source /scratch/shahils/bert_lu_glue_palmetto_20261206/code_launch/env.sh
G2=/scratch/shahils/bert_gqa_mqa_glue_palmetto_20261207
declare -A epochs=([mnli]=4 [qnli]=4 [sst2]=4 [qqp]=4 [cola]=8 [mrpc]=8 [stsb]=8 [rte]=8)
declare -A metric=([cola]=matthews_correlation [mrpc]=combined_score [stsb]=combined_score [qqp]=combined_score [rte]=accuracy [mnli]=accuracy [qnli]=accuracy [sst2]=accuracy)
finals=$G2/code_launch/finals_${SLURM_JOB_ID}.txt; : > "$finals"   # one file per selection job
for encoder in $ENCODERS; do   # exported, e.g. "gqa:44"
  method=${encoder%%:*}; pseed=${encoder#*:}
  for task in mnli qqp qnli sst2 cola mrpc stsb rte; do
    prefix=glue_base_papersweep_v1_${task}
    if python experiments/select_glue_learning_rates.py --root "$G2/runs" --prefix "$prefix" \
         --methods "${method}_s${pseed}" --metric-key "eval_${metric[$task]}" \
         --output-json "$G2/selection/${prefix}_${method}_s${pseed}.json" \
         --output-tsv "$G2/selection/${prefix}_${method}_s${pseed}.tsv"; then
      lr=$(cut -f2 "$G2/selection/${prefix}_${method}_s${pseed}.tsv")
      for fseed in 45 46; do echo "$method $pseed $task $lr $fseed final ${epochs[$task]} ${metric[$task]} 4" >> "$finals"; done
    else
      echo "INCOMPLETE grid: $method seed $pseed $task"
    fi
  done
done
n=$(wc -l < "$finals")
(( n > 0 )) || { echo "no complete grids"; exit 1; }
cd "$G2/code_launch"
sbatch --parsable --job-name=glue-gqamqa-final --array=0-$((n - 1))%24 --time=08:00:00 \
    --export=ALL,SPECS="$finals" run_glue.slurm
echo "SUBMITTED $n final runs"
