#!/bin/bash
#SBATCH --job-name=glue-lu-select
#SBATCH --account=cuuser_yue6_imitation_learning_shahil
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/shahils/bert_lu_glue_palmetto_20261206/logs/%x-%j.log
# After the grid: per pretrained seed and task, select the learning rate with the highest mean over
# fine-tuning seeds 42-44 (ties to the smaller rate; select_glue_learning_rates.py, unchanged), then
# submit seeds 45 and 46 at that rate. Tasks with an incomplete grid are reported and skipped.
set -euo pipefail
source /scratch/shahils/bert_lu_glue_palmetto_20261206/code_launch/env.sh
declare -A epochs=([mnli]=4 [qnli]=4 [sst2]=4 [qqp]=4 [cola]=8 [mrpc]=8 [stsb]=8 [rte]=8)
declare -A metric=([cola]=matthews_correlation [mrpc]=combined_score [stsb]=combined_score [qqp]=combined_score [rte]=accuracy [mnli]=accuracy [qnli]=accuracy [sst2]=accuracy)
finals=$G/code_launch/finals.txt; : > "$finals"
mkdir -p "$G/selection"
for pseed in 42 43 44; do
  for task in mnli qqp qnli sst2 cola mrpc stsb rte; do
    prefix=glue_lu_papersweep_v1_${task}
    if python experiments/select_glue_learning_rates.py --root "$G/runs" --prefix "$prefix" \
         --methods "gt_mha_lu_s${pseed}" --metric-key "eval_${metric[$task]}" \
         --output-json "$G/selection/${prefix}_gt_mha_lu_s${pseed}.json" \
         --output-tsv "$G/selection/${prefix}_gt_mha_lu_s${pseed}.tsv"; then
      lr=$(cut -f2 "$G/selection/${prefix}_gt_mha_lu_s${pseed}.tsv")
      for fseed in 45 46; do echo "$pseed $task $lr $fseed final ${epochs[$task]} ${metric[$task]} 4" >> "$finals"; done
    else
      echo "INCOMPLETE grid: seed $pseed $task"
    fi
  done
done
n=$(wc -l < "$finals")
(( n > 0 )) || { echo "no complete grids"; exit 1; }
cd "$G/code_launch"
sbatch --parsable --job-name=glue-lu-final --array=0-$((n - 1))%24 --time=08:00:00 \
    --export=ALL,SPECS="$finals" run_glue.slurm
echo "SUBMITTED $n final runs"
