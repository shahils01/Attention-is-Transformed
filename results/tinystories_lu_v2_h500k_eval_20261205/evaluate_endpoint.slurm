#!/bin/bash
#SBATCH --job-name=ts-lu-v2h500k-eval
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
# Official full-validation evaluation of locked TinyStories LU endpoints with the protocol's own
# evaluator. Each line of $EVAL_SPECS is "SEED SOURCES_DIR RUN_DIR RESULTS_DIR EXPECTED_CHECKPOINT_SHA256"
# (the last field may be "-").
set -euo pipefail
module load python/miniforge3_pytorch/2.12.0
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
echo "$(date -Is) job=$SLURM_JOB_ID node=$SLURM_JOB_NODELIST"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
while read -r seed sources run_dir results expected; do
    [[ -n "$seed" ]] || continue
    actual=$(sha256sum "$run_dir/checkpoint_final.pt" | cut -d' ' -f1)
    echo "seed $seed checkpoint sha256 $actual"
    if [[ "$expected" != "-" && "$actual" != "$expected" ]]; then
        echo "checkpoint differs from the transferred copy (expected $expected)"; exit 1
    fi
    mkdir -p "$results"
    if [[ -s "$results/gt_mha_lu_seed${seed}.json" ]]; then echo "seed $seed already evaluated"; continue; fi
    (cd "$sources" && PYTHONPATH="$PWD/src" python -u experiments/evaluate_lu_protocol.py evaluate \
        --arm gt_mha_lu --seed "$seed" --run-dir "$run_dir" --data-dir "$DATA_DIR" --results-dir "$results")
done <<< "$EVAL_SPECS"
echo "$(date -Is) EVALUATION_DONE"
