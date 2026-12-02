#!/bin/bash
#SBATCH --job-name=bert-lu-valres
#SBATCH --account=bicn-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@1200
#SBATCH --open-mode=append
#SBATCH --output=/work/hdd/bicn/anayak2/lgma_jobs/bert_lu_value_pathway_seed42_20261201/%x-%j.log
# BERT LU GT-MHA with the residual value pathway. Seeds come from SEEDS (default: 42) and run in turn.
# The wall-time handoff is the one used by train_bert_mlm_lu_anayak2_gh200x4.slurm.
set -euo pipefail
source /work/hdd/bicn/anayak2/lgma_jobs/bert_lu_value_pathway_seed42_20261201/source/deltaai/bert_lu_value_pathway_common.sh
test -s "$job_dir/preflight.ok"

exec 9>"$job_dir/cohort.lock"
flock -n 9 || { echo "The value-pathway pilot already has a trainer."; exit 1; }
warned=0
trap 'warned=1' USR1

requeue_cohort() {
    if ! scontrol requeue "$SLURM_JOB_ID"; then
        successor=$(sbatch --parsable --dependency="afterany:$SLURM_JOB_ID" "$job_dir/source/deltaai/train_bert_mlm_lu_value_pathway_anayak2_gh200x4.slurm")
        echo "$(date -Is) queued successor $successor"
    fi
}
latest_step() { python experiments/bert_mlm_run.py "$run_dir" 4; }

for seed in ${SEEDS:-42}; do
    run_dir="$project/lgma_runs/bert_base_lu_valueres_g8_wikitext103_seed${seed}_v1"
    mkdir -p "$run_dir"
    exec 8>"$run_dir/run.lock"
    flock -n 8 || { echo "Seed $seed already has a trainer."; exit 1; }
    if [[ -s "$run_dir/bert_lu_finished.json" ]]; then
        echo "$(date -Is) seed $seed already finished"
        exec 8>&-
        continue
    fi
    if (( warned )); then
        echo "$(date -Is) wall-time handoff before seed $seed"
        requeue_cohort
        exit
    fi

    start_step=$(latest_step)
    seed_args=(--seed "$seed" --output-dir "$run_dir")
    if (( start_step > 0 )); then
        seed_args+=(--resume-from-checkpoint "$run_dir/checkpoint-$start_step")
    elif [[ -e "$run_dir/bert_lu_run.json" || -e "$run_dir/initialization_step_0.pt" ]]; then
        echo "Seed $seed has initialization evidence without a complete training checkpoint."
        exit 1
    fi
    echo "$(date -Is) job=$SLURM_JOB_ID restart=${SLURM_RESTART_COUNT:-0} seed=$seed starting from step $start_step"
    "${launch[@]}" "${seed_args[@]}" --dataset-name "$wiki_dir" --dataset-config '' \
        --max-steps 100000 --warmup-steps 10000 --logging-steps 100 --eval-steps 1000 --save-steps 1000 \
        8>&- 9>&- &
    trainer=$!
    status=0
    if (( ! warned )); then wait "$trainer" || status=$?; fi
    if (( ! warned )); then
        (( status == 0 )) || exit "$status"
        test -s "$run_dir/bert_lu_finished.json"
        exec 8>&-
        continue
    fi

    # Allow one more complete checkpoint while reserving three minutes for handoff.
    trap '' USR1
    at_warning=$(latest_step)
    deadline=$((SECONDS + 17 * 60))
    while kill -0 "$trainer" 2>/dev/null && (( SECONDS < deadline )); do
        if [[ -s "$run_dir/bert_lu_finished.json" ]] || (( $(latest_step) > at_warning )); then break; fi
        sleep 10
    done
    if [[ -s "$run_dir/bert_lu_finished.json" ]] || ! kill -0 "$trainer" 2>/dev/null; then
        wait "$trainer"
        test -s "$run_dir/bert_lu_finished.json"
        exec 8>&-
        continue
    fi

    kill -TERM "$trainer" 2>/dev/null || true
    wait "$trainer" || true
    if [[ -s "$run_dir/bert_lu_finished.json" ]]; then
        exec 8>&-
        continue
    fi
    next_step=$(latest_step)
    (( next_step > start_step )) || { echo "No saved progress for seed $seed this allocation."; exit 1; }
    echo "$(date -Is) wall-time handoff for seed $seed at checkpoint $next_step"
    requeue_cohort
    exit
done
echo "$(date -Is) seeds ${SEEDS:-42} finished"
