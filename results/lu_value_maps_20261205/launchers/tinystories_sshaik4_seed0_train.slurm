#!/bin/bash
#SBATCH --job-name=ts-lu-v3luv-seed0
#SBATCH --account=bicn-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=2-00:00:00
#SBATCH --time-min=04:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@1200
#SBATCH --open-mode=append
#SBATCH --output=/work/hdd/bicn/sshaik4/lgma_runs/tinystories_lu_gqa4_v3_luvalues_h500k/gt_mha_lu/seed-0/slurm/%j.log
# Fresh start or resume of the v3_luvalues_h500k protocol (LU value maps; 500k cosine horizon, 250k steps).
set -euo pipefail
module load python/miniforge3_pytorch/2.12.0
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
cohort=/work/hdd/bicn/sshaik4/lgma_runs/tinystories_lu_gqa4_v3_luvalues_h500k
run_dir="$cohort/gt_mha_lu/seed-0"
data_dir=/work/hdd/bicn/anayak2/lgma_data/tinystories
cd "$cohort/sources/src"
test "$(git rev-parse HEAD)" = 74f4edb156e4cf897bcf1d12c5cfa81e974e7540
test -z "$(git status --porcelain)"
exec 9>"$run_dir/slurm/run.lock"
flock -n 9 || { echo "Training is already active for this seed."; exit 1; }
[[ ! -s "$run_dir/checkpoint_final.pt" ]] || exit 0

latest_step() {
    local path step highest=0
    shopt -s nullglob
    for path in "$run_dir"/checkpoint_step_*.pt; do
        if [[ -s "$path" && "$path" =~ /checkpoint_step_([0-9]+)\.pt$ ]]; then
            step=$((10#${BASH_REMATCH[1]}))
            if (( step > highest )); then highest=$step; fi
        fi
    done
    printf '%s\n' "$highest"
}

start_step=$(latest_step)
# An attempt stopped before its first checkpoint (e.g. preemption) leaves a manifest,
# initialization and metrics behind, which the trainer refuses to overwrite. With no
# checkpoint there is nothing to resume, so move that attempt aside and start fresh.
if (( start_step == 0 )); then
    stash="$run_dir/aborted_attempts/$(date +%Y%m%dT%H%M%S)-job${SLURM_JOB_ID}-r${SLURM_RESTART_COUNT:-0}"
    for name in run_manifest.json initialization_step_0.pt metrics.jsonl; do
        if [[ -e "$run_dir/$name" ]]; then
            mkdir -p "$stash"
            mv -- "$run_dir/$name" "$stash/"
        fi
    done
    [[ ! -d "$stash" ]] || echo "$(date -Is) moved pre-checkpoint attempt to $stash"
fi
args=(--arm gt_mha_lu --seed 0 --train-path "$data_dir/TinyStoriesV2-GPT4-train.txt"
      --val-path "$data_dir/TinyStoriesV2-GPT4-valid.txt" --output-dir "$run_dir" --wandb-mode disabled)
if (( start_step > 0 )); then
    args+=(--resume-checkpoint "$run_dir/checkpoint_step_${start_step}.pt")
fi
echo "$(date -Is) job=$SLURM_JOB_ID node=$SLURM_JOB_NODELIST restart=${SLURM_RESTART_COUNT:-0} start_step=$start_step"
warned=0
trap 'warned=1' USR1
start_uploader() {
    CUDA_VISIBLE_DEVICES= /sw/user/python/miniforge3-pytorch-2.12.0/bin/python -u "$run_dir/slurm/wandb_numeric.py" \
        >> "$run_dir/slurm/wandb-numeric-$SLURM_JOB_ID.log" 2>&1 9>&- &
    uploader=$!
}
start_uploader
python experiments/tinystories_lu_protocol.py launch "${args[@]}" 9>&- &
trainer=$!

stop_uploader() {
    kill -TERM "$uploader" 2>/dev/null || true
    local deadline=$((SECONDS + 60))
    while kill -0 "$uploader" 2>/dev/null && (( SECONDS < deadline )); do sleep 2; done
    if kill -0 "$uploader" 2>/dev/null; then
        echo "W&B upload timed out. The next allocation will backfill from the local metrics file."
        kill -KILL "$uploader" 2>/dev/null || true
    fi
    wait "$uploader" || true
}

while (( ! warned )) && kill -0 "$trainer" 2>/dev/null; do
    if [[ ! -s "$run_dir/checkpoint_final.pt" ]] && ! kill -0 "$uploader" 2>/dev/null; then
        wait "$uploader" || true
        echo "$(date -Is) restarting numeric W&B uploader"
        start_uploader
    fi
    sleep 20 &
    timer=$!
    wait "$timer" || true
done
trap '' USR1

if (( warned )) && [[ ! -s "$run_dir/checkpoint_final.pt" ]]; then
    at_warning=$(latest_step)
    deadline=$((SECONDS + 17 * 60))
    while kill -0 "$trainer" 2>/dev/null && (( SECONDS < deadline )); do
        if [[ -s "$run_dir/checkpoint_final.pt" ]] || (( $(latest_step) > at_warning )); then break; fi
        sleep 5
    done
fi

if [[ -s "$run_dir/checkpoint_final.pt" ]] || ! kill -0 "$trainer" 2>/dev/null; then
    status=0
    wait "$trainer" || status=$?
    stop_uploader
    (( status == 0 )) || exit "$status"
    test -s "$run_dir/checkpoint_final.pt"
    exit
fi

next_step=$(latest_step)
echo "$(date -Is) wall-time handoff at checkpoint $next_step"
kill -TERM "$trainer" 2>/dev/null || true
wait "$trainer" || true
stop_uploader
[[ ! -s "$run_dir/checkpoint_final.pt" ]] || exit 0
(( next_step > start_step )) || { echo "No saved progress this allocation; stopping."; exit 1; }
if ! scontrol requeue "$SLURM_JOB_ID"; then
    successor=$(sbatch --parsable --dependency="afterany:$SLURM_JOB_ID" "$run_dir/slurm/train.slurm")
    echo "$(date -Is) queued successor $successor"
fi
