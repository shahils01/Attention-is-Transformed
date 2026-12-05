#!/bin/bash
#SBATCH --job-name=ts-lu-v3luv-s100
#SBATCH --account=cuuser_yue6_imitation_learning_shahil
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --constraint=gpu_h200|gpu_h100
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=3-00:00:00
#SBATCH --time-min=04:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@1200
#SBATCH --open-mode=append
#SBATCH --output=/scratch/shahils/lgma_runs/tinystories_lu_gqa4_palmetto_v3_luvalues_h500k/gt_mha_lu/seed-100/slurm/%j.log
# Palmetto v3_luvalues_h500k: LU value maps; 500k cosine horizon, 250k steps; fresh start or resume; H100 or H200.
set -euo pipefail
source /scratch/shahils/vla_research/scripts/scratch_env.sh
export PATH=/home/shahils/.conda/envs/flowm/bin:$PATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
export WANDB_CACHE_DIR=/scratch/shahils/.cache/wandb WANDB_DATA_DIR=/scratch/shahils/.cache/wandb-data
export TRITON_CACHE_DIR=/scratch/shahils/.cache/triton
export WANDB_RUN_ID=ts-lu-palmetto-v3luv-h500k-s100 WANDB_RESUME=allow
run_dir=/scratch/shahils/lgma_runs/tinystories_lu_gqa4_palmetto_v3_luvalues_h500k/gt_mha_lu/seed-100
data_dir=/scratch/shahils/lgma_data/tinystories_talking_heads_20261107
cd /scratch/shahils/lu-training-sources/tinystories-lu-palmetto-v3-luvalues-h500k
test "$(git rev-parse HEAD)" = 3731feda24a8b61718d952d1541bb33fe4235cd5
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
args=(--arm gt_mha_lu --seed 100 --train-path "$data_dir/TinyStoriesV2-GPT4-train.txt"
      --val-path "$data_dir/TinyStoriesV2-GPT4-valid.txt" --output-dir "$run_dir"
      --wandb-entity i2rLAB --wandb-project lgma --wandb-mode online
      --wandb-run-name "TinyStories LU GT-MHA + LU value maps · Palmetto · 500k horizon · seed 100"
      --wandb-group tinystories_lu_gqa4_v3_luvalues_h500k
      --wandb-tags tinystories,fixed-base-lu,lu-value-maps,palmetto,seed-100,h500k)
if (( start_step > 0 )); then
    args+=(--resume-checkpoint "$run_dir/checkpoint_step_${start_step}.pt")
fi
echo "$(date -Is) job=$SLURM_JOB_ID node=$SLURM_JOB_NODELIST restart=${SLURM_RESTART_COUNT:-0} start_step=$start_step"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv
warned=0
trap 'warned=1' USR1
python experiments/tinystories_lu_protocol.py launch "${args[@]}" 9>&- &
trainer=$!
while (( ! warned )) && kill -0 "$trainer" 2>/dev/null; do
    sleep 20 &
    wait $! || true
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
    (( status == 0 )) || exit "$status"
    test -s "$run_dir/checkpoint_final.pt"
    exit
fi

next_step=$(latest_step)
echo "$(date -Is) wall-time handoff at checkpoint $next_step"
kill -TERM "$trainer" 2>/dev/null || true
wait "$trainer" || true
[[ ! -s "$run_dir/checkpoint_final.pt" ]] || exit 0
(( next_step > start_step )) || { echo "No saved progress this allocation; stopping."; exit 1; }
if ! scontrol requeue "$SLURM_JOB_ID"; then
    successor=$(sbatch --parsable --dependency="afterany:$SLURM_JOB_ID" "$run_dir/slurm/train.slurm")
    echo "$(date -Is) queued successor $successor"
fi
