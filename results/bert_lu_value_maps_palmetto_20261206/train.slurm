#!/bin/bash
#SBATCH --job-name=bert-lu-vallu
#SBATCH --account=cuuser_yue6_imitation_learning_shahil
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --constraint=gpu_h200|gpu_h100
#SBATCH --exclude=nodeai07
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=3-00:00:00
#SBATCH --time-min=04:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@1200
#SBATCH --open-mode=append
#SBATCH --output=/scratch/shahils/bert_lu_value_maps_palmetto_20261206/logs/%x-%j.log
# BERT LU GT-MHA with LU value maps, seed 42, on Palmetto: a copy of the DeltaAI job (anayak2 3727478,
# deltaai/train_bert_mlm_lu_value_maps_anayak2_gh200x4.slurm of snapshot 9b72635) with Palmetto paths.
# The DeltaAI preflight (tests, four-rank two-step run and resume) runs first in the same allocation,
# once, before any training; training starts only after it passes.
set -euo pipefail
source /scratch/shahils/bert_lu_value_maps_palmetto_20261206/code/common.sh
echo "$(date -Is) job=$SLURM_JOB_ID node=$SLURM_JOB_NODELIST restart=${SLURM_RESTART_COUNT:-0}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

exec 9>"$job_dir/cohort.lock"
flock -n 9 || { echo "The LU value-map run already has a trainer."; exit 1; }

if [[ ! -s "$job_dir/preflight.ok" ]]; then
    export PYTHONPATH="$PWD/src:$job_dir/pytest-packages"
    python -c 'import torch, transformers
root = "/scratch/shahils/bert_lu_value_maps_palmetto_20261206/venv/"
assert torch.__file__.startswith(root) and transformers.__file__.startswith(root), (torch.__file__, transformers.__file__)
import pytest
print("torch", torch.__version__, "transformers", transformers.__version__, "pytest", pytest.__version__)'
    python -m pytest -c /dev/null tests/test_fixed_base_lu.py tests/test_lu_value_maps.py tests/test_lgma_attention.py \
        -q -p no:cacheprovider --basetemp "$job_dir/pytest-$SLURM_JOB_ID" -rfE
    python -m pytest -c /dev/null tests/test_bert_integration.py -k fixed_base_lu \
        -q -p no:cacheprovider --basetemp "$job_dir/pytest-bert-$SLURM_JOB_ID" -rfE
    unset PYTHONPATH
    probe="$job_dir/preflight-$SLURM_JOB_ID"
    smoke=(--seed 42 --dataset-name "$inputs_dir/smoke_data" --dataset-config '' --output-dir "$probe/run"
           --max-steps 2 --warmup-steps 1 --logging-steps 1 --eval-steps 1 --save-steps 1)
    "${launch[@]}" "${smoke[@]}" 9>&-
    test -s "$probe/run/checkpoint-1/bert_lu_complete.json"
    before=$(stat -c '%y' "$probe/run/checkpoint-2/bert_lu_complete.json")
    rm "$probe/run/bert_lu_finished.json"
    "${launch[@]}" "${smoke[@]}" --resume-from-checkpoint "$probe/run/checkpoint-1" 9>&-
    test "$(stat -c '%y' "$probe/run/checkpoint-2/bert_lu_complete.json")" != "$before"
    python - "$probe/run" <<'PY'
import json
import math
from pathlib import Path
import sys

directory = Path(sys.argv[1])
run = json.loads((directory / "bert_lu_run.json").read_text())["run"]
state = json.loads((directory / "checkpoint-2/trainer_state.json").read_text())
assert run["world_size"] == 4 and run["gpu_name"].startswith(("NVIDIA H100", "NVIDIA H200")), run["gpu_name"]
assert run["scheduler"] == "linear" and run["num_hidden_layers"] == 12
assert run["lu_value_maps"] is True and run["num_value_generators"] == 0
for row in run["replacement_audit"]:
    assert row["identity_heads"] == [0, 3, 6, 9] and row["lu_init_scale"] == 0.02
    assert row["value_transform"] == "lu" and row["lu_value_maps"] is True
    assert row["gt_mha_config"]["lu_value_maps"] is True
# Plain LU is 14,585,856; LU value maps add 8 maps of 64 x 64 entries per layer.
assert run["parameter_counts"]["attention_block_parameter_count"] == 14_585_856 + 12 * 8 * 64 * 64
assert run["head_coordinate_parameters"] == []
assert state["global_step"] == 2
losses = [row["eval_loss"] for row in state["log_history"] if row.get("step") == 2 and "eval_loss" in row]
assert losses and all(math.isfinite(loss) for loss in losses)
print(json.dumps({"preflight": "passed", "eval_loss_step_2": losses[-1],
                  "attention_block_parameter_count": run["parameter_counts"]["attention_block_parameter_count"]}))
PY
    printf 'Tests and four-rank run and resume passed in Slurm job %s\n' "$SLURM_JOB_ID" > "$job_dir/.preflight.tmp"
    mv "$job_dir/.preflight.tmp" "$job_dir/preflight.ok"
fi

warned=0
trap 'warned=1' USR1
requeue_cohort() {
    if ! scontrol requeue "$SLURM_JOB_ID"; then
        successor=$(sbatch --parsable --dependency="afterany:$SLURM_JOB_ID" "$job_dir/code/train.slurm")
        echo "$(date -Is) queued successor $successor"
    fi
}
latest_step() { python experiments/bert_mlm_run.py "$run_dir" 4; }

for seed in ${SEEDS:-42}; do
    run_dir="$job_dir/runs/bert_base_lu_valuelu_wikitext103_seed${seed}_v1"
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
    elif [[ -n "$(ls -A "$run_dir" | grep -v '^run\.lock$')" ]]; then
        # Palmetto work1 can preempt an attempt before its first checkpoint. With nothing to resume,
        # move that attempt aside and start again from the same seed (the initialization is seeded).
        stash="$run_dir/../aborted_attempts/seed${seed}-$(date +%Y%m%dT%H%M%S)-job${SLURM_JOB_ID}-r${SLURM_RESTART_COUNT:-0}"
        mkdir -p "$stash"
        find "$run_dir" -mindepth 1 -maxdepth 1 ! -name run.lock -exec mv -t "$stash" {} +
        echo "$(date -Is) moved pre-checkpoint attempt to $stash"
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
