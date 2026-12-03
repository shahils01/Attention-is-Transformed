#!/bin/bash
#SBATCH --job-name=bert-lu-valres-preflight
#SBATCH --account=bicn-dtai-gh
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --output=/work/hdd/bicn/anayak2/lgma_jobs/bert_lu_value_pathway_seed42_20261201/%x-%j.log
# Tests, then a four-rank two-step run and a resume on the smoke data. Writes preflight.ok on success.
set -euo pipefail
source /work/hdd/bicn/anayak2/lgma_jobs/bert_lu_value_pathway_seed42_20261201/source/deltaai/bert_lu_value_pathway_common.sh
# The training environment has no pytest. Link the Python module's copy and its pure-Python dependencies
# into a directory of their own, so torch and transformers still come from the training environment.
module_site=/sw/user/python/miniforge3-pytorch-2.12.0/lib/python3.12/site-packages
pytest_dir="$job_dir/pytest-packages-$SLURM_JOB_ID"
mkdir "$pytest_dir"
for package in pytest _pytest pluggy iniconfig pygments; do
    test -d "$module_site/$package"
    ln -s "$module_site/$package" "$pytest_dir/$package"
done
# pytest also installs a one-file module, py.py, beside its packages.
test -f "$module_site/py.py"
ln -s "$module_site/py.py" "$pytest_dir/py.py"
export PYTHONPATH="$PWD/src:$pytest_dir"
python -c 'import torch, transformers
root = "/work/hdd/bicn/anayak2/venvs/lgma-clean/"
assert torch.__file__.startswith(root) and transformers.__file__.startswith(root), (torch.__file__, transformers.__file__)
import pytest
print("pytest", pytest.__version__, pytest.__file__)'
python -m pytest -c /dev/null tests/test_fixed_base_lu.py tests/test_lgma_attention.py \
    -q -p no:cacheprovider --basetemp "$job_dir/pytest-$SLURM_JOB_ID" -rfE
python -m pytest -c /dev/null tests/test_bert_integration.py -k fixed_base_lu \
    -q -p no:cacheprovider --basetemp "$job_dir/pytest-bert-$SLURM_JOB_ID" -rfE
unset PYTHONPATH

probe="$job_dir/preflight-$SLURM_JOB_ID"
smoke=(--seed 42 --dataset-name "$inputs_dir/smoke_data" --dataset-config '' --output-dir "$probe/run"
       --max-steps 2 --warmup-steps 1 --logging-steps 1 --eval-steps 1 --save-steps 1)
"${launch[@]}" "${smoke[@]}"
test -s "$probe/run/checkpoint-1/bert_lu_complete.json"
before=$(stat -c '%y' "$probe/run/checkpoint-2/bert_lu_complete.json")
rm "$probe/run/bert_lu_finished.json"
"${launch[@]}" "${smoke[@]}" --resume-from-checkpoint "$probe/run/checkpoint-1"
test "$(stat -c '%y' "$probe/run/checkpoint-2/bert_lu_complete.json")" != "$before"
python - "$probe/run" <<'PY'
import json
import math
from pathlib import Path
import sys

directory = Path(sys.argv[1])
run = json.loads((directory / "bert_lu_run.json").read_text())["run"]
state = json.loads((directory / "checkpoint-2/trainer_state.json").read_text())
assert run["world_size"] == 4 and run["gpu_name"] == "NVIDIA GH200 120GB"
assert run["scheduler"] == "linear" and run["num_hidden_layers"] == 12
assert run["num_value_generators"] == 8
for row in run["replacement_audit"]:
    assert row["identity_heads"] == [0, 3, 6, 9] and row["lu_init_scale"] == 0.02
    assert row["value_transform"] == "residual" and row["num_value_generators"] == 8
    config = row["gt_mha_config"]
    assert config["theta_init"] == "random_sphere" and config["theta_init_scale"] == 0.02
    assert config["generator_init_scale"] == 0.02 and config["generator_mixing"] == "softmax"
# Plain LU is 14,585,856; the value pathway adds 8 x 64 x 64 generators and 12 x 8 coordinates per layer.
assert run["parameter_counts"]["attention_block_parameter_count"] == 14_585_856 + 12 * (8 * 64 * 64 + 12 * 8)
coordinates = run["head_coordinate_parameters"]
assert len(coordinates) == 12 and all(name.endswith("gt_attention.value_theta") for name in coordinates)
assert state["global_step"] == 2
losses = [row["eval_loss"] for row in state["log_history"] if row.get("step") == 2 and "eval_loss" in row]
assert losses and all(math.isfinite(loss) for loss in losses)
print(json.dumps({"preflight": "passed", "eval_loss_step_2": losses[-1],
                  "attention_block_parameter_count": run["parameter_counts"]["attention_block_parameter_count"]}))
PY
printf 'Tests and four-rank run and resume passed in Slurm job %s\n' "$SLURM_JOB_ID" > "$job_dir/.preflight.tmp"
mv "$job_dir/.preflight.tmp" "$job_dir/preflight.ok"
