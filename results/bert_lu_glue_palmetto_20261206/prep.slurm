#!/bin/bash
#SBATCH --job-name=glue-lu-prep
#SBATCH --account=cuuser_yue6_imitation_learning_shahil
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/shahils/bert_lu_glue_palmetto_20261206/logs/%x-%j.log
# CPU only. Builds the offline GLUE dataset caches once (so array tasks never race on them), loads the
# glue metric offline, and checks each LU encoder: gt_mha_state_dict.pt (read by the GLUE loader) equals
# checkpoint-100000/model.safetensors, and the sequence classifier is LU with plain values.
set -euo pipefail
source /scratch/shahils/bert_lu_glue_palmetto_20261206/code_launch/env.sh
python -u experiments/cache_glue_tasks.py --tasks cola sst2 mrpc stsb qqp mnli qnli rte wnli
python -u - <<'PY'
import json, evaluate, torch
from pathlib import Path
from safetensors.torch import load_file
from lgma.bert import load_bert_masked_lm, load_bert_sequence_classifier
for task in ["cola", "sst2", "mrpc", "stsb", "qqp", "mnli", "qnli", "rte", "wnli"]:
    evaluate.load("glue", task)
print("glue metric modules load offline", flush=True)
G = Path("/scratch/shahils/bert_lu_glue_palmetto_20261206")
for seed in (42, 43, 44):
    d = G / "models" / f"bert_base_lu_wikitext103_seed{seed}_v1"
    model, _ = load_bert_masked_lm(str(d))
    state = model.state_dict()
    reference = load_file(str(d / "checkpoint-100000" / "model.safetensors"))
    assert all(torch.equal(state[k], v) for k, v in reference.items()), seed
    clf, audit = load_bert_sequence_classifier(str(d), num_labels=3, attention_type="gt_mha_lu")
    types = {row["attention_type"] for row in audit}
    values = {row.get("gt_mha_config", {}).get("value_transform", "none") for row in audit}
    assert types == {"gt_mha_lu"} and values <= {"none"}, (types, values)
    run = json.loads((d / "bert_lu_run.json").read_text())["run"]
    print(json.dumps({"seed": seed, "state_dict_equals_step_100000": len(reference),
                      "attention_types": sorted(types), "value_transform": sorted(values),
                      "attention_block_parameters": run["parameter_counts"]["attention_block_parameter_count"],
                      "classifier_parameters": sum(p.numel() for p in clf.parameters())}), flush=True)
PY
echo PREP_OK
