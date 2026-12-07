"""Pick the GLUE test-submission checkpoint per task for one LU encoder.

Same rule as the baseline submissions: at the learning rate selected from the seed 42-44 means
(finals.txt, written by select_and_finals.slurm), take the run with the highest validation score
among fine-tuning seeds 42-46; ties go to the smaller seed. WNLI is the fixed lr 2e-5, seed 42 run.
Only validation scores are read; no test labels exist locally.

usage: resolve_lu_checkpoints.py RUNS_DIR FINALS_TXT PRETRAIN_SEED OUTPUT_JSON
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

runs, finals, pseed, output = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
TASKS = ("mnli", "qqp", "qnli", "sst2", "cola", "mrpc", "stsb", "rte")


def run_dir(task: str, lr: str, seed: int, stage: str) -> Path:
    return runs / f"glue_lu_papersweep_v1_{task}_gt_mha_lu_s{pseed}_lr{lr.replace('e-', 'em')}_seed{seed}_{stage}"


def record(path: Path, task: str, metric: str, lr: str, seed: int, stage: str) -> dict:
    manifest = json.loads((path / "bert_glue_manifest.json").read_text())
    args = manifest["arguments"]
    assert manifest["attention_type"] == "gt_mha_lu" and manifest["task"] == task, path
    assert float(args["learning_rate"]) == float(lr) and int(args["seed"]) == seed, path
    metrics = json.loads((path / "eval_results.json").read_text())
    return {
        "checkpoint_dir": str(path),
        "learning_rate": lr,
        "seed": seed,
        "stage": stage,
        "validation_loss": metrics["eval_loss"],
        "validation_metric": f"eval_{metric}",
        "validation_score": metrics[f"eval_{metric}"],
    }


selected_lr, metric_of = {}, {}
for line in finals.read_text().splitlines():
    p, task, lr, _seed, _stage, _epochs, metric, _accum = line.split()
    if int(p) == pseed:
        assert selected_lr.setdefault(task, lr) == lr, (task, lr)
        metric_of[task] = metric
assert set(selected_lr) == set(TASKS), sorted(selected_lr)

chosen, candidates = {}, {}
for task in TASKS:
    lr, metric = selected_lr[task], metric_of[task]
    rows = [record(run_dir(task, lr, s, "grid"), task, metric, lr, s, "grid") for s in (42, 43, 44)]
    rows += [record(run_dir(task, lr, s, "final"), task, metric, lr, s, "final") for s in (45, 46)]
    candidates[task] = rows
    chosen[task] = max(rows, key=lambda row: (row["validation_score"], -row["seed"]))
chosen["wnli"] = record(run_dir("wnli", "2e-5", 42, "fixed"), "wnli", "accuracy", "2e-5", 42, "fixed")

output.write_text(json.dumps({"gt_mha_lu": chosen, "candidates": candidates}, indent=2) + "\n")
for task, row in chosen.items():
    print(f"{task:5s} lr={row['learning_rate']} seed={row['seed']} {row['validation_metric']}={row['validation_score']:.4f}")
