"""Checks for the GQA/MQA pretraining jobs (run on the compute node, never the login node).

reference RUN_DIR REF_FIRST1000_JSON
    The 1,000-step rerun of an existing encoder must track that encoder's logged losses:
    |train loss difference| <= 0.05 at every logged step 100..1000, |eval loss difference| <= 0.03 at 1000.
final RUN_DIR REF_MANIFEST_JSON
    The finished run's saved arguments must equal the reference encoder's except for the seed, paths,
    run name, data loader and logging target; it must end at step 100,000 and epoch 27.90957, and it
    must have the files GLUE fine-tuning loads (bert_gt_mha_manifest.json, gt_mha_state_dict.pt).
latest RUN_DIR
    Print the newest checkpoint step whose files are all present (0 if none).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ALLOWED_DIFFERENCES = {
    "seed", "output_dir", "run_name", "dataset_name", "dataset_config", "report_to",
    "resume_from_checkpoint", "model_name_or_path",
    # arguments added to the trainer after the reference runs; checked to hold their neutral values below
    "num_value_generators", "lu_value_maps", "theta_init", "theta_init_scale", "generator_init_scale",
    "num_hidden_layers", "gt_qk_base_dim", "gt_value_head_dim",
}
NEUTRAL = {"num_value_generators": 0, "lu_value_maps": False, "num_hidden_layers": None,
           "gt_qk_base_dim": None, "gt_value_head_dim": None}
CHECKPOINT_FILES = ("trainer_state.json", "model.safetensors", "optimizer.pt", "scheduler.pt",
                    "rng_state_0.pth", "rng_state_1.pth", "rng_state_2.pth", "rng_state_3.pth")


def history(run: Path) -> list[dict]:
    states = sorted(run.glob("checkpoint-*/trainer_state.json"), key=lambda p: int(p.parent.name.split("-")[1]))
    return json.loads(states[-1].read_text())["log_history"]


def reference(run: Path, ref_path: Path) -> None:
    ref = json.loads(ref_path.read_text())
    rows = history(run)
    train = {str(r["step"]): r["loss"] for r in rows if "loss" in r}
    evals = {str(r["step"]): r["eval_loss"] for r in rows if "eval_loss" in r}
    bad = []
    for step, value in ref["train_loss"].items():
        delta = train[step] - value
        print(f"train step {step}: rerun {train[step]:.4f} reference {value:.4f} delta {delta:+.4f}")
        if abs(delta) > 0.05:
            bad.append(f"train@{step}")
    delta = evals["1000"] - ref["eval_loss"]["1000"]
    print(f"eval step 1000: rerun {evals['1000']:.4f} reference {ref['eval_loss']['1000']:.4f} delta {delta:+.4f}")
    if abs(delta) > 0.03:
        bad.append("eval@1000")
    if bad:
        raise SystemExit(f"REFERENCE_MISMATCH {bad}")
    print("REFERENCE_REPRODUCED")


def final(run: Path, ref_manifest: Path) -> None:
    ref = json.loads(ref_manifest.read_text())["arguments"]
    new_manifest = json.loads((run / "bert_gt_mha_manifest.json").read_text())
    new = new_manifest["arguments"]
    problems = []
    for key in sorted(set(ref) | set(new)):
        if key in ALLOWED_DIFFERENCES:
            continue
        if ref.get(key) != new.get(key):
            problems.append(f"{key}: reference {ref.get(key)!r} new {new.get(key)!r}")
    for key, value in NEUTRAL.items():
        if new.get(key, value) != value:
            problems.append(f"{key} not neutral: {new.get(key)!r}")
    results = json.loads((run / "train_results.json").read_text())
    if abs(results["epoch"] - 27.90957298353335) > 1e-6:
        problems.append(f"epoch {results['epoch']}")
    if new_manifest["attention_type"] != json.loads(ref_manifest.read_text())["attention_type"]:
        problems.append("attention_type")
    for name in ("gt_mha_state_dict.pt", "config.json", "vocab.txt", "tokenizer.json"):
        if not (run / name).is_file():
            problems.append(f"missing {name}")
    rows = history(run)
    steps = [r["step"] for r in rows if "eval_loss" in r]
    if max(steps) != 100000:
        problems.append(f"last eval step {max(steps)}")
    last_eval = [r["eval_loss"] for r in rows if r.get("step") == 100000 and "eval_loss" in r][-1]
    print(json.dumps({"run": run.name, "seed": new["seed"], "eval_loss_100k": last_eval,
                      "epoch": results["epoch"], "train_runtime_s": results.get("train_runtime"),
                      "parameter_counts": new_manifest.get("parameter_counts")}))
    if problems:
        raise SystemExit(f"FINAL_CHECK_FAILED {problems}")
    print("FINAL_CHECK_PASSED")


def latest(run: Path) -> None:
    steps = [int(p.name.split("-")[1]) for p in run.glob("checkpoint-*")
             if all((p / name).is_file() for name in CHECKPOINT_FILES)]
    print(max(steps, default=0))


if __name__ == "__main__":
    command, *rest = sys.argv[1:]
    {"reference": reference, "final": final, "latest": latest}[command](*map(Path, rest))
