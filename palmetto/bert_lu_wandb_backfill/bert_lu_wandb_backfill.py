"""Upload the BERT LU GT-MHA pretraining history to W&B from saved checkpoints.

The LU cohort (deltaai/train_bert_mlm_lu_anayak2_gh200x4.slurm) trains with --report-to none.
Every checkpoint's trainer_state.json holds the full log history, so this script reads the newest
complete checkpoint of each seed and logs the rows it has not uploaded yet, under the names the
Hugging Face W&B callback would have used (train/loss, eval/loss, x-axis train/global_step).
It only reads the run directories; its own state lives in --state-dir.

DeltaAI rejects jobs without a GPU and its queue was full, so the small JSON files are mirrored to
Palmetto (mirror_and_upload.sh) and this runs there in a CPU-only job (upload.slurm).
"""
import argparse
import json
from pathlib import Path
import time

import wandb

parser = argparse.ArgumentParser()
parser.add_argument("--runs", type=Path, required=True, help="directory holding the run directories")
parser.add_argument("--state-dir", type=Path, required=True)
parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
parser.add_argument("--project", default="bert-gt-mha")
parser.add_argument("--entity", default="i2rLAB")
parser.add_argument("--poll-seconds", type=int, default=600)
parser.add_argument("--max-hours", type=float, default=47.0)
parser.add_argument("--once", action="store_true", help="upload what is saved now and exit instead of polling")
args = parser.parse_args()
deadline = time.time() + 3600 * args.max_hours
args.state_dir.mkdir(parents=True, exist_ok=True)


def latest_history(run_dir):
    """Log history of the newest complete checkpoint, or of the final trainer state if it is longer."""
    best = []
    checkpoints = sorted(run_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]), reverse=True)
    candidates = [c / "trainer_state.json" for c in checkpoints if (c / "bert_lu_complete.json").is_file()][:1]
    candidates.append(run_dir / "trainer_state.json")
    for path in candidates:
        try:  # checkpoints rotate while training runs
            history = json.loads(path.read_text())["log_history"]
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        if len(history) > len(best):
            best = history
    return best


def rename(row):
    """The key mapping of transformers.integrations.WandbCallback."""
    out = {"train/global_step": row["step"]}
    for key, value in row.items():
        if key == "step":
            continue
        if key.startswith("eval_"):
            out["eval/" + key[len("eval_"):]] = value
        elif key.startswith("test_"):
            out["test/" + key[len("test_"):]] = value
        else:
            out["train/" + key] = value
    return out


def start(seed, run_dir, resumed_before):
    name = run_dir.name
    meta = json.loads((run_dir / "bert_lu_run.json").read_text())["run"]
    config = dict(meta["arguments"])
    config.update({k: v for k, v in meta.items() if isinstance(v, (str, int, float, bool))})
    # No system metrics: they would describe this uploader's node, not the training node.
    try:
        settings = wandb.Settings(x_disable_stats=True)
    except Exception:  # older wandb spells it with a leading underscore
        settings = wandb.Settings(_disable_stats=True)
    run = wandb.init(project=args.project, entity=args.entity, id=name, name=name, resume="allow",
                     config=config, tags=["gt_mha_lu", "backfilled-from-trainer-state"],
                     notes="Trained with --report-to none; history uploaded from checkpoint trainer_state.json.",
                     settings=settings)
    if run.resumed and not resumed_before:
        run.finish()
        raise SystemExit(f"W&B run {name} already exists and was not created by this script; not touching it.")
    wandb.define_metric("train/global_step")
    wandb.define_metric("*", step_metric="train/global_step", step_sync=True)
    return run


for seed in args.seeds:
    run_dir = args.runs / f"bert_base_lu_wikitext103_seed{seed}_v1"
    marker = args.state_dir / f"seed{seed}.json"
    state = json.loads(marker.read_text()) if marker.is_file() else {"rows": 0, "last_step": 0}
    run = None
    while True:
        finished = (run_dir / "bert_lu_finished.json").is_file()
        history = latest_history(run_dir) if run_dir.is_dir() else []
        # After a resume the history is the checkpoint's; never go back before what is uploaded.
        if 0 < state["rows"] <= len(history) and history[state["rows"] - 1]["step"] == state["last_step"]:
            new = history[state["rows"]:]
        else:
            new = [row for row in history if row["step"] > state["last_step"]]
        if new:
            if run is None:
                run = start(seed, run_dir, resumed_before=marker.is_file())
            for row in new:
                run.log(rename(row))
            state = {"rows": len(history), "last_step": new[-1]["step"]}
            temporary = marker.with_suffix(".tmp")
            temporary.write_text(json.dumps(state) + "\n")
            temporary.replace(marker)
            print(f"{time.strftime('%F %T')} seed {seed}: uploaded {len(new)} rows through step {state['last_step']}",
                  flush=True)
        if finished or args.once:
            break
        if time.time() > deadline:
            if run is not None:
                run.finish()
            raise SystemExit(f"Time budget reached with seed {seed} unfinished; resubmit to continue.")
        time.sleep(args.poll_seconds)
    if run is not None:
        run.finish()
    print(f"{time.strftime('%F %T')} seed {seed}: {'finished' if finished else 'in progress'}, "
          f"{state['rows']} rows uploaded through step {state['last_step']}", flush=True)
