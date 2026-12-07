"""Reload each selected checkpoint the way the submission script does and recompute its validation
score; it must agree with the trainer's eval_results.json. Catches a loader or tokenization mismatch
before any test prediction is written.

usage: verify_validation.py REPO_DIR SELECTED_JSON METHOD
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import evaluate
import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

repo, method = Path(sys.argv[1]), sys.argv[3]
selected = json.loads(Path(sys.argv[2]).read_text())[method]
expected_layers = 0 if method == "mha" else 12
sys.path.insert(0, str(repo / "experiments"))
from load_finetuned_glue_checkpoint import load_finetuned_glue_checkpoint  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from generate_official_glue_submission import TASK_COLUMNS, materialize_transformers_meta_buffers  # noqa: E402

TOLERANCE = 0.005
device = torch.device("cuda:0")
failures = []
for task, row in selected.items():
    checkpoint = Path(row["checkpoint_dir"])
    model, audit = load_finetuned_glue_checkpoint(checkpoint)
    assert len(audit) == expected_layers, (task, len(audit))
    materialize_transformers_meta_buffers(model)
    model.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=True)
    split = "validation_matched" if task == "mnli" else "validation"
    data = load_dataset("nyu-mll/glue", task)[split]
    first, second = TASK_COLUMNS[task]
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(data), 128):
            rows = data[start:start + 128]
            encoded = tokenizer(rows[first], rows[second] if second else None, truncation=True,
                                max_length=128, padding=True, return_tensors="pt").to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs.append(model(**encoded).logits.float().cpu().numpy())
    logits = np.concatenate(outputs)
    predictions = np.squeeze(logits, axis=-1) if task == "stsb" else np.argmax(logits, axis=-1)
    scores = evaluate.load("glue", task).compute(predictions=predictions, references=data["label"])
    if row["validation_metric"] == "eval_combined_score":
        recomputed = float(np.mean(list(scores.values())))
    else:
        recomputed = float(scores[row["validation_metric"].removeprefix("eval_")])
    delta = recomputed - row["validation_score"]
    print(json.dumps({"task": task, "trainer": row["validation_score"], "reloaded": recomputed,
                      "delta": delta}), flush=True)
    if abs(delta) > TOLERANCE:
        failures.append(task)
    del model
    torch.cuda.empty_cache()
if failures:
    raise SystemExit(f"validation scores do not reproduce for {failures}")
print("VALIDATION_REPRODUCED")
