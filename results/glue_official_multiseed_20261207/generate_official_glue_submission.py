from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader


TASK_COLUMNS = {
    "cola": ("sentence", None),
    "mnli": ("premise", "hypothesis"),
    "mrpc": ("sentence1", "sentence2"),
    "qnli": ("question", "sentence"),
    "qqp": ("question1", "question2"),
    "rte": ("sentence1", "sentence2"),
    "sst2": ("sentence", None),
    "stsb": ("sentence1", "sentence2"),
    "wnli": ("sentence1", "sentence2"),
    "ax": ("premise", "hypothesis"),
}
EXPECTED_LINES = {
    "AX.tsv": 1105,
    "CoLA.tsv": 1064,
    "MNLI-mm.tsv": 9848,
    "MNLI-m.tsv": 9797,
    "MRPC.tsv": 1726,
    "QNLI.tsv": 5464,
    "QQP.tsv": 390966,
    "RTE.tsv": 3001,
    "SST-2.tsv": 1822,
    "STS-B.tsv": 1380,
    "WNLI.tsv": 147,
}
NUMERIC_TASKS = {"cola", "mrpc", "qqp", "sst2", "wnli"}
LABEL_NAMES = {
    "mnli": ("entailment", "neutral", "contradiction"),
    "ax": ("entailment", "neutral", "contradiction"),
    "qnli": ("entailment", "not_entailment"),
    "rte": ("entailment", "not_entailment"),
}


def materialize_transformers_meta_buffers(model: torch.nn.Module) -> list[str]:
    """Materialize BERT's non-persistent position buffers after assign=True loading."""
    materialized = []
    for module_name, module in model.named_modules():
        for buffer_name, buffer in tuple(module._buffers.items()):
            if buffer is None or not buffer.is_meta:
                continue
            qualified_name = f"{module_name}.{buffer_name}" if module_name else buffer_name
            if buffer_name == "position_ids":
                values = torch.arange(buffer.shape[-1], dtype=buffer.dtype).reshape(1, -1)
                replacement = values.expand(buffer.shape).clone()
            elif buffer_name == "token_type_ids":
                replacement = torch.zeros(buffer.shape, dtype=buffer.dtype)
            elif buffer_name in ("_lu_lower_indices", "_lu_upper_indices"):
                # LU GT-MHA: flat indices of the strict lower/upper triangle, rebuilt exactly as
                # lgma/attention.py registers them (non-persistent, so absent from the checkpoint).
                dim = module.base_dim
                rows, cols = (torch.tril_indices if "lower" in buffer_name else torch.triu_indices)(
                    dim, dim, offset=-1 if "lower" in buffer_name else 1
                )
                replacement = (rows * dim + cols).to(buffer.dtype)
                if replacement.shape != buffer.shape:
                    raise ValueError(f"{qualified_name}: rebuilt {tuple(replacement.shape)}, expected {tuple(buffer.shape)}")
            else:
                raise ValueError(f"unexpected meta buffer after strict loading: {qualified_name}")
            module._buffers[buffer_name] = replacement
            materialized.append(qualified_name)
    remaining = [
        name for name, value in model.named_buffers() if value.is_meta
    ] + [
        name for name, value in model.named_parameters() if value.is_meta
    ]
    if remaining:
        raise ValueError(f"model still contains meta tensors: {remaining}")
    return materialized


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prediction_text(task: str, prediction: float | int) -> str:
    if task == "stsb":
        return f"{min(5.0, max(0.0, float(prediction))):.6f}"
    index = int(prediction)
    if task in NUMERIC_TASKS:
        if index not in (0, 1):
            raise ValueError(f"invalid binary prediction for {task}: {index}")
        return str(index)
    return LABEL_NAMES[task][index]


def run_split(
    *,
    model: torch.nn.Module,
    tokenizer: Any,
    dataset: Any,
    task: str,
    output_path: Path,
    device: torch.device,
    batch_size: int,
) -> dict[str, Any]:
    first, second = TASK_COLUMNS[task]
    ids = [int(value) for value in dataset["idx"]]
    if ids != list(range(len(dataset))):
        raise ValueError(f"{task}: expected contiguous official IDs, got {ids[:5]} ...")

    def collate(indices: list[int]) -> tuple[list[int], dict[str, torch.Tensor]]:
        rows = dataset.select(indices)
        encoded = tokenizer(
            rows[first],
            rows[second] if second else None,
            truncation=True,
            max_length=128,
            padding=True,
            return_tensors="pt",
        )
        return indices, encoded

    loader = DataLoader(
        list(range(len(dataset))),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )
    rows: list[tuple[int, str]] = []
    with torch.inference_mode():
        for indices, encoded in loader:
            encoded = {key: value.to(device) for key, value in encoded.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(**encoded).logits.float().cpu().numpy()
            if not np.all(np.isfinite(logits)):
                raise ValueError(f"{task}: non-finite logits")
            if task == "stsb":
                predictions = np.squeeze(logits, axis=-1)
            else:
                predictions = np.argmax(logits, axis=-1)
            if not np.all(np.isfinite(predictions)):
                raise ValueError(f"{task}: non-finite predictions")
            for local_index, prediction in zip(indices, predictions, strict=True):
                example_id = ids[int(local_index)]
                rows.append((example_id, prediction_text(task, prediction)))

    if [row[0] for row in rows] != ids:
        raise ValueError(f"{task}: prediction IDs changed order")
    output_path.write_text(
        "index\tprediction\n"
        + "".join(f"{example_id}\t{prediction}\n" for example_id, prediction in rows)
    )
    return {
        "task": task,
        "examples": len(rows),
        "lines": len(rows) + 1,
        "sha256": sha256(output_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("gt_mha_lu", "mha", "collaborative"), required=True)
    parser.add_argument("--checkpoint-manifest", type=Path, required=True)
    parser.add_argument("--repo-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    sys.path.insert(0, str(args.repo_dir / "experiments"))
    from load_finetuned_glue_checkpoint import load_finetuned_glue_checkpoint
    from datasets import load_dataset
    from transformers import AutoTokenizer

    manifest = json.loads(args.checkpoint_manifest.read_text())
    checkpoints = manifest[args.method]
    output_dir = args.output_root / args.method
    output_dir.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda:0")

    specs = [
        ("mnli", "mnli", "test_matched", "MNLI-m.tsv"),
        ("mnli", "mnli", "test_mismatched", "MNLI-mm.tsv"),
        ("mnli", "ax", "test", "AX.tsv"),
        ("cola", "cola", "test", "CoLA.tsv"),
        ("sst2", "sst2", "test", "SST-2.tsv"),
        ("mrpc", "mrpc", "test", "MRPC.tsv"),
        ("stsb", "stsb", "test", "STS-B.tsv"),
        ("qqp", "qqp", "test", "QQP.tsv"),
        ("qnli", "qnli", "test", "QNLI.tsv"),
        ("rte", "rte", "test", "RTE.tsv"),
        ("wnli", "wnli", "test", "WNLI.tsv"),
    ]

    results = []
    model_audits = {}
    active_checkpoint = None
    model = None
    tokenizer = None
    for checkpoint_task, dataset_task, split, filename in specs:
        checkpoint = Path(checkpoints[checkpoint_task]["checkpoint_dir"])
        if checkpoint != active_checkpoint:
            saved_manifest = json.loads((checkpoint / "bert_glue_manifest.json").read_text())
            if saved_manifest["attention_type"] != args.method:
                raise ValueError(f"Wrong architecture at {checkpoint}")
            if saved_manifest["task"] != checkpoint_task:
                raise ValueError(f"Wrong task at {checkpoint}")
            if model is not None:
                del model
                torch.cuda.empty_cache()
            model, audit = load_finetuned_glue_checkpoint(checkpoint)
            materialized = materialize_transformers_meta_buffers(model)
            print(f"materialized non-persistent buffers: {materialized}", flush=True)
            model.to(device)
            model.eval()
            model_audits[checkpoint_task] = {
                "total_parameters": sum(p.numel() for p in model.parameters()),
                "parameters_excluding_word_embeddings": sum(
                    p.numel() for name, p in model.named_parameters()
                    if name != "bert.embeddings.word_embeddings.weight"
                ),
                "checkpoint_sha256": sha256(checkpoint / "model.safetensors"),
                "replacement_audit": audit,
            }
            print(f"loaded {checkpoint_task}: {model_audits[checkpoint_task]}", flush=True)
            tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=True)
            active_checkpoint = checkpoint
            expected_layers = 0 if args.method == "mha" else 12
            if len(audit) != expected_layers:
                raise ValueError(
                    f"{args.method}/{checkpoint_task}: expected {expected_layers} replacements, "
                    f"got {len(audit)}"
                )
        dataset = load_dataset("nyu-mll/glue", dataset_task)[split]
        result = run_split(
            model=model,
            tokenizer=tokenizer,
            dataset=dataset,
            task=dataset_task,
            output_path=output_dir / filename,
            device=device,
            batch_size=args.batch_size,
        )
        result.update(
            {
                "file": filename,
                "checkpoint_task": checkpoint_task,
                "checkpoint_dir": str(checkpoint),
                "checkpoint_seed": checkpoints[checkpoint_task]["seed"],
                "checkpoint_learning_rate": checkpoints[checkpoint_task]["learning_rate"],
            }
        )
        if result["lines"] != EXPECTED_LINES[filename]:
            raise ValueError(
                f"{filename}: expected {EXPECTED_LINES[filename]} lines, "
                f"got {result['lines']}"
            )
        results.append(result)
        print(f"wrote {filename}: {result['examples']} predictions", flush=True)

    expected_files = set(EXPECTED_LINES)
    actual_files = {path.name for path in output_dir.glob("*.tsv")}
    if actual_files != expected_files:
        raise ValueError(f"submission files mismatch: {actual_files ^ expected_files}")

    zip_path = args.output_root / f"GT-MHA_GLUE_official_{args.method}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for filename in sorted(expected_files):
            archive.write(output_dir / filename, arcname=filename)
    with zipfile.ZipFile(zip_path) as archive:
        if set(archive.namelist()) != expected_files:
            raise ValueError("ZIP contains missing, extra, or nested files")

    provenance = {
        "method": args.method,
        "official_test_labels_accessed": False,
        "selection_basis": "best validation seed at LR selected by seeds 42-44 mean",
        "wnli_policy": "fixed lr=2e-5, seed=42, four epochs, effective batch 32; no LR sweep",
        "model_audits": model_audits,
        "files": results,
        "zip": str(zip_path),
        "zip_sha256": sha256(zip_path),
    }
    provenance_path = args.output_root / f"GT-MHA_GLUE_official_{args.method}_provenance.json"
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"zip": str(zip_path), "sha256": provenance["zip_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
