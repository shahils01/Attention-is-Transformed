#!/usr/bin/env python3
"""Deterministic, nonwrapping FineWeb pretraining (torchrun or single process)."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import timedelta
import hashlib
import inspect
import json
import math
import os
import platform
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from lgma.pretraining import (TokenStream, build_pretraining_model,
                              effective_model_manifest, rank_block_ids)

DEFAULTS = {
    "schema_version": 1,
    "model": {"vocab_size": 50257, "d_model": 2048, "n_heads": 16,
              "n_layers": 24, "ffn_dim": 8192, "max_seq_len": 2048,
              "dropout": 0.0, "attention_type": "mha", "seed": 0,
              "activation_checkpointing": False, "loss_chunk_size": 256},
    "data": {"root": "", "expected_fingerprint": "07c49c4c790c0463266102c426c1bb09423d09c09c2412c388309c8b0ff1d46e",
             "seq_len": 2048, "train_target_tokens": 29999999999},
    "training": {"seed": 0, "world_size": 4, "micro_batch_size": 4,
                 "grad_accum_steps": 16, "precision": "bf16", "tf32": False,
                 "peak_lr": 0.0003, "min_lr": 0.00003,
                 "warmup_target_tokens": 300000000, "weight_decay": 0.1,
                 "adam_beta1": 0.9, "adam_beta2": 0.95, "grad_clip": 1.0,
                 "eval_interval_updates": 1000, "eval_subset_targets": 1048576,
                 "checkpoint_interval_updates": 1000,
                 "milestone_targets": [5000000000, 10000000000, 20000000000, 29999999999],
                 "preflight_warmup_updates": 2, "preflight_measured_updates": 3}}
MODEL_EXTRA = {"kv_lora_rank", "q_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim", "rope_theta", "rms_norm_eps", "theta_init", "theta_init_scale", "generator_init_scale", "num_base_heads",
               "talking_heads_backend", "talking_heads_init", "num_generators", "generator_type", "generator_mixing", "value_transform",
               "metric_beta", "value_beta", "stabilize_generators", "normalize_generators",
               "logit_scale_mode", "learn_head_temperature", "head_dim", "num_kv_heads",
               "lu_init_scale", "fuse_lu_queries"}


def load_config(path):
    raw = json.loads(Path(path).read_text())
    if set(raw) - set(DEFAULTS):
        raise ValueError(f"unknown config sections: {sorted(set(raw) - set(DEFAULTS))}")
    config = {"schema_version": raw.get("schema_version", 1)}
    if config["schema_version"] != 1:
        raise ValueError("unsupported config schema_version")
    for section in ("model", "data", "training"):
        given = raw.get(section, {})
        allowed = set(DEFAULTS[section]) | (MODEL_EXTRA if section == "model" else set())
        if set(given) - allowed:
            raise ValueError(f"unknown {section} keys: {sorted(set(given) - allowed)}")
        config[section] = DEFAULTS[section] | given
    m, d, t = (config[s] for s in ("model", "data", "training"))
    for section, keys in ((m, ("vocab_size", "d_model", "n_heads", "n_layers", "ffn_dim", "max_seq_len", "loss_chunk_size")),
                          (d, ("seq_len", "train_target_tokens")),
                          (t, ("world_size", "micro_batch_size", "grad_accum_steps", "preflight_measured_updates", "eval_subset_targets"))):
        for key in keys:
            if type(section[key]) is not int or section[key] <= 0:
                raise ValueError(f"{key} must be a positive integer")
    for key in ("warmup_target_tokens", "eval_interval_updates", "checkpoint_interval_updates", "preflight_warmup_updates"):
        if type(t[key]) is not int or t[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    if t["precision"] not in ("bf16", "fp32") or type(t["tf32"]) is not bool:
        raise ValueError("precision must be bf16 or fp32, tf32 must be boolean")
    if not 0 <= t["min_lr"] <= t["peak_lr"] or t["peak_lr"] <= 0:
        raise ValueError("require 0 <= min_lr <= peak_lr and peak_lr > 0")
    if not (0 <= t["adam_beta1"] < 1 and 0 <= t["adam_beta2"] < 1) or t["weight_decay"] < 0 or t["grad_clip"] <= 0:
        raise ValueError("invalid AdamW or clipping settings")
    if d["seq_len"] > m["max_seq_len"] or m["d_model"] % m["n_heads"]:
        raise ValueError("incompatible model dimensions or sequence length")
    if not d["root"]:
        raise ValueError("data.root is required")
    d["root"] = str(Path(d["root"]).expanduser().resolve())
    milestones = t["milestone_targets"]
    if any(type(x) is not int or x <= 0 for x in milestones) or milestones != sorted(set(milestones)):
        raise ValueError("milestone_targets must be strictly increasing positive integers")
    if m["attention_type"] == "gt_mha_residual":
        for key, value in {"theta_init": "balanced_simplex", "theta_init_scale": 4.0, "generator_init_scale": 0.02}.items():
            if key in m and m[key] != value:
                raise ValueError(f"fresh GT-MHA requires {key}={value!r}")
            m[key] = value
    return config


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_identity():
    paths = set((ROOT / "src").rglob("*.py")) | set((ROOT / "experiments").glob("*.py"))
    for pattern in ("pyproject.toml", "requirements*.txt", "*lock*"):
        paths.update(p for p in ROOT.glob(pattern) if p.is_file())
    hashes = {str(p.relative_to(ROOT)): sha256(p) for p in sorted(paths)}
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    return {"revision": revision, "sha256": hashes}


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def atomic_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as handle:
        torch.save(value, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def lr_for_tokens(consumed, config):
    t, budget = config["training"], config["data"]["train_target_tokens"]
    warmup = t["warmup_target_tokens"]
    if warmup and consumed <= warmup:
        return t["peak_lr"] * consumed / warmup
    progress = min(1.0, max(0.0, (consumed - warmup) / max(1, budget - warmup)))
    return t["min_lr"] + 0.5 * (t["peak_lr"] - t["min_lr"]) * (1 + math.cos(math.pi * progress))


def bounded_batch(stream, blocks, seq_len, device, target):
    inputs, labels, _ = stream.batch(blocks, seq_len, device)
    for row, block in enumerate(blocks):
        keep = max(0, min(seq_len, target - block * seq_len))
        labels[row, keep:] = -100
    return inputs, labels, int(labels.ne(-100).sum().item())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="JSON run configuration")
    parser.add_argument("--mode", choices=("train", "preflight"), default="train")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume", help="checkpoint path or latest")
    parser.add_argument("--wandb-project")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-name")
    parser.add_argument("--max-updates", type=int)
    parser.add_argument("--deadline-seconds", "--max-runtime-seconds", dest="deadline_seconds", type=float)
    parser.add_argument("--stop-request-file", help="stop at next update boundary when this file exists")
    args = parser.parse_args(argv)
    if args.max_updates is not None and args.max_updates <= 0:
        parser.error("--max-updates must be positive")
    if args.deadline_seconds is not None and args.deadline_seconds <= 0:
        parser.error("--deadline-seconds must be positive")
    if args.mode == "preflight" and args.resume:
        parser.error("preflight must start fresh")
    if (args.wandb_entity or args.wandb_name) and not args.wandb_project:
        parser.error("--wandb-entity/name require --wandb-project")
    program_started = time.monotonic()
    config = load_config(args.config)
    t, d = config["training"], config["data"]
    rank, world, local_rank = (int(os.environ.get(k, v)) for k, v in (("RANK", "0"), ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0")))
    if world != t["world_size"]:
        raise ValueError(f"configured world_size={t['world_size']} differs from actual {world}")
    cuda = torch.cuda.is_available()
    device = torch.device("cuda", local_rank) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(minutes=30))
    def barrier():
        if world > 1:
            dist.barrier()
    def sum_tensor(value):
        if world > 1:
            dist.all_reduce(value, op=dist.ReduceOp.SUM)
        return value
    out = Path(args.output_dir).expanduser().resolve()
    # The immutable builder READY receipt attests full shard checksum verification.
    # Startup checks small control artifacts and all shard sizes without rereading 60 GB.
    train = TokenStream(d["root"], "train", d["expected_fingerprint"], verify_hashes=False)
    validation = TokenStream(d["root"], "validation", d["expected_fingerprint"], verify_hashes=False)
    test = TokenStream(d["root"], "test", d["expected_fingerprint"], verify_hashes=False)
    data_receipts = {}
    if rank == 0:
        root = Path(d["root"])
        for name, key in (("protocol.json", "protocol_sha256"), ("tokenizer.json", "tokenizer_sha256")):
            if sha256(root / name) != train.metadata[key]:
                raise ValueError(f"dataset {name} checksum mismatch")
        ready_path = root / "READY.json"
        ready = json.loads(ready_path.read_text())
        if (ready.get("dataset_fingerprint_sha256") != train.metadata["dataset_fingerprint_sha256"]
                or ready.get("all_final_shards_verified") is not True):
            raise ValueError("dataset READY receipt does not attest verified final shards")
        data_receipts = {name: sha256(root / name) for name in
                         ("READY.json", "SHA256SUMS") if (root / name).is_file()}
    if world > 1:
        receipts = [data_receipts]
        dist.broadcast_object_list(receipts, src=0)
        data_receipts = receipts[0]
    barrier()
    if d["train_target_tokens"] > train.target_tokens:
        raise ValueError("training target exceeds available nonwrapping predicted labels")
    if config["model"]["vocab_size"] != train.metadata["vocab_size"]:
        raise ValueError("model vocabulary size differs from verified dataset tokenizer")
    runtime = {"python_version": platform.python_version(), "machine": platform.machine(), "torch_version": str(torch.__version__), "cuda_version": torch.version.cuda,
               "cudnn_version": torch.backends.cudnn.version(), "device_type": device.type,
               "gpu": torch.cuda.get_device_name(device) if cuda else None,
               "compute_capability": list(torch.cuda.get_device_capability(device)) if cuda else None,
               "optimizer": {"name": "AdamW", "eps": 1e-8, "fused": cuda},
               "master_parameter_dtype": "float32", "autocast_precision": t["precision"], "tf32": t["tf32"]}
    identity = {"config": config, "source": source_identity(), "world_size": world,
                "dataset_metadata_sha256": sha256(Path(d["root"]) / "dataset_metadata.json"),
                "dataset_fingerprint": train.metadata.get("dataset_fingerprint_sha256"),
                "data_receipts": data_receipts, "runtime": runtime,
                "tokenizer_sha256": train.metadata["tokenizer_sha256"],
                "protocol_sha256": train.metadata["protocol_sha256"],
                "stored_tokens_by_split": {name: int(train.metadata["splits"][name]["tokens"])
                                           for name in ("train", "validation", "test")},
                "predicted_target_budget": d["train_target_tokens"]}
    identity_digest = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    torch.backends.cuda.matmul.allow_tf32 = t["tf32"]
    torch.backends.cudnn.allow_tf32 = t["tf32"]
    random.seed(t["seed"] + rank)
    np.random.seed((t["seed"] + rank) % 2**32)
    torch.manual_seed(t["seed"] + rank)
    if cuda:
        torch.cuda.manual_seed_all(t["seed"] + rank)
    torch.set_default_dtype(torch.float32)
    model = build_pretraining_model(config["model"]).to(device)
    effective = effective_model_manifest(model, config["model"])
    decay, no_decay = [], []
    for _, parameter in model.named_parameters():
        (decay if parameter.ndim >= 2 else no_decay).append(parameter)
    groups = [{"params": decay, "weight_decay": t["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}]
    options = dict(lr=t["peak_lr"], betas=(t["adam_beta1"], t["adam_beta2"]), eps=1e-8)
    if cuda:
        options["fused"] = True
    optimizer = torch.optim.AdamW(groups, **options)
    capacity = world * t["micro_batch_size"] * t["grad_accum_steps"] * d["seq_len"]

    completed, consumed, reached = 0, 0, []
    initialization = None
    if args.resume:
        resume = Path(args.resume)
        if args.resume == "latest":
            latest = json.loads((out / "checkpoints" / "latest.json").read_text())
            resume = out / "checkpoints" / latest["path"]
            if sha256(resume) != latest["sha256"]:
                raise ValueError("latest checkpoint checksum mismatch")
        load_options = {"map_location": "cpu"}
        if "weights_only" in inspect.signature(torch.load).parameters:
            load_options["weights_only"] = False
        saved = torch.load(resume, **load_options)
        if saved["identity"] != identity:
            raise ValueError("resume rejected: config, source, dataset or world-size identity differs")
        completed, consumed, reached = saved["completed_updates"], saved["consumed_targets"], saved["reached_milestones"]
        budget = d["train_target_tokens"]
        if (type(completed) is not int or type(consumed) is not int
                or not 0 <= completed <= math.ceil(budget / capacity)
                or not 0 <= consumed <= budget or consumed != min(completed * capacity, budget)):
            raise ValueError("resume rejected: inconsistent completed update/token progress")
        if len(saved["rng_by_rank"]) != world:
            raise ValueError("resume rejected: missing rank RNG states")
        if reached != [x for x in t["milestone_targets"] if x <= consumed]:
            raise ValueError("resume rejected: inconsistent milestone history")
        initialization = saved["initialization"]
        evidence = out / initialization["path"]
        if not evidence.is_file() or sha256(evidence) != initialization["sha256"]:
            raise ValueError("resume requires unchanged original step-zero evidence in output-dir")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
    else:
        if rank == 0:
            if out.exists() and any(out.iterdir()):
                raise ValueError("fresh runs require an empty isolated output-dir")
            out.mkdir(parents=True, exist_ok=True)
            atomic_json(out / "manifest.json", {**identity, "mode": args.mode, "effective_model": effective, "runtime": runtime})
            initial_path = out / "initialization" / "step_zero.pt"
            atomic_save(initial_path, {"model": model.state_dict(), "identity": identity, "effective_model": effective})
            initialization = {"path": str(initial_path.relative_to(out)), "sha256": sha256(initial_path)}
            atomic_json(out / "initialization" / "manifest.json", {**initialization, "effective_model": effective, "identity": identity})
        if world > 1:
            values = [initialization]
            dist.broadcast_object_list(values, src=0)
            initialization = values[0]
    barrier()
    def write_status(state, **fields):
        # A stop receipt is only authoritative after every rank committed its
        # update-boundary checkpoint and reached this synchronization point.
        barrier()
        if rank == 0:
            atomic_json(out / "run_status.json", {
                "state": state, "completed_updates": completed,
                "consumed_targets": consumed, "identity_sha256": identity_digest,
                "job_id": os.environ.get("SLURM_JOB_ID"),
                "launch_id": os.environ.get("GT_MHA_LAUNCH_ID"), **fields})
        barrier()
    write_status("running")
    wrapped = DistributedDataParallel(model, device_ids=[local_rank] if cuda else None) if world > 1 else model
    wandb_run = None
    if rank == 0:
        tracking_path = out / "tracking.json"
        tracking = json.loads(tracking_path.read_text()) if args.resume and tracking_path.exists() else None
        if tracking is not None:
            for key, requested in (("project", args.wandb_project), ("entity", args.wandb_entity), ("name", args.wandb_name)):
                if requested is not None and requested != tracking[key]:
                    raise ValueError(f"resume W&B {key} differs from persisted tracking identity")
        elif args.wandb_project:
            tracking = {"run_id": uuid.uuid4().hex, "project": args.wandb_project,
                        "entity": args.wandb_entity, "name": args.wandb_name}
            # Persist first so an initialization interruption cannot fragment
            # the logical tracking run on a subsequent scheduler allocation.
            atomic_json(tracking_path, tracking)
        if tracking is not None:
            import wandb
            wandb_run = wandb.init(project=tracking["project"], entity=tracking["entity"],
                                  name=tracking["name"], id=tracking["run_id"], resume="allow",
                                  config=config, dir=str(out))
    if args.resume:
        # Setup must not consume any portion of the checkpoint continuation RNG.
        restore_rng(saved["rng_by_rank"][rank])
        del saved  # Release checkpoint tensor copies before the first update.
    def log(event):
        event=dict(event)
        if "loss" in event:
            prefix="train" if event.get("event")=="train" else event.get("split")
            if prefix:
                event[prefix+"/loss"]=event["loss"]
        if rank == 0:
            with (out / "metrics.jsonl").open("a") as handle:
                handle.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
            print(json.dumps(event, sort_keys=True, allow_nan=False), flush=True)
            if wandb_run:
                wandb_run.log(event, step=completed)
    def autocast():
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16) if t["precision"] == "bf16" else nullcontext()
    def evaluate(stream, limit, name):
        target = min(stream.target_tokens, limit) if limit is not None else stream.target_tokens
        total = torch.zeros(2, dtype=torch.float64, device=device)
        model.eval()
        with torch.no_grad():
            blocks = math.ceil(target / d["seq_len"])
            # All ranks may have different eval batch counts: no DDP forward collectives.
            for first in range(rank * t["micro_batch_size"], blocks, world * t["micro_batch_size"]):
                ids = list(range(first, min(first + t["micro_batch_size"], blocks)))
                x, y, count = bounded_batch(stream, ids, d["seq_len"], device, target)
                with autocast():
                    result = model(x, labels=y)
                total[0] += result["loss_sum"].detach().double()
                total[1] += count
        sum_tensor(total)
        model.train()
        event = {"event": "evaluation", "split": name, "completed_updates": completed,
                 "consumed_targets": consumed, "targets": int(total[1].item()),
                 "loss": total[0].item() / max(1, total[1].item())}
        log(event)
        return event
    def checkpoint():
        states = [None] * world
        local_state = rng_state()
        if world > 1:
            dist.all_gather_object(states, local_state)
        else:
            states[0] = local_state
        if rank == 0:
            path = out / "checkpoints" / f"step_{completed:09d}.pt"
            atomic_save(path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                              "identity": identity, "initialization": initialization, "runtime": runtime,
                              "completed_updates": completed, "consumed_targets": consumed,
                              "reached_milestones": reached, "rng_by_rank": states})
            atomic_json(path.parent / "latest.json", {"path": path.name, "completed_updates": completed,
                                                       "consumed_targets": consumed, "sha256": sha256(path)})
            for old in sorted(path.parent.glob("step_*.pt"))[:-2]:
                old.unlink()
        barrier()
    stop = {"signal": None}
    def request_stop(signum, _frame):
        stop["signal"] = signum
    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(signum, request_stop)
    started = program_started
    externally_stopped = False
    external_stop_reason = None
    def synchronized_stop_reason():
        flags = torch.tensor([
            int(stop["signal"] is not None),
            int(bool(args.stop_request_file and Path(args.stop_request_file).exists())),
            int(args.deadline_seconds is not None and time.monotonic() - started >= args.deadline_seconds),
        ], device=device)
        if world > 1:
            dist.all_reduce(flags, op=dist.ReduceOp.MAX)
        for index, reason in enumerate(("signal", "stop_file", "deadline")):
            if flags[index].item():
                return reason
        return None
    measured_seconds, measured_targets, measured_updates = 0.0, 0, 0
    limit = args.max_updates
    if args.mode == "preflight":
        preflight_limit = t["preflight_warmup_updates"] + t["preflight_measured_updates"]
        limit = min(limit, preflight_limit) if limit is not None else preflight_limit
    model.train()
    endpoint_validation = None
    if args.mode == "train" and not args.resume:
        # Commit rank RNG and empty optimizer state before the first update so
        # a node failure can resume a fresh run without replacing its evidence.
        checkpoint()
    while consumed < d["train_target_tokens"] and (limit is None or completed < limit):
        boundary_reason = synchronized_stop_reason()
        if boundary_reason is not None:
            externally_stopped = True
            external_stop_reason = boundary_reason
            break
        if cuda:
            torch.cuda.synchronize()
            if args.mode == "preflight" and completed == t["preflight_warmup_updates"]:
                torch.cuda.reset_peak_memory_stats()
        update_started = time.monotonic()
        target_count = min(capacity, d["train_target_tokens"] - consumed)
        lr = lr_for_tokens(consumed + target_count, config)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        totals = torch.zeros(2, dtype=torch.float64, device=device)
        for micro in range(t["grad_accum_steps"]):
            ids = rank_block_ids(completed, micro, rank, world, t["micro_batch_size"], t["grad_accum_steps"])
            x, y, count = bounded_batch(train, ids, d["seq_len"], device, d["train_target_tokens"])
            sync = wrapped.no_sync() if world > 1 and micro + 1 < t["grad_accum_steps"] else nullcontext()
            with sync:
                with autocast():
                    result = wrapped(x, labels=y)
                    loss = result["loss_sum"] * (world / target_count)
                loss.backward()
            totals[0] += result["loss_sum"].detach().double()
            totals[1] += count
        sum_tensor(totals)
        if int(totals[1].item()) != target_count:
            raise RuntimeError("global label count violates sequential schedule")
        if completed == 0 and config["model"]["attention_type"] == "mla":
            gradient_audit=[]
            for index,block in enumerate(model.blocks):
                grads={name:float(p.grad.detach().float().norm()) if p.grad is not None else None
                       for name,p in block.attn.named_parameters()}
                if any(value is None or not math.isfinite(value) or value <= 0 for value in grads.values()):
                    raise RuntimeError(f"MLA gradient gate failed in layer {index}: {grads}")
                gradient_audit.append({"layer":index,"parameter_gradient_norms":grads})
            if rank == 0:
                atomic_json(out / "mla_gradient_gate.json", {"passed":True,"layers":gradient_audit})
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"], error_if_nonfinite=True)
        if not bool(torch.isfinite(totals[0])):
            raise RuntimeError("nonfinite training loss")
        optimizer.step()
        completed += 1
        consumed += target_count
        if cuda:
            torch.cuda.synchronize()
        seconds = time.monotonic() - update_started
        if args.mode == "preflight" and completed > t["preflight_warmup_updates"]:
            measured_seconds += seconds
            measured_targets += target_count
            measured_updates += 1
        log({"event": "train", "completed_updates": completed, "consumed_targets": consumed,
             "update_targets": target_count, "loss": totals[0].item() / target_count,
             "lr": lr, "grad_norm": float(grad_norm), "seconds": seconds,
             "targets_per_second": target_count / seconds})
        update_stop_reason = synchronized_stop_reason()
        milestone_hits = [x for x in t["milestone_targets"] if x <= consumed and x not in reached]
        if args.mode == "train":
            if milestone_hits:
                evaluation = evaluate(validation, None, "validation_full")
                if consumed == d["train_target_tokens"]:
                    endpoint_validation = evaluation
                reached.extend(milestone_hits)
                if rank == 0:
                    for milestone in milestone_hits:
                        atomic_save(out / "milestones" / f"targets_{milestone:012d}.pt",
                                    {"model": model.state_dict(), "identity": identity, "initialization": initialization,
                                     "requested_milestone_targets": milestone, "consumed_targets": consumed,
                                     "completed_updates": completed, "validation": evaluation})
            elif t["eval_interval_updates"] and completed % t["eval_interval_updates"] == 0:
                evaluate(validation, t["eval_subset_targets"], "validation_fixed_subset")
            if t["checkpoint_interval_updates"] and completed % t["checkpoint_interval_updates"] == 0:
                checkpoint()
        if update_stop_reason is not None:
            externally_stopped = True
            external_stop_reason = update_stop_reason
            break
    if args.mode == "preflight":
        stats = torch.tensor([measured_seconds, torch.cuda.max_memory_allocated() if cuda else 0,
                              torch.cuda.max_memory_reserved() if cuda else 0], dtype=torch.float64, device=device)
        if world > 1:
            dist.all_reduce(stats, op=dist.ReduceOp.MAX)
        result = {"success": measured_updates == t["preflight_measured_updates"] and not externally_stopped, "mode": "preflight",
                  "identity": identity, "identity_sha256": identity_digest, "runtime": runtime,
                  "completed_updates": completed, "consumed_targets": consumed,
                  "warmup_updates": t["preflight_warmup_updates"], "measured_updates": measured_updates,
                  "measured_targets": measured_targets, "measured_seconds": stats[0].item(),
                  "targets_per_second": measured_targets / stats[0].item() if stats[0].item() else 0,
                  "peak_memory_allocated_bytes": int(stats[1].item()), "peak_memory_reserved_bytes": int(stats[2].item()),
                  "device": str(device), "world_size": world, "precision": t["precision"], "tf32": t["tf32"]}
        if rank == 0:
            atomic_json(out / "preflight_result.json", result)
        write_status("preflight_pass" if result["success"] else "preflight_fail",
                     result_path="preflight_result.json", reason=external_stop_reason)
        log({"event": "preflight_complete", **result})
    else:
        checkpoint()
        if consumed == d["train_target_tokens"]:
            if endpoint_validation is not None:
                validation_result = {**endpoint_validation, "split": "validation_final",
                                     "reused_from": "validation_full"}
                log(validation_result)
            else:
                validation_result = evaluate(validation, None, "validation_final")
            if rank == 0:
                final = out / "final" / "model.pt"
                atomic_save(final, {"model": model.state_dict(), "identity": identity,
                                    "initialization": initialization, "completed_updates": completed,
                                    "consumed_targets": consumed, "validation": validation_result})
                atomic_json(out / "final" / "endpoint.json", {"consumed_targets": consumed,
                            "completed_updates": completed, "model_sha256": sha256(final), "frozen": True})
            barrier()
            test_result = evaluate(test, None, "test_final")
            if rank == 0:
                atomic_json(out / "final" / "evaluation.json", {"validation": validation_result, "test": test_result})
        if consumed == d["train_target_tokens"]:
            write_status("completed", paths={"model": "final/model.pt", "endpoint": "final/endpoint.json",
                                            "evaluation": "final/evaluation.json"})
        else:
            index = json.loads((out / "checkpoints" / "latest.json").read_text()) if rank == 0 else None
            write_status("checkpointed_stop" if externally_stopped else "bounded_stop",
                         reason=external_stop_reason if externally_stopped else "max_updates",
                         checkpoint_index=index)
        log({"event": "stopped", "completed_updates": completed, "consumed_targets": consumed,
             "endpoint_reached": consumed == d["train_target_tokens"]})
    if wandb_run:
        wandb_run.finish()
    barrier()
    if world > 1:
        dist.destroy_process_group()
    return 75 if externally_stopped and consumed < d["train_target_tokens"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
