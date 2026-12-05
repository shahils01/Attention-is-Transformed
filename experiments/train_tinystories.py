from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from lgma.accounting import attention_accounting, count_parameters
from lgma.attention import LieGeneratedMetricAttention
from lgma.checkpointing import load_full_checkpoint
from lgma.diagnostics import (
    attention_cosine_similarity,
    centered_attention_cosine_similarity,
    grouped_gradient_norms,
    grouped_similarity_stats,
    induced_bilinear_forms,
    induced_metric_cosine_similarity,
    mean_off_diagonal,
    metric_cosine_similarity,
    metric_delta_cosine_similarity,
    metric_diversity_loss,
    metric_condition_number,
    metric_distance_from_identity,
    metric_singular_values,
    score_cosine_similarity,
)
from lgma.packed_data import PackedTokenSplit, load_packed_token_corpus
from lgma.synthetic import CharTokenizer, SyntheticBatch, make_lm_batch
from lgma.tracking import finish_wandb, init_wandb_run, log_wandb
from lgma.transformer import (
    LGMA_ATTENTION_TYPES,
    TinyTransformerLM,
    load_model_config,
    validate_paper_gt_mha_module,
)

if __package__:
    from . import tinystories_protocol_training as protocol_training
else:
    import tinystories_protocol_training as protocol_training


ATTENTION_TYPES = [
    "mha",
    "mqa",
    "gqa",
    "collaborative",
    "shared_identity",
    "lgma",
    "lgma_v2",
    "lgma_residual",
    "lgma_quad",
    "lgma_unconstrained",
    "lgma_value_diag",
    "lgma_multibase",
    "lgma_multibase_value_diag",
    "gt_mha_exact",
    "gt_mha_residual",
    "gt_mha_quadratic",
    "gt_mha_lu",
]
GENERATOR_TYPES = ["full", "diagonal", "symmetric"]
GENERATOR_MIXING_MODES = ["softmax", "none"]
EVAL_SEED = 17_029
DIAGNOSTIC_SEED = 91_337
LU_MANIFEST_NAME = "run_manifest.json"
LU_UNUSED_MODEL_FIELDS = {
    "generator_type",
    "generator_mixing",
    "theta_init",
    "theta_init_scale",
    "generator_init_scale",
    "stabilize_generators",
    "normalize_generators",
    "value_beta",
    "fold_value_transform_into_output",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Text LM runner with LGMA/MHA diagnostics."
    )
    data_group = parser.add_mutually_exclusive_group(required=True)
    data_group.add_argument("--data_path")
    parser.add_argument(
        "--locked_protocol", action="store_true",
        help="Enforce the frozen TinyStories LU versus GQA4 comparison and its checkpoint lineage.",
    )
    data_group.add_argument(
        "--packed_data_dir",
        type=Path,
        help="Packed-token corpus produced by experiments/prepare_fineweb.py.",
    )
    parser.add_argument(
        "--val_data_path",
        default=None,
        help="Optional validation text file. If omitted, validation batches use data_path.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional JSON config. CLI model args override config values.",
    )
    parser.add_argument("--attention", choices=ATTENTION_TYPES, default=None)
    parser.add_argument(
        "--enforce_paper_gt_mha",
        action="store_true",
        help="Fail fast unless a manuscript-faithful C=4 exact, residual, or quadratic GT-MHA configuration is active.",
    )
    parser.add_argument("--generator_type", choices=GENERATOR_TYPES, default=None)
    parser.add_argument(
        "--generator_mixing",
        choices=GENERATOR_MIXING_MODES,
        default=None,
        help="Map per-head generator coordinates with softmax or use them directly.",
    )
    parser.add_argument("--num_generators", type=int, default=None)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--eval_batches", type=int, default=8)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--eval_every", type=int, default=0)
    parser.add_argument("--save_every", type=int, default=0)
    parser.add_argument(
        "--keep_last_checkpoints",
        type=int,
        default=0,
        help=(
            "Keep only the newest N checkpoint_step_*.pt files. "
            "Use 0 to retain all periodic checkpoints."
        ),
    )
    parser.add_argument(
        "--milestone_checkpoint_every",
        type=int,
        default=0,
        help=(
            "Never prune periodic checkpoints whose step is divisible by N. "
            "Use 0 to disable milestone retention."
        ),
    )
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--resume_checkpoint", type=Path, default=None)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--lr_schedule",
        choices=["constant", "cosine"],
        default="constant",
        help="Learning-rate schedule after optional warmup.",
    )
    parser.add_argument(
        "--lr_schedule_steps",
        type=int,
        default=None,
        help=(
            "Optional step horizon used only by the learning-rate schedule. "
            "Defaults to --steps, allowing a shorter run to match a longer "
            "reference run's schedule."
        ),
    )
    parser.add_argument(
        "--warmup_steps",
        type=int,
        default=0,
        help="Linearly warm up from 0 to --lr over this many optimizer steps.",
    )
    parser.add_argument(
        "--lr_hold_steps",
        type=int,
        default=0,
        help="Keep --lr constant for this many steps after warmup before decay.",
    )
    parser.add_argument(
        "--min_lr",
        type=float,
        default=0.0,
        help="Final LR for cosine decay. Ignored by the constant schedule.",
    )
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument(
        "--compile_backend",
        choices=["eager", "aot_eager", "inductor"],
        default="inductor",
        help=(
            "torch.compile backend. Use eager to test TorchDynamo capture, "
            "aot_eager to additionally test AOTAutograd, or inductor for the "
            "fully optimized training path. Only used with --compile."
        ),
    )
    parser.add_argument(
        "--compile_mode",
        choices=[
            "default",
            "reduce-overhead",
            "max-autotune",
            "max-autotune-no-cudagraphs",
        ],
        default=None,
        help="Optional torch.compile optimization mode; only valid with the inductor backend.",
    )
    parser.add_argument(
        "--no_ddp",
        action="store_true",
        help="Disable automatic DDP even when launched with torchrun.",
    )
    parser.add_argument("--d_model", type=int, default=None)
    parser.add_argument("--num_layers", type=int, default=None)
    parser.add_argument("--num_heads", type=int, default=None)
    parser.add_argument("--head_dim", type=int, default=None)
    parser.add_argument("--base_dim", type=int, default=None)
    parser.add_argument("--value_dim", type=int, default=None)
    parser.add_argument("--num_base_heads", type=int, default=None)
    parser.add_argument(
        "--lu_init_scale",
        type=float,
        default=None,
        help="Near-identity LU factor initialization scale for gt_mha_lu (default: 0.02).",
    )
    parser.add_argument(
        "--fuse_lu_queries",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use the fused CUDA training kernel for LU query transforms (default: enabled).",
    )
    parser.add_argument(
        "--fuse_base_qkv",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Issue one checkpoint-compatible concatenated base QKV projection.",
    )
    parser.add_argument(
        "--fold_value_transform_into_output",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Fold head-specific value transforms into output-projection blocks.",
    )
    parser.add_argument(
        "--sdpa_gqa_mode",
        choices=["auto", "native", "expand"],
        default=None,
        help="Select native GQA SDPA or temporary K/V expansion for performance testing.",
    )
    parser.add_argument("--context_length", type=int, default=None)
    parser.add_argument("--num_kv_heads", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument(
        "--theta_init_scale",
        type=float,
        default=None,
        help="LGMA head-coordinate initialization scale.",
    )
    parser.add_argument(
        "--generator_init_scale",
        type=float,
        default=None,
        help="LGMA generator initialization scale before division by sqrt(head_dim).",
    )
    parser.add_argument(
        "--stabilize_generators",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Make dense metric and Lie-value generator bases trace zero.",
    )
    parser.add_argument(
        "--normalize_generators",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Normalize each metric and Lie-value generator to unit Frobenius norm.",
    )
    parser.add_argument(
        "--head_generator_symmetric_cap",
        type=float,
        default=None,
        help=(
            "Optional Frobenius-norm cap on sym(A_h) before constructing the metric. "
            "For exp metrics, log(C) guarantees singular values in [1/C, C]."
        ),
    )
    parser.add_argument(
        "--metric_mode",
        choices=["exp", "residual", "quadratic", "unconstrained", "lu"],
        default=None,
    )
    parser.add_argument("--metric_beta", type=float, default=None)
    parser.add_argument("--metric_clip_min", type=float, default=None)
    parser.add_argument("--metric_clip_max", type=float, default=None)
    parser.add_argument(
        "--value_beta",
        type=float,
        default=None,
        help="Optional separate gain for value Lie transforms. Defaults to metric_beta.",
    )
    parser.add_argument(
        "--theta_init",
        choices=["balanced_simplex", "random_sphere", "circle"],
        default=None,
    )
    parser.add_argument("--logit_scale_mode", choices=["sqrt_dim", "rms_metric"], default=None)
    parser.add_argument(
        "--learn_head_temperature",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--value_transform",
        choices=[
            "none",
            "diag",
            "lie",
            "lie_exp",
            "lie_residual",
            "lie_quadratic",
            "unconstrained",
            "lu",
        ],
        default=None,
    )
    parser.add_argument(
        "--metric_diversity_weight",
        type=float,
        default=0.0,
        help="Weight for off-diagonal metric cosine diversity regularization.",
    )
    parser.add_argument(
        "--metric_diversity_squared",
        action="store_true",
        help="Use squared off-diagonal metric cosine regularization.",
    )
    parser.add_argument(
        "--metric_diversity_on_full_metric",
        action="store_true",
        help="Regularize full M_h cosine instead of default delta metric cosine over M_h - I.",
    )
    parser.add_argument(
        "--induced_metric_diversity_weight",
        type=float,
        default=0.0,
        help="Weight for off-diagonal induced B_h cosine diversity regularization.",
    )
    parser.add_argument(
        "--ah_norm_weight",
        type=float,
        default=0.0,
        help="Weight for A_h Frobenius norm regularization.",
    )
    parser.add_argument(
        "--ah_norm_max",
        type=float,
        default=0.0,
        help="If positive, only penalize A_h norms above this radius.",
    )
    parser.add_argument(
        "--diagnostic_every",
        type=int,
        default=0,
        help="Emit attention diagnostics every N steps. Final report always includes diagnostics.",
    )
    parser.add_argument(
        "--diagnostic_batches",
        type=int,
        default=1,
        help="Number of batches used for attention diagnostic logging.",
    )
    parser.add_argument(
        "--non_causal",
        action="store_true",
        help="Disable causal masking. Text LM runs are causal by default.",
    )
    parser.add_argument(
        "--wandb_project",
        default=None,
        help="Enable Weights & Biases logging to this project.",
    )
    parser.add_argument("--wandb_entity", default=None)
    parser.add_argument("--wandb_run_name", default=None)
    parser.add_argument("--wandb_group", default=None)
    parser.add_argument(
        "--wandb_tags",
        default=None,
        help="Comma-separated W&B tags, for example `tinystories,lgma,b2`.",
    )
    parser.add_argument(
        "--wandb_mode",
        choices=["online", "offline", "disabled"],
        default="online",
        help="Use `disabled` to force no W&B logging even if a project is set.",
    )
    parser.add_argument(
        "--wandb_dir",
        type=Path,
        default=None,
        help="Optional W&B run directory. Defaults to output_dir when set.",
    )
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested, but CUDA is not available")
    return torch.device(device_arg)


def distributed_env_enabled(args: argparse.Namespace) -> bool:
    return not args.no_ddp and int(os.environ.get("WORLD_SIZE", "1")) > 1


def setup_distributed(args: argparse.Namespace) -> tuple[bool, int, int, int]:
    if not distributed_env_enabled(args):
        return False, 0, 0, 1
    if not torch.cuda.is_available():
        raise SystemExit("DDP requires CUDA. Launch with GPUs and --device cuda.")
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    return True, rank, local_rank, world_size


def cleanup_distributed(enabled: bool) -> None:
    if enabled and dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank: int) -> bool:
    return rank == 0


def unwrap_model(model):
    if isinstance(model, DistributedDataParallel):
        return model.module
    return model


def autocast_context(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.cuda.amp.autocast(dtype=dtype)


def make_grad_scaler(device: torch.device, precision: str):
    enabled = device.type == "cuda" and precision == "fp16"
    return torch.cuda.amp.GradScaler(enabled=enabled)


def learning_rate_for_step(
    step: int,
    *,
    base_lr: float,
    min_lr: float,
    total_steps: int,
    warmup_steps: int,
    hold_steps: int,
    schedule: str,
) -> float:
    if step <= 0:
        raise ValueError("step must be positive")
    if warmup_steps > 0 and step <= warmup_steps:
        return base_lr * step / warmup_steps
    hold_end = warmup_steps + hold_steps
    if step <= hold_end:
        return base_lr
    if schedule == "constant":
        return base_lr
    if schedule != "cosine":
        raise ValueError(f"unsupported lr schedule: {schedule}")

    decay_steps = max(total_steps - hold_end, 1)
    decay_step = min(max(step - hold_end, 0), decay_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * decay_step / decay_steps))
    return min_lr + (base_lr - min_lr) * cosine


def set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def write_jsonl(path: Path | None, payload: dict[str, object]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")


def distributed_mean(tensor: torch.Tensor, enabled: bool) -> torch.Tensor:
    if not enabled:
        return tensor
    reduced = tensor.detach().clone()
    dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
    reduced = reduced / dist.get_world_size()
    return reduced


def effective_attention_config(module) -> dict[str, object]:
    keys = [
        "head_dim",
        "base_dim",
        "value_dim",
        "num_heads",
        "num_base_heads",
        "num_value_base_heads",
        "generated_heads_per_base",
        "num_generators",
        "generator_type",
        "generator_mixing",
        "stabilize_generators",
        "normalize_generators",
        "head_generator_symmetric_cap",
        "metric_mode",
        "metric_beta",
        "metric_clip_min",
        "metric_clip_max",
        "value_beta",
        "theta_init",
        "theta_init_scale",
        "generator_init_scale",
        "logit_scale_mode",
        "learn_head_temperature",
        "value_transform",
        "value_transform_mode",
        "fuse_base_qkv",
        "fold_value_transform_into_output",
        "sdpa_gqa_mode",
    ]
    if getattr(module, "metric_mode", None) == "lu":
        keys = [key for key in keys if key not in LU_UNUSED_MODEL_FIELDS]
        keys.extend(("lu_init_scale", "fuse_lu_queries"))
    return {key: getattr(module, key) for key in keys if hasattr(module, key)}


def model_config_from_args(args: argparse.Namespace) -> dict[str, object]:
    if args.config is None:
        config: dict[str, object] = {}
    else:
        config = load_model_config(args.config)

    defaults: dict[str, object] = {
        "d_model": 128,
        "num_layers": 4,
        "num_heads": 8,
        "head_dim": 16,
        "attention_type": "lgma",
        "num_generators": 4,
        "generator_type": "full",
        "generator_mixing": "softmax",
        "context_length": 128,
        "dropout": 0.0,
        "num_kv_heads": None,
        "causal": not args.non_causal,
        "theta_init_scale": 4.0,
        "generator_init_scale": 0.02,
        "stabilize_generators": True,
        "normalize_generators": False,
        "head_generator_symmetric_cap": None,
        "base_dim": None,
        "value_dim": None,
        "num_base_heads": 1,
        "metric_mode": "exp",
        "metric_beta": 1.0,
        "metric_clip_min": None,
        "metric_clip_max": None,
        "value_beta": None,
        "theta_init": "balanced_simplex",
        "logit_scale_mode": "sqrt_dim",
        "learn_head_temperature": False,
        "value_transform": "none",
        "fuse_base_qkv": False,
        "fold_value_transform_into_output": False,
        "sdpa_gqa_mode": "auto",
    }
    merged = {**defaults, **config}

    overrides = {
        "attention_type": args.attention,
        "generator_type": args.generator_type,
        "generator_mixing": args.generator_mixing,
        "num_generators": args.num_generators,
        "d_model": args.d_model,
        "num_layers": args.num_layers,
        "num_heads": args.num_heads,
        "head_dim": args.head_dim,
        "base_dim": args.base_dim,
        "value_dim": args.value_dim,
        "num_base_heads": args.num_base_heads,
        "context_length": args.context_length,
        "num_kv_heads": args.num_kv_heads,
        "dropout": args.dropout,
        "theta_init_scale": args.theta_init_scale,
        "generator_init_scale": args.generator_init_scale,
        "stabilize_generators": args.stabilize_generators,
        "normalize_generators": args.normalize_generators,
        "head_generator_symmetric_cap": args.head_generator_symmetric_cap,
        "metric_mode": args.metric_mode,
        "metric_beta": args.metric_beta,
        "metric_clip_min": args.metric_clip_min,
        "metric_clip_max": args.metric_clip_max,
        "value_beta": args.value_beta,
        "theta_init": args.theta_init,
        "logit_scale_mode": args.logit_scale_mode,
        "learn_head_temperature": args.learn_head_temperature,
        "value_transform": args.value_transform,
        "fuse_base_qkv": args.fuse_base_qkv,
        "fold_value_transform_into_output": args.fold_value_transform_into_output,
        "sdpa_gqa_mode": args.sdpa_gqa_mode,
    }
    for key, value in overrides.items():
        if value is not None:
            merged[key] = value

    merged["causal"] = not args.non_causal
    if merged["attention_type"] == "gt_mha_lu":
        generators = args.num_generators
        if generators is None:
            generators = config.get("num_generators", 0)
        if generators != 0:
            raise SystemExit("gt_mha_lu requires --num_generators 0")
        requested_mode = args.metric_mode or config.get("metric_mode")
        if requested_mode not in (None, "lu"):
            raise SystemExit("gt_mha_lu requires --metric_mode lu")
        for key in LU_UNUSED_MODEL_FIELDS:
            merged.pop(key, None)
        merged.update(num_generators=0, metric_mode="lu")
        for key, default, override in (
            ("lu_init_scale", 0.02, args.lu_init_scale),
            ("fuse_lu_queries", True, args.fuse_lu_queries),
        ):
            if override is not None:
                merged[key] = override
            else:
                merged.setdefault(key, default)
    else:
        if merged["metric_mode"] == "lu":
            raise SystemExit("--metric_mode lu requires --attention gt_mha_lu")
        if merged["attention_type"] not in LGMA_ATTENTION_TYPES:
            merged["num_generators"] = 0
    return merged


def build_tokenizer(train_text: str, val_text: str | None) -> CharTokenizer:
    if val_text is None:
        return CharTokenizer(train_text)
    return CharTokenizer(train_text + val_text)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def lu_data_provenance(
    args: argparse.Namespace,
    tokenizer,
    train_encoded: torch.Tensor | PackedTokenSplit,
    val_encoded: torch.Tensor | PackedTokenSplit,
) -> dict[str, object]:
    if isinstance(train_encoded, PackedTokenSplit):
        root = train_encoded.root
        metadata_path = root / "dataset_metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        tokenizer_path = root / metadata.get("tokenizer", "tokenizer.json")
        runtime_tokenizer = json.dumps(vars(tokenizer), sort_keys=True).encode("utf-8")
        return {
            "backend": "packed_uint16",
            "root": str(root),
            "metadata_sha256": file_sha256(metadata_path),
            "tokenizer_file_sha256": (
                file_sha256(tokenizer_path) if tokenizer_path.is_file() else None
            ),
            "runtime_tokenizer_sha256": hashlib.sha256(runtime_tokenizer).hexdigest(),
            "splits": {
                split.split: {
                    "tokens": split.numel(),
                    "files_sha256": {
                        str(path.relative_to(root)): file_sha256(path) for path in split.paths
                    },
                }
                for split in (train_encoded, val_encoded)
            },
        }

    def text_split(path: str, encoded: torch.Tensor) -> dict[str, object]:
        return {"path": path, "file_sha256": file_sha256(Path(path)), "tokens": encoded.numel()}

    vocab = json.dumps(tokenizer.itos, ensure_ascii=False).encode("utf-8")
    return {
        "backend": "character_text",
        "runtime_tokenizer_sha256": hashlib.sha256(vocab).hexdigest(),
        "train": text_split(args.data_path, train_encoded),
        "validation": text_split(args.val_data_path, val_encoded)
        if args.val_data_path is not None
        else {"uses_train_split": True, "tokens": val_encoded.numel()},
    }


@torch.no_grad()
def build_lu_run_manifest(
    args: argparse.Namespace,
    config: dict[str, object],
    model: TinyTransformerLM,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    world_size: int,
    tokenizer,
    train_encoded: torch.Tensor | PackedTokenSplit,
    val_encoded: torch.Tensor | PackedTokenSplit,
) -> dict[str, object]:
    git = shutil.which("git")
    revision = None
    if git is not None:
        result = subprocess.run(
            [git, "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
        )
        if result.returncode == 0:
            revision = result.stdout.strip()
    source_paths = [
        Path(__file__).resolve(), ROOT / "pyproject.toml", *sorted((SRC / "lgma").rglob("*.py"))
    ]

    first_attn = model.first_attention
    attention_config = effective_attention_config(first_attn)
    initialization_layers = []
    for index, block in enumerate(model.blocks):
        attn = block.attn
        if effective_attention_config(attn) != attention_config:
            raise RuntimeError(f"attention configuration differs at layer {index}")
        metrics = attn.compute_metrics()[::attn.generated_heads_per_base]
        identity = torch.eye(attn.base_dim, dtype=metrics.dtype, device=metrics.device)
        if not torch.equal(metrics, identity.expand_as(metrics)):
            raise RuntimeError(f"fixed LU score metrics are not identity at layer {index}")
        factors = {}
        for name in (
            "lu_lower", "lu_upper", "lu_log_diag",
            "value_lu_lower", "value_lu_upper", "value_lu_log_diag",
        ):
            parameter = getattr(attn, name, None)
            if parameter is not None:
                values = parameter.detach().cpu().contiguous()
                factors[name] = {
                    "shape": list(values.shape),
                    "dtype": str(values.dtype),
                    "sha256": hashlib.sha256(values.numpy().tobytes()).hexdigest(),
                    "max_abs": float(values.abs().max()) if values.numel() else None,
                }
        initialization_layers.append(
            {"layer": index, "fixed_identity_heads": len(metrics), "factors": factors}
        )

    global_batch = args.batch_size * args.grad_accum_steps * world_size
    tokens_per_step = global_batch * int(config["context_length"])
    return {
        "schema_version": 1,
        "initialization": {
            "step": 0,
            "recipe": "fixed_base_identity_near_identity_lu",
            "layers": initialization_layers,
        },
        "seed": args.seed,
        "source_revision": revision,
        "source_sha256": {str(path.relative_to(ROOT)): file_sha256(path) for path in source_paths},
        "model_config": {"vocab_size": model.vocab_size, **config},
        "effective_attention_config": attention_config,
        "data": lu_data_provenance(args, tokenizer, train_encoded, val_encoded),
        "optimizer": {"name": type(optimizer).__name__, "defaults": optimizer.defaults},
        "launch_args": vars(args),
        "runtime": {
            "device": str(device),
            "torch": torch.__version__,
            "effective_precision": args.precision if device.type == "cuda" else "fp32",
            "parameter_dtype": str(next(model.parameters()).dtype),
            "cuda_matmul_allow_tf32": (
                torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else None
            ),
            "world_size": world_size,
            "rank_data_seeds": [args.seed + rank for rank in range(world_size)],
            "effective_global_batch": global_batch,
            "tokens_per_step": tokens_per_step,
            "target_sampled_tokens": args.steps * tokens_per_step,
            "lr_schedule_steps": args.lr_schedule_steps or args.steps,
        },
        "evaluation": {"seed": EVAL_SEED, "calibration_seed": DIAGNOSTIC_SEED},
    }


def write_lu_run_manifest(path: Path, manifest: dict[str, object], *, inherited: bool) -> None:
    contents = json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent) as source:
        source.write(contents)
        source.flush()
        os.fsync(source.fileno())
        try:
            os.link(source.name, path)
        except FileExistsError:
            if not inherited or path.read_text(encoding="utf-8") != contents:
                raise SystemExit(f"{path} already records another run. Use a new --output_dir.") from None


def make_data_batch(
    data: torch.Tensor | PackedTokenSplit,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    *,
    generator: torch.Generator | None = None,
) -> SyntheticBatch:
    if isinstance(data, PackedTokenSplit):
        return data.sample_batch(
            batch_size,
            seq_len,
            device=device,
            generator=generator,
        )
    compact = data.dtype == torch.uint8
    batch = make_lm_batch(
        data,
        batch_size,
        seq_len,
        device="cpu" if compact else device,
        generator=generator,
    )
    if not compact:
        return batch
    return SyntheticBatch(
        input_ids=batch.input_ids.to(device=device, dtype=torch.long),
        targets=batch.targets.to(device=device, dtype=torch.long),
    )


def sampled_rng_context(device: torch.device, locked_protocol: bool):
    devices = [device] if device.type == "cuda" else []
    return torch.random.fork_rng(devices=devices) if locked_protocol else nullcontext()


@torch.no_grad()
def evaluate_text_loss(
    model: TinyTransformerLM,
    encoded: torch.Tensor | PackedTokenSplit,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    eval_batches: int,
    *,
    locked_protocol: bool = False,
) -> float:
    model.eval()
    losses = []
    generator = None
    is_lu = getattr(model.first_attention, "metric_mode", None) == "lu"
    if locked_protocol or isinstance(encoded, PackedTokenSplit) or is_lu:
        generator = torch.Generator().manual_seed(EVAL_SEED)
    with sampled_rng_context(device, locked_protocol):
        for _ in range(eval_batches):
            batch = make_data_batch(
                encoded,
                batch_size,
                seq_len,
                device,
                generator=generator,
            )
            _, loss = model(batch.input_ids, batch.targets)
            losses.append(loss.detach())
    model.train()
    return float(torch.stack(losses).mean().cpu())


def compute_diversity_regularizers(
    model: TinyTransformerLM,
    metric_weight: float,
    induced_weight: float,
    squared: bool,
    use_delta: bool,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if metric_weight == 0.0 and induced_weight == 0.0:
        zero = torch.zeros((), device=device)
        return zero, zero
    lgma_layers = [
        module for module in model.modules() if isinstance(module, LieGeneratedMetricAttention)
    ]
    if not lgma_layers:
        zero = torch.zeros((), device=device)
        return zero, zero
    metric_loss = torch.zeros((), device=device)
    induced_loss = torch.zeros((), device=device)
    if metric_weight != 0.0:
        metric_loss = torch.stack(
            [
                metric_diversity_loss(
                    module.compute_metrics(),
                    squared=squared,
                    use_delta=use_delta,
                )
                for module in lgma_layers
            ]
        ).mean()
    if induced_weight != 0.0:
        induced_loss = torch.stack(
            [
                metric_diversity_loss(
                    induced_bilinear_forms(module),
                    squared=squared,
                    use_delta=False,
                )
                for module in lgma_layers
            ]
        ).mean()
    return metric_loss, induced_loss


def compute_ah_norm_regularizer(
    model: TinyTransformerLM,
    ah_norm_weight: float,
    ah_norm_max: float,
    device: torch.device,
) -> torch.Tensor:
    if ah_norm_weight == 0.0:
        return torch.zeros((), device=device)
    lgma_layers = [
        module
        for module in model.modules()
        if isinstance(module, LieGeneratedMetricAttention) and module.metric_mode != "lu"
    ]
    if not lgma_layers:
        return torch.zeros((), device=device)
    penalties = []
    for module in lgma_layers:
        ah = module.compute_head_generators()
        norms = ah.float().reshape(ah.shape[0], -1).norm(dim=-1)
        if ah_norm_max > 0.0:
            penalties.append((norms - ah_norm_max).clamp_min(0.0).square().mean())
        else:
            penalties.append(norms.square().mean())
    return torch.stack(penalties).mean().to(device=device)


def lu_conditioning_diagnostics(model: TinyTransformerLM) -> dict[str, object]:
    singular_values = torch.stack(
        [
            metric_singular_values(block.attn.compute_metrics(dtype=torch.float64))
            for block in model.blocks
        ]
    ).cpu()
    condition_numbers = singular_values[..., 0] / singular_values[..., -1]
    return {
        "dtype": "float64",
        "uses_tf32": False,
        "formula": "largest singular value / smallest singular value",
        "layers": [
            {
                "layer": layer,
                "singular_value_min": float(values.min()),
                "singular_value_max": float(values.max()),
                "mean_head_condition_number": float(conditions.mean()),
                "max_head_condition_number": float(conditions.max()),
            }
            for layer, (values, conditions) in enumerate(zip(singular_values, condition_numbers))
        ],
        "whole_model": {
            "singular_value_min": float(singular_values.min()),
            "singular_value_max": float(singular_values.max()),
            "mean_head_condition_number": float(condition_numbers.mean()),
            "max_head_condition_number": float(condition_numbers.max()),
        },
    }


@contextmanager
def evaluation_mode(module: torch.nn.Module):
    was_training = module.training
    module.eval()
    try:
        yield
    finally:
        module.train(was_training)


def add_attention_diagnostics(
    report: dict[str, object],
    model: TinyTransformerLM,
    encoded: torch.Tensor | PackedTokenSplit,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    diagnostic_batches: int,
    *,
    locked_protocol: bool = False,
) -> None:
    model = unwrap_model(model)
    first_attn = model.first_attention
    is_lu = getattr(first_attn, "metric_mode", None) == "lu"
    report["attention_diagnostics_layer"] = 0
    mode = evaluation_mode(first_attn) if locked_protocol or is_lu else nullcontext()
    with torch.no_grad(), mode, sampled_rng_context(device, locked_protocol):
        generator = None
        if locked_protocol or isinstance(encoded, PackedTokenSplit) or is_lu:
            generator = torch.Generator().manual_seed(DIAGNOSTIC_SEED)
        attention_sims = []
        centered_sims = []
        score_sims = []
        for _ in range(max(1, diagnostic_batches)):
            batch = make_data_batch(
                encoded,
                batch_size,
                seq_len,
                device,
                generator=generator,
            )
            x = model.blocks[0].norm1(
                model.token_embedding(batch.input_ids)
                + model.position_embedding(torch.arange(seq_len, device=device))[None, :, :]
            )
            _, attn = first_attn(x, need_weights=True)
            attention_sims.append(attention_cosine_similarity(attn))
            centered_sims.append(centered_attention_cosine_similarity(attn))
            if hasattr(first_attn, "compute_scores"):
                q, k, _ = first_attn._project(x)
                score_sims.append(score_cosine_similarity(first_attn.compute_scores(q, k)))

        attention_similarity = torch.stack(attention_sims).mean(dim=0)
        centered_similarity = torch.stack(centered_sims).mean(dim=0)
        report["attention_diversity_mean_cosine"] = float(attention_similarity.mean())
        report["attention_diversity_offdiag_mean_cosine"] = float(
            mean_off_diagonal(attention_similarity)
        )
        report["centered_attention_diversity_mean_cosine"] = float(
            centered_similarity.mean()
        )
        report["centered_attention_diversity_offdiag_mean_cosine"] = float(
            mean_off_diagonal(centered_similarity)
        )
        if hasattr(first_attn, "num_base_heads") and first_attn.num_base_heads > 1:
            report.update(
                {
                    f"attention_{key}": float(value)
                    for key, value in grouped_similarity_stats(
                        attention_similarity,
                        first_attn.num_base_heads,
                        first_attn.generated_heads_per_base,
                    ).items()
                }
            )
            report.update(
                {
                    f"centered_attention_{key}": float(value)
                    for key, value in grouped_similarity_stats(
                        centered_similarity,
                        first_attn.num_base_heads,
                        first_attn.generated_heads_per_base,
                    ).items()
                }
            )
        if score_sims:
            score_similarity = torch.stack(score_sims).mean(dim=0)
            report["score_diversity_mean_cosine"] = float(score_similarity.mean())
            report["score_diversity_offdiag_mean_cosine"] = float(
                mean_off_diagonal(score_similarity)
            )
            if hasattr(first_attn, "num_base_heads") and first_attn.num_base_heads > 1:
                report.update(
                    {
                        f"score_{key}": float(value)
                        for key, value in grouped_similarity_stats(
                            score_similarity,
                            first_attn.num_base_heads,
                            first_attn.generated_heads_per_base,
                        ).items()
                    }
                )
        if hasattr(first_attn, "compute_metrics"):
            metrics = first_attn.compute_metrics()
            metric_similarity = metric_cosine_similarity(metrics)
            metric_delta_similarity = metric_delta_cosine_similarity(metrics)
            report["metric_diversity_mean_cosine"] = float(metric_similarity.mean())
            report["metric_diversity_offdiag_mean_cosine"] = float(
                mean_off_diagonal(metric_similarity)
            )
            report["metric_delta_diversity_mean_cosine"] = float(
                metric_delta_similarity.mean()
            )
            report["metric_delta_diversity_offdiag_mean_cosine"] = float(
                mean_off_diagonal(metric_delta_similarity)
            )
            identity_distance = metric_distance_from_identity(metrics)
            report["metric_identity_distance_mean"] = float(identity_distance.mean())
            report["metric_identity_distance_max"] = float(identity_distance.max())
            if is_lu:
                report["lu_metric_conditioning"] = lu_conditioning_diagnostics(model)
            else:
                condition_numbers = metric_condition_number(metrics)
                report["metric_condition_number_mean"] = float(condition_numbers.mean())
                report["metric_condition_number_max"] = float(condition_numbers.max())
                singular_values = metric_singular_values(metrics)
                report["metric_singular_value_min"] = float(singular_values.min())
                report["metric_singular_value_max"] = float(singular_values.max())
                ah = first_attn.compute_head_generators()
                ah_norms = ah.float().reshape(ah.shape[0], -1).norm(dim=-1)
                report["ah_fro_norm_mean"] = float(ah_norms.mean())
                report["ah_fro_norm_max"] = float(ah_norms.max())
            cap_norms = []
            cap_active = []
            for module in model.modules():
                if not isinstance(module, LieGeneratedMetricAttention) or module.metric_mode == "lu":
                    continue
                pre_cap_norms = module.pre_cap_head_generator_symmetric_norms()
                if pre_cap_norms is None:
                    continue
                cap_norms.append(pre_cap_norms)
                cap_active.append(pre_cap_norms > module.head_generator_symmetric_cap)
            if cap_norms:
                all_pre_cap_norms = torch.cat(cap_norms)
                all_cap_active = torch.cat(cap_active)
                report["head_generator_symmetric_pre_cap_norm_mean"] = float(
                    all_pre_cap_norms.mean()
                )
                report["head_generator_symmetric_pre_cap_norm_max"] = float(
                    all_pre_cap_norms.max()
                )
                report["head_generator_symmetric_cap_active_fraction"] = float(
                    all_cap_active.float().mean()
                )
                report["head_generator_symmetric_cap_active_heads"] = int(
                    all_cap_active.sum()
                )
                report["head_generator_symmetric_cap_total_heads"] = int(
                    all_cap_active.numel()
                )
            induced_similarity = induced_metric_cosine_similarity(first_attn, metrics)
            report["induced_metric_diversity_mean_cosine"] = float(induced_similarity.mean())
            report["induced_metric_diversity_offdiag_mean_cosine"] = float(
                mean_off_diagonal(induced_similarity)
            )
            if hasattr(first_attn, "num_base_heads") and first_attn.num_base_heads > 1:
                report.update(
                    {
                        f"metric_{key}": float(value)
                        for key, value in grouped_similarity_stats(
                            metric_similarity,
                            first_attn.num_base_heads,
                            first_attn.generated_heads_per_base,
                        ).items()
                    }
                )
                report.update(
                    {
                        f"induced_metric_{key}": float(value)
                        for key, value in grouped_similarity_stats(
                            induced_similarity,
                            first_attn.num_base_heads,
                            first_attn.generated_heads_per_base,
                        ).items()
                    }
                )
                if is_lu:
                    report.update(
                        {
                            f"metric_delta_{key}": float(value)
                            for key, value in grouped_similarity_stats(
                                metric_delta_similarity,
                                first_attn.num_base_heads,
                                first_attn.generated_heads_per_base,
                            ).items()
                        }
                    )


def save_checkpoint(
    path: Path,
    model,
    optimizer: torch.optim.Optimizer,
    scaler,
    step: int,
    config: dict[str, object],
    args: argparse.Namespace,
    data_generator_states: list[torch.Tensor] | None = None,
    run_manifest: dict[str, object] | None = None,
    protocol_rng_states: list[dict] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    base_model = unwrap_model(model)
    payload = {
        "step": step,
        "model_state": base_model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "model_config": config,
        "args": vars(args),
        "data_generator_states": data_generator_states,
    }
    if run_manifest is not None:
        payload["run_manifest"] = run_manifest
    if getattr(args, "locked_protocol", False):
        if protocol_rng_states is None or run_manifest is None:
            raise RuntimeError("locked checkpoint requires the immutable manifest and all rank RNG states")
        payload["protocol_resume"] = protocol_training.checkpoint_binding(
            step, run_manifest, protocol_rng_states,
        )
    temporary_path = path.with_name(f".{path.name}.tmp")
    torch.save(payload, temporary_path)
    os.replace(temporary_path, path)
    print(json.dumps({"event": "checkpoint_saved", "step": step, "path": str(path)}))


def prune_old_checkpoints(
    output_dir: Path,
    keep: int,
    milestone_every: int = 0,
) -> None:
    if keep <= 0:
        return
    checkpoints: list[tuple[int, Path]] = []
    prefix = "checkpoint_step_"
    suffix = ".pt"
    for path in output_dir.glob(f"{prefix}*{suffix}"):
        step_text = path.name[len(prefix) : -len(suffix)]
        if step_text.isdigit():
            checkpoints.append((int(step_text), path))
    checkpoints.sort(key=lambda item: item[0], reverse=True)
    latest_steps = {step for step, _ in checkpoints[:keep]}
    for step, path in checkpoints:
        if step in latest_steps:
            continue
        if milestone_every > 0 and step % milestone_every == 0:
            continue
        path.unlink()
        print(json.dumps({"event": "checkpoint_pruned", "step": step, "path": str(path)}))


def normalize_data_generator_state(state: torch.Tensor) -> torch.Tensor:
    """Return a generator state in the format required by set_state()."""
    return state.detach().to(device="cpu", dtype=torch.uint8)


def restore_data_generator_state(
    data_generator: torch.Generator,
    states: list[torch.Tensor],
    data_rank: int,
) -> bool:
    """Restore a saved rank state, or retain the seeded state for a new rank."""
    if data_rank >= len(states):
        return False
    state = states[data_rank]
    if torch.is_tensor(state):
        state = normalize_data_generator_state(state)
    data_generator.set_state(state)
    return True


def load_checkpoint(
    path: Path,
    model,
    optimizer: torch.optim.Optimizer,
    scaler,
    device: torch.device,
    data_generator: torch.Generator | None = None,
    data_rank: int = 0,
) -> tuple[int, dict[str, object] | None]:
    # Trainer checkpoints contain optimizer/config objects in addition to tensors.
    # PyTorch 2.6+ defaults torch.load to weights_only=True, so explicitly opt in
    # to loading the full payload created by save_checkpoint above.
    checkpoint = load_full_checkpoint(path, map_location=device)
    if protocol_training.is_locked_checkpoint(checkpoint):
        raise ValueError("use --locked_protocol to resume a locked comparison checkpoint")
    apply_training_checkpoint(checkpoint, model, optimizer, scaler)
    data_generator_states = checkpoint.get("data_generator_states")
    if data_generator is not None and data_generator_states is not None:
        # Checkpoints are loaded with ``map_location=device`` so that model and
        # optimizer tensors are immediately available on the training device.
        # That also moves the CPU generator state to CUDA, but
        # torch.Generator.set_state() requires a CPU ByteTensor.
        restored = restore_data_generator_state(
            data_generator, data_generator_states, data_rank
        )
        if not restored:
            # A checkpoint may be resumed with a larger DDP world size. The
            # generator was already initialized with seed + rank, giving each
            # newly added rank an independent deterministic sampling stream.
            print(
                json.dumps(
                    {
                        "event": "data_generator_initialized_for_new_rank",
                        "rank": data_rank,
                        "checkpoint_sampler_states": len(data_generator_states),
                    }
                )
            )
    elif (
        data_generator is not None
        and data_rank == 0
        and checkpoint.get("data_generator_state") is not None
    ):
        # Backward compatibility with single-state checkpoints created before
        # per-rank DDP sampler state was recorded.
        generator_state = checkpoint["data_generator_state"]
        if torch.is_tensor(generator_state):
            generator_state = normalize_data_generator_state(generator_state)
        data_generator.set_state(generator_state)
    step = int(checkpoint.get("step", 0))
    print(json.dumps({"event": "checkpoint_loaded", "step": step, "path": str(path)}))
    return step, checkpoint.get("run_manifest")


def apply_training_checkpoint(checkpoint, model, optimizer, scaler) -> None:
    unwrap_model(model).load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    if scaler is not None and checkpoint.get("scaler_state") is not None:
        scaler.load_state_dict(checkpoint["scaler_state"])


def gather_data_generator_states(
    data_generator: torch.Generator,
    ddp_enabled: bool,
    rank: int,
    world_size: int,
) -> list[torch.Tensor] | None:
    local_state = data_generator.get_state()
    if not ddp_enabled:
        return [local_state]
    gathered: list[torch.Tensor | None] | None = (
        [None] * world_size if rank == 0 else None
    )
    dist.gather_object(local_state, gathered, dst=0)
    if rank != 0:
        return None
    assert gathered is not None
    if any(state is None for state in gathered):
        raise RuntimeError("failed to gather every DDP data sampler state")
    return [state for state in gathered if state is not None]


def gather_checkpoint_rng(
    data_generator: torch.Generator, device: torch.device, ddp_enabled: bool,
    rank: int, world_size: int, locked_protocol: bool,
) -> tuple[list[torch.Tensor] | None, list[dict] | None]:
    if locked_protocol:
        states = protocol_training.gather_training_rng(data_generator, device, rank, world_size)
        return ([state["sampler"] for state in states] if states is not None else None), states
    return gather_data_generator_states(data_generator, ddp_enabled, rank, world_size), None


def build_report(
    args: argparse.Namespace,
    config: dict[str, object],
    model: TinyTransformerLM,
    tokenizer,
    train_encoded: torch.Tensor | PackedTokenSplit,
    val_encoded: torch.Tensor | PackedTokenSplit,
    device: torch.device,
    final_loss: float,
    final_diversity_loss: float,
    final_induced_diversity_loss: float,
    final_ah_norm_loss: float,
    gradient_norms: dict[str, float],
) -> dict[str, object]:
    seq_len = int(config["context_length"])
    base_model = unwrap_model(model)
    first_attn = base_model.first_attention
    validation_loss = evaluate_text_loss(
        model,
        val_encoded,
        args.batch_size,
        seq_len,
        device,
        args.eval_batches,
        locked_protocol=getattr(args, "locked_protocol", False),
    )
    report: dict[str, object] = {
        "data_path": args.data_path,
        "val_data_path": args.val_data_path,
        "packed_data_dir": str(args.packed_data_dir) if args.packed_data_dir else None,
        "data_backend": "packed_uint16" if args.packed_data_dir else "character_text",
        "config": args.config,
        "model_config": config,
        "vocab_size": tokenizer.vocab_size,
        "train_tokens": int(train_encoded.numel()),
        "validation_tokens": int(val_encoded.numel()),
        "parameters": count_parameters(base_model),
        "effective_attention_config": effective_attention_config(first_attn),
        "attention_accounting": attention_accounting(
            first_attn, sequence_length=seq_len, batch_size=args.batch_size
        ).__dict__,
        "final_loss": final_loss,
        "final_perplexity": math.exp(min(float(final_loss), 20.0)),
        "validation_loss": validation_loss,
        "validation_perplexity": math.exp(min(validation_loss, 20.0)),
        "final_metric_diversity_loss": final_diversity_loss,
        "final_induced_metric_diversity_loss": final_induced_diversity_loss,
        "metric_diversity_weight": args.metric_diversity_weight,
        "induced_metric_diversity_weight": args.induced_metric_diversity_weight,
        "metric_diversity_squared": args.metric_diversity_squared,
        "metric_diversity_on_delta": not args.metric_diversity_on_full_metric,
        "device": str(device),
        "precision": args.precision,
        "grad_accum_steps": args.grad_accum_steps,
        "gradient_norms": gradient_norms,
    }
    if config["attention_type"] != "gt_mha_lu":
        report.update(
            final_ah_norm_loss=final_ah_norm_loss,
            ah_norm_weight=args.ah_norm_weight,
            ah_norm_max=args.ah_norm_max,
        )
    add_attention_diagnostics(
        report,
        base_model,
        val_encoded,
        args.batch_size,
        seq_len,
        device,
        args.diagnostic_batches,
        locked_protocol=getattr(args, "locked_protocol", False),
    )
    return report


def main() -> None:
    args = parse_args()
    protocol = None
    if args.locked_protocol:
        if __package__:
            from . import tinystories_lu_protocol as lu_protocol
        else:
            import tinystories_lu_protocol as lu_protocol

        protocol = lu_protocol.load_protocol()
        source = lu_protocol.source_fingerprints()
        lu_protocol.validate_source_fingerprints(source)
    if args.packed_data_dir is not None and args.val_data_path is not None:
        raise SystemExit("--val_data_path cannot be used with --packed_data_dir")
    if args.grad_accum_steps <= 0:
        raise SystemExit("--grad_accum_steps must be positive")
    if args.lr <= 0:
        raise SystemExit("--lr must be positive")
    if args.warmup_steps < 0:
        raise SystemExit("--warmup_steps must be non-negative")
    if args.lr_hold_steps < 0:
        raise SystemExit("--lr_hold_steps must be non-negative")
    if args.min_lr < 0:
        raise SystemExit("--min_lr must be non-negative")
    if args.min_lr > args.lr:
        raise SystemExit("--min_lr must be <= --lr")
    if args.lr_schedule_steps is not None and args.lr_schedule_steps <= 0:
        raise SystemExit("--lr_schedule_steps must be positive")
    if args.log_every < 0 or args.eval_every < 0 or args.save_every < 0:
        raise SystemExit("--log_every, --eval_every, and --save_every must be non-negative")
    if args.keep_last_checkpoints < 0:
        raise SystemExit("--keep_last_checkpoints must be non-negative")
    if args.milestone_checkpoint_every < 0:
        raise SystemExit("--milestone_checkpoint_every must be non-negative")
    if args.metric_clip_min is not None and args.metric_clip_min < 0:
        raise SystemExit("--metric_clip_min must be non-negative")
    if (
        args.head_generator_symmetric_cap is not None
        and args.head_generator_symmetric_cap <= 0
    ):
        raise SystemExit("--head_generator_symmetric_cap must be positive")
    if (
        args.metric_clip_min is not None
        and args.metric_clip_max is not None
        and args.metric_clip_min > args.metric_clip_max
    ):
        raise SystemExit("--metric_clip_min must be <= --metric_clip_max")
    if args.ah_norm_weight < 0:
        raise SystemExit("--ah_norm_weight must be non-negative")
    if args.ah_norm_max < 0:
        raise SystemExit("--ah_norm_max must be non-negative")

    ddp_enabled, rank, local_rank, world_size = setup_distributed(args)
    main_process = is_main_process(rank)
    try:
        torch.manual_seed(args.seed + rank)
        # Keep data ordering independent of architecture initialization and save
        # its state in checkpoints for exact continuation after preemption.
        data_generator = torch.Generator().manual_seed(args.seed + rank)
        if ddp_enabled:
            if args.device != "cuda":
                raise SystemExit("DDP requires --device cuda")
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = resolve_device(args.device)
        if device.type == "cuda":
            if device.index is None:
                device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_device(device)
            if protocol is None:
                torch.backends.cuda.matmul.allow_tf32 = True
        config = model_config_from_args(args)
        if protocol is not None:
            lu_protocol.validate_training_args(protocol, args, config)
            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            runtime = lu_protocol.validate_training_runtime(
                protocol, device, rank=rank, local_rank=local_rank, world_size=world_size,
            )
            rank_runtimes = [None] * world_size
            dist.all_gather_object(rank_runtimes, runtime)
            tokenizer = protocol_training.build_locked_character_tokenizer(
                protocol["data"]["tokenizer"]["vocabulary"],
            )
            validated_data = [None]
            if main_process:
                validated_data[0] = lu_protocol.validate_training_data(
                    protocol, args.data_path, args.val_data_path, tokenizer,
                )
            dist.broadcast_object_list(validated_data, src=0)
            train_encoded = protocol_training.encode_locked_character_text(
                Path(args.data_path), tokenizer, expected_sha256=protocol["data"]["train"]["sha256"],
            )
            val_encoded = protocol_training.encode_locked_character_text(
                Path(args.val_data_path), tokenizer, expected_sha256=protocol["data"]["validation"]["sha256"],
            )
            decoded_counts = {"train": train_encoded.numel(), "validation": val_encoded.numel()}
            for split, count in decoded_counts.items():
                if count != protocol["data"][split]["decoded_characters"]:
                    raise ValueError(f"locked TinyStories {split} decoded length differs from the protocol")
            data_backend = "character_text"
        elif args.packed_data_dir is not None:
            corpus = load_packed_token_corpus(args.packed_data_dir)
            tokenizer = corpus.tokenizer
            train_encoded = corpus.train
            val_encoded = corpus.validation
            data_backend = "packed_uint16"
        else:
            train_text = Path(args.data_path).read_text(encoding="utf-8")
            val_text = (
                Path(args.val_data_path).read_text(encoding="utf-8")
                if args.val_data_path is not None
                else None
            )
            tokenizer = build_tokenizer(train_text, val_text)
            train_encoded = tokenizer.encode(train_text)
            val_encoded = tokenizer.encode(val_text) if val_text is not None else train_encoded
            data_backend = "character_text"

        is_lu = config["attention_type"] == "gt_mha_lu"
        if is_lu and args.ah_norm_weight != 0.0:
            raise SystemExit("--ah_norm_weight applies to generator-backed attention")
        seq_len = int(config["context_length"])
        if protocol is not None:
            base_model = protocol_training.initialize_locked_model(
                TinyTransformerLM, tokenizer.vocab_size, config, args.seed,
            ).to(device)
        else:
            base_model = TinyTransformerLM(vocab_size=tokenizer.vocab_size, **config).to(device)
        if args.enforce_paper_gt_mha:
            validate_paper_gt_mha_module(base_model.first_attention)
        optimizer = torch.optim.AdamW(
            base_model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
            **(protocol_training.ADAMW_OPTIONS if protocol is not None else {}),
        )
        scaler = make_grad_scaler(device, args.precision)

        effective_global_batch = args.batch_size * args.grad_accum_steps * world_size
        tokens_per_step = effective_global_batch * seq_len

        def step_learning_rate(step: int) -> float:
            return learning_rate_for_step(
                step,
                base_lr=args.lr,
                min_lr=args.min_lr,
                total_steps=args.lr_schedule_steps or args.steps,
                warmup_steps=args.warmup_steps,
                hold_steps=args.lr_hold_steps,
                schedule=args.lr_schedule,
            )

        last_loss = None
        last_diversity_loss = 0.0
        last_induced_diversity_loss = 0.0
        last_ah_norm_loss = 0.0
        last_grad_norms: dict[str, float] = {}
        use_delta = not args.metric_diversity_on_full_metric

        output_dir = args.output_dir
        metrics_path = output_dir / "metrics.jsonl" if output_dir is not None else None
        if output_dir is not None and main_process:
            output_dir.mkdir(parents=True, exist_ok=True)
        wandb_run = None

        start_step = 0
        run_manifest = None
        resume_rng_states = None
        if protocol is not None:
            effective_model = lu_protocol.validate_training_model(
                protocol, config["attention_type"], base_model, optimizer,
            )
            identity = {
                "protocol_id": protocol["protocol_id"],
                "protocol_sha256": protocol["protocol_sha256"],
                "arm": config["attention_type"],
                "seed": args.seed,
                "lock": {
                    "model_config": config,
                    "effective_model": effective_model,
                    "source": source,
                    "data": {
                        **validated_data[0],
                        "train_tokens": decoded_counts["train"],
                        "validation_tokens": decoded_counts["validation"],
                    },
                    "runtime": {
                        "ranks": rank_runtimes,
                        "world_size": world_size,
                        "effective_global_batch": effective_global_batch,
                        "tokens_per_step": tokens_per_step,
                        "target_sampled_tokens": args.steps * tokens_per_step,
                        "effective_precision": args.precision,
                        "parameter_dtype": str(next(base_model.parameters()).dtype),
                        "rank_data_seeds": [args.seed + i for i in range(world_size)],
                    },
                    "training": protocol["training"],
                    "official_evaluation": protocol["official_evaluation"],
                    "sampled_evaluation": protocol["training"]["sampled_evaluation"],
                },
            }
            assert output_dir is not None
            if args.resume_checkpoint is None:
                if main_process:
                    run_manifest = protocol_training.write_initialization(
                        output_dir, identity, base_model, vars(args),
                    )
                    write_lu_run_manifest(output_dir / LU_MANIFEST_NAME, run_manifest, inherited=False)
            else:
                checkpoint = load_full_checkpoint(args.resume_checkpoint, map_location="cpu")
                start_step, run_manifest, resume_rng_states = protocol_training.validate_resume_checkpoint(
                    checkpoint, identity, optimizer, data_generator, device, step_learning_rate,
                )
                if main_process:
                    initialization_artifact = protocol_training.verify_initialization(
                        args.resume_checkpoint.parent, run_manifest,
                    )
                    protocol_training.inherit_initialization(
                        initialization_artifact, output_dir, run_manifest, start_step,
                    )
                    write_lu_run_manifest(output_dir / LU_MANIFEST_NAME, run_manifest, inherited=True)
                dist.barrier()
                apply_training_checkpoint(checkpoint, base_model, optimizer, scaler)
                del checkpoint
                if main_process:
                    print(json.dumps({
                        "event": "checkpoint_loaded", "step": start_step,
                        "path": str(args.resume_checkpoint), "protocol": protocol["protocol_id"],
                    }))

        if main_process:
            first_attn = base_model.first_attention
            wandb_run = init_wandb_run(
                project=args.wandb_project,
                entity=args.wandb_entity,
                name=args.wandb_run_name,
                group=args.wandb_group,
                tags=args.wandb_tags,
                mode=args.wandb_mode,
                output_dir=args.wandb_dir or output_dir,
                config={
                    "args": vars(args),
                    "model_config": config,
                    "effective_attention_config": effective_attention_config(first_attn),
                    "attention_accounting": attention_accounting(
                        first_attn,
                        sequence_length=seq_len,
                        batch_size=args.batch_size,
                    ).__dict__,
                    "parameters": count_parameters(base_model),
                    "vocab_size": tokenizer.vocab_size,
                    "data_backend": data_backend,
                    "train_tokens": int(train_encoded.numel()),
                    "validation_tokens": int(val_encoded.numel()),
                    "data_sampling": "uniform_random_with_replacement",
                    "data_seed": args.seed + rank,
                    "distributed": ddp_enabled,
                    "world_size": world_size,
                },
            )

        if protocol is None and args.resume_checkpoint is not None:
            start_step, run_manifest = load_checkpoint(
                args.resume_checkpoint,
                base_model,
                optimizer,
                scaler,
                device,
                data_generator,
                rank,
            )
        if protocol is None and is_lu and main_process:
            if args.resume_checkpoint is None:
                run_manifest = build_lu_run_manifest(
                    args, config, base_model, optimizer, device, world_size,
                    tokenizer, train_encoded, val_encoded,
                )
            if run_manifest is not None:
                if output_dir is not None:
                    write_lu_run_manifest(
                        output_dir / LU_MANIFEST_NAME, run_manifest,
                        inherited=args.resume_checkpoint is not None,
                    )
                elif args.resume_checkpoint is None:
                    print(json.dumps(
                        {"event": "step_zero_manifest", "manifest": run_manifest}, default=str
                    ))
        if ddp_enabled:
            dist.barrier()

        # Compile after restoring the checkpoint. This avoids charging lazy
        # compiler work to checkpoint loading and keeps checkpoint/optimizer
        # state tied to the original module and Parameter objects.
        if args.compile:
            if not hasattr(base_model, "compile"):
                raise SystemExit("--compile requires a PyTorch version with torch.compile")
            if args.compile_mode is not None and args.compile_backend != "inductor":
                raise SystemExit("--compile_mode requires --compile_backend inductor")
            compile_kwargs: dict[str, object] = {"backend": args.compile_backend}
            if args.compile_mode is not None:
                compile_kwargs["mode"] = args.compile_mode
            base_model.compile(**compile_kwargs)

        if ddp_enabled:
            model = DistributedDataParallel(
                base_model,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=(
                    args.metric_diversity_weight != 0.0
                    or args.induced_metric_diversity_weight != 0.0
                ),
            )
        else:
            model = base_model

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        if protocol is not None:
            if resume_rng_states is None:
                protocol_training.seed_training_rng(args.seed, rank, device)
            else:
                protocol_training.restore_training_rng(resume_rng_states[rank], data_generator, device)

        training_start_time = time.perf_counter()
        last_log_time = training_start_time
        last_log_step = start_step

        for step_idx in range(start_step, args.steps):
            step = step_idx + 1
            should_log = args.log_every > 0 and (step == 1 or step % args.log_every == 0)
            should_eval = args.eval_every > 0 and step % args.eval_every == 0
            should_diagnose = args.diagnostic_every > 0 and step % args.diagnostic_every == 0
            is_final = step == args.steps
            should_report = should_log or should_eval or should_diagnose or is_final
            current_lr = step_learning_rate(step)
            set_optimizer_lr(optimizer, current_lr)
            optimizer.zero_grad(set_to_none=True)

            task_losses = []
            diversity_losses = []
            induced_diversity_losses = []
            ah_norm_losses = []
            for accum_idx in range(args.grad_accum_steps):
                batch = make_data_batch(
                    train_encoded,
                    args.batch_size,
                    seq_len,
                    device,
                    generator=data_generator,
                )
                sync_context = (
                    model.no_sync()
                    if ddp_enabled and accum_idx < args.grad_accum_steps - 1
                    else nullcontext()
                )
                with sync_context:
                    with autocast_context(device, args.precision):
                        _, task_loss = model(batch.input_ids, batch.targets)
                        diversity_loss, induced_diversity_loss = compute_diversity_regularizers(
                            model,
                            metric_weight=args.metric_diversity_weight,
                            induced_weight=args.induced_metric_diversity_weight,
                            squared=args.metric_diversity_squared,
                            use_delta=use_delta,
                            device=device,
                        )
                        ah_norm_loss = compute_ah_norm_regularizer(
                            model,
                            ah_norm_weight=args.ah_norm_weight,
                            ah_norm_max=args.ah_norm_max,
                            device=device,
                        )
                        loss = (
                            task_loss
                            + args.metric_diversity_weight * diversity_loss
                            + args.induced_metric_diversity_weight * induced_diversity_loss
                            + args.ah_norm_weight * ah_norm_loss
                        )
                        loss = loss / args.grad_accum_steps
                    scaler.scale(loss).backward()
                task_losses.append(task_loss.detach())
                diversity_losses.append(diversity_loss.detach())
                induced_diversity_losses.append(induced_diversity_loss.detach())
                ah_norm_losses.append(ah_norm_loss.detach())

            if device.type == "cuda" and args.precision == "fp16":
                scaler.unscale_(optimizer)
            first_attention = unwrap_model(model).first_attention
            if (
                should_report
                and main_process
                and isinstance(first_attention, LieGeneratedMetricAttention)
            ):
                last_grad_norms = grouped_gradient_norms(first_attention)
            if args.max_grad_norm > 0:
                if not (device.type == "cuda" and args.precision == "fp16"):
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()

            if should_report:
                mean_task_loss = distributed_mean(
                    torch.stack(task_losses).mean(), ddp_enabled
                )
                mean_diversity_loss = distributed_mean(
                    torch.stack(diversity_losses).mean(), ddp_enabled
                )
                mean_induced_diversity_loss = distributed_mean(
                    torch.stack(induced_diversity_losses).mean(), ddp_enabled
                )
                mean_ah_norm_loss = distributed_mean(
                    torch.stack(ah_norm_losses).mean(), ddp_enabled
                )
                last_loss = float(mean_task_loss.cpu())
                last_diversity_loss = float(mean_diversity_loss.cpu())
                last_induced_diversity_loss = float(mean_induced_diversity_loss.cpu())
                last_ah_norm_loss = float(mean_ah_norm_loss.cpu())

            if should_report and main_process:
                now = time.perf_counter()
                elapsed = max(now - last_log_time, 1e-12)
                elapsed_training_seconds = now - training_start_time
                steps_since_log = max(step - last_log_step, 1)
                tokens_per_second = tokens_per_step * steps_since_log / elapsed
                tokens_seen = step * tokens_per_step
                elapsed_training_hours = elapsed_training_seconds / 3600.0
                payload: dict[str, object] = {
                    "step": step,
                    "loss": last_loss,
                    "perplexity": math.exp(min(last_loss, 20.0)),
                    "metric_diversity_loss": last_diversity_loss,
                    "induced_metric_diversity_loss": last_induced_diversity_loss,
                    "tokens_seen": tokens_seen,
                    "tokens_per_step": tokens_per_step,
                    "tokens_per_second": tokens_per_second,
                    "tokens_per_second_per_gpu": tokens_per_second / max(world_size, 1),
                    "effective_global_batch": effective_global_batch,
                    "elapsed_training_seconds": elapsed_training_seconds,
                    "elapsed_training_hours": elapsed_training_hours,
                    "gpu_hours": elapsed_training_hours * world_size,
                    "lr": optimizer.param_groups[0]["lr"],
                    "rank": rank,
                    "world_size": world_size,
                }
                if not is_lu:
                    payload["ah_norm_loss"] = last_ah_norm_loss
                payload.update(last_grad_norms)
                if device.type == "cuda":
                    peak_memory = torch.cuda.max_memory_allocated(device)
                    payload["peak_memory_bytes"] = peak_memory
                    payload["peak_memory_gib"] = peak_memory / float(1024**3)
                if should_eval or is_final:
                    validation_loss = evaluate_text_loss(
                        unwrap_model(model),
                        val_encoded,
                        args.batch_size,
                        seq_len,
                        device,
                        args.eval_batches,
                        locked_protocol=args.locked_protocol,
                    )
                    payload["validation_loss"] = validation_loss
                    payload["validation_perplexity"] = math.exp(min(validation_loss, 20.0))
                if should_diagnose:
                    add_attention_diagnostics(
                        payload,
                        unwrap_model(model),
                        val_encoded,
                        args.batch_size,
                        seq_len,
                        device,
                        args.diagnostic_batches,
                        locked_protocol=args.locked_protocol,
                    )
                print(json.dumps(payload))
                write_jsonl(metrics_path, payload)
                log_wandb(wandb_run, payload, step=step)
                last_log_time = now
                last_log_step = step

            if (
                args.save_every > 0
                and output_dir is not None
                and step % args.save_every == 0
                and (protocol is None or not is_final)
            ):
                data_generator_states, protocol_rng_states = gather_checkpoint_rng(
                    data_generator, device, ddp_enabled, rank, world_size, args.locked_protocol,
                )
                if main_process:
                    save_checkpoint(
                        output_dir / f"checkpoint_step_{step}.pt",
                        model,
                        optimizer,
                        scaler,
                        step,
                        config,
                        args,
                        data_generator_states,
                        run_manifest,
                        protocol_rng_states,
                    )
                    prune_old_checkpoints(
                        output_dir,
                        args.keep_last_checkpoints,
                        args.milestone_checkpoint_every,
                    )

        if last_loss is None:
            raise SystemExit("--steps must be greater than resume checkpoint step")

        final_data_generator_states, final_protocol_rng_states = gather_checkpoint_rng(
            data_generator, device, ddp_enabled, rank, world_size, args.locked_protocol,
        )
        if main_process:
            report = build_report(
                args,
                config,
                unwrap_model(model),
                tokenizer,
                train_encoded,
                val_encoded,
                device,
                last_loss,
                last_diversity_loss,
                last_induced_diversity_loss,
                last_ah_norm_loss,
                last_grad_norms,
            )
            report["distributed"] = ddp_enabled
            report["world_size"] = world_size
            report["tokens_per_step"] = tokens_per_step
            report["tokens_seen"] = args.steps * tokens_per_step
            report["effective_global_batch"] = effective_global_batch
            report["data_sampling"] = "uniform_random_with_replacement"
            report["data_seed"] = args.seed
            if is_lu or protocol is not None:
                report["initialization_provenance"] = (
                    "recorded_at_step_zero" if args.resume_checkpoint is None
                    else "inherited_from_checkpoint" if run_manifest is not None
                    else "unavailable_in_checkpoint"
                )
                if output_dir is not None and run_manifest is not None:
                    report["run_manifest"] = LU_MANIFEST_NAME
                if args.resume_checkpoint is not None:
                    report["resumed_from"] = str(args.resume_checkpoint)
                    report["resume_step"] = start_step
            elapsed_training_seconds = time.perf_counter() - training_start_time
            report["elapsed_training_seconds"] = elapsed_training_seconds
            report["elapsed_training_hours"] = elapsed_training_seconds / 3600.0
            report["gpu_hours"] = report["elapsed_training_hours"] * world_size
            if device.type == "cuda":
                peak_memory = torch.cuda.max_memory_allocated(device)
                report["peak_memory_bytes"] = peak_memory
                report["peak_memory_gib"] = peak_memory / float(1024**3)
            if output_dir is not None:
                final_report_path = output_dir / "final_report.json"
                final_report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
                save_checkpoint(
                    output_dir / "checkpoint_final.pt",
                    model,
                    optimizer,
                    scaler,
                    args.steps,
                    config,
                    args,
                    final_data_generator_states,
                    run_manifest,
                    final_protocol_rng_states,
                )
            log_wandb(wandb_run, {"final": report}, step=args.steps)
            print(json.dumps(report, indent=2))
            finish_wandb(wandb_run)
            wandb_run = None
        if ddp_enabled:
            dist.barrier()
    finally:
        if "wandb_run" in locals() and wandb_run is not None:
            finish_wandb(wandb_run)
        cleanup_distributed(ddp_enabled if "ddp_enabled" in locals() else False)


if __name__ == "__main__":
    main()
