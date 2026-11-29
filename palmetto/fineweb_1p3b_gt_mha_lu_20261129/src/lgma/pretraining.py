"""Isolated, deterministic model and contiguous-stream helpers for pretraining.

This module deliberately leaves the historical TinyStories model unchanged.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from lgma.attention import LieGeneratedMetricAttention
from lgma.transformer import TinyTransformerLM


MODEL_DEFAULTS = dict(
    vocab_size=50257, d_model=2048, n_layers=24, n_heads=16,
    head_dim=128, max_seq_len=2048, ffn_dim=8192, attention_type="mha",
    num_base_heads=4, num_generators=8, num_kv_heads=None, dropout=0.0, seed=0,
    activation_checkpointing=False, loss_chunk_size=256,
    talking_heads_backend="triton", talking_heads_init="glorot_uniform",
    kv_lora_rank=512, q_lora_rank=None, qk_nope_head_dim=128, qk_rope_head_dim=64,
    v_head_dim=128, rope_theta=10000.0, rms_norm_eps=1e-6,
    lu_init_scale=0.02, fuse_lu_queries=True,
    theta_init="balanced_simplex", theta_init_scale=4.0,
    generator_init_scale=0.02, generator_type="full", generator_mixing="softmax",
    stabilize_generators=False, normalize_generators=False,
    value_transform="lie", metric_beta=1.0, value_beta=1.0,
    logit_scale_mode="sqrt_dim", learn_head_temperature=False,
)


def _name_seed(seed: int, name: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{name}".encode()).digest()[:8], "little") % (2**63)


class PretrainingLM(TinyTransformerLM):
    """Pre-LN GPT with tied output weights and token-summed masked loss."""

    def __init__(self, config: dict) -> None:
        constructor = {k: v for k, v in config.items() if k not in {
            "seed", "activation_checkpointing", "loss_chunk_size", "ffn_dim", "talking_heads_backend", "talking_heads_init", "kv_lora_rank", "q_lora_rank",
            "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim", "rope_theta", "rms_norm_eps",
            "lu_init_scale", "fuse_lu_queries"}}
        for canonical, legacy in (("n_layers", "num_layers"), ("n_heads", "num_heads"), ("max_seq_len", "context_length")):
            constructor[legacy] = constructor.pop(canonical)
        if config["attention_type"] in {"talking_heads", "mla", "gt_mha_lu"}:
            constructor["attention_type"]="mha"
        super().__init__(**constructor)
        if config["attention_type"]=="talking_heads":
            from lgma.fineweb_talking_heads import FinewebTalkingHeadsAttention
            for index,block in enumerate(self.blocks):
                block.attn=FinewebTalkingHeadsAttention(config["d_model"],config["n_heads"],
                    config["head_dim"],config["dropout"],causal=True,backend=config["talking_heads_backend"])
                for field in ("pre_softmax_mix","post_softmax_mix"):
                    rng=torch.Generator(device="cpu").manual_seed(_name_seed(config["seed"],f"blocks.{index}.attn.{field}"))
                    nn.init.xavier_uniform_(getattr(block.attn,field),generator=rng)
        if config["attention_type"] == "mla":
            from lgma.mla import MultiheadLatentAttention
            for block in self.blocks:
                block.attn = MultiheadLatentAttention(config["d_model"], config["n_heads"], config["head_dim"],
                    dropout=config["dropout"], **{k:config[k] for k in (
                    "kv_lora_rank", "q_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim", "rope_theta", "rms_norm_eps")})
        if config["attention_type"] == "gt_mha_lu":
            # Fixed-base LU GT-MHA, exactly as in the TinyStories LU protocol:
            # shared Q/K/V per base, identity anchor, near-identity LU maps for the
            # other heads of each base, no value transform (heads of a base share V).
            from lgma.lu_attention import LieGeneratedMetricAttention as LUAttention
            for block in self.blocks:
                block.attn = LUAttention(
                    d_model=config["d_model"], num_heads=config["n_heads"], head_dim=config["head_dim"],
                    num_generators=0, dropout=config["dropout"], causal=True,
                    base_dim=config["head_dim"], value_dim=config["head_dim"], metric_mode="lu",
                    value_transform="none", num_base_heads=config["num_base_heads"],
                    logit_scale_mode="sqrt_dim", learn_head_temperature=False, sdpa_gqa_mode="native",
                    lu_init_scale=config["lu_init_scale"], fuse_lu_queries=config["fuse_lu_queries"])
        if config["ffn_dim"] != 4 * config["d_model"]:
            for block in self.blocks:
                block.mlp[0] = nn.Linear(config["d_model"], config["ffn_dim"])
                block.mlp[2] = nn.Linear(config["ffn_dim"], config["d_model"])
        self.config = dict(config)
        self.lm_head.weight = self.token_embedding.weight
        # Name-specific CPU RNG streams keep shared parameters bit-identical
        # across attention architectures, independent of constructor RNG draws.
        residual_std = 0.02 / math.sqrt(2 * config["n_layers"])
        with torch.no_grad():
            for name, module in self.named_modules():
                if isinstance(module, nn.LayerNorm):
                    module.weight.fill_(1)
                    module.bias.zero_()
                elif isinstance(module, (nn.Linear, nn.Embedding)) and name != "lm_head":
                    generator = torch.Generator(device="cpu")
                    generator.manual_seed(_name_seed(config["seed"], name + ".weight"))
                    std = residual_std if name.endswith(("attn.out_proj", "mlp.2")) else 0.02
                    module.weight.normal_(std=std, generator=generator)
                    if isinstance(module, nn.Linear) and module.bias is not None:
                        module.bias.zero_()
        # Generator banks and head coordinates are direct Parameters, never
        # touched by the ordinary Linear/Embedding initialization above.
        if config["attention_type"] == "gt_mha_lu":
            # LU factors get name-specific CPU streams too, with the TinyStories LU
            # recipe: strict triangles ~ N(0, (scale/sqrt(d_h))^2), log-pivots ~ N(0, scale^2).
            with torch.no_grad():
                for index, block in enumerate(self.blocks):
                    attention = block.attn
                    if attention.generated_heads_per_base == 1:
                        continue
                    for field, std in (("lu_lower", config["lu_init_scale"] / math.sqrt(attention.base_dim)),
                                       ("lu_upper", config["lu_init_scale"] / math.sqrt(attention.base_dim)),
                                       ("lu_log_diag", config["lu_init_scale"])):
                        generator = torch.Generator(device="cpu")
                        generator.manual_seed(_name_seed(config["seed"], f"blocks.{index}.attn.{field}"))
                        getattr(attention, field).normal_(std=std, generator=generator)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None):
        if input_ids.ndim != 2 or not 0 < input_ids.shape[1] <= self.context_length:
            raise ValueError("input_ids must be [batch, sequence] within context_length")
        if labels is not None and labels.shape != input_ids.shape:
            raise ValueError("labels must have the same shape as input_ids")
        position = torch.arange(input_ids.shape[1], device=input_ids.device)
        hidden = self.drop(self.token_embedding(input_ids) + self.position_embedding(position))
        for block in self.blocks:
            if self.config["activation_checkpointing"] and self.training and torch.is_grad_enabled():
                hidden = checkpoint(block, hidden, use_reentrant=False)
            else:
                hidden = block(hidden)
        hidden = self.norm(hidden)
        if labels is None:
            return self.lm_head(hidden)
        hidden = hidden.reshape(-1, self.d_model)
        labels = labels.reshape(-1)
        chunk_size = self.config["loss_chunk_size"]
        loss_sum = hidden.new_zeros((), dtype=torch.float32)

        def chunk_loss(x, weight, target):
            # FP32 CE arithmetic, including under autocast. Sum reduction gives
            # differentiable zero for a fully masked dummy rank/microbatch.
            return F.cross_entropy(F.linear(x, weight).float(), target,
                                   ignore_index=-100, reduction="sum")

        for start in range(0, hidden.shape[0], chunk_size):
            args = (hidden[start:start + chunk_size], self.lm_head.weight,
                    labels[start:start + chunk_size])
            if self.training and torch.is_grad_enabled():
                # Recompute each projection during backward instead of saving
                # the complete batch-by-vocabulary logits for all chunks.
                loss_sum = loss_sum + checkpoint(chunk_loss, *args, use_reentrant=False)
            else:
                loss_sum = loss_sum + chunk_loss(*args)
        return {"loss_sum": loss_sum, "token_count": labels.ne(-100).sum()}


def build_pretraining_model(model_config: dict) -> nn.Module:
    model_config = dict(model_config)
    for legacy, canonical in (("num_layers", "n_layers"), ("num_heads", "n_heads"), ("context_length", "max_seq_len")):
        if legacy in model_config:
            if canonical in model_config and model_config[legacy] != model_config[canonical]:
                raise ValueError(f"conflicting {legacy}/{canonical}")
            model_config[canonical] = model_config.pop(legacy)
    unknown = set(model_config) - set(MODEL_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown pretraining model settings: {sorted(unknown)}")
    config = MODEL_DEFAULTS | model_config
    for key in ("vocab_size", "d_model", "n_layers", "n_heads", "head_dim", "max_seq_len", "ffn_dim", "loss_chunk_size"):
        if not isinstance(config[key], int) or isinstance(config[key], bool) or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if config["d_model"] != config["n_heads"] * config["head_dim"]:
        raise ValueError("d_model must equal num_heads * head_dim")
    if config["attention_type"] not in {"mha", "gqa", "gt_mha_residual", "talking_heads", "mla", "gt_mha_lu"}:
        raise ValueError("pretraining supports mha, gqa, gt_mha_residual and gt_mha_lu")
    if config["attention_type"] == "gt_mha_lu":
        bases = config["num_base_heads"]
        if type(bases) is not int or bases <= 0 or config["n_heads"] % bases:
            raise ValueError("gt_mha_lu requires a positive num_base_heads dividing n_heads")
        scale = config["lu_init_scale"]
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale < 0:
            raise ValueError("lu_init_scale must be finite and non-negative")
        if type(config["fuse_lu_queries"]) is not bool:
            raise ValueError("fuse_lu_queries must be boolean")
    if config["attention_type"]=="talking_heads":
        if config["n_heads"]!=16 or config["dropout"]!=0 or config["talking_heads_init"]!="glorot_uniform":
            raise ValueError("Talking-Heads baseline requires 16 heads, no dropout, Glorot mixing")
        if config["talking_heads_backend"] not in {"reference","triton"}:
            raise ValueError("Unknown Talking-Heads backend")
    if config["attention_type"] == "gqa":
        kv_heads = config["num_kv_heads"]
        if type(kv_heads) is not int or kv_heads <= 0 or config["n_heads"] % kv_heads:
            raise ValueError("GQA requires explicit positive num_kv_heads dividing n_heads")
    elif config["num_kv_heads"] is not None:
        raise ValueError("num_kv_heads applies only to GQA pretraining")
    if config["attention_type"] == "gt_mha_residual":
        recipe = {key: MODEL_DEFAULTS[key] for key in (
            "theta_init", "theta_init_scale", "generator_init_scale", "generator_type",
            "generator_mixing", "stabilize_generators", "normalize_generators",
            "value_transform", "metric_beta", "value_beta", "logit_scale_mode", "learn_head_temperature")}
        if any(config[k] != v for k, v in recipe.items()):
            raise ValueError("GT-MHA pretraining requires the explicit balanced-simplex residual recipe")
    # Construction consumes no caller RNG state. Nonattention parameters are
    # independently reinitialized by their names inside PretrainingLM.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config["seed"])
        return PretrainingLM(config)


def effective_model_manifest(model: nn.Module, config: dict) -> dict:
    if hasattr(model, "module"):
        model = model.module
    layers = []
    fields = ("generated_heads_per_base", "lu_init_scale", "fuse_lu_queries", "sdpa_gqa_mode", "kv_lora_rank", "q_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "qk_head_dim", "v_head_dim", "rope_theta", "rms_norm_eps", "scale", "cache_scalars_per_token", "mixing_init", "optimized_backend", "d_model", "num_heads", "head_dim", "num_kv_heads", "kv_dim", "num_base_heads", "num_value_base_heads",
              "num_generators", "base_dim", "value_dim", "generator_type", "generator_mixing",
              "theta_init", "theta_init_scale", "generator_init_scale", "stabilize_generators",
              "normalize_generators", "metric_mode", "metric_beta", "value_beta",
              "value_transform", "value_transform_mode", "logit_scale_mode", "learn_head_temperature")
    for index, block in enumerate(model.blocks):
        attention = block.attn
        layer = {"layer": index, "class": type(attention).__name__,
                 **{key: getattr(attention, key) for key in fields if hasattr(attention, key)}}
        if isinstance(attention, LieGeneratedMetricAttention):
            layer["score_initial_coefficients"] = attention.metric_theta_weights().detach().cpu().tolist()
            layer["value_initial_coefficients"] = attention.value_theta_weights().detach().cpu().tolist()
        layers.append(layer)
    return {"requested_config": dict(config), "effective_config": dict(model.config),
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "trainable_parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "tied_embeddings": model.lm_head.weight is model.token_embedding.weight,
            "position_scheme": "learned_absolute_plus_decoupled_rope" if model.config["attention_type"] == "mla" else "learned_absolute",
            "persistent_cache_scalars_per_token_per_layer": getattr(model.blocks[0].attn,"cache_scalars_per_token",None),
            "initialization": {"ordinary_std": 0.02, "residual_std": 0.02 / math.sqrt(2 * len(model.blocks)),
                               "rng": "sha256(seed:parameter_name), CPU torch.Generator",
                               "layer_norm_weight": 1.0, "layer_norm_bias": 0.0},
            "layers": layers}


def rank_block_ids(step: int, microstep: int, rank: int, world_size: int,
                   micro_batch_size: int, grad_accum_steps: int) -> list[int]:
    if (step < 0 or world_size <= 0 or micro_batch_size <= 0 or grad_accum_steps <= 0
            or not 0 <= rank < world_size or not 0 <= microstep < grad_accum_steps):
        raise ValueError("invalid block schedule coordinates")
    first = (step * world_size * micro_batch_size * grad_accum_steps
             + microstep * world_size * micro_batch_size + rank * micro_batch_size)
    return list(range(first, first + micro_batch_size))


class TokenStream:
    """Metadata-ordered uint16-LE shards read as one nonwrapping token stream."""

    def __init__(self, root, split, expected_fingerprint=None, verify_hashes=False):
        self.root = Path(root).resolve()
        self.split = split
        self.metadata = json.loads((self.root / "dataset_metadata.json").read_text())
        metadata = self.metadata
        if metadata.get("schema_version") != 1 or metadata.get("dtype") != "uint16-le":
            raise ValueError("unsupported token stream schema/dtype")
        fingerprint = metadata.get("dataset_fingerprint_sha256")
        if expected_fingerprint is not None and fingerprint != expected_fingerprint:
            raise ValueError("dataset fingerprint differs from expected fingerprint")
        if fingerprint:
            records = [shard for name in ("train", "validation", "test")
                       for shard in metadata["splits"].get(name, {}).get("shards", [])]
            canonical = json.dumps({"protocol_sha256": metadata["protocol_sha256"], "shards": records},
                                   sort_keys=True, separators=(",", ":")).encode()
            if hashlib.sha256(canonical).hexdigest() != fingerprint:
                raise ValueError("dataset fingerprint does not match shard manifest")
        self.eos_token_id = int(metadata["special_token_ids"]["<eos>"])
        self._arrays = []
        self._ends = []
        self.paths = []
        total = 0
        for shard in metadata["splits"][split]["shards"]:
            path = (self.root / shard["path"]).resolve()
            if not path.is_relative_to(self.root):
                raise ValueError("shard path escapes dataset root")
            count = int(shard["tokens"])
            if count <= 0 or path.stat().st_size != count * 2:
                raise ValueError(f"invalid shard byte/token count: {path}")
            if verify_hashes:
                digest = hashlib.sha256()
                with path.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                        digest.update(chunk)
                if digest.hexdigest() != shard["sha256"]:
                    raise ValueError(f"shard checksum mismatch: {path}")
            self.paths.append(path)
            self._arrays.append(np.memmap(path, mode="r", dtype=np.dtype("<u2")))
            total += count
            self._ends.append(total)
        if total < 1 or total != int(metadata["splits"][split]["tokens"]):
            raise ValueError("split token count differs from shard manifest")
        self.total_tokens = total
        self.target_tokens = total - 1

    def read_tokens(self, start: int, count: int) -> np.ndarray:
        if start < 0 or count < 0 or start + count > self.total_tokens:
            raise ValueError("token read outside stream")
        result = np.empty(count, dtype=np.int64)
        offset = 0
        while offset < count:
            index = bisect.bisect_right(self._ends, start)
            previous = self._ends[index - 1] if index else 0
            take = min(count - offset, self._ends[index] - start)
            result[offset:offset + take] = self._arrays[index][start - previous:start - previous + take]
            start += take
            offset += take
        return result

    def batch(self, block_ids: list[int], seq_len: int, device):
        if seq_len <= 0 or any(block < 0 for block in block_ids):
            raise ValueError("sequence length must be positive and block IDs nonnegative")
        inputs = np.full((len(block_ids), seq_len), self.eos_token_id, dtype=np.int64)
        labels = np.full(inputs.shape, -100, dtype=np.int64)
        valid_count = 0
        for row, block in enumerate(block_ids):
            start = block * seq_len
            valid = max(0, min(seq_len, self.target_tokens - start))
            if valid:
                tokens = self.read_tokens(start, valid + 1)
                inputs[row, :valid] = tokens[:-1]
                labels[row, :valid] = tokens[1:]
                valid_count += valid
        return (torch.from_numpy(inputs).to(device), torch.from_numpy(labels).to(device), valid_count)
