from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Literal

import torch
from torch import nn

from lgma.attention import LieGeneratedMetricAttention, _negative_large
from lgma.baselines import CollaborativeAttention, GroupedQueryAttention
from lgma.transformer import validate_paper_gt_mha_module

BertAttentionType = Literal[
    "mha", "mqa", "gqa", "collaborative",
    "gt_mha_exact", "gt_mha_residual", "gt_mha_quadratic", "gt_mha_lu",
]
GENERATOR_BERT_ATTENTION_TYPES = {"gt_mha_exact", "gt_mha_residual", "gt_mha_quadratic"}
GT_MHA_BERT_ATTENTION_TYPES = {*GENERATOR_BERT_ATTENTION_TYPES, "gt_mha_lu"}
BERT_ATTENTION_TYPES = {"mha", "mqa", "gqa", "collaborative", *GT_MHA_BERT_ATTENTION_TYPES}
HEAD_COORDINATE_PARAMETER_NAMES = {"theta", "value_theta", "mixing_vector"}


def is_head_coordinate_parameter(name: str) -> bool:
    return name.rsplit(".", 1)[-1] in HEAD_COORDINATE_PARAMETER_NAMES


def bert_optimizer_parameter_groups(
    model: nn.Module,
    *,
    weight_decay: float,
    get_parameter_names: Any,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Build Hugging Face optimizer groups without decaying head coordinates."""
    decay_names = set(get_parameter_names(model, [nn.LayerNorm]))
    decay_names = {name for name in decay_names if "bias" not in name}
    coordinate_names = sorted(
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and is_head_coordinate_parameter(name)
    )
    decay_names.difference_update(coordinate_names)
    groups = [
        {
            "params": [
                parameter
                for name, parameter in model.named_parameters()
                if parameter.requires_grad and name in decay_names
            ],
            "weight_decay": weight_decay,
        },
        {
            "params": [
                parameter
                for name, parameter in model.named_parameters()
                if parameter.requires_grad and name not in decay_names
            ],
            "weight_decay": 0.0,
        },
    ]
    return groups, coordinate_names


@dataclass(frozen=True)
class BertCollaborativeConfig:
    hidden_size: int
    num_attention_heads: int
    attention_probs_dropout_prob: float = 0.1
    initializer_range: float = 0.02
    attention_bias: bool = True

    def __post_init__(self) -> None:
        if self.hidden_size <= 0 or self.num_attention_heads <= 0:
            raise ValueError("hidden_size and num_attention_heads must be positive")
        if self.initializer_range <= 0:
            raise ValueError("initializer_range must be positive")
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")


class BertCollaborativeSelfAttention(nn.Module):
    """Drop-in BERT adapter for collaborative multi-head attention."""

    def __init__(self, config: BertCollaborativeConfig) -> None:
        super().__init__()
        self.collaborative_config = config
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = config.hidden_size // config.num_attention_heads
        self.all_head_size = config.hidden_size
        self.collaborative_attention = CollaborativeAttention(
            d_model=config.hidden_size,
            num_heads=config.num_attention_heads,
            head_dim=self.attention_head_size,
            base_dim=self.attention_head_size,
            value_dim=self.attention_head_size,
            dropout=config.attention_probs_dropout_prob,
            bias=config.attention_bias,
            causal=False,
        )
        self.collaborative_attention.out_proj = nn.Identity()
        for projection in (self.query, self.key, self.value):
            nn.init.normal_(projection.weight, mean=0.0, std=config.initializer_range)
            if projection.bias is not None:
                nn.init.zeros_(projection.bias)
        nn.init.ones_(self.collaborative_attention.mixing_vector)

    @property
    def query(self) -> nn.Linear:
        return self.collaborative_attention.q_proj

    @property
    def key(self) -> nn.Linear:
        return self.collaborative_attention.k_proj

    @property
    def value(self) -> nn.Linear:
        return self.collaborative_attention.v_proj

    def _mask(self, mask: torch.Tensor | None, hidden: torch.Tensor) -> torch.Tensor | None:
        if mask is None:
            return None
        mask = mask.to(hidden.device)
        if mask.ndim == 2:
            if mask.dtype == torch.bool or not mask.is_floating_point():
                additive = torch.zeros_like(mask, dtype=hidden.dtype).masked_fill(
                    ~mask.bool(), _negative_large(hidden.dtype)
                )
                return additive[:, None, None, :]
            if mask.numel() == 0 or (mask.min() >= 0 and mask.max() <= 1):
                return ((1 - mask.to(hidden.dtype)) * _negative_large(hidden.dtype))[
                    :, None, None, :
                ]
        return mask.to(dtype=hidden.dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        head_mask: torch.Tensor | None = None,
        encoder_hidden_states: torch.Tensor | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        past_key_value: Any | None = None,
        output_attentions: bool = False,
        **_: Any,
    ) -> tuple[torch.Tensor, ...]:
        if encoder_hidden_states is not None or encoder_attention_mask is not None:
            raise ValueError("BertCollaborativeSelfAttention supports encoder self-attention only")
        if past_key_value is not None:
            raise ValueError("BertCollaborativeSelfAttention does not support decoder KV caching")
        if hidden_states.ndim != 3:
            raise ValueError("hidden_states must have shape [batch, sequence, hidden]")
        additive_mask = self._mask(attention_mask, hidden_states)
        if head_mask is None:
            result = self.collaborative_attention(
                hidden_states, attn_mask=additive_mask, need_weights=output_attentions
            )
            if output_attentions:
                context, probabilities = result
                return context, probabilities
            return (result,)

        batch, sequence, _ = hidden_states.shape
        q = self.query(hidden_states)
        k = self.key(hidden_states)
        v = self.value(hidden_states).view(
            batch, sequence, self.num_attention_heads, self.attention_head_size
        ).transpose(1, 2)
        scores = torch.einsum(
            "btd,hd,bsd->bhts",
            q,
            self.collaborative_attention.mixing_vector,
            k,
        ) / self.attention_head_size**0.5
        if additive_mask is not None:
            scores = scores + additive_mask
        probabilities = torch.softmax(scores.float(), dim=-1).to(scores.dtype)
        probabilities = self.collaborative_attention.attn_dropout(probabilities)
        probabilities = probabilities * head_mask.to(
            device=probabilities.device, dtype=probabilities.dtype
        )
        context = torch.einsum("bhts,bhsd->bhtd", probabilities, v)
        context = context.transpose(1, 2).contiguous().view(batch, sequence, self.all_head_size)
        return (context, probabilities) if output_attentions else (context,)


@dataclass(frozen=True)
class BertGqaConfig:
    hidden_size: int
    num_attention_heads: int
    num_kv_heads: int = 4
    attention_probs_dropout_prob: float = 0.1
    initializer_range: float = 0.02
    attention_bias: bool = True

    def __post_init__(self) -> None:
        if self.hidden_size <= 0 or self.num_attention_heads <= 0 or self.num_kv_heads <= 0:
            raise ValueError("hidden_size, num_attention_heads, and num_kv_heads must be positive")
        if self.initializer_range <= 0:
            raise ValueError("initializer_range must be positive")
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.num_attention_heads % self.num_kv_heads:
            raise ValueError("num_attention_heads must be divisible by num_kv_heads")


class BertGqaSelfAttention(nn.Module):
    """Drop-in ``BertSelfAttention`` using conventional grouped-query attention."""

    def __init__(self, config: BertGqaConfig) -> None:
        super().__init__()
        self.gqa_config = config
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = config.hidden_size // config.num_attention_heads
        self.all_head_size = config.hidden_size
        self.gqa_attention = GroupedQueryAttention(
            d_model=config.hidden_size,
            num_heads=config.num_attention_heads,
            head_dim=self.attention_head_size,
            num_kv_heads=config.num_kv_heads,
            dropout=config.attention_probs_dropout_prob,
            bias=config.attention_bias,
            causal=False,
        )
        self.gqa_attention.out_proj = nn.Identity()
        for projection in (self.query, self.key, self.value):
            nn.init.normal_(projection.weight, mean=0.0, std=config.initializer_range)
            if projection.bias is not None:
                nn.init.zeros_(projection.bias)

    @property
    def query(self) -> nn.Linear:
        return self.gqa_attention.q_proj

    @property
    def key(self) -> nn.Linear:
        return self.gqa_attention.k_proj

    @property
    def value(self) -> nn.Linear:
        return self.gqa_attention.v_proj

    def _mask(self, mask: torch.Tensor | None, hidden: torch.Tensor) -> torch.Tensor | None:
        if mask is None:
            return None
        mask = mask.to(hidden.device)
        if mask.ndim == 2:
            if mask.dtype == torch.bool or not mask.is_floating_point():
                additive = torch.zeros_like(mask, dtype=hidden.dtype).masked_fill(
                    ~mask.bool(), _negative_large(hidden.dtype)
                )
                return additive[:, None, None, :]
            if mask.numel() == 0 or (mask.min() >= 0 and mask.max() <= 1):
                return ((1 - mask.to(hidden.dtype)) * _negative_large(hidden.dtype))[
                    :, None, None, :
                ]
        return mask.to(dtype=hidden.dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        head_mask: torch.Tensor | None = None,
        encoder_hidden_states: torch.Tensor | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        past_key_value: Any | None = None,
        output_attentions: bool = False,
        **_: Any,
    ) -> tuple[torch.Tensor, ...]:
        if encoder_hidden_states is not None or encoder_attention_mask is not None:
            raise ValueError("BertGqaSelfAttention supports encoder self-attention only")
        if past_key_value is not None:
            raise ValueError("BertGqaSelfAttention does not support decoder KV caching")
        if hidden_states.ndim != 3:
            raise ValueError("hidden_states must have shape [batch, sequence, hidden]")
        additive_mask = self._mask(attention_mask, hidden_states)
        if head_mask is None:
            result = self.gqa_attention(
                hidden_states, attn_mask=additive_mask, need_weights=output_attentions
            )
            if output_attentions:
                context, probabilities = result
                return context, probabilities
            return (result,)

        batch, sequence, _ = hidden_states.shape
        q = self.query(hidden_states).view(
            batch, sequence, self.num_attention_heads, self.attention_head_size
        ).transpose(1, 2)
        k = self.key(hidden_states).view(
            batch, sequence, self.gqa_config.num_kv_heads, self.attention_head_size
        ).transpose(1, 2)
        v = self.value(hidden_states).view(
            batch, sequence, self.gqa_config.num_kv_heads, self.attention_head_size
        ).transpose(1, 2)
        repeat = self.num_attention_heads // self.gqa_config.num_kv_heads
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
        scores = torch.einsum("bhtd,bhsd->bhts", q, k) / self.attention_head_size**0.5
        if additive_mask is not None:
            scores = scores + additive_mask
        probabilities = torch.softmax(scores.float(), dim=-1).to(scores.dtype)
        probabilities = self.gqa_attention.attn_dropout(probabilities)
        probabilities = probabilities * head_mask.to(
            device=probabilities.device, dtype=probabilities.dtype
        )
        context = torch.einsum("bhts,bhsd->bhtd", probabilities, v)
        context = context.transpose(1, 2).contiguous().view(batch, sequence, self.all_head_size)
        return (context, probabilities) if output_attentions else (context,)


@dataclass(frozen=True)
class BertGtMhaConfig:
    hidden_size: int
    num_attention_heads: int
    attention_probs_dropout_prob: float = 0.1
    initializer_range: float = 0.02
    attention_type: str = "gt_mha_exact"
    num_base_heads: int = 4
    num_generators: int = 8
    # LU only: generators of the residual value pathway V_h = I + sum_m w_hm G_m (0 = no value transform).
    num_value_generators: int = 0
    qk_base_dim: int | None = None
    value_head_dim: int | None = None
    generator_type: str = "full"
    generator_mixing: str = "softmax"
    theta_init: str = "balanced_simplex"
    theta_init_scale: float = 4.0
    generator_init_scale: float = 0.02
    use_sdpa: bool = False
    fuse_base_qkv: bool = False
    sdpa_gqa_mode: str = "auto"
    attention_bias: bool = True

    def __post_init__(self) -> None:
        if self.hidden_size <= 0 or self.num_attention_heads <= 0:
            raise ValueError("hidden_size and num_attention_heads must be positive")
        if self.initializer_range <= 0:
            raise ValueError("initializer_range must be positive")
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        default_head_dim = self.hidden_size // self.num_attention_heads
        if self.qk_base_dim is None:
            object.__setattr__(self, "qk_base_dim", default_head_dim)
        if self.value_head_dim is None:
            object.__setattr__(self, "value_head_dim", default_head_dim)
        if self.qk_base_dim <= 0 or self.value_head_dim <= 0:
            raise ValueError("qk_base_dim and value_head_dim must be positive")
        if self.num_attention_heads * self.value_head_dim != self.hidden_size:
            raise ValueError(
                "num_attention_heads * value_head_dim must equal hidden_size "
                "while BertSelfOutput owns the output projection"
            )
        if self.num_attention_heads % self.num_base_heads:
            raise ValueError("num_attention_heads must be divisible by num_base_heads")
        if self.attention_type not in GT_MHA_BERT_ATTENTION_TYPES:
            raise ValueError(f"unsupported BERT GT-MHA attention type: {self.attention_type}")
        if self.attention_type == "gt_mha_lu" and self.num_generators != 0:
            raise ValueError("BERT LU requires num_generators=0")
        if self.num_value_generators < 0:
            raise ValueError("num_value_generators must be non-negative")
        if self.num_value_generators and self.attention_type != "gt_mha_lu":
            raise ValueError("num_value_generators applies to BERT LU only")
        if self.theta_init not in {"balanced_simplex", "random_sphere", "circle"}:
            raise ValueError(f"unsupported theta_init: {self.theta_init}")
        if self.theta_init_scale < 0 or self.generator_init_scale <= 0:
            raise ValueError(
                "theta_init_scale must be non-negative and generator_init_scale positive"
            )


class BertGtMhaSelfAttention(nn.Module):
    """Drop-in ``BertSelfAttention`` with shared projections and head transforms."""

    def __init__(self, config: BertGtMhaConfig) -> None:
        super().__init__()
        self.gt_mha_config = config
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = config.hidden_size // config.num_attention_heads
        self.all_head_size = config.hidden_size
        mode = {
            "gt_mha_exact": "exp",
            "gt_mha_residual": "residual",
            "gt_mha_quadratic": "quadratic",
            "gt_mha_lu": "lu",
        }[config.attention_type]
        self.gt_attention = LieGeneratedMetricAttention(
            d_model=config.hidden_size,
            num_heads=config.num_attention_heads,
            head_dim=self.attention_head_size,
            num_generators=config.num_generators,
            dropout=config.attention_probs_dropout_prob,
            bias=config.attention_bias,
            generator_type=config.generator_type,
            generator_mixing=config.generator_mixing,
            use_sdpa=config.use_sdpa,
            causal=False,
            stabilize_generators=False,
            normalize_generators=False,
            base_dim=config.qk_base_dim,
            value_dim=config.value_head_dim,
            metric_mode=mode,
            theta_init=config.theta_init,
            theta_init_scale=config.theta_init_scale,
            generator_init_scale=config.generator_init_scale,
            logit_scale_mode="sqrt_dim",
            learn_head_temperature=False,
            value_transform=(
                ("lie_residual" if config.num_value_generators else "none")
                if mode == "lu" else "lie"
            ),
            num_value_generators=config.num_value_generators if mode == "lu" else None,
            num_base_heads=config.num_base_heads,
            fuse_base_qkv=config.fuse_base_qkv,
            sdpa_gqa_mode=config.sdpa_gqa_mode,
            lu_init_scale=0.02,
        )
        # BERT's surrounding BertSelfOutput retains the official output projection.
        self.gt_attention.out_proj = nn.Identity()
        self._reset_base_projections_with_bert_initializer()

    def _reset_base_projections_with_bert_initializer(self) -> None:
        """Match Hugging Face BERT's projection initialization.

        The generic GT-MHA module uses Xavier initialization, whose variance
        changes with the number of base heads. BERT instead initializes every
        linear weight from ``N(0, config.initializer_range)``. Keeping that
        convention prevents the reduced base projections from starting with
        substantially larger query/key logits than the MHA control.
        """
        for projection in (self.query, self.key, self.value):
            nn.init.normal_(projection.weight, mean=0.0, std=self.gt_mha_config.initializer_range)
            if projection.bias is not None:
                nn.init.zeros_(projection.bias)

    @property
    def query(self) -> nn.Linear:
        return self.gt_attention.q_proj

    @property
    def key(self) -> nn.Linear:
        return self.gt_attention.k_proj

    @property
    def value(self) -> nn.Linear:
        return self.gt_attention.v_proj

    def _mask(self, mask: torch.Tensor | None, hidden: torch.Tensor) -> torch.Tensor | None:
        if mask is None:
            return None
        mask = mask.to(hidden.device)
        if mask.ndim == 2:
            if mask.dtype == torch.bool or not mask.is_floating_point():
                additive = torch.zeros_like(mask, dtype=hidden.dtype).masked_fill(
                    ~mask.bool(), _negative_large(hidden.dtype)
                )
                return additive[:, None, None, :]
            if mask.numel() == 0 or (mask.min() >= 0 and mask.max() <= 1):
                return ((1 - mask.to(hidden.dtype)) * _negative_large(hidden.dtype))[
                    :, None, None, :
                ]
        return mask.to(dtype=hidden.dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        head_mask: torch.Tensor | None = None,
        encoder_hidden_states: torch.Tensor | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        past_key_value: Any | None = None,
        output_attentions: bool = False,
        **_: Any,
    ) -> tuple[torch.Tensor, ...]:
        if encoder_hidden_states is not None or encoder_attention_mask is not None:
            raise ValueError("BertGtMhaSelfAttention supports encoder self-attention only")
        if past_key_value is not None:
            raise ValueError("BertGtMhaSelfAttention does not support decoder KV caching")
        if hidden_states.ndim != 3:
            raise ValueError("hidden_states must have shape [batch, sequence, hidden]")
        additive_mask = self._mask(attention_mask, hidden_states)
        if head_mask is None:
            result = self.gt_attention(
                hidden_states,
                attn_mask=additive_mask,
                need_weights=output_attentions,
            )
            if output_attentions:
                context, probabilities = result
                return context, probabilities
            return (result,)

        # BERT head masks act on attention probabilities, so retain the
        # explicit path when one is supplied. The normal MLM path above can
        # use fused QKV projection and native SDPA/GQA.
        q, k, v = self.gt_attention._project(hidden_states)
        scores = self.gt_attention.compute_scores(q, k, apply_scale=True)
        scores = self.gt_attention._prepare_additive_mask(
            scores, additive_mask, None
        )
        probs = torch.softmax(scores.float(), dim=-1).to(scores.dtype)
        probs = self.gt_attention.attn_dropout(probs)
        if head_mask is not None:
            probs = probs * head_mask.to(device=probs.device, dtype=probs.dtype)
        context = torch.einsum("bhts,bhsd->bhtd", probs, self.gt_attention._expand_values(v))
        # Apply GT-MHA's per-head Value Lie transformations before returning to
        # BERT's surrounding self-output projection.  ``out_proj`` is Identity
        # in this adapter because BertSelfOutput already owns that projection.
        context = self.gt_attention._output_projection(context)
        return (context, probs) if output_attentions else (context,)


def _average_attention_heads(
    tensor: torch.Tensor, *, source_heads: int, target_heads: int
) -> torch.Tensor:
    if source_heads % target_heads or tensor.shape[0] % source_heads:
        raise ValueError("projection shape is incompatible with target base heads")
    head_dim = tensor.shape[0] // source_heads
    return tensor.reshape(
        target_heads, source_heads // target_heads, head_dim, *tensor.shape[1:]
    ).mean(dim=1).reshape(target_heads * head_dim, *tensor.shape[1:])


def initialize_gt_mha_from_bert_attention(
    student: BertGtMhaSelfAttention, teacher: nn.Module
) -> None:
    """Warm-start reduced GT-MHA projections by averaging teacher heads."""
    for name in ("query", "key", "value"):
        if not isinstance(getattr(teacher, name, None), nn.Linear):
            raise ValueError(f"teacher attention must expose a linear {name} projection")
    source_head_dim = teacher.query.out_features // student.num_attention_heads
    expected_qk_width = student.gt_mha_config.num_base_heads * source_head_dim
    if student.query.out_features != expected_qk_width:
        raise ValueError(
            "checkpoint initialization requires qk_base_dim to equal the teacher head "
            "dimension; use random initialization for widened Q/K bases"
        )
    with torch.no_grad():
        for name in ("query", "key", "value"):
            source, target = getattr(teacher, name), getattr(student, name)
            kwargs = {
                "source_heads": student.num_attention_heads,
                "target_heads": student.gt_mha_config.num_base_heads,
            }
            target.weight.copy_(_average_attention_heads(source.weight.detach(), **kwargs))
            if target.bias is not None:
                target.bias.zero_() if source.bias is None else target.bias.copy_(
                    _average_attention_heads(source.bias.detach(), **kwargs)
                )


def initialize_gqa_from_bert_attention(
    student: BertGqaSelfAttention, teacher: nn.Module
) -> None:
    """Copy query heads and average teacher key/value heads into KV groups."""
    for name in ("query", "key", "value"):
        if not isinstance(getattr(teacher, name, None), nn.Linear):
            raise ValueError(f"teacher attention must expose a linear {name} projection")
    with torch.no_grad():
        student.query.weight.copy_(teacher.query.weight.detach())
        if student.query.bias is not None:
            student.query.bias.zero_() if teacher.query.bias is None else student.query.bias.copy_(
                teacher.query.bias.detach()
            )
        for name in ("key", "value"):
            source, target = getattr(teacher, name), getattr(student, name)
            kwargs = {
                "source_heads": student.num_attention_heads,
                "target_heads": student.gqa_config.num_kv_heads,
            }
            target.weight.copy_(_average_attention_heads(source.weight.detach(), **kwargs))
            if target.bias is not None:
                target.bias.zero_() if source.bias is None else target.bias.copy_(
                    _average_attention_heads(source.bias.detach(), **kwargs)
                )


def initialize_collaborative_from_bert_attention(
    student: BertCollaborativeSelfAttention, teacher: nn.Module
) -> None:
    """Average teacher Q/K heads and retain its independent value heads."""
    for name in ("query", "key", "value"):
        if not isinstance(getattr(teacher, name, None), nn.Linear):
            raise ValueError(f"teacher attention must expose a linear {name} projection")
    with torch.no_grad():
        for name in ("query", "key"):
            source, target = getattr(teacher, name), getattr(student, name)
            kwargs = {"source_heads": student.num_attention_heads, "target_heads": 1}
            target.weight.copy_(_average_attention_heads(source.weight.detach(), **kwargs))
            if target.bias is not None:
                target.bias.zero_() if source.bias is None else target.bias.copy_(
                    _average_attention_heads(source.bias.detach(), **kwargs)
                )
        student.value.weight.copy_(teacher.value.weight.detach())
        if student.value.bias is not None:
            student.value.bias.zero_() if teacher.value.bias is None else student.value.bias.copy_(
                teacher.value.bias.detach()
            )
        student.collaborative_attention.mixing_vector.fill_(1.0)


def _bert_encoder_layers(model: nn.Module) -> nn.ModuleList:
    for backbone in (getattr(model, "bert", None), getattr(model, "base_model", None), model):
        layers = getattr(getattr(backbone, "encoder", None), "layer", None)
        if isinstance(layers, nn.ModuleList):
            return layers
    raise ValueError("expected a Hugging Face BERT model exposing bert.encoder.layer")


def bert_parameter_counts(model: nn.Module) -> dict[str, int]:
    """Return paper-facing BERT parameter counts without double-counting tensors."""
    layers = _bert_encoder_layers(model)
    self_attention = sum(
        parameter.numel()
        for layer in layers
        for parameter in layer.attention.self.parameters()
    )
    attention_output = sum(
        parameter.numel()
        for layer in layers
        for parameter in layer.attention.output.parameters()
    )
    return {
        "model_parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameter_count": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        "self_attention_parameter_count": self_attention,
        "attention_output_parameter_count": attention_output,
        "attention_block_parameter_count": self_attention + attention_output,
    }


def replace_bert_self_attention(
    model: nn.Module,
    *,
    attention_type: BertAttentionType,
    num_kv_heads: int = 4,
    num_base_heads: int = 4,
    num_generators: int = 8,
    num_value_generators: int = 0,
    qk_base_dim: int | None = None,
    value_head_dim: int | None = None,
    generator_mixing: str = "softmax",
    theta_init: str = "balanced_simplex",
    theta_init_scale: float = 4.0,
    generator_init_scale: float = 0.02,
    use_sdpa: bool = False,
    fuse_base_qkv: bool = False,
    sdpa_gqa_mode: str = "auto",
    initialize_from_mha: bool = True,
    enforce_paper_gt_mha: bool = True,
) -> list[dict[str, Any]]:
    if attention_type == "mha":
        return []
    if attention_type not in BERT_ATTENTION_TYPES:
        raise ValueError(f"unsupported BERT attention type: {attention_type}")
    if attention_type in GENERATOR_BERT_ATTENTION_TYPES and enforce_paper_gt_mha and (
        num_base_heads != 4 or num_generators != 8
    ):
        raise ValueError("paper GT-MHA requires num_base_heads=4 and num_generators=8")
    config = getattr(model, "config", None)
    if config is None or bool(getattr(config, "is_decoder", False)):
        raise ValueError("attention replacement requires an encoder-only BERT config")
    audit = []
    for index, layer in enumerate(_bert_encoder_layers(model)):
        teacher = layer.attention.self
        teacher_params = sum(p.numel() for p in teacher.parameters())
        if attention_type in {"gqa", "mqa"}:
            replacement: nn.Module = BertGqaSelfAttention(
                BertGqaConfig(
                    hidden_size=int(config.hidden_size),
                    num_attention_heads=int(config.num_attention_heads),
                    num_kv_heads=1 if attention_type == "mqa" else num_kv_heads,
                    attention_probs_dropout_prob=float(config.attention_probs_dropout_prob),
                    initializer_range=float(getattr(config, "initializer_range", 0.02)),
                )
            )
        elif attention_type == "collaborative":
            replacement = BertCollaborativeSelfAttention(
                BertCollaborativeConfig(
                    hidden_size=int(config.hidden_size),
                    num_attention_heads=int(config.num_attention_heads),
                    attention_probs_dropout_prob=float(config.attention_probs_dropout_prob),
                    initializer_range=float(getattr(config, "initializer_range", 0.02)),
                )
            )
        else:
            replacement = BertGtMhaSelfAttention(BertGtMhaConfig(
                hidden_size=int(config.hidden_size),
                num_attention_heads=int(config.num_attention_heads),
                attention_probs_dropout_prob=float(config.attention_probs_dropout_prob),
                initializer_range=float(getattr(config, "initializer_range", 0.02)),
                attention_type=attention_type,
                num_base_heads=num_base_heads,
                num_generators=num_generators,
                num_value_generators=num_value_generators,
                qk_base_dim=qk_base_dim,
                value_head_dim=value_head_dim,
                generator_mixing=generator_mixing,
                theta_init=theta_init,
                theta_init_scale=theta_init_scale,
                generator_init_scale=generator_init_scale,
                use_sdpa=use_sdpa,
                fuse_base_qkv=fuse_base_qkv,
                sdpa_gqa_mode=sdpa_gqa_mode,
            ))
        if attention_type in GENERATOR_BERT_ATTENTION_TYPES and enforce_paper_gt_mha:
            assert isinstance(replacement, BertGtMhaSelfAttention)
            validate_paper_gt_mha_module(replacement.gt_attention)
        parameter = next(teacher.parameters())
        replacement.to(device=parameter.device, dtype=parameter.dtype)
        if initialize_from_mha:
            if isinstance(replacement, BertGqaSelfAttention):
                initialize_gqa_from_bert_attention(replacement, teacher)
            elif isinstance(replacement, BertCollaborativeSelfAttention):
                initialize_collaborative_from_bert_attention(replacement, teacher)
            else:
                initialize_gt_mha_from_bert_attention(replacement, teacher)
        replacement.train(teacher.training)
        layer.attention.self = replacement
        student_params = sum(p.numel() for p in replacement.parameters())
        initialization_name = "random"
        if initialize_from_mha:
            initialization_name = (
                "mean_teacher_query_key_copy_value"
                if isinstance(replacement, BertCollaborativeSelfAttention)
                else "mean_teacher_heads"
            )
        entry = {
                "layer": index,
                "attention_type": attention_type,
                "initialization": initialization_name,
                "teacher_attention_parameters": teacher_params,
                "replacement_attention_parameters": student_params,
                "attention_parameter_reduction": teacher_params - student_params,
        }
        if isinstance(replacement, BertGqaSelfAttention):
            entry["gqa_attention_parameters"] = student_params
            entry["gqa_config"] = asdict(replacement.gqa_config)
        elif isinstance(replacement, BertCollaborativeSelfAttention):
            entry["collaborative_attention_parameters"] = student_params
            entry["collaborative_config"] = asdict(replacement.collaborative_config)
        else:
            entry["gt_mha_attention_parameters"] = student_params
            entry["gt_mha_config"] = asdict(replacement.gt_mha_config)
            if attention_type == "gt_mha_lu":
                attention = replacement.gt_attention
                entry["lu_init_scale"] = attention.lu_init_scale
                entry["identity_heads"] = list(range(0, attention.num_heads, attention.generated_heads_per_base))
                entry["value_transform"] = attention.value_transform_mode
                entry["num_value_generators"] = attention.num_value_generators
        audit.append(entry)
    return audit


def load_bert_masked_lm(
    model_name_or_path: str,
    *,
    attention_type: BertAttentionType | None = None,
    initialization: Literal["checkpoint", "random"] = "checkpoint",
    num_hidden_layers: int | None = None,
    num_kv_heads: int = 4,
    num_base_heads: int = 4,
    num_generators: int = 8,
    num_value_generators: int = 0,
    qk_base_dim: int | None = None,
    value_head_dim: int | None = None,
    generator_mixing: str = "softmax",
    theta_init: str = "balanced_simplex",
    theta_init_scale: float = 4.0,
    generator_init_scale: float = 0.02,
    use_sdpa: bool = False,
    fuse_base_qkv: bool = False,
    sdpa_gqa_mode: str = "auto",
    enforce_paper_gt_mha: bool = True,
    trust_remote_code: bool = False,
) -> tuple[nn.Module, list[dict[str, Any]]]:
    try:
        from transformers import AutoConfig, AutoModelForMaskedLM
    except ImportError as exc:
        raise ImportError("install BERT dependencies with `pip install -e '.[bert]'`") from exc
    path = Path(model_name_or_path)
    if num_hidden_layers is not None and num_hidden_layers <= 0:
        raise ValueError("num_hidden_layers must be positive")
    manifest_path, state_path = path / "bert_gt_mha_manifest.json", path / "gt_mha_state_dict.pt"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
    if manifest:
        saved_type = manifest["attention_type"]
        if attention_type is not None and attention_type != saved_type:
            raise ValueError(f"requested {attention_type!r}, saved model uses {saved_type!r}")
        attention_type = saved_type
        num_kv_heads = int(manifest.get("num_kv_heads", num_kv_heads))
        num_base_heads = int(manifest.get("num_base_heads", num_base_heads))
        num_generators = int(manifest.get("num_generators", num_generators))
        num_value_generators = int(manifest.get("num_value_generators", num_value_generators))
        qk_base_dim = manifest.get("qk_base_dim", qk_base_dim)
        value_head_dim = manifest.get("value_head_dim", value_head_dim)
        generator_mixing = manifest.get("generator_mixing", "softmax")
        theta_init = manifest.get("theta_init", theta_init)
        theta_init_scale = float(manifest.get("theta_init_scale", theta_init_scale))
        generator_init_scale = float(
            manifest.get("generator_init_scale", generator_init_scale)
        )
        use_sdpa = bool(manifest.get("use_sdpa", use_sdpa))
        fuse_base_qkv = bool(manifest.get("fuse_base_qkv", fuse_base_qkv))
        sdpa_gqa_mode = manifest.get("sdpa_gqa_mode", sdpa_gqa_mode)
        enforce_paper_gt_mha = bool(
            manifest.get("enforce_paper_gt_mha", enforce_paper_gt_mha)
        )
    attention_type = attention_type or "mha"
    if manifest and attention_type != "mha":
        if not state_path.is_file():
            raise FileNotFoundError(f"attention state file is missing: {state_path}")
        config = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)
        model = AutoModelForMaskedLM.from_config(config, trust_remote_code=trust_remote_code)
        audit = replace_bert_self_attention(
            model, attention_type=attention_type, num_kv_heads=num_kv_heads,
            num_base_heads=int(num_base_heads),
            num_generators=int(num_generators),
            num_value_generators=num_value_generators, qk_base_dim=qk_base_dim,
            value_head_dim=value_head_dim, generator_mixing=generator_mixing,
            theta_init=theta_init, theta_init_scale=theta_init_scale,
            generator_init_scale=generator_init_scale,
            use_sdpa=use_sdpa, fuse_base_qkv=fuse_base_qkv,
            sdpa_gqa_mode=sdpa_gqa_mode,
            initialize_from_mha=False,
            enforce_paper_gt_mha=enforce_paper_gt_mha,
        )
        try:
            state = torch.load(state_path, map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(state_path, map_location="cpu")
        model.load_state_dict(state, strict=True)
        return model, audit
    if initialization == "checkpoint":
        if num_hidden_layers is not None:
            raise ValueError(
                "num_hidden_layers can only be overridden with random initialization"
            )
        model = AutoModelForMaskedLM.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)
    elif initialization == "random":
        config = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)
        if num_hidden_layers is not None:
            config.num_hidden_layers = num_hidden_layers
        model = AutoModelForMaskedLM.from_config(config, trust_remote_code=trust_remote_code)
    else:
        raise ValueError("initialization must be 'checkpoint' or 'random'")
    return model, replace_bert_self_attention(
        model, attention_type=attention_type, num_kv_heads=num_kv_heads,
        num_base_heads=num_base_heads,
        num_generators=num_generators,
        num_value_generators=num_value_generators, qk_base_dim=qk_base_dim,
        value_head_dim=value_head_dim, generator_mixing=generator_mixing,
        theta_init=theta_init, theta_init_scale=theta_init_scale,
        generator_init_scale=generator_init_scale,
        use_sdpa=use_sdpa, fuse_base_qkv=fuse_base_qkv,
        sdpa_gqa_mode=sdpa_gqa_mode,
        initialize_from_mha=initialization == "checkpoint",
        enforce_paper_gt_mha=enforce_paper_gt_mha,
    )


def load_bert_sequence_classifier(
    model_name_or_path: str,
    *,
    num_labels: int,
    attention_type: BertAttentionType = "mha",
    num_kv_heads: int = 4,
    num_base_heads: int = 4,
    num_generators: int = 8,
    num_value_generators: int = 0,
    qk_base_dim: int | None = None,
    value_head_dim: int | None = None,
    generator_mixing: str = "softmax",
    theta_init: str = "balanced_simplex",
    theta_init_scale: float = 4.0,
    generator_init_scale: float = 0.02,
    use_sdpa: bool = False,
    fuse_base_qkv: bool = False,
    sdpa_gqa_mode: str = "auto",
    enforce_paper_gt_mha: bool = True,
    trust_remote_code: bool = False,
) -> tuple[nn.Module, list[dict[str, Any]]]:
    try:
        from transformers import AutoConfig, AutoModelForSequenceClassification
    except ImportError as exc:
        raise ImportError("install BERT dependencies with `pip install -e '.[bert]'`") from exc
    path = Path(model_name_or_path)
    manifest_path = path / "bert_gt_mha_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
    if manifest and manifest["attention_type"] != "mha":
        saved_type = manifest["attention_type"]
        if attention_type != saved_type:
            raise ValueError(f"requested {attention_type!r}, saved model uses {saved_type!r}")
        num_kv_heads = int(manifest.get("num_kv_heads", num_kv_heads))
        num_base_heads = int(manifest.get("num_base_heads", num_base_heads))
        num_generators = int(manifest.get("num_generators", num_generators))
        num_value_generators = int(manifest.get("num_value_generators", num_value_generators))
        qk_base_dim = manifest.get("qk_base_dim", qk_base_dim)
        value_head_dim = manifest.get("value_head_dim", value_head_dim)
        generator_mixing = manifest.get("generator_mixing", generator_mixing)
        theta_init = manifest.get("theta_init", theta_init)
        theta_init_scale = float(manifest.get("theta_init_scale", theta_init_scale))
        generator_init_scale = float(
            manifest.get("generator_init_scale", generator_init_scale)
        )
        use_sdpa = bool(manifest.get("use_sdpa", use_sdpa))
        fuse_base_qkv = bool(manifest.get("fuse_base_qkv", fuse_base_qkv))
        sdpa_gqa_mode = manifest.get("sdpa_gqa_mode", sdpa_gqa_mode)
        enforce_paper_gt_mha = bool(
            manifest.get("enforce_paper_gt_mha", enforce_paper_gt_mha)
        )
        masked_lm, _ = load_bert_masked_lm(
            model_name_or_path,
            attention_type=saved_type,
            num_kv_heads=num_kv_heads,
            num_base_heads=num_base_heads,
            num_generators=num_generators,
            num_value_generators=num_value_generators,
            qk_base_dim=qk_base_dim,
            value_head_dim=value_head_dim,
            generator_mixing=generator_mixing,
            theta_init=theta_init,
            theta_init_scale=theta_init_scale,
            generator_init_scale=generator_init_scale,
            use_sdpa=use_sdpa,
            fuse_base_qkv=fuse_base_qkv,
            sdpa_gqa_mode=sdpa_gqa_mode,
            enforce_paper_gt_mha=enforce_paper_gt_mha,
            trust_remote_code=trust_remote_code,
        )
        config = AutoConfig.from_pretrained(
            model_name_or_path,
            num_labels=num_labels,
            trust_remote_code=trust_remote_code,
        )
        model = AutoModelForSequenceClassification.from_config(
            config, trust_remote_code=trust_remote_code
        )
        audit = replace_bert_self_attention(
            model,
            attention_type=saved_type,
            num_kv_heads=num_kv_heads,
            num_base_heads=num_base_heads,
            num_generators=num_generators,
            num_value_generators=num_value_generators,
            qk_base_dim=qk_base_dim,
            value_head_dim=value_head_dim,
            generator_mixing=generator_mixing,
            theta_init=theta_init,
            theta_init_scale=theta_init_scale,
            generator_init_scale=generator_init_scale,
            use_sdpa=use_sdpa,
            fuse_base_qkv=fuse_base_qkv,
            sdpa_gqa_mode=sdpa_gqa_mode,
            initialize_from_mha=False,
            enforce_paper_gt_mha=enforce_paper_gt_mha,
        )
        source_backbone = getattr(masked_lm, "bert", None)
        target_backbone = getattr(model, "bert", None)
        if source_backbone is None or target_backbone is None:
            raise ValueError("expected BERT MLM and sequence-classification backbones")
        target_backbone.embeddings.load_state_dict(
            source_backbone.embeddings.state_dict(), strict=True
        )
        target_backbone.encoder.load_state_dict(
            source_backbone.encoder.state_dict(), strict=True
        )
        return model, audit
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name_or_path, num_labels=num_labels, trust_remote_code=trust_remote_code
    )
    return model, replace_bert_self_attention(
        model, attention_type=attention_type, num_kv_heads=num_kv_heads,
        num_base_heads=num_base_heads,
        num_generators=num_generators,
        num_value_generators=num_value_generators, qk_base_dim=qk_base_dim,
        value_head_dim=value_head_dim, generator_mixing=generator_mixing,
        theta_init=theta_init, theta_init_scale=theta_init_scale,
        generator_init_scale=generator_init_scale,
        use_sdpa=use_sdpa, fuse_base_qkv=fuse_base_qkv,
        sdpa_gqa_mode=sdpa_gqa_mode,
        initialize_from_mha=True,
        enforce_paper_gt_mha=enforce_paper_gt_mha,
    )
