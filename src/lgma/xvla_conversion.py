"""Convert X-VLA's token attention to fixed-base LU GT-MHA.

X-VLA (Zheng et al., 2025) has three kinds of token self-attention:

* ``policy``: the 24 ``SoftPromptedTransformer`` blocks (timm-style fused-QKV
  attention, no masks, no QK norm).
* ``text``: the 12 Florence-2 BART-style encoder layers (separate q/k/v/out
  projections and an additive padding mask).
* ``vision``: the DaViT ``WindowAttention`` blocks (fused QKV inside
  non-overlapping windows, zero padding, no relative bias).

DaViT ``ChannelAttention`` scores channels against channels with a softmax
normalised over tokens, so it is not token attention and is left unchanged.

Every layer is fitted with :func:`lgma.mha_conversion.fit_lu_heads` from
activations captured at its input. The modules are duck-typed, so this file
does not import X-VLA. Pass the converted model's spec to
:func:`apply_lu_structure` to rebuild it before loading a saved state dict.
"""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from types import SimpleNamespace
from typing import Callable, Iterable

import torch
from torch import nn

from lgma.baselines import CollaborativeAttention, GroupedQueryAttention
from lgma.mha_conversion import (
    ConvertedLU,
    HeadWeights,
    SignedPivotLUAttention,
    _build_collaborative_module,
    _build_gqa_module,
    _build_lu_module,
    _linear_heads,
    _output_heads,
    fit_collaborative_heads,
    fit_gqa_heads,
    fit_lu_heads,
)

TARGETS = ("lu", "gqa", "collaborative")

KINDS = ("vision", "text", "policy")


@dataclass
class AttentionSite:
    """One convertible attention module and how to rebuild its LU replacement."""

    path: str
    kind: str
    d_model: int
    num_heads: int
    head_dim: int
    num_base_heads: int
    dropout: float
    window_size: int | None = None
    target: str = "lu"  # lu | gqa | collaborative
    rank: int | None = None  # collaborative shared Q/K width
    num_value_base_heads: int | None = None  # LU value groups; None = one per base

    def to_dict(self) -> dict:
        return asdict(self)


class LUSelfAttention(nn.Module):
    """Drop-in for X-VLA's timm-style ``Attention.forward(x)``."""

    def __init__(self, lu: nn.Module) -> None:
        super().__init__()
        self.lu = lu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lu(x)


class LUWindowAttention(nn.Module):
    """Drop-in for DaViT ``WindowAttention.forward(x, size)``.

    Repeats the source's zero padding and window partitioning. The LU layer
    attends within each window, which matches the source exactly because
    DaViT window attention has no mask and no relative position bias.
    """

    def __init__(self, lu: nn.Module, window_size: int, module_name: str) -> None:
        super().__init__()
        self.lu = lu
        self.window_size = window_size
        self.dim = lu.d_model
        self.num_heads = lu.num_heads
        self._module_name = module_name

    def _helpers(self):
        module = sys.modules[self._module_name]
        return module.window_partition, module.window_reverse

    def forward(self, x: torch.Tensor, size):
        window_partition, window_reverse = self._helpers()
        height, width = size
        batch, length, channels = x.shape
        if length != height * width:
            raise ValueError("input feature has wrong size")
        x = x.view(batch, height, width, channels)
        pad_r = (self.window_size - width % self.window_size) % self.window_size
        pad_b = (self.window_size - height % self.window_size) % self.window_size
        x = nn.functional.pad(x, (0, 0, 0, pad_r, 0, pad_b))
        _, padded_h, padded_w, _ = x.shape
        windows = window_partition(x, self.window_size)
        windows = windows.view(-1, self.window_size * self.window_size, channels)
        windows = self.lu(windows)
        windows = windows.view(-1, self.window_size, self.window_size, channels)
        x = window_reverse(windows, batch, self.window_size, padded_h, padded_w)
        if pad_r > 0 or pad_b > 0:
            x = x[:, :height, :width, :].contiguous()
        return x.view(batch, height * width, channels), size


class LUFlorenceAttention(nn.Module):
    """Drop-in for Florence-2 encoder self-attention (BART signature)."""

    def __init__(self, lu: nn.Module) -> None:
        super().__init__()
        self.lu = lu
        self.embed_dim = lu.d_model
        self.num_heads = lu.num_heads
        self.head_dim = lu.head_dim

    def forward(
        self,
        hidden_states: torch.Tensor,
        key_value_states: torch.Tensor | None = None,
        past_key_value=None,
        attention_mask: torch.Tensor | None = None,
        layer_head_mask: torch.Tensor | None = None,
        output_attentions: bool = False,
    ):
        if key_value_states is not None or past_key_value is not None:
            raise ValueError("LUFlorenceAttention supports encoder self-attention only")
        if layer_head_mask is not None:
            raise ValueError("LUFlorenceAttention does not support head masks")
        if output_attentions:
            out, weights = self.lu(hidden_states, attn_mask=attention_mask, need_weights=True)
            return out, weights, None
        return self.lu(hidden_states, attn_mask=attention_mask), None, None


class FastLUAttention(nn.Module):
    """Inference form of a fixed-base LU layer with the metrics precomputed.

    One fused Linear produces the C base queries, keys and values at width
    ``C * d``. A cached batched expansion ``q_c @ [I | M_c1 | ... ]`` then
    yields every head's query, and SDPA attends with ``enable_gqa``. The
    output matches the LU layer it was built from (frozen weights, eval mode).
    """

    def __init__(self, lu: nn.Module, dtype: torch.dtype | None = None,
                 fold_queries: bool = False, kv_repeat: bool = True) -> None:
        super().__init__()
        self.fold_queries, self.kv_repeat = fold_queries, kv_repeat
        if lu.metric_mode != "lu" or lu.logit_scale_mode != "sqrt_dim" or hasattr(lu, "head_logit_scale"):
            raise ValueError("FastLUAttention requires an LU layer with sqrt_dim scaling")
        if lu.value_dim != lu.head_dim:
            raise ValueError("FastLUAttention requires value width equal to head width")
        self.num_heads, self.head_dim = lu.num_heads, lu.head_dim
        self.bases, self.per_base = lu.num_base_heads, lu.generated_heads_per_base
        self.value_bases, self.per_value = lu.num_value_base_heads, lu.generated_value_heads_per_base
        if self.value_bases % self.bases:
            raise ValueError("FastLUAttention requires value groups nested in the bases")
        self.d_model = lu.d_model
        width = self.bases * self.head_dim
        weight = lu.q_proj.weight
        dtype = dtype or weight.dtype
        has_bias = lu.q_proj.bias is not None
        d, g, c = self.head_dim, self.per_base, self.bases
        self.query_width = self.num_heads * d if fold_queries else width
        self.qkv = nn.Linear(self.d_model, self.query_width + width + self.value_bases * self.head_dim,
                             bias=has_bias, device=weight.device, dtype=dtype)
        with torch.no_grad():
            exact = torch.float64 if weight.dtype == torch.float64 else torch.float32
            metrics = lu.compute_metrics(dtype=exact)  # [H, d, d], base-major
            expand = metrics.view(c, g, d, d).permute(0, 2, 1, 3).reshape(c, d, g * d)
            q_weight, q_bias = lu.q_proj.weight, lu.q_proj.bias
            if fold_queries:
                # Head (c, j) computes x Wq_c M_cj: fold M into the query weights and bias.
                base = q_weight.to(exact).view(c, d, self.d_model)
                q_weight = torch.einsum("cdi,cde->cei", base, expand).reshape(self.query_width, self.d_model)
                if q_bias is not None:
                    q_bias = torch.einsum("cd,cde->ce", q_bias.to(exact).view(c, d), expand).reshape(-1)
            self.qkv.weight.copy_(torch.cat([q_weight.to(dtype), lu.k_proj.weight, lu.v_proj.weight]))
            if has_bias:
                self.qkv.bias.copy_(torch.cat([q_bias.to(dtype), lu.k_proj.bias, lu.v_proj.bias]))
        if fold_queries:
            self.expand = None
        else:
            self.register_buffer("expand", expand.to(device=weight.device, dtype=dtype))
        self.out_proj = lu.out_proj

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None,
                need_weights: bool = False) -> torch.Tensor:
        if need_weights:
            raise ValueError("FastLUAttention does not return attention weights")
        batch, length, _ = x.shape
        c, d, cv = self.bases, self.head_dim, self.value_bases
        q, k, v = self.qkv(x).split((self.query_width, c * d, cv * d), dim=-1)
        if not self.fold_queries:
            q = torch.einsum("btcd,cde->btce", q.view(batch, length, c, d), self.expand.to(q.dtype))
        q = q.reshape(batch, length, self.num_heads, d).transpose(1, 2)
        k = k.view(batch, length, c, d).transpose(1, 2)
        v = v.view(batch, length, cv, d).transpose(1, 2)
        if cv != c:
            # Head h reads key base h // per_base = (h // per_value) // (cv // c).
            k = k.repeat_interleave(cv // c, dim=1)
        if attn_mask is not None:
            attn_mask = attn_mask.to(q.dtype)
        if self.kv_repeat:
            # Repeated K/V keep SDPA on its fused kernels; enable_gqa may fall back to math.
            k = k.repeat_interleave(self.per_value, dim=1)
            v = v.repeat_interleave(self.per_value, dim=1)
            out = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        else:
            out = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, enable_gqa=True)
        out = out.transpose(1, 2).reshape(batch, length, self.num_heads * d)
        return self.out_proj(out)


def export_fast(model: nn.Module, dtype: torch.dtype | None = None, fold_queries: bool = False,
                kv_repeat: bool = True) -> nn.Module:
    """Swap every converted LU layer for its precomputed inference form, in place.

    ``fold_queries=False`` keeps the compact LU query path (fewest parameters);
    ``True`` folds the metrics into full-width query weights (fewest kernels).
    """
    for module in model.modules():
        if (isinstance(module, (LUSelfAttention, LUWindowAttention, LUFlorenceAttention))
                and getattr(module.lu, "metric_mode", None) == "lu"):  # baselines have no fast form
            module.lu = FastLUAttention(module.lu, dtype=dtype, fold_queries=fold_queries,
                                        kv_repeat=kv_repeat).eval()
    return model


def _fused_qkv_head_weights(qkv: nn.Linear, proj: nn.Linear, num_heads: int) -> HeadWeights:
    dim = qkv.out_features // 3
    head_dim = dim // num_heads
    weight, bias = qkv.weight, qkv.bias
    parts = []
    for index in range(3):
        rows = slice(index * dim, (index + 1) * dim)
        parts.append(SimpleNamespace(weight=weight[rows], bias=None if bias is None else bias[rows]))
    query, query_bias = _linear_heads(parts[0], num_heads, head_dim)
    key, _ = _linear_heads(parts[1], num_heads, head_dim)
    value, value_bias = _linear_heads(parts[2], num_heads, head_dim)
    output, output_bias = _output_heads(proj, num_heads, head_dim)
    return HeadWeights(query, key, value, output, query_bias, value_bias, output_bias)


def _florence_head_weights(attention: nn.Module) -> HeadWeights:
    heads, head_dim = attention.num_heads, attention.head_dim
    query, query_bias = _linear_heads(attention.q_proj, heads, head_dim)
    key, _ = _linear_heads(attention.k_proj, heads, head_dim)
    value, value_bias = _linear_heads(attention.v_proj, heads, head_dim)
    output, output_bias = _output_heads(attention.out_proj, heads, head_dim)
    return HeadWeights(query, key, value, output, query_bias, value_bias, output_bias)


def _classify(name: str, module: nn.Module) -> str | None:
    cls = type(module).__name__
    if cls == "WindowAttention" and hasattr(module, "qkv"):
        return "vision"
    if cls.startswith("Florence2") and cls.endswith("Attention") and ".encoder." in f".{name}.":
        if getattr(module, "is_decoder", False):
            return None
        return "text"
    if cls == "Attention" and hasattr(module, "qkv") and name.startswith("transformer.blocks."):
        return "policy"
    return None


def find_attention_sites(model: nn.Module, heads_per_base: int = 4,
                         kinds: Iterable[str] = KINDS, target: str = "lu",
                         value_heads_per_base: int | None = None) -> list[AttentionSite]:
    """List convertible attention modules in dataflow order (vision, text, policy).

    ``heads_per_base`` sets LU bases and GQA key/value groups per layer; the
    collaborative shared width is ``bases * head_dim``, the same width as the
    LU shared projections at that compression level. ``value_heads_per_base``
    (LU only) gives values smaller groups nested in each base; ``None`` shares
    one value projection per base.
    """
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}")
    if value_heads_per_base is not None and target != "lu":
        raise ValueError("value_heads_per_base applies to the LU target only")
    kinds = set(kinds)
    sites = []
    for name, module in model.named_modules():
        kind = _classify(name, module)
        if kind is None or kind not in kinds:
            continue
        if kind == "text":
            heads, head_dim, d_model = module.num_heads, module.head_dim, module.embed_dim
            dropout, window = float(module.dropout), None
        else:
            heads = module.num_heads
            d_model = module.qkv.in_features
            head_dim = d_model // heads
            drop = getattr(module, "attn_drop", None)
            dropout = float(drop.p) if drop is not None else 0.0
            window = getattr(module, "window_size", None) if kind == "vision" else None
        # Layers with fewer heads than heads_per_base use a single base (maximum sharing).
        per_base = min(heads_per_base, heads)
        if heads % per_base:
            raise ValueError(f"{name}: {heads} heads not divisible by {per_base}")
        bases = heads // per_base
        value_bases = None
        if value_heads_per_base is not None:
            per_value = min(value_heads_per_base, per_base)
            if per_base % per_value:
                raise ValueError(f"{name}: {per_value} value heads do not divide a base of {per_base}")
            value_bases = heads // per_value if per_value != per_base else None
        sites.append(AttentionSite(name, kind, d_model, heads, head_dim, bases, dropout, window,
                                   target, bases * head_dim if target == "collaborative" else None,
                                   value_bases))
    order = {kind: index for index, kind in enumerate(KINDS)}
    return sorted(sites, key=lambda site: order[site.kind])


def _get(model: nn.Module, path: str) -> nn.Module:
    return model.get_submodule(path)


def _set(model: nn.Module, path: str, module: nn.Module) -> None:
    parent, _, child = path.rpartition(".")
    setattr(model.get_submodule(parent) if parent else model, child, module)


def _wrap(site: AttentionSite, lu: nn.Module, source: nn.Module) -> nn.Module:
    if site.kind == "policy":
        return LUSelfAttention(lu)
    if site.kind == "text":
        return LUFlorenceAttention(lu)
    return LUWindowAttention(lu, site.window_size, type(source).__module__)


def _empty_lu(site: AttentionSite, device, dtype) -> nn.Module:
    """An uninitialised replacement of the site's target type (for loading)."""
    with torch.random.fork_rng(devices=[]):
        if site.target == "gqa":
            module = GroupedQueryAttention(
                d_model=site.d_model, num_heads=site.num_heads, head_dim=site.head_dim,
                num_kv_heads=site.num_base_heads, dropout=site.dropout, causal=False, bias=True,
            )
        elif site.target == "collaborative":
            module = CollaborativeAttention(
                d_model=site.d_model, num_heads=site.num_heads, head_dim=site.head_dim,
                dropout=site.dropout, bias=True, causal=False, base_dim=site.rank,
            )
        else:
            module = SignedPivotLUAttention(
                d_model=site.d_model, num_heads=site.num_heads, head_dim=site.head_dim,
                num_generators=0, dropout=site.dropout, bias=True, causal=False,
                metric_mode="lu", num_base_heads=site.num_base_heads, value_transform="none",
                num_value_base_heads=site.num_value_base_heads,
            )
    return module.to(device=device, dtype=dtype)


def apply_lu_structure(model: nn.Module, sites: list[AttentionSite | dict]) -> nn.Module:
    """Replace the listed modules with uninitialised LU wrappers (for loading)."""
    for site in sites:
        site = site if isinstance(site, AttentionSite) else AttentionSite(**site)
        source = _get(model, site.path)
        parameter = next(source.parameters())
        _set(model, site.path, _wrap(site, _empty_lu(site, parameter.device, parameter.dtype), source))
    return model


class _Capture:
    """Forward pre-hook that keeps a bounded random subset of input tokens."""

    def __init__(self, max_tokens: int, seed: int) -> None:
        self.max_tokens = max_tokens
        self.generator = torch.Generator().manual_seed(seed)
        self.chunks: list[torch.Tensor] = []
        self.seen = 0

    def __call__(self, _module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        rows = hidden.detach().reshape(-1, hidden.shape[-1])
        self.seen += rows.shape[0]
        per_call = max(1, self.max_tokens // 4)
        if rows.shape[0] > per_call:
            keep = torch.randperm(rows.shape[0], generator=self.generator)[:per_call]
            rows = rows[keep.to(rows.device)]
        self.chunks.append(rows.float().cpu())

    def tokens(self) -> torch.Tensor:
        rows = torch.cat(self.chunks)
        if rows.shape[0] > self.max_tokens:
            keep = torch.randperm(rows.shape[0], generator=self.generator)[: self.max_tokens]
            rows = rows[keep]
        return rows


def _site_weights(site: AttentionSite, module: nn.Module) -> HeadWeights:
    if site.kind == "text":
        return _florence_head_weights(module)
    return _fused_qkv_head_weights(module.qkv, module.proj, site.num_heads)


@torch.no_grad()
def convert_xvla(
    model: nn.Module,
    run_vlm: Callable[[nn.Module], None],
    run_full: Callable[[nn.Module], None],
    *,
    heads_per_base: int = 4,
    kinds: Iterable[str] = KINDS,
    target: str = "lu",
    value_heads_per_base: int | None = None,
    max_tokens: int = 131072,
    fit_device: str | torch.device | None = None,
    log: Callable[[str], None] = print,
    **fit_options,
) -> tuple[nn.Module, list[dict], list[dict]]:
    """Convert X-VLA attention in place, layer by layer.

    ``run_vlm(model)`` runs the vision-language encoder on the calibration
    observations and ``run_full(model)`` runs complete action generation,
    covering every denoising step. Each layer is calibrated on the inputs it
    receives from the already-converted earlier layers. Returns the model, the
    site specs for :func:`apply_lu_structure`, and per-layer reports.
    """
    if target == "lu":
        fit_options.setdefault("grouping", "contiguous")
        fit_options.setdefault("max_core_condition", 100.0)
    sites = find_attention_sites(model, heads_per_base, kinds, target, value_heads_per_base)
    reports = []
    was_training = model.training
    model.eval()
    try:
        for index, site in enumerate(sites):
            source = _get(model, site.path)
            capture = _Capture(max_tokens, seed=index)
            handle = source.register_forward_pre_hook(capture, with_kwargs=True)
            try:
                (run_full if site.kind == "policy" else run_vlm)(model)
            finally:
                handle.remove()
            inputs = capture.tokens()
            weights = _site_weights(site, source)
            parameter = next(source.parameters())
            shape = dict(d_model=site.d_model, num_heads=site.num_heads, head_dim=site.head_dim,
                         dropout=site.dropout, causal=False, bias=True,
                         device=parameter.device, dtype=parameter.dtype)
            if target == "gqa":
                fit = fit_gqa_heads(weights, inputs, site.num_base_heads, fit_device=fit_device,
                                    ridge=fit_options.get("ridge", 1e-6))
                module = _build_gqa_module(fit, num_kv_heads=site.num_base_heads, **shape)
                report = {**fit["report"], "max_metric_condition": float("nan")}
            elif target == "collaborative":
                fit = fit_collaborative_heads(weights, inputs, site.rank, fit_device=fit_device,
                                              **{k: v for k, v in fit_options.items() if k in ("iters", "tol", "ridge")})
                module = _build_collaborative_module(fit, rank=site.rank, **shape)
                report = {**fit["report"], "max_metric_condition": float("nan")}
            else:
                converted: ConvertedLU = fit_lu_heads(
                    weights, inputs, site.num_base_heads, fit_device=fit_device,
                    num_value_base_heads=site.num_value_base_heads, **fit_options,
                )
                module = _build_lu_module(converted, num_base_heads=site.num_base_heads,
                                          num_value_base_heads=site.num_value_base_heads,
                                          signed_pivots=True, **shape)
                report = converted.report.to_dict()
            _set(model, site.path, _wrap(site, module.eval(), source))
            report.update(path=site.path, kind=site.kind, tokens=int(inputs.shape[0]),
                          tokens_seen=int(capture.seen))
            reports.append(report)
            log(f"[{index + 1}/{len(sites)}] {site.path} ({site.kind}, {site.num_heads}h/"
                f"{site.num_base_heads}b): qk {report['qk_relative_error']:.3f} "
                f"ov {report['ov_relative_error']:.3f} cond {report['max_metric_condition']:.1e}")
    finally:
        model.train(was_training)
    return model, [site.to_dict() for site in sites], reports


__all__ = [
    "AttentionSite",
    "LUFlorenceAttention",
    "LUSelfAttention",
    "LUWindowAttention",
    "apply_lu_structure",
    "FastLUAttention",
    "convert_xvla",
    "export_fast",
    "find_attention_sites",
]
