"""Activation-aware conversion of trained MHA layers to fixed-base LU GT-MHA.

Row-vector convention: an MHA head scores ``x Wq_h Wk_h^T y^T``. A GT-MHA head in
base ``c`` scores ``x Wq_c M_h Wk_c^T y^T`` and reads values through a shared
``Wv_c``. With ``S = E[x^T x]^{1/2}`` the whitened bilinear forms are
``B_h = (S Wq_h)(S Wk_h)^T``, and the best shared query and key subspaces
``U, V`` maximise ``sum_h ||U^T B_h V||^2``, a Tucker-2 problem solved here by
higher-order orthogonal iteration. One head per group becomes the identity
anchor, the others get ``M_h = G_a^{-1} G_h`` from the Tucker cores, and an
orthogonal similarity gauge is chosen before an unpivoted LU factorisation.

Values only need a shared input subspace, because each head keeps its own
output projection, so they use the top principal subspace of the whitened OV
circuits. Every step is exact when the source heads already share subspaces.
A per-head linear map on the values would fold into that output projection, so
the only way to lower the value error is a wider value subspace: with
``num_value_base_heads`` larger than ``num_base_heads`` each base is split into
value groups of consecutive heads (anchor first), each with its own subspace.

Biases are handled exactly. Query biases enter through an input augmented
with a constant 1. Key biases add a per-query constant to every score, which
softmax cancels, so they are dropped. Value biases add ``b_v W_o`` to every
output row because attention rows sum to one, so they fold into the output
bias. The value-bias fold assumes eval mode and at least one visible key.

Positive LU pivots force ``det M_h > 0``, so heads whose determinant sign
differs from their anchor's cannot be represented. ``SignedPivotLUAttention``
adds frozen pivot signs for those heads without changing the trained LU class.
The protocol-pinned source files are not modified.
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import asdict, dataclass, field

import torch
from torch import nn

from lgma.attention import LieGeneratedMetricAttention
from lgma.baselines import CollaborativeAttention, GroupedQueryAttention, StandardMultiheadAttention
from lgma.bert import BertGqaConfig, BertGqaSelfAttention, BertGtMhaSelfAttention, _bert_encoder_layers
from lgma.transformer import TinyTransformerLM


class SignedPivotLUAttention(LieGeneratedMetricAttention):
    """Fixed-base LU attention whose pivots carry frozen conversion-time signs.

    ``M = L diag(sign * exp(s)) U`` covers every matrix with nonzero leading
    principal minors, including negative determinants. The signs are a
    persistent buffer, so they are saved with checkpoints but never trained.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.metric_mode != "lu":
            raise ValueError("SignedPivotLUAttention requires metric_mode='lu'")
        shape = (self.num_base_heads, self.generated_heads_per_base - 1, self.base_dim)
        self.register_buffer("lu_pivot_signs", torch.ones(shape))

    def compute_lu_factors(self, *, dtype: torch.dtype | None = None):
        lower, pivots, upper = super().compute_lu_factors(dtype=dtype)
        return lower, pivots * self.lu_pivot_signs.to(pivots.dtype), upper


class BertLUSelfAttention(BertGtMhaSelfAttention):
    """Drop-in ``BertSelfAttention`` around a converted LU layer.

    Reuses the BERT GT-MHA adapter's mask handling and forward. As in that
    adapter, ``BertSelfOutput`` owns the output projection.
    """

    def __init__(self, gt_attention: LieGeneratedMetricAttention) -> None:
        nn.Module.__init__(self)
        self.hidden_size = gt_attention.d_model
        self.num_attention_heads = gt_attention.num_heads
        self.attention_head_size = gt_attention.head_dim
        self.all_head_size = gt_attention.num_heads * gt_attention.value_dim
        gt_attention.out_proj = nn.Identity()
        self.gt_attention = gt_attention


@dataclass
class HeadWeights:
    """Per-head row-vector weights: ``q_h = x query[h] + query_bias[h]``."""

    query: torch.Tensor  # [H, D, d]
    key: torch.Tensor  # [H, D, d]
    value: torch.Tensor  # [H, D, d]
    output: torch.Tensor  # [H, d, D_out]
    query_bias: torch.Tensor | None = None  # [H, d]
    value_bias: torch.Tensor | None = None  # [H, d]
    output_bias: torch.Tensor | None = None  # [D_out]

    @property
    def heads(self) -> int:
        return self.query.shape[0]

    def to(self, device) -> "HeadWeights":
        move = lambda t: None if t is None else t.to(device)  # noqa: E731
        return HeadWeights(*(move(getattr(self, name)) for name in (
            "query", "key", "value", "output", "query_bias", "value_bias", "output_bias")))

    @property
    def dim(self) -> int:
        return self.query.shape[-1]


def _linear_heads(linear: nn.Linear, heads: int, dim: int, repeat: int = 1):
    weight = linear.weight.detach().cpu().to(torch.float64)
    groups = weight.shape[0] // dim
    per_head = weight.view(groups, dim, -1).transpose(-1, -2).repeat_interleave(repeat, 0)
    bias = None
    if linear.bias is not None:
        bias = linear.bias.detach().cpu().to(torch.float64).view(groups, dim).repeat_interleave(repeat, 0)
    if per_head.shape[0] != heads:
        raise ValueError("projection does not match the head layout")
    return per_head, bias


def _output_heads(linear: nn.Linear, heads: int, dim: int):
    weight = linear.weight.detach().cpu().to(torch.float64)
    output = weight.T.reshape(heads, dim, weight.shape[0])
    bias = None if linear.bias is None else linear.bias.detach().cpu().to(torch.float64)
    return output, bias


def mha_head_weights(module: StandardMultiheadAttention) -> HeadWeights:
    heads, dim = module.num_heads, module.head_dim
    query, query_bias = _linear_heads(module.q_proj, heads, dim)
    key, _ = _linear_heads(module.k_proj, heads, dim)
    value, value_bias = _linear_heads(module.v_proj, heads, dim)
    output, output_bias = _output_heads(module.out_proj, heads, dim)
    return HeadWeights(query, key, value, output, query_bias, value_bias, output_bias)


def bert_head_weights(self_attention: nn.Module, output_dense: nn.Linear) -> HeadWeights:
    heads, dim = self_attention.num_attention_heads, self_attention.attention_head_size
    query, query_bias = _linear_heads(self_attention.query, heads, dim)
    key, _ = _linear_heads(self_attention.key, heads, dim)
    value, value_bias = _linear_heads(self_attention.value, heads, dim)
    output, output_bias = _output_heads(output_dense, heads, dim)
    return HeadWeights(query, key, value, output, query_bias, value_bias, output_bias)


@dataclass
class LayerConversionReport:
    groups: list[list[int]]
    anchors: list[int]
    qk_relative_error: float
    ov_relative_error: float
    contiguous_qk_relative_error: float
    contiguous_ov_relative_error: float
    negative_pivots: int
    heads_needing_signs: int
    max_factor_entry: float
    max_metric_condition: float
    hooi_iterations: int
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _sym_sqrt(matrix: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    values, vectors = torch.linalg.eigh(matrix)
    floor = values.amax(dim=-1, keepdim=True).clamp_min(1e-300) * 1e-12
    values = torch.maximum(values, floor)
    power = -0.5 if inverse else 0.5
    return (vectors * values.pow(power).unsqueeze(-2)) @ vectors.transpose(-1, -2)


def _whitening(inputs: torch.Tensor, ridge: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``S`` and ``S^{-1}`` for the uncentred second moment of the inputs."""
    x = inputs.reshape(-1, inputs.shape[-1]).to(torch.float64)
    second = x.T @ x / x.shape[0]
    second = second + ridge * second.diagonal().mean() * torch.eye(
        second.shape[0], dtype=second.dtype, device=second.device
    )
    return _sym_sqrt(second), _sym_sqrt(second, inverse=True)


def _whitened_factors(weights: HeadWeights, inputs: torch.Tensor, ridge: float):
    """Whitened factors plus the inverse whitening for query and key spaces."""
    x = inputs.reshape(-1, inputs.shape[-1]).to(torch.float64)
    key_sqrt, key_inv = _whitening(x, ridge)
    if weights.query_bias is None:
        query_sqrt, query_inv, query = key_sqrt, key_inv, weights.query
    else:
        augmented = torch.cat((x, x.new_ones(x.shape[0], 1)), dim=1)
        query_sqrt, query_inv = _whitening(augmented, ridge)
        query = torch.cat((weights.query, weights.query_bias[:, None, :]), dim=1)
    q = query_sqrt @ query
    k = key_sqrt @ weights.key
    v = key_sqrt @ weights.value
    return q, k, v, weights.output, query_inv, key_inv


def _output_bias(weights: HeadWeights) -> torch.Tensor | None:
    bias = weights.output_bias
    if weights.value_bias is not None:
        folded = torch.einsum("hd,hdo->o", weights.value_bias, weights.output)
        bias = folded if bias is None else bias + folded
    return bias


def _split_query(rows: torch.Tensor, has_bias: bool):
    """Split a ``[D(+1), d]`` query block into Linear weight and bias rows."""
    if has_bias:
        return rows[:-1].T, rows[-1]
    return rows.T, None


def _top_subspace(columns: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    left, singular, _ = torch.linalg.svd(columns, full_matrices=False)
    return left[:, :rank], singular[:rank].square().sum()


def _side_columns(q, k, v, o):
    """Columns whose top-d left subspace is the best shared subspace per side."""
    query_side = q @ _sym_sqrt(k.transpose(-1, -2) @ k)
    key_side = k @ _sym_sqrt(q.transpose(-1, -2) @ q)
    value_side = v @ _sym_sqrt(o @ o.transpose(-1, -2))
    return query_side, key_side, value_side


def _group_energy(columns: torch.Tensor, members: list[int], rank: int) -> float:
    block = torch.cat([columns[h] for h in members], dim=1)
    return float(torch.linalg.eigvalsh(block.T @ block)[-rank:].sum())


def group_heads(q, k, v, o, num_groups: int, max_sweeps: int = 20) -> list[list[int]]:
    """Balanced head grouping that maximises captured Q, K and V subspace energy.

    Starts from contiguous groups and applies improving cross-group swaps.
    """
    heads, rank = q.shape[0], q.shape[-1]
    per_group = heads // num_groups
    groups = [list(range(c * per_group, (c + 1) * per_group)) for c in range(num_groups)]
    if num_groups == 1 or per_group == 1:
        return groups
    sides = _side_columns(q, k, v, o)
    totals = [float(side.square().sum()) for side in sides]

    def score(members):
        return sum(_group_energy(side, members, rank) / total for side, total in zip(sides, totals))

    scores = [score(members) for members in groups]
    for _ in range(max_sweeps):
        improved = False
        for a in range(num_groups):
            for b in range(a + 1, num_groups):
                for i in range(per_group):
                    for j in range(per_group):
                        first, second = list(groups[a]), list(groups[b])
                        first[i], second[j] = second[j], first[i]
                        new_a, new_b = score(first), score(second)
                        if new_a + new_b > scores[a] + scores[b] + 1e-10:
                            groups[a], groups[b] = sorted(first), sorted(second)
                            scores[a], scores[b] = new_a, new_b
                            improved = True
        if not improved:
            break
    return groups


def _tucker2(q, k, rank: int, iters: int, tol: float):
    """Shared orthonormal U, V maximising sum_h ||U^T Q_h K_h^T V||^2."""
    query_side = q @ _sym_sqrt(k.transpose(-1, -2) @ k)
    key_side = k @ _sym_sqrt(q.transpose(-1, -2) @ q)
    u, _ = _top_subspace(torch.cat(list(query_side), dim=1), rank)
    v, _ = _top_subspace(torch.cat(list(key_side), dim=1), rank)
    previous = None
    iteration = 0
    for iteration in range(1, iters + 1):
        u, _ = _top_subspace(torch.cat([qh @ (kh.T @ v) for qh, kh in zip(q, k)], dim=1), rank)
        v, energy = _top_subspace(torch.cat([kh @ (qh.T @ u) for qh, kh in zip(q, k)], dim=1), rank)
        energy = float(energy)
        if previous is not None and abs(energy - previous) <= tol * max(energy, 1e-300):
            break
        previous = energy
    cores = torch.stack([(u.T @ qh) @ (kh.T @ v) for qh, kh in zip(q, k)])
    return u, v, cores, iteration


def _qk_total(q, k) -> float:
    gram_q = q.transpose(-1, -2) @ q
    gram_k = k.transpose(-1, -2) @ k
    return float((gram_q * gram_k).sum())


def unpivoted_lu(matrices: torch.Tensor):
    """Doolittle LU without pivoting: ``M = L diag(p) U`` with unit triangles."""
    work = matrices.clone()
    dim = work.shape[-1]
    lower = torch.eye(dim, dtype=work.dtype, device=work.device).expand_as(work).clone()
    for column in range(dim - 1):
        pivot = work[..., column, column]
        factors = work[..., column + 1:, column] / pivot[..., None]
        lower[..., column + 1:, column] = factors
        work[..., column + 1:, column:] -= factors[..., :, None] * work[..., column, None, column:]
    pivots = work.diagonal(dim1=-2, dim2=-1).clone()
    upper = torch.triu(work) / pivots[..., :, None]
    return lower, pivots, upper


def _choose_gauge(metrics: torch.Tensor, trials: int, seed: int, require_positive: bool):
    """Pick an orthogonal similarity A giving the best-conditioned LU factors."""
    dim = metrics.shape[-1]
    generator = torch.Generator().manual_seed(seed)
    best = None
    for trial in range(trials + 1):
        if trial == 0:
            gauge = torch.eye(dim, dtype=metrics.dtype, device=metrics.device)
        else:
            draw = torch.randn(dim, dim, generator=generator, dtype=metrics.dtype).to(metrics.device)
            gauge = torch.linalg.qr(draw)[0]
        lower, pivots, upper = unpivoted_lu(gauge.T @ metrics @ gauge)
        if not (torch.isfinite(lower).all() and torch.isfinite(upper).all()) or (pivots == 0).any():
            continue
        negative = int((pivots < 0).sum())
        growth = float(torch.maximum(lower.abs().amax(), upper.abs().amax()))
        key = (negative if require_positive else 0, growth)
        if best is None or key < best[0]:
            best = (key, gauge, lower, pivots, upper)
    if best is None:
        raise ValueError("no orthogonal gauge gave a nonsingular unpivoted LU factorisation")
    return best[1:]


def _cap_condition(cores: torch.Tensor, max_condition: float | None):
    """Floor each core's singular values at ``sigma_max / max_condition``.

    Bounds ``cond(G_a^{-1} G_h)`` by ``max_condition**2``. Returns the capped
    cores and the added squared whitened error ``sum_h ||G_h - G_h'||^2``.
    """
    if max_condition is None:
        return cores, 0.0
    left, singular, right = torch.linalg.svd(cores)
    floor = singular[..., :1] / max_condition
    capped = (left * torch.maximum(singular, floor).unsqueeze(-2)) @ right
    return capped, float((capped - cores).square().sum())


def _fit_group(q, k, v, o, members, rank, hooi_iters, tol, max_condition=None):
    gq, gk, gv, go = q[members], k[members], v[members], o[members]
    u, v_basis, cores, iterations = _tucker2(gq, gk, rank, hooi_iters, tol)
    captured = float(cores.square().sum())
    cores, cap_error = _cap_condition(cores, max_condition)
    _, _, value_side = _side_columns(gq, gk, gv, go)
    p_basis, ov_energy = _top_subspace(torch.cat(list(value_side), dim=1), rank)
    return dict(
        u=u, v=v_basis, cores=cores, p=p_basis, iterations=iterations,
        # Residual = Tucker projection error + orthogonal capping error.
        qk=(captured - cap_error, _qk_total(gq, gk)),
        ov=(float(ov_energy), float(value_side.square().sum())),
        outputs=torch.stack([(p_basis.T @ vh) @ oh for vh, oh in zip(gv, go)]),
    )


def _value_side(v, o):
    return v @ _sym_sqrt(o @ o.transpose(-1, -2))


def _split_values(value_side, members, anchor_local, per_value, rank, max_sweeps=20):
    """Partition a base's heads into value groups of ``per_value``, anchor in the first.

    Greedy pairwise swaps (the anchor never moves) maximise the value energy the
    groups' top subspaces capture. Returns the local head order, value groups
    as consecutive runs of it.
    """
    others = [i for i in range(len(members)) if i != anchor_local]
    order = [anchor_local] + others
    chunks = [order[i:i + per_value] for i in range(0, len(order), per_value)]
    energy = lambda chunk: _group_energy(value_side, [members[i] for i in chunk], rank)  # noqa: E731
    for _ in range(max_sweeps):
        improved = False
        for a in range(len(chunks)):
            for b in range(a + 1, len(chunks)):
                for ia in range(len(chunks[a])):
                    for ib in range(len(chunks[b])):
                        if chunks[a][ia] == anchor_local or chunks[b][ib] == anchor_local:
                            continue
                        new_a, new_b = list(chunks[a]), list(chunks[b])
                        new_a[ia], new_b[ib] = chunks[b][ib], chunks[a][ia]
                        gain = energy(new_a) + energy(new_b) - energy(chunks[a]) - energy(chunks[b])
                        if gain > 1e-12 * (1.0 + energy(chunks[a]) + energy(chunks[b])):
                            chunks[a], chunks[b], improved = new_a, new_b, True
        if not improved:
            break
    return [i for chunk in chunks for i in chunk]


def _fit_values(value_side, v, o, members, order, per_value, rank):
    """Value subspace per run of ``per_value`` heads in ``order`` (local indices)."""
    p_bases, outputs, captured, total = [], {}, 0.0, 0.0
    for start in range(0, len(order), per_value):
        heads = [members[i] for i in order[start:start + per_value]]
        p_basis, energy = _top_subspace(torch.cat([value_side[h] for h in heads], dim=1), rank)
        p_bases.append(p_basis)
        captured += float(energy)
        total += float(value_side[heads].square().sum())
        for local, h in zip(order[start:start + per_value], heads):
            outputs[local] = (p_basis.T @ v[h]) @ o[h]
    return p_bases, outputs, captured, total


def _relative_error(fits, key) -> float:
    captured = sum(fit[key][0] for fit in fits)
    total = sum(fit[key][1] for fit in fits)
    return max(0.0, 1.0 - captured / total) ** 0.5 if total > 0 else 0.0


@dataclass
class ConvertedLU:
    """Projection weights in ``nn.Linear`` layout plus dense LU factors."""

    query_weight: torch.Tensor
    query_bias: torch.Tensor | None
    key_weight: torch.Tensor
    value_weight: torch.Tensor
    output_weight: torch.Tensor
    output_bias: torch.Tensor | None
    lower: torch.Tensor | None  # [C, g-1, d, d]
    pivots: torch.Tensor | None  # [C, g-1, d], signed
    upper: torch.Tensor | None
    report: LayerConversionReport


@torch.no_grad()
def fit_lu_heads(
    weights: HeadWeights,
    inputs: torch.Tensor,
    num_base_heads: int,
    *,
    grouping: str | list[list[int]] = "auto",
    signed_pivots: bool = True,
    hooi_iters: int = 100,
    hooi_tol: float = 1e-10,
    gauge_trials: int = 32,
    ridge: float = 1e-6,
    seed: int = 0,
    max_core_condition: float | None = None,
    fit_device: str | torch.device | None = None,
    num_value_base_heads: int | None = None,
) -> ConvertedLU:
    """Fit LU GT-MHA weights for one layer.

    ``max_core_condition`` trades a small, reported score error for bounded
    metric conditioning; ``None`` keeps the fit exact for shared subspaces.
    ``num_value_base_heads`` (default ``num_base_heads``) must be a multiple of
    ``num_base_heads``: value groups nest inside the query-key bases.
    """
    heads, rank = weights.heads, weights.dim
    if num_base_heads <= 0 or heads % num_base_heads:
        raise ValueError("num_base_heads must divide num_heads")
    per_group = heads // num_base_heads
    if num_value_base_heads is None:
        num_value_base_heads = num_base_heads
    if heads % num_value_base_heads or num_value_base_heads % num_base_heads:
        raise ValueError("num_value_base_heads must divide num_heads and be a multiple of num_base_heads")
    per_value = heads // num_value_base_heads
    separate_values = per_value != per_group
    has_query_bias = weights.query_bias is not None
    if fit_device is not None:
        weights, inputs = weights.to(fit_device), inputs.to(fit_device)
    q, k, v, o, query_inv, key_inv = _whitened_factors(weights, inputs, ridge)
    contiguous = [list(range(c * per_group, (c + 1) * per_group)) for c in range(num_base_heads)]
    if grouping == "auto":
        groups = group_heads(q, k, v, o, num_base_heads)
    elif grouping == "contiguous":
        groups = contiguous
    else:
        groups = [list(members) for members in grouping]
        if sorted(h for members in groups for h in members) != list(range(heads)) or any(
            len(members) != per_group for members in groups
        ):
            raise ValueError("grouping must partition the heads into equal groups")

    fit = lambda members: _fit_group(  # noqa: E731
        q, k, v, o, members, rank, hooi_iters, hooi_tol, max_core_condition
    )
    fits = [fit(members) for members in groups]
    contiguous_fits = fits if groups == contiguous else [fit(members) for members in contiguous]
    if separate_values:
        value_side = _value_side(v, o)
        # Diagnostic: value groups of consecutive heads within the contiguous bases.
        contiguous_ov = [0.0, 0.0]
        for members in contiguous:
            _, _, captured, total = _fit_values(value_side, v, o, members, list(range(per_group)), per_value, rank)
            contiguous_ov[0] += captured
            contiguous_ov[1] += total
        ov_captured = ov_total = 0.0

    query_rows, key_rows, value_rows, out_columns = [], [], [], []
    lowers, pivot_list, uppers = [], [], []
    anchors, negative, needing_signs, growth, condition = [], 0, 0, 0.0, 1.0
    for group_index, (members, fit) in enumerate(zip(groups, fits)):
        cores = fit["cores"]
        # Anchor: the head whose inverse core gives the best-conditioned metrics.
        anchor_local = 0
        if per_group > 1:
            candidates = []
            for local in range(per_group):
                others = [i for i in range(per_group) if i != local]
                metrics = torch.linalg.solve(cores[local].expand(len(others), -1, -1), cores[others])
                worst = float(torch.linalg.cond(metrics).max())
                candidates.append((worst if math.isfinite(worst) else math.inf, local))
            anchor_local = min(candidates)[1]
        order = [anchor_local] + [i for i in range(per_group) if i != anchor_local]
        if separate_values:
            order = _split_values(value_side, members, anchor_local, per_value, rank)
        anchors.append(members[anchor_local])
        gauge = torch.eye(rank, dtype=torch.float64, device=q.device)
        if per_group > 1:
            nonanchor = torch.linalg.solve(
                cores[anchor_local].expand(per_group - 1, -1, -1), cores[order[1:]]
            )
            gauge, lower, pivots, upper = _choose_gauge(
                nonanchor, gauge_trials, seed + group_index, require_positive=not signed_pivots
            )
            if not signed_pivots and (pivots < 0).any():
                raise ValueError(
                    f"group {group_index}: {int((pivots < 0).any(-1).sum())} heads need negative "
                    "pivots; use signed_pivots=True"
                )
            negative += int((pivots < 0).sum())
            needing_signs += int((pivots < 0).any(-1).sum())
            growth = max(growth, float(torch.maximum(lower.abs().amax(), upper.abs().amax())))
            condition = max(condition, float(torch.linalg.cond(nonanchor).max()))
            lowers.append(lower)
            pivot_list.append(pivots)
            uppers.append(upper)
        # Score-preserving gauge: Wq_c -> Wq_c A, Wk_c -> Wk_c A^{-T}, M -> A^T M A.
        query_rows.append(query_inv @ fit["u"] @ cores[anchor_local] @ gauge)
        key_rows.append((key_inv @ fit["v"] @ gauge).T)
        if separate_values:
            p_bases, outputs, captured, total = _fit_values(value_side, v, o, members, order, per_value, rank)
            value_rows.extend((key_inv @ p_basis).T for p_basis in p_bases)
            out_columns.extend(outputs[i].T for i in order)
            ov_captured += captured
            ov_total += total
        else:
            value_rows.append((key_inv @ fit["p"]).T)
            out_columns.extend(fit["outputs"][i].T for i in order)

    split = [_split_query(rows, has_query_bias) for rows in query_rows]
    if separate_values:
        ov_error = max(0.0, 1 - ov_captured / ov_total) ** 0.5 if ov_total > 0 else 0.0
        contiguous_ov_error = (max(0.0, 1 - contiguous_ov[0] / contiguous_ov[1]) ** 0.5
                               if contiguous_ov[1] > 0 else 0.0)
    else:
        ov_error = _relative_error(fits, "ov")
        contiguous_ov_error = _relative_error(contiguous_fits, "ov")
    report = LayerConversionReport(
        groups=groups,
        anchors=anchors,
        qk_relative_error=_relative_error(fits, "qk"),
        ov_relative_error=ov_error,
        contiguous_qk_relative_error=_relative_error(contiguous_fits, "qk"),
        contiguous_ov_relative_error=contiguous_ov_error,
        negative_pivots=negative,
        heads_needing_signs=needing_signs,
        max_factor_entry=growth,
        max_metric_condition=condition,
        hooi_iterations=max(fit["iterations"] for fit in fits),
    )
    stack = lambda items: torch.stack(items) if items else None  # noqa: E731
    return ConvertedLU(
        query_weight=torch.cat([w for w, _ in split]),
        query_bias=torch.cat([b for _, b in split]) if has_query_bias else None,
        key_weight=torch.cat(key_rows),
        value_weight=torch.cat(value_rows),
        output_weight=torch.cat(out_columns, dim=1),
        output_bias=_output_bias(weights),
        lower=stack(lowers), pivots=stack(pivot_list), upper=stack(uppers),
        report=report,
    )


@torch.no_grad()
def fit_gqa_heads(
    weights: HeadWeights, inputs: torch.Tensor, num_kv_heads: int, *, ridge: float = 1e-6,
    fit_device: str | torch.device | None = None,
):
    """Activation-aware GQA reference with contiguous groups and free queries.

    Shares the key subspace that best preserves each group's whitened bilinear
    forms, with per-head queries ``Wq_h (K_h^T V)``. Values use the same shared
    OV subspace as the LU conversion, so the two differ only in the query
    constraint.
    """
    heads, rank = weights.heads, weights.dim
    if heads % num_kv_heads:
        raise ValueError("num_kv_heads must divide num_heads")
    per_group = heads // num_kv_heads
    has_query_bias = weights.query_bias is not None
    if fit_device is not None:
        weights, inputs = weights.to(fit_device), inputs.to(fit_device)
    q, k, v, o, query_inv, key_inv = _whitened_factors(weights, inputs, ridge)
    _, key_side, value_side = _side_columns(q, k, v, o)
    query_rows, key_rows, value_rows, out_columns = [], [], [], []
    captured = total = ov_captured = ov_total = 0.0
    for c in range(num_kv_heads):
        members = list(range(c * per_group, (c + 1) * per_group))
        basis, energy = _top_subspace(torch.cat([key_side[h] for h in members], dim=1), rank)
        captured += float(energy)
        total += _qk_total(q[members], k[members])
        p_basis, p_energy = _top_subspace(torch.cat([value_side[h] for h in members], dim=1), rank)
        ov_captured += float(p_energy)
        ov_total += float(value_side[members].square().sum())
        key_rows.append((key_inv @ basis).T)
        value_rows.append((key_inv @ p_basis).T)
        for h in members:
            query_rows.append(query_inv @ q[h] @ (k[h].T @ basis))
            out_columns.append(((p_basis.T @ v[h]) @ o[h]).T)
    split = [_split_query(rows, has_query_bias) for rows in query_rows]
    return dict(
        query_weight=torch.cat([w for w, _ in split]),
        query_bias=torch.cat([b for _, b in split]) if has_query_bias else None,
        key_weight=torch.cat(key_rows),
        value_weight=torch.cat(value_rows),
        output_weight=torch.cat(out_columns, dim=1),
        output_bias=_output_bias(weights),
        report={
            "qk_relative_error": max(0.0, 1 - captured / total) ** 0.5,
            "ov_relative_error": max(0.0, 1 - ov_captured / ov_total) ** 0.5,
        },
    )


@torch.no_grad()
def fit_collaborative_heads(
    weights: HeadWeights,
    inputs: torch.Tensor,
    rank: int,
    *,
    iters: int = 300,
    tol: float = 1e-9,
    ridge: float = 1e-6,
    fit_device: str | torch.device | None = None,
) -> dict:
    """Activation-aware collaborative-attention fit (Cordonnier et al.).

    Fits the whitened bilinear forms of all heads jointly as a rank-``rank``
    CP decomposition, ``B_h ~ U diag(m_h) V^T``, by alternating least squares
    in factored form, so no D x D matrix is formed. ``U`` and ``V`` become the
    shared query and key projections and ``m_h`` the mixing vectors, rescaled
    from the source ``1/sqrt(d)`` to the collaborative ``1/sqrt(rank)``. Values
    and output projections are per head in collaborative attention, so they
    are copied exactly. Query biases enter through the augmented input; key
    biases are dropped because softmax cancels them.
    """
    if fit_device is not None:
        weights, inputs = weights.to(fit_device), inputs.to(fit_device)
    heads, dim = weights.heads, weights.dim
    has_query_bias = weights.query_bias is not None
    q, k, _, _, query_inv, key_inv = _whitened_factors(weights, inputs, ridge)
    eye = torch.eye(rank, dtype=q.dtype, device=q.device)
    query_side = q @ _sym_sqrt(k.transpose(-1, -2) @ k)
    key_side = k @ _sym_sqrt(q.transpose(-1, -2) @ q)
    u, _ = _top_subspace(torch.cat(list(query_side), dim=1), rank)
    v, _ = _top_subspace(torch.cat(list(key_side), dim=1), rank)
    total = _qk_total(q, k)

    def mixing(u, v):
        gram = (u.T @ u) * (v.T @ v)
        rhs = torch.einsum("hrd,hrd->hr", u.T @ q, v.T @ k)  # diag(U^T B_h V) per head
        scale = gram.diagonal().mean().clamp_min(1e-300)
        return torch.linalg.solve(gram + 1e-10 * scale * eye, rhs.T).T, rhs

    def residual(u, v, m, rhs):
        approx = torch.einsum("hr,rs,hs->", m, (u.T @ u) * (v.T @ v), m)
        return float(total - 2 * (rhs * m).sum() + approx)

    m, rhs = mixing(u, v)
    previous = residual(u, v, m, rhs)
    iteration = 0
    for iteration in range(1, iters + 1):
        gram = (v.T @ v) * (m.T @ m)
        u = torch.einsum("hie,her,hr->ir", q, k.transpose(-1, -2) @ v, m)
        u = torch.linalg.solve(gram + 1e-10 * gram.diagonal().mean() * eye, u.T).T
        m, _ = mixing(u, v)
        gram = (u.T @ u) * (m.T @ m)
        v = torch.einsum("hje,her,hr->jr", k, q.transpose(-1, -2) @ u, m)
        v = torch.linalg.solve(gram + 1e-10 * gram.diagonal().mean() * eye, v.T).T
        # Keep the factor columns unit-norm; the scale lives in the mixing vectors.
        u = u / u.norm(dim=0, keepdim=True).clamp_min(1e-300)
        v = v / v.norm(dim=0, keepdim=True).clamp_min(1e-300)
        m, rhs = mixing(u, v)
        current = residual(u, v, m, rhs)
        if abs(previous - current) <= tol * total:
            break
        previous = current
    error = max(0.0, residual(u, v, m, rhs) / total) ** 0.5 if total > 0 else 0.0
    query_rows = query_inv @ u  # [D(+1), rank]
    query_weight, query_bias = _split_query(query_rows, has_query_bias)
    value_weight = weights.value.transpose(-1, -2).reshape(heads * dim, -1)
    value_bias = None if weights.value_bias is None else weights.value_bias.reshape(-1)
    output_weight = weights.output.reshape(heads * dim, -1).T
    return dict(
        query_weight=query_weight, query_bias=query_bias,
        key_weight=(key_inv @ v).T,
        mixing=m * (rank / dim) ** 0.5,
        value_weight=value_weight, value_bias=value_bias,
        output_weight=output_weight, output_bias=weights.output_bias,
        report={"qk_relative_error": error, "ov_relative_error": 0.0, "als_iterations": iteration, "rank": rank},
    )


@torch.no_grad()
def _build_collaborative_module(fit: dict, *, d_model, num_heads, head_dim, rank, dropout, causal,
                                bias, device, dtype) -> CollaborativeAttention:
    with torch.random.fork_rng(devices=[]):
        target = CollaborativeAttention(d_model=d_model, num_heads=num_heads, head_dim=head_dim,
                                        dropout=dropout, bias=bias, causal=causal, base_dim=rank)
    target = target.to(device=device, dtype=dtype)
    _copy(target.q_proj.weight, fit["query_weight"])
    _copy(target.q_proj.bias, fit["query_bias"])
    _copy(target.k_proj.weight, fit["key_weight"])
    _copy(target.k_proj.bias, None)
    _copy(target.v_proj.weight, fit["value_weight"])
    _copy(target.v_proj.bias, fit["value_bias"])
    _copy(target.out_proj.weight, fit["output_weight"])
    _copy(target.out_proj.bias, fit["output_bias"])
    _copy(target.mixing_vector, fit["mixing"])
    return target


@torch.no_grad()
def _build_gqa_module(fit: dict, *, d_model, num_heads, head_dim, num_kv_heads, dropout, causal,
                      bias, device, dtype) -> GroupedQueryAttention:
    with torch.random.fork_rng(devices=[]):
        target = GroupedQueryAttention(d_model=d_model, num_heads=num_heads, head_dim=head_dim,
                                       num_kv_heads=num_kv_heads, dropout=dropout, causal=causal, bias=bias)
    target = target.to(device=device, dtype=dtype)
    _fill_gqa(target, fit)
    _copy(target.out_proj.weight, fit["output_weight"])
    _copy(target.out_proj.bias, fit["output_bias"])
    return target


def _copy(parameter: torch.Tensor | None, value: torch.Tensor | None) -> None:
    if parameter is None:
        return
    if value is None:
        parameter.zero_()
    else:
        parameter.copy_(value.to(device=parameter.device, dtype=parameter.dtype))


def _build_lu_module(converted: ConvertedLU, *, d_model, num_heads, head_dim, num_base_heads,
                     dropout, causal, bias, signed_pivots, device, dtype, num_value_base_heads=None):
    cls = SignedPivotLUAttention if signed_pivots else LieGeneratedMetricAttention
    with torch.random.fork_rng(devices=[]):
        target = cls(
            d_model=d_model, num_heads=num_heads, head_dim=head_dim, num_generators=0,
            dropout=dropout, bias=bias, causal=causal, metric_mode="lu",
            num_base_heads=num_base_heads, value_transform="none",
            num_value_base_heads=num_value_base_heads,
        )
    target = target.to(device=device, dtype=dtype)
    _copy(target.q_proj.weight, converted.query_weight)
    _copy(target.q_proj.bias, converted.query_bias)
    _copy(target.k_proj.weight, converted.key_weight)
    _copy(target.k_proj.bias, None)
    _copy(target.v_proj.weight, converted.value_weight)
    _copy(target.v_proj.bias, None)
    _copy(target.out_proj.weight, converted.output_weight)
    _copy(target.out_proj.bias, converted.output_bias)
    if converted.lower is not None:
        lower_index = target._lu_lower_indices.to(converted.lower.device)
        upper_index = target._lu_upper_indices.to(converted.lower.device)
        _copy(target.lu_lower, converted.lower.flatten(-2)[..., lower_index])
        _copy(target.lu_upper, converted.upper.flatten(-2)[..., upper_index])
        _copy(target.lu_log_diag, converted.pivots.abs().log())
        if signed_pivots:
            _copy(target.lu_pivot_signs, converted.pivots.sign())
    return target


@torch.no_grad()
def convert_mha_attention(
    source: StandardMultiheadAttention,
    inputs: torch.Tensor,
    num_base_heads: int,
    *,
    signed_pivots: bool = True,
    **fit_options,
) -> tuple[LieGeneratedMetricAttention, LayerConversionReport]:
    """Convert one MHA layer, calibrated on its inputs ``[..., d_model]``."""
    if type(source) is not StandardMultiheadAttention:
        raise TypeError("conversion requires a StandardMultiheadAttention layer")
    weights = mha_head_weights(source)
    converted = fit_lu_heads(weights, inputs, num_base_heads, signed_pivots=signed_pivots, **fit_options)
    target = _build_lu_module(
        converted, d_model=source.d_model, num_heads=source.num_heads, head_dim=source.head_dim,
        num_base_heads=num_base_heads, dropout=source.dropout, causal=source.causal,
        bias=source.q_proj.bias is not None, signed_pivots=signed_pivots,
        device=source.q_proj.weight.device, dtype=source.q_proj.weight.dtype,
    )
    return target.train(source.training), converted.report


@torch.no_grad()
def convert_mha_to_gqa_attention(
    source: StandardMultiheadAttention,
    inputs: torch.Tensor,
    num_kv_heads: int,
    *,
    ridge: float = 1e-6,
    fit_device: str | torch.device | None = None,
) -> tuple[GroupedQueryAttention, dict]:
    """Activation-aware MHA to GQA reference conversion of one layer."""
    if type(source) is not StandardMultiheadAttention:
        raise TypeError("conversion requires a StandardMultiheadAttention layer")
    weights = mha_head_weights(source)
    fit = fit_gqa_heads(weights, inputs, num_kv_heads, ridge=ridge, fit_device=fit_device)
    with torch.random.fork_rng(devices=[]):
        target = GroupedQueryAttention(
            d_model=source.d_model, num_heads=source.num_heads, head_dim=source.head_dim,
            num_kv_heads=num_kv_heads, dropout=source.dropout, causal=source.causal,
            bias=source.q_proj.bias is not None,
        )
    target = target.to(device=source.q_proj.weight.device, dtype=source.q_proj.weight.dtype)
    _fill_gqa(target, fit)
    _copy(target.out_proj.weight, fit["output_weight"])
    _copy(target.out_proj.bias, fit["output_bias"])
    return target.train(source.training), fit["report"]


def _fill_gqa(target: nn.Module, fit: dict) -> None:
    _copy(target.q_proj.weight, fit["query_weight"])
    _copy(target.q_proj.bias, fit["query_bias"])
    _copy(target.k_proj.weight, fit["key_weight"])
    _copy(target.k_proj.bias, None)
    _copy(target.v_proj.weight, fit["value_weight"])
    _copy(target.v_proj.bias, None)


def _capture_inputs(module: nn.Module, run) -> torch.Tensor:
    captured = []

    def hook(_module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        captured.append(hidden.detach().reshape(-1, hidden.shape[-1]).cpu().to(torch.float64))

    handle = module.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        run()
    finally:
        handle.remove()
    return torch.cat(captured)


@torch.no_grad()
def convert_mha_model(
    model: TinyTransformerLM,
    calibration_ids: torch.Tensor,
    num_base_heads: int,
    *,
    target: str = "lu",
    sequential: bool = True,
    batch_size: int = 16,
    **kwargs,
) -> tuple[TinyTransformerLM, list[dict]]:
    """Copy an MHA TinyTransformerLM with every attention layer converted.

    ``target`` is ``"lu"`` (GT-MHA) or ``"gqa"`` (reference). With
    ``sequential=True`` each layer is calibrated on the inputs it receives
    from the already-converted earlier layers.
    """
    if type(model) is not TinyTransformerLM:
        raise TypeError("conversion requires a TinyTransformerLM")
    if target not in {"lu", "gqa"}:
        raise ValueError("target must be 'lu' or 'gqa'")
    was_training = model.training
    student = deepcopy(model).eval()
    teacher = model.eval()
    calibration_ids = calibration_ids.to(model.token_embedding.weight.device)
    reports = []
    try:
        for layer, block in enumerate(student.blocks):
            source = teacher.blocks[layer].attn
            runner = student if sequential else teacher

            def run():
                for start in range(0, calibration_ids.shape[0], batch_size):
                    runner(calibration_ids[start:start + batch_size])

            inputs = _capture_inputs(runner.blocks[layer].attn, run)
            if target == "lu":
                converted, report = convert_mha_attention(source, inputs, num_base_heads, **kwargs)
                report = report.to_dict()
            else:
                converted, report = convert_mha_to_gqa_attention(
                    source, inputs, num_base_heads, ridge=kwargs.get("ridge", 1e-6),
                    fit_device=kwargs.get("fit_device"),
                )
            block.attn = converted.eval()
            reports.append(report)
    finally:
        model.train(was_training)
    return student, reports


@torch.no_grad()
def convert_bert_mha(
    model: nn.Module,
    calibration_ids: torch.Tensor,
    num_base_heads: int,
    *,
    target: str = "lu",
    calibration_mask: torch.Tensor | None = None,
    sequential: bool = True,
    batch_size: int = 8,
    signed_pivots: bool = True,
    **fit_options,
) -> tuple[nn.Module, list[dict]]:
    """Copy a Hugging Face BERT model with every MHA self-attention converted.

    Rewrites ``attention.self`` and the ``attention.output.dense`` projection,
    which owns BERT's per-head output weights. ``target`` is ``"lu"`` or
    ``"gqa"``. Calibration ids should be unpadded or come with a mask.
    """
    if target not in {"lu", "gqa"}:
        raise ValueError("target must be 'lu' or 'gqa'")
    was_training = model.training
    student = deepcopy(model).eval()
    teacher = model.eval()
    device = next(model.parameters()).device
    calibration_ids = calibration_ids.to(device)
    if calibration_mask is None:
        calibration_mask = torch.ones_like(calibration_ids)
    calibration_mask = calibration_mask.to(device)
    reports = []
    try:
        teacher_layers, student_layers = _bert_encoder_layers(teacher), _bert_encoder_layers(student)
        for index, (source_layer, layer) in enumerate(zip(teacher_layers, student_layers)):
            runner = student if sequential else teacher
            runner_layer = _bert_encoder_layers(runner)[index]

            def run():
                for start in range(0, calibration_ids.shape[0], batch_size):
                    stop = start + batch_size
                    runner(input_ids=calibration_ids[start:stop],
                           attention_mask=calibration_mask[start:stop])

            hidden = _capture_inputs(runner_layer.attention.self, run)
            visible = calibration_mask.reshape(-1).bool().cpu()
            hidden = hidden[visible]
            source = source_layer.attention.self
            dense = layer.attention.output.dense
            weights = bert_head_weights(source, source_layer.attention.output.dense)
            parameter = next(source.parameters())
            dropout = float(getattr(source.dropout, "p", 0.0))
            heads, head_dim = source.num_attention_heads, source.attention_head_size
            if target == "lu":
                converted = fit_lu_heads(
                    weights, hidden, num_base_heads, signed_pivots=signed_pivots, **fit_options
                )
                module = _build_lu_module(
                    converted, d_model=heads * head_dim, num_heads=heads, head_dim=head_dim,
                    num_base_heads=num_base_heads, dropout=dropout, causal=False, bias=True,
                    signed_pivots=signed_pivots, device=parameter.device, dtype=parameter.dtype,
                )
                replacement = BertLUSelfAttention(module)
                output_weight, output_bias = converted.output_weight, converted.output_bias
                reports.append(converted.report.to_dict())
            else:
                fit = fit_gqa_heads(
                    weights, hidden, num_base_heads, ridge=fit_options.get("ridge", 1e-6),
                    fit_device=fit_options.get("fit_device"),
                )
                replacement = BertGqaSelfAttention(BertGqaConfig(
                    hidden_size=heads * head_dim, num_attention_heads=heads,
                    num_kv_heads=num_base_heads, attention_probs_dropout_prob=dropout,
                ))
                replacement.to(device=parameter.device, dtype=parameter.dtype)
                _fill_gqa(replacement.gqa_attention, fit)
                output_weight, output_bias = fit["output_weight"], fit["output_bias"]
                reports.append(fit["report"])
            _copy(dense.weight, output_weight)
            _copy(dense.bias, output_bias)
            layer.attention.self = replacement.eval()
    finally:
        model.train(was_training)
    return student, reports


__all__ = [
    "BertLUSelfAttention",
    "ConvertedLU",
    "HeadWeights",
    "LayerConversionReport",
    "SignedPivotLUAttention",
    "bert_head_weights",
    "convert_bert_mha",
    "convert_mha_attention",
    "convert_mha_model",
    "convert_mha_to_gqa_attention",
    "fit_collaborative_heads",
    "fit_gqa_heads",
    "fit_lu_heads",
    "group_heads",
    "mha_head_weights",
    "unpivoted_lu",
]
