"""LU value maps: every non-anchor head maps its base's aggregated values by L diag(exp(s)) U."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from lgma.accounting import attention_accounting
from lgma.attention import LieGeneratedMetricAttention
from lgma.diagnostics import grouped_gradient_norms
from lgma.lu_export import export_lu_model, fold_lu_attention
from lgma.transformer import TinyTransformerLM, build_attention


def make_layer(**overrides):
    settings = {
        "d_model": 13, "num_heads": 6, "head_dim": 4, "num_base_heads": 2,
        "num_generators": 0, "metric_mode": "lu", "value_transform": "lu",
    }
    settings.update(overrides)
    return LieGeneratedMetricAttention(**settings)


def dense_lu(dim, lower_entries, upper_entries, log_diag, dtype):
    """L diag(exp(s)) U, assembled one matrix at a time from the stored triangle entries."""
    eye = torch.eye(dim, dtype=dtype)
    lower, upper = eye.clone(), eye.clone()
    lower[tuple(torch.tril_indices(dim, dim, offset=-1))] = lower_entries
    upper[tuple(torch.triu_indices(dim, dim, offset=1))] = upper_entries
    return lower @ torch.diag(log_diag.exp()) @ upper


def dense_query_maps(layer):
    dtype = layer.q_proj.weight.dtype
    maps = []
    for base in range(layer.num_base_heads):
        maps.append(torch.eye(layer.base_dim, dtype=dtype))
        for head in range(layer.generated_heads_per_base - 1):
            maps.append(dense_lu(
                layer.base_dim, layer.lu_lower[base, head], layer.lu_upper[base, head],
                layer.lu_log_diag[base, head], dtype,
            ))
    return maps


def dense_value_maps(layer):
    dtype = layer.v_proj.weight.dtype
    maps = []
    for group in range(layer.num_value_base_heads):
        maps.append(torch.eye(layer.value_dim, dtype=dtype))
        for head in range(layer.generated_value_heads_per_base - 1):
            maps.append(dense_lu(
                layer.value_dim, layer.value_lu_lower[group, head], layer.value_lu_upper[group, head],
                layer.value_lu_log_diag[group, head], dtype,
            ))
    return maps


def dense_reference(layer, x, value_maps=True):
    """Every head computed separately: softmax(x W_Q M_h (x W_K)^T / sqrt(d)) x W_V N_h, then W_O."""
    batch, length, _ = x.shape
    w_q = layer.q_proj.weight.view(layer.num_base_heads, layer.base_dim, layer.d_model)
    w_k = layer.k_proj.weight.view(layer.num_base_heads, layer.base_dim, layer.d_model)
    w_v = layer.v_proj.weight.view(layer.num_value_base_heads, layer.value_dim, layer.d_model)
    b_q = layer.q_proj.bias.split(layer.base_dim) if layer.q_proj.bias is not None else [None] * layer.num_base_heads
    b_k = layer.k_proj.bias.split(layer.base_dim) if layer.k_proj.bias is not None else [None] * layer.num_base_heads
    b_v = (layer.v_proj.bias.split(layer.value_dim) if layer.v_proj.bias is not None
           else [None] * layer.num_value_base_heads)
    query_maps, maps = dense_query_maps(layer), dense_value_maps(layer)
    future = torch.ones(length, length, dtype=torch.bool).triu(1)
    heads = []
    for head in range(layer.num_heads):
        base = head // layer.generated_heads_per_base
        group = head // layer.generated_value_heads_per_base
        query = F.linear(x, w_q[base], b_q[base])
        keys = F.linear(x, w_k[base], b_k[base])
        values = F.linear(x, w_v[group], b_v[group])
        scores = query @ query_maps[head] @ keys.transpose(-2, -1) / math.sqrt(layer.base_dim)
        if layer.causal:
            scores = scores.masked_fill(future, -torch.inf)
        aggregated = scores.softmax(-1) @ values
        heads.append(aggregated @ maps[head] if value_maps else aggregated)
    output = F.linear(torch.cat(heads, dim=-1), layer.out_proj.weight, layer.out_proj.bias)
    return output.reshape(batch, length, layer.d_model)


@torch.no_grad()
def randomize(layer, std=0.4):
    for name in ("lu_lower", "lu_upper", "lu_log_diag", "value_lu_lower", "value_lu_upper", "value_lu_log_diag"):
        getattr(layer, name).normal_(std=std)
    for projection in (layer.q_proj, layer.k_proj, layer.v_proj, layer.out_proj):
        if projection.bias is not None:
            projection.bias.normal_(std=0.2)


@pytest.mark.parametrize("fold", [False, True])
@pytest.mark.parametrize("value_groups", [2, 3])
def test_lu_value_maps_match_per_head_fp64_forward_and_gradients(fold, value_groups):
    torch.manual_seed(31)
    settings = {"causal": True, "bias": True, "num_value_base_heads": value_groups}
    layer = make_layer(
        **settings, fuse_base_qkv=True, fuse_lu_queries=False, sdpa_gqa_mode="expand",
        fold_value_transform_into_output=fold,
    ).double()
    randomize(layer)
    reference = make_layer(**settings).double()
    reference.load_state_dict(layer.state_dict())
    x = torch.randn(2, 5, 13, dtype=torch.float64, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()

    actual = layer(x)
    expected = dense_reference(reference, ref_x)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    # The value maps must change the output, or the comparison proves nothing about them.
    assert (dense_reference(reference, ref_x, value_maps=False) - expected).abs().max() > 1e-3
    # The explicit path (attention weights returned) applies the same maps.
    torch.testing.assert_close(layer(x, need_weights=True)[0], expected, rtol=1e-12, atol=1e-12)

    gradient = torch.randn_like(actual)
    actual.backward(gradient)
    expected.backward(gradient)
    torch.testing.assert_close(x.grad, ref_x.grad, rtol=1e-11, atol=1e-11)
    for (name, parameter), (ref_name, ref_parameter) in zip(layer.named_parameters(), reference.named_parameters()):
        assert name == ref_name and parameter.grad is not None
        torch.testing.assert_close(parameter.grad, ref_parameter.grad, rtol=1e-11, atol=1e-11)
    for name in ("value_lu_lower", "value_lu_upper", "value_lu_log_diag"):
        assert getattr(layer, name).grad.abs().max() > 0


def test_lu_value_maps_parameters_initialization_and_cost():
    torch.manual_seed(5)
    sizes = {"num_heads": 16, "num_base_heads": 4, "d_model": 1024, "head_dim": 64}
    layer = make_layer(**sizes)
    plain = make_layer(**sizes, value_transform="none")
    assert set(dict(layer.named_parameters())) == {
        "q_proj.weight", "k_proj.weight", "v_proj.weight", "out_proj.weight",
        "lu_lower", "lu_upper", "lu_log_diag", "value_lu_lower", "value_lu_upper", "value_lu_log_diag",
    }
    assert layer.value_lu_lower.shape == layer.value_lu_upper.shape == (4, 3, 64 * 63 // 2)
    assert layer.value_lu_log_diag.shape == (4, 3, 64)
    # Same near-identity initialization as the query factors.
    assert layer.value_lu_lower.std().item() == pytest.approx(0.02 / 8, rel=0.05)
    assert layer.value_lu_upper.std().item() == pytest.approx(0.02 / 8, rel=0.05)
    assert layer.value_lu_log_diag.std().item() == pytest.approx(0.02, rel=0.12)

    maps = layer.compute_value_transforms().double()
    assert maps.shape == (16, 64, 64)
    assert torch.equal(maps[::4], torch.eye(64, dtype=maps.dtype).expand(4, -1, -1))
    torch.testing.assert_close(maps, torch.stack(dense_value_maps(layer.double())), rtol=1e-6, atol=1e-6)
    sign, log_magnitude = torch.linalg.slogdet(maps.view(4, 4, 64, 64)[:, 1:])
    assert torch.equal(sign, torch.ones_like(sign))
    torch.testing.assert_close(log_magnitude, layer.value_lu_log_diag.double().sum(-1), rtol=1e-6, atol=1e-6)

    with_maps = attention_accounting(layer, sequence_length=512, dtype=torch.bfloat16)
    without = attention_accounting(plain, sequence_length=512, dtype=torch.bfloat16)
    assert without.total_parameters == 1_884_160
    assert with_maps.total_parameters == 1_884_160 + 12 * 64**2
    assert with_maps.lu_value_parameters == 12 * 64**2 and without.lu_value_parameters == 0
    assert with_maps.lu_metric_parameters == without.lu_metric_parameters == 12 * 64**2
    assert with_maps.kv_cache_bytes_per_token_per_layer == without.kv_cache_bytes_per_token_per_layer


def test_lu_value_maps_with_identity_factors_equal_plain_lu():
    torch.manual_seed(3)
    layer = make_layer(lu_init_scale=0.3).double()
    plain = make_layer(lu_init_scale=0.3, value_transform="none").double()
    with torch.no_grad():
        for name in ("value_lu_lower", "value_lu_upper", "value_lu_log_diag"):
            getattr(layer, name).zero_()
    plain.load_state_dict({k: v for k, v in layer.state_dict().items() if not k.startswith("value_")})
    x = torch.randn(2, 5, 13, dtype=torch.float64)
    torch.testing.assert_close(layer(x), plain(x), rtol=1e-12, atol=1e-12)


def test_lu_value_maps_keep_base_sized_cache():
    torch.manual_seed(17)
    layer = make_layer(causal=True, sdpa_gqa_mode="expand").double().eval()
    randomize(layer)
    x = torch.randn(2, 6, 13, dtype=torch.float64)
    with torch.no_grad():
        full = layer(x)
        cache, steps = None, []
        for position in range(6):
            output, cache = layer(x[:, position:position + 1], past_key_value=cache, use_cache=True)
            steps.append(output)
    torch.testing.assert_close(torch.cat(steps, dim=1), full, rtol=1e-11, atol=1e-11)
    keys, values = cache
    assert keys.shape == (2, layer.num_base_heads, 6, layer.base_dim)
    assert values.shape == (2, layer.num_value_base_heads, 6, layer.value_dim)


@torch.no_grad()
def test_lu_value_maps_fold_into_gqa_output_projection():
    torch.manual_seed(41)
    layer = make_layer(causal=True, sdpa_gqa_mode="expand").double().eval()
    randomize(layer)
    folded = fold_lu_attention(layer)
    x = torch.randn(2, 5, 13, dtype=torch.float64)
    torch.testing.assert_close(folded(x), layer(x), rtol=1e-11, atol=1e-11)

    settings = {
        "vocab_size": 19, "d_model": 16, "num_layers": 2, "num_heads": 6, "num_base_heads": 2,
        "head_dim": 4, "attention_type": "gt_mha_lu", "num_generators": 0, "metric_mode": "lu",
        "value_transform": "lu", "context_length": 8, "lu_init_scale": 0.3, "sdpa_gqa_mode": "expand",
    }
    model = TinyTransformerLM(**settings).double().eval()
    assert model.first_attention.value_transform_mode == "lu"
    tokens = torch.randint(0, 19, (2, 8))
    torch.testing.assert_close(export_lu_model(model)(tokens), model(tokens), rtol=1e-11, atol=1e-11)


def test_lu_value_map_gradients_are_reported_apart_from_query_factors():
    torch.manual_seed(2)
    layer = make_layer()
    layer(torch.randn(2, 5, 13)).square().mean().backward()
    norms = grouped_gradient_norms(layer)
    query = sum(float(getattr(layer, n).grad.pow(2).sum()) for n in ("lu_lower", "lu_upper", "lu_log_diag"))
    value = sum(float(getattr(layer, n).grad.pow(2).sum())
                for n in ("value_lu_lower", "value_lu_upper", "value_lu_log_diag"))
    assert norms["grad_norm_lu_factors"] == pytest.approx(query**0.5, rel=1e-5)
    assert norms["grad_norm_lu_value_factors"] == pytest.approx(value**0.5, rel=1e-5)
    assert "grad_norm_lu_value_factors" not in grouped_gradient_norms(make_layer(value_transform="none"))


def test_lu_value_maps_require_lu_scores_and_are_built_by_the_lu_factory():
    with pytest.raises(ValueError, match="requires LU metric mode"):
        LieGeneratedMetricAttention(d_model=8, num_heads=4, head_dim=4, num_generators=2, value_transform="lu")
    layer = build_attention("gt_mha_lu", d_model=8, num_heads=4, head_dim=4, num_base_heads=2, value_transform="lu")
    assert layer.value_transform_mode == "lu" and layer.value_lu_log_diag.shape == (2, 1, 4)
    one_head_per_group = make_layer(num_value_base_heads=6)
    assert not hasattr(one_head_per_group, "value_lu_lower")
    assert torch.equal(one_head_per_group.compute_value_transforms(), torch.eye(4).expand(6, -1, -1))
