"""Fixed-base LU GT-MHA correctness and matched FineWeb exposure/restart checks."""
import copy
import math

import pytest
import torch

import test_pretraining as protocol
from lgma.pretraining import build_pretraining_model, effective_model_manifest


def lu_config(**overrides):
    # 4 heads in 2 bases: every base has an identity anchor and one LU map.
    return protocol.tiny_model_config(attention_type="gt_mha_lu", num_base_heads=2) | overrides


def test_lu_initialization_is_deterministic_and_shares_backbone_with_mha():
    config = lu_config()
    before = torch.get_rng_state().clone()
    model = build_pretraining_model(config)
    assert torch.equal(before, torch.get_rng_state())
    duplicate = build_pretraining_model(config)
    mha = build_pretraining_model(protocol.tiny_model_config())
    mha_state = mha.state_dict()
    shared = 0
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, duplicate.state_dict()[name]), name
        if name in mha_state and tensor.shape == mha_state[name].shape:
            assert torch.equal(tensor, mha_state[name]), name
            shared += 1
    assert shared > 0
    # The LU factors are drawn from name-specific streams, so a different seed
    # changes them while the same seed reproduces them exactly.
    other = build_pretraining_model(config | {"seed": 18})
    assert not torch.equal(other.blocks[0].attn.lu_lower, model.blocks[0].attn.lu_lower)


def test_lu_initialization_statistics_follow_tinystories_recipe():
    config = protocol.tiny_model_config(attention_type="gt_mha_lu", d_model=256, n_heads=2,
                                        head_dim=128, num_base_heads=1, ffn_dim=64)
    attention = build_pretraining_model(config).blocks[0].attn
    d = attention.base_dim
    assert attention.lu_lower.shape == (1, 1, d * (d - 1) // 2)
    assert attention.lu_log_diag.shape == (1, 1, d)
    assert abs(attention.lu_lower.std().item() - 0.02 / math.sqrt(d)) < 0.1 * 0.02 / math.sqrt(d)
    assert abs(attention.lu_upper.std().item() - 0.02 / math.sqrt(d)) < 0.1 * 0.02 / math.sqrt(d)
    assert abs(attention.lu_log_diag.std().item() - 0.02) < 0.25 * 0.02
    # Base projections use the backbone's name-seeded N(0, 0.02^2) initializer.
    assert abs(attention.q_proj.weight.std().item() - 0.02) < 0.05 * 0.02
    residual = 0.02 / math.sqrt(2 * config["n_layers"])
    assert abs(attention.out_proj.weight.std().item() - residual) < 0.05 * residual


def test_lu_effective_manifest_and_parameter_count():
    config = lu_config()
    model = build_pretraining_model(config)
    mha = build_pretraining_model(protocol.tiny_model_config())
    manifest = effective_model_manifest(model, config)
    assert manifest["tied_embeddings"]
    for layer in manifest["layers"]:
        assert layer["class"] == "LieGeneratedMetricAttention"
        assert layer["metric_mode"] == "lu" and layer["value_transform"] == "none"
        assert layer["num_heads"] == 4 and layer["num_base_heads"] == 2
        assert layer["generated_heads_per_base"] == 2 and layer["base_dim"] == 8
        assert layer["lu_init_scale"] == 0.02 and layer["num_generators"] == 0
    d_model, heads, d, bases, layers = 32, 4, 8, 2, 2
    mha_attention = 4 * d_model * d_model
    lu_attention = 3 * d_model * bases * d + d_model * d_model + bases * (heads // bases - 1) * d * d
    expected = sum(p.numel() for p in mha.parameters()) - layers * (mha_attention - lu_attention)
    assert manifest["parameter_count"] == expected
    # 1.3B FineWeb-Edu model: 24 layers, width 2048, 16 heads of 128 in 4 bases.
    per_layer = 3 * 2048 * 4 * 128 + 2048 * 2048 + 4 * 3 * 128 * 128
    assert 1_315_526_656 - 24 * (4 * 2048 * 2048 - per_layer) == 1_093_752_832


@pytest.mark.parametrize("overrides,match", [
    ({"num_base_heads": 3}, "num_base_heads"),
    ({"num_base_heads": 0}, "num_base_heads"),
    ({"num_base_heads": True}, "num_base_heads"),
    ({"lu_init_scale": -0.1}, "lu_init_scale"),
    ({"lu_init_scale": float("nan")}, "lu_init_scale"),
    ({"fuse_lu_queries": 1}, "fuse_lu_queries"),
    ({"num_kv_heads": 2}, "num_kv_heads"),
])
def test_lu_rejects_invalid_settings(overrides, match):
    with pytest.raises(ValueError, match=match):
        build_pretraining_model(lu_config(**overrides))


def reference_attention(attention, x):
    """Explicit per-head GT-MHA: q_h = q_base(h) M_h, k_h = k_base(h), v_h = v_base(h)."""
    batch, length, _ = x.shape
    bases, d, per_base = attention.num_base_heads, attention.base_dim, attention.generated_heads_per_base
    q = attention.q_proj(x).reshape(batch, length, bases, d)
    k = attention.k_proj(x).reshape(batch, length, bases, d)
    v = attention.v_proj(x).reshape(batch, length, bases, d)
    lower, pivots, upper = attention.compute_lu_factors(dtype=x.dtype)
    blocked = torch.ones(length, length, dtype=torch.bool).triu(1)
    heads = []
    for head in range(attention.num_heads):
        base, slot = divmod(head, per_base)
        metric = torch.eye(d, dtype=x.dtype) if slot == 0 else (
            lower[base, slot - 1] @ torch.diag(pivots[base, slot - 1]) @ upper[base, slot - 1])
        score = (q[:, :, base] @ metric) @ k[:, :, base].transpose(-1, -2) / math.sqrt(d)
        weights = score.masked_fill(blocked, float("-inf")).softmax(-1)
        heads.append(weights @ v[:, :, base])
    return attention.out_proj(torch.cat(heads, dim=-1))


def test_lu_per_head_reference_forward_and_parameter_gradients():
    config = lu_config(lu_init_scale=0.5)  # far from identity, so every map matters
    attention = build_pretraining_model(config).blocks[0].attn.double()
    reference = copy.deepcopy(attention)
    x = torch.randn(2, 6, 32, dtype=torch.float64, requires_grad=True)
    other = x.detach().clone().requires_grad_(True)
    output = attention(x)
    expected = reference_attention(reference, other)
    torch.testing.assert_close(output, expected, rtol=1e-10, atol=1e-12)
    probe = torch.randn_like(output)
    (output * probe).sum().backward()
    (expected * probe).sum().backward()
    torch.testing.assert_close(x.grad, other.grad, rtol=1e-9, atol=1e-12)
    names = []
    for (name, actual), (_, wanted) in zip(attention.named_parameters(), reference.named_parameters()):
        assert actual.grad is not None and torch.count_nonzero(actual.grad) > 0, name
        torch.testing.assert_close(actual.grad, wanted.grad, rtol=1e-9, atol=1e-12, msg=name)
        names.append(name)
    assert {"lu_lower", "lu_upper", "lu_log_diag"} <= set(names)


def test_lu_zero_scale_makes_every_head_of_a_base_identical():
    attention = build_pretraining_model(lu_config(lu_init_scale=0.0)).blocks[0].attn
    metrics = attention.compute_metrics()
    torch.testing.assert_close(metrics, torch.eye(8).expand_as(metrics), rtol=0, atol=0)


def test_lu_causality_and_compact_cache():
    model = build_pretraining_model(lu_config())
    inputs = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    changed = inputs.clone()
    changed[:, 5:] = torch.tensor([20, 21, 22])
    with torch.no_grad():
        torch.testing.assert_close(model(inputs)[:, :5], model(changed)[:, :5], rtol=0, atol=0)
        attention = model.blocks[0].attn
        x = torch.randn(2, 8, 32)
        full = attention(x)
        prefix, cache = attention(x[:, :5], use_cache=True)
        suffix, cache = attention(x[:, 5:], past_key_value=cache, use_cache=True)
        torch.testing.assert_close(torch.cat((prefix, suffix), dim=1), full, rtol=1e-5, atol=1e-6)
        # One key and one value per base: the same cache as GQA with 2 KV heads.
        assert all(t.shape == (2, 2, 8, 8) for t in cache)


@pytest.mark.parametrize("case", [
    "test_resume_matches_uninterrupted_next_update_with_dropout_and_partial_tail",
    "test_preflight_is_bounded_and_external_stop_creates_resumable_state",
    "test_ddp_two_ranks_matches_global_batch_with_empty_final_rank",
])
def test_lu_preserves_trainer_exposure_and_restart_contract(case, tmp_path, monkeypatch):
    original = protocol.write_run_config

    def write_lu(path, *args, **kwargs):
        import json
        config = original(path, *args, **kwargs)
        config["model"].update(attention_type="gt_mha_lu", num_base_heads=1)
        path.write_text(json.dumps(config))
        return config

    monkeypatch.setattr(protocol, "write_run_config", write_lu)
    getattr(protocol, case)(tmp_path)
