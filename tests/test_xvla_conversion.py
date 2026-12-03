"""X-VLA attention adapters, tested on minimal stand-ins of the X-VLA modules.

The stand-ins reproduce the forward passes of X-VLA's timm-style policy
``Attention``, Florence-2's encoder attention, and DaViT's ``WindowAttention``
(including zero padding), so the tests need neither X-VLA nor its weights.
"""

import torch
from torch import nn
import torch.nn.functional as F

from lgma.xvla_conversion import (
    LUFlorenceAttention,
    LUSelfAttention,
    LUWindowAttention,
    FastLUAttention,
    apply_lu_structure,
    convert_xvla,
    export_fast,
    find_attention_sites,
)
from test_mha_conversion import _orthogonal, plant_linears

D, H, DIM = 24, 8, 3  # 8 heads of width 3; 2 bases of 4 heads each


def window_partition(x, window_size: int):
    B, H_, W, C = x.shape
    x = x.view(B, H_ // window_size, window_size, W // window_size, window_size, C)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)


def window_reverse(windows, batch_size: int, window_size: int, H_: int, W: int):
    B = batch_size
    x = windows.view(B, H_ // window_size, W // window_size, window_size, window_size, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H_, W, -1)


class Attention(nn.Module):  # X-VLA policy attention (non-fused branch)
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.attn_drop = nn.Dropout(0.1)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        attn = ((q * self.scale) @ k.transpose(-2, -1)).softmax(-1)
        return self.proj((attn @ v).transpose(1, 2).reshape(B, T, C))


class WindowAttention(nn.Module):  # DaViT spatial window attention
    def __init__(self, dim, num_heads, window_size):
        super().__init__()
        self.dim, self.window_size, self.num_heads = dim, window_size, num_heads
        self.scale = float(dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, size):
        H_, W = size
        B, L, C = x.shape
        x = x.view(B, H_, W, C)
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H_ % self.window_size) % self.window_size
        x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
        _, Hp, Wp, _ = x.shape
        x = window_partition(x, self.window_size).view(-1, self.window_size ** 2, C)
        B_, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        attn = ((q * self.scale) @ k.transpose(-2, -1)).softmax(-1)
        x = self.proj((attn @ v).transpose(1, 2).reshape(B_, N, C))
        x = window_reverse(x.view(-1, self.window_size, self.window_size, C), B, self.window_size, Hp, Wp)
        if pad_r > 0 or pad_b > 0:
            x = x[:, :H_, :W, :].contiguous()
        return x.view(B, H_ * W, C), size


class Florence2Attention(nn.Module):  # BART-style encoder self-attention
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.embed_dim, self.num_heads = embed_dim, num_heads
        self.head_dim = embed_dim // num_heads
        self.scaling = self.head_dim ** -0.5
        self.dropout, self.is_decoder = 0.1, False
        self.q_proj, self.k_proj = nn.Linear(embed_dim, embed_dim), nn.Linear(embed_dim, embed_dim)
        self.v_proj, self.out_proj = nn.Linear(embed_dim, embed_dim), nn.Linear(embed_dim, embed_dim)

    def forward(self, hidden_states, key_value_states=None, past_key_value=None,
                attention_mask=None, layer_head_mask=None, output_attentions=False):
        B, T, _ = hidden_states.shape
        shape = lambda t: t.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # noqa: E731
        q = shape(self.q_proj(hidden_states) * self.scaling)
        k, v = shape(self.k_proj(hidden_states)), shape(self.v_proj(hidden_states))
        scores = q @ k.transpose(-1, -2)
        if attention_mask is not None:
            scores = scores + attention_mask
        out = (scores.softmax(-1) @ v).transpose(1, 2).reshape(B, T, self.embed_dim)
        return self.out_proj(out), None, None


def _fused_plant(qkv: nn.Linear, proj: nn.Linear, generator):
    dim = proj.in_features
    q, k, v = (nn.Linear(dim, dim).double() for _ in range(3))
    plant_linears(q, k, v, proj, [[0, 1, 2, 3], [4, 5, 6, 7]], generator, negative=(1, 2), dim=DIM)
    with torch.no_grad():
        qkv.weight.copy_(torch.cat([q.weight, k.weight, v.weight]))
        qkv.bias.copy_(torch.cat([q.bias, k.bias, v.bias]))


class TinyXVLA(nn.Module):
    """Module tree with X-VLA's attention paths: vision, text encoder, policy."""

    def __init__(self, generator):
        super().__init__()
        self.vlm = nn.Module()
        self.vlm.vision_tower = nn.Module()
        self.vlm.vision_tower.window_attn = WindowAttention(D, H, window_size=3)
        lm = nn.Module()
        lm.model = nn.Module()
        lm.model.encoder = nn.Module()
        lm.model.encoder.layers = nn.ModuleList([nn.Module()])
        lm.model.encoder.layers[0].self_attn = Florence2Attention(D, H)
        self.vlm.language_model = lm
        self.transformer = nn.Module()
        self.transformer.blocks = nn.ModuleList([nn.Module()])
        self.transformer.blocks[0].attn = Attention(D, H)
        self.double().eval()
        window = self.vlm.vision_tower.window_attn
        _fused_plant(window.qkv, window.proj, generator)
        text = lm.model.encoder.layers[0].self_attn
        plant_linears(text.q_proj, text.k_proj, text.v_proj, text.out_proj,
                      [[0, 1, 2, 3], [4, 5, 6, 7]], generator, dim=DIM)
        policy = self.transformer.blocks[0].attn
        _fused_plant(policy.qkv, policy.proj, generator)

    def vlm_forward(self, image, text, mask):
        vision, _ = self.vlm.vision_tower.window_attn(image, (5, 4))
        encoded, _, _ = self.vlm.language_model.model.encoder.layers[0].self_attn(
            hidden_states=torch.cat([vision, text], 1), attention_mask=mask)
        return encoded

    def forward(self, image, text, mask):
        return self.transformer.blocks[0].attn(self.vlm_forward(image, text, mask))


def _batch(generator, batch=6):
    image = torch.randn(batch, 20, D, generator=generator, dtype=torch.float64)
    text = torch.randn(batch, 7, D, generator=generator, dtype=torch.float64)
    mask = torch.zeros(batch, 1, 27, 27, dtype=torch.float64)
    mask[0, ..., -2:] = torch.finfo(torch.float64).min
    return image, text, mask


def test_sites_are_found_in_dataflow_order():
    model = TinyXVLA(torch.Generator().manual_seed(0))
    sites = find_attention_sites(model)
    assert [s.kind for s in sites] == ["vision", "text", "policy"]
    assert [s.num_base_heads for s in sites] == [2, 2, 2]
    assert sites[0].window_size == 3


def test_planted_xvla_converts_exactly_and_round_trips():
    generator = torch.Generator().manual_seed(1)
    model = TinyXVLA(generator)
    batches = [_batch(generator) for _ in range(4)]
    probe = _batch(generator, batch=3)
    with torch.no_grad():
        expected = model(*probe)

    def run_vlm(m):
        for b in batches:
            m.vlm_forward(*b)

    def run_full(m):
        for b in batches:
            m(*b)

    converted, sites, reports = convert_xvla(
        model, run_vlm, run_full, max_core_condition=None, log=lambda _: None,
    )
    assert isinstance(converted.vlm.vision_tower.window_attn, LUWindowAttention)
    assert isinstance(converted.vlm.language_model.model.encoder.layers[0].self_attn, LUFlorenceAttention)
    assert isinstance(converted.transformer.blocks[0].attn, LUSelfAttention)
    assert all(r["qk_relative_error"] < 1e-6 and r["ov_relative_error"] < 1e-6 for r in reports)
    assert reports[0]["heads_needing_signs"] >= 1
    with torch.no_grad():
        actual = converted(*probe)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

    fresh = apply_lu_structure(TinyXVLA(torch.Generator().manual_seed(2)), sites)
    fresh.load_state_dict(converted.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(fresh.eval()(*probe), actual)


def test_fast_inference_form_matches_converted_model():
    generator = torch.Generator().manual_seed(3)
    model = TinyXVLA(generator)
    batches = [_batch(generator) for _ in range(3)]
    probe = _batch(generator, batch=3)

    def run_vlm(m):
        for b in batches:
            m.vlm_forward(*b)

    def run_full(m):
        for b in batches:
            m(*b)

    # Random (unplanted) heads with the default condition cap, as in practice.
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.3, generator=generator)
    converted, _, _ = convert_xvla(model, run_vlm, run_full, log=lambda _: None)
    import copy
    with torch.no_grad():
        expected = converted(*probe)
        for fold, repeat in [(False, True), (False, False), (True, True), (True, False)]:
            fast = export_fast(copy.deepcopy(converted), fold_queries=fold, kv_repeat=repeat)
            assert isinstance(fast.transformer.blocks[0].attn.lu, FastLUAttention)
            torch.testing.assert_close(fast(*probe), expected, rtol=1e-9, atol=1e-9)


def test_heads_per_base_is_capped_at_the_layer_head_count():
    model = TinyXVLA(torch.Generator().manual_seed(4))
    assert [s.num_base_heads for s in find_attention_sites(model, heads_per_base=8)] == [1, 1, 1]
    assert [s.num_base_heads for s in find_attention_sites(model, heads_per_base=16)] == [1, 1, 1]
    assert [s.num_base_heads for s in find_attention_sites(model, heads_per_base=2)] == [4, 4, 4]


def _run_fns(batches):
    def run_vlm(m):
        for b in batches:
            m.vlm_forward(*b)

    def run_full(m):
        for b in batches:
            m(*b)

    return run_vlm, run_full


def test_gqa_target_is_exact_for_grouped_structure_and_round_trips():
    from lgma.baselines import GroupedQueryAttention
    generator = torch.Generator().manual_seed(7)
    model = TinyXVLA(generator)  # planted keys/values are shared per contiguous group
    batches = [_batch(generator) for _ in range(4)]
    probe = _batch(generator, batch=3)
    with torch.no_grad():
        expected = model(*probe)
    converted, sites, reports = convert_xvla(model, *_run_fns(batches), target="gqa", log=lambda _: None)
    assert all(s["target"] == "gqa" for s in sites)
    assert isinstance(converted.transformer.blocks[0].attn.lu, GroupedQueryAttention)
    assert all(r["qk_relative_error"] < 1e-6 and r["ov_relative_error"] < 1e-6 for r in reports)
    with torch.no_grad():
        actual = converted(*probe)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    fresh = apply_lu_structure(TinyXVLA(torch.Generator().manual_seed(8)), sites)
    fresh.load_state_dict(converted.state_dict())
    export_fast(fresh)  # skips non-LU layers
    with torch.no_grad():
        torch.testing.assert_close(fresh.eval()(*probe), actual)


@torch.no_grad()
def _plant_collaborative(q_proj, k_proj, generator, rank, dim=DIM):
    """Heads whose bilinear forms share a rank-`rank` CP structure U diag(m_h) V^T."""
    width = q_proj.in_features
    heads = q_proj.out_features // dim
    u = torch.randn(width, rank, generator=generator, dtype=torch.float64)
    v = torch.randn(width, rank, generator=generator, dtype=torch.float64)
    for h in range(heads):
        support = torch.randperm(rank, generator=generator)[:dim]
        m = torch.randn(dim, generator=generator, dtype=torch.float64) + 1.5
        basis = _orthogonal(dim, generator)
        rows = slice(h * dim, (h + 1) * dim)
        q_proj.weight[rows] = (u[:, support] * m @ basis).T
        k_proj.weight[rows] = (v[:, support] @ basis).T
        if q_proj.bias is not None:
            q_proj.bias[rows] = 0.0
            k_proj.bias[rows] = torch.randn(dim, generator=generator, dtype=torch.float64)


def test_collaborative_fit_recovers_planted_cp_structure():
    from lgma.baselines import StandardMultiheadAttention
    from lgma.mha_conversion import _build_collaborative_module, fit_collaborative_heads, mha_head_weights
    generator = torch.Generator().manual_seed(11)
    rank = 2 * DIM
    mha = StandardMultiheadAttention(D, H, DIM, bias=True).double().eval()
    _plant_collaborative(mha.q_proj, mha.k_proj, generator, rank)
    calibration = _batch(generator, batch=16)[0].reshape(-1, D)
    fit = fit_collaborative_heads(mha_head_weights(mha), calibration, rank, iters=2000, tol=1e-14)
    assert fit["report"]["qk_relative_error"] < 1e-5, fit["report"]
    module = _build_collaborative_module(fit, d_model=D, num_heads=H, head_dim=DIM, rank=rank,
                                         dropout=0.0, causal=False, bias=True,
                                         device="cpu", dtype=torch.float64).eval()
    x = _batch(generator, batch=3)[0]
    with torch.no_grad():
        torch.testing.assert_close(module(x), mha(x), rtol=1e-4, atol=1e-4)


def test_collaborative_target_converts_and_round_trips():
    from lgma.baselines import CollaborativeAttention
    generator = torch.Generator().manual_seed(12)
    model = TinyXVLA(generator)
    batches = [_batch(generator) for _ in range(3)]
    probe = _batch(generator, batch=2)
    converted, sites, reports = convert_xvla(model, *_run_fns(batches), target="collaborative",
                                             log=lambda _: None)
    assert [s["rank"] for s in sites] == [2 * DIM] * 3
    assert isinstance(converted.transformer.blocks[0].attn.lu, CollaborativeAttention)
    assert all(0 <= r["qk_relative_error"] < 1 for r in reports)
    with torch.no_grad():
        actual = converted(*probe)
    fresh = apply_lu_structure(TinyXVLA(torch.Generator().manual_seed(13)), sites)
    fresh.load_state_dict(converted.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(fresh.eval()(*probe), actual)


def _replant_values(model, generator, pairs=None):
    """Replace every site's value projections: independent per head, or shared within ``pairs``."""
    rand = lambda *shape: torch.randn(*shape, generator=generator, dtype=torch.float64)  # noqa: E731
    window = model.vlm.vision_tower.window_attn
    text = model.vlm.language_model.model.encoder.layers[0].self_attn
    policy = model.transformer.blocks[0].attn
    with torch.no_grad():
        for weight in (window.qkv.weight[2 * D:], text.v_proj.weight, policy.qkv.weight[2 * D:]):
            groups = pairs if pairs is not None else [[h] for h in range(H)]
            for members in groups:
                shared = rand(D, DIM)
                for h in members:
                    mix = rand(DIM, DIM) if pairs is not None else torch.eye(DIM, dtype=torch.float64)
                    weight[h * DIM:(h + 1) * DIM] = (shared @ mix).T


def test_separate_value_groups_are_exact_for_planted_values_and_round_trip():
    import copy
    for value_heads, pairs in [(1, None), (2, [[0, 2], [1, 3], [4, 7], [5, 6]])]:
        generator = torch.Generator().manual_seed(11)
        model = TinyXVLA(generator)
        _replant_values(model, generator, pairs)
        run_vlm, run_full = _run_fns([_batch(generator) for _ in range(4)])
        probe = _batch(generator, batch=3)
        with torch.no_grad():
            expected = model(*probe)

        # One value projection per base cannot represent these values.
        _, _, shared = convert_xvla(copy.deepcopy(model), run_vlm, run_full,
                                    max_core_condition=None, log=lambda _: None)
        assert min(r["ov_relative_error"] for r in shared) > 1e-2

        converted, sites, reports = convert_xvla(
            model, run_vlm, run_full, value_heads_per_base=value_heads,
            max_core_condition=None, log=lambda _: None,
        )
        assert [s["num_value_base_heads"] for s in sites] == [H // value_heads] * 3
        assert all(r["qk_relative_error"] < 1e-6 and r["ov_relative_error"] < 1e-6 for r in reports)
        lu = converted.transformer.blocks[0].attn.lu
        assert lu.v_proj.out_features == H // value_heads * DIM
        with torch.no_grad():
            actual = converted(*probe)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

        fresh = apply_lu_structure(TinyXVLA(torch.Generator().manual_seed(2)), sites)
        fresh.load_state_dict(converted.state_dict())
        with torch.no_grad():
            torch.testing.assert_close(fresh.eval()(*probe), actual)
            for fold, repeat in [(False, True), (False, False), (True, True), (True, False)]:
                fast = export_fast(copy.deepcopy(converted), fold_queries=fold, kv_repeat=repeat)
                torch.testing.assert_close(fast(*probe), actual, rtol=1e-9, atol=1e-9)


def test_value_groups_must_nest_in_the_bases():
    model = TinyXVLA(torch.Generator().manual_seed(4))
    assert [s.num_value_base_heads for s in find_attention_sites(model, value_heads_per_base=4)] == [None] * 3
    assert [s.num_value_base_heads for s in find_attention_sites(model, value_heads_per_base=2)] == [4] * 3
    for bad in ({"value_heads_per_base": 3}, {"target": "gqa", "value_heads_per_base": 2}):
        try:
            find_attention_sites(model, **bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")
