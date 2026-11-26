import pytest
import torch

from lgma.baselines import StandardMultiheadAttention
from lgma.lu_export import export_lu_model
from lgma.mha_conversion import (
    BertLUSelfAttention,
    convert_bert_mha,
    SignedPivotLUAttention,
    convert_mha_attention,
    convert_mha_model,
    convert_mha_to_gqa_attention,
    unpivoted_lu,
)
from lgma.transformer import TinyTransformerLM

D, H, DIM, C = 24, 6, 4, 2


def _orthogonal(dim, generator):
    return torch.linalg.qr(torch.randn(dim, dim, generator=generator, dtype=torch.float64))[0]


@torch.no_grad()
def plant_linears(q_proj, k_proj, v_proj, out_proj, groups, generator, negative=None, dim=DIM):
    """Give MHA projections exact GT-MHA structure hidden by per-head basis changes.

    Query biases follow the shared base (``b_c M_h R_h``); key, value and output
    biases are arbitrary, since conversion handles them exactly.
    """
    width = q_proj.in_features
    rand = lambda *shape: torch.randn(*shape, generator=generator, dtype=torch.float64)  # noqa: E731
    for c, members in enumerate(groups):
        wq, wk, wv, bq = rand(width, dim), rand(width, dim), rand(width, dim), rand(dim)
        for i, h in enumerate(members):
            metric = torch.eye(dim, dtype=torch.float64)
            if i:
                metric = metric + 0.3 * rand(dim, dim)
            if negative == (c, i):
                metric = metric @ torch.diag(torch.tensor([-1.0] + [1.0] * (dim - 1), dtype=torch.float64))
            basis = _orthogonal(dim, generator)
            rows = slice(h * dim, (h + 1) * dim)
            q_proj.weight[rows] = (wq @ metric @ basis).T.to(q_proj.weight.dtype)
            k_proj.weight[rows] = (wk @ basis).T.to(k_proj.weight.dtype)
            mixing = torch.eye(dim, dtype=torch.float64) + 0.5 * rand(dim, dim)
            v_proj.weight[rows] = (wv @ mixing).T.to(v_proj.weight.dtype)
            out_proj.weight[:, rows] = rand(dim, out_proj.out_features).T.to(out_proj.weight.dtype)
            if q_proj.bias is not None:
                q_proj.bias[rows] = (bq @ metric @ basis).to(q_proj.bias.dtype)
                k_proj.bias[rows] = rand(dim).to(k_proj.bias.dtype)
                v_proj.bias[rows] = rand(dim).to(v_proj.bias.dtype)
    if out_proj.bias is not None:
        out_proj.bias.copy_(rand(out_proj.out_features).to(out_proj.bias.dtype))


def plant_gt_structure(mha, groups, generator, negative=None):
    plant_linears(mha.q_proj, mha.k_proj, mha.v_proj, mha.out_proj, groups, generator, negative)


def _inputs(generator, *shape):
    mix = torch.eye(D, dtype=torch.float64) + 0.3 * torch.randn(D, D, generator=generator, dtype=torch.float64)
    return torch.randn(*shape, D, generator=generator, dtype=torch.float64) @ mix


def _structured_layer(seed=0, negative=None, bias=False):
    generator = torch.Generator().manual_seed(seed)
    mha = StandardMultiheadAttention(D, H, DIM, causal=True, bias=bias).double().eval()
    planted = [[0, 3, 5], [1, 2, 4]]
    plant_gt_structure(mha, planted, generator, negative=negative)
    return mha, planted, generator


def test_unpivoted_lu_reconstructs():
    matrices = torch.eye(5, dtype=torch.float64) + 0.4 * torch.randn(3, 5, 5, dtype=torch.float64)
    lower, pivots, upper = unpivoted_lu(matrices)
    assert torch.allclose(lower.triu(1), torch.zeros_like(lower))
    assert torch.allclose(upper.tril(-1), torch.zeros_like(upper))
    torch.testing.assert_close((lower * pivots[..., None, :]) @ upper, matrices)


@pytest.mark.parametrize("signed, bias", [(True, False), (False, False), (True, True)])
def test_planted_structure_is_recovered_exactly(signed, bias):
    mha, planted, generator = _structured_layer(bias=bias)
    converted, report = convert_mha_attention(
        mha, _inputs(generator, 512), C, signed_pivots=signed,
    )
    assert isinstance(converted, SignedPivotLUAttention) == signed
    assert sorted(report.groups) == sorted(planted)
    assert report.qk_relative_error < 1e-6 and report.ov_relative_error < 1e-6
    assert report.contiguous_qk_relative_error > 0.1
    x = _inputs(generator, 2, 9)
    with torch.no_grad():
        expected, actual = mha(x), converted.eval()(x)
    torch.testing.assert_close(actual, expected, rtol=1e-7, atol=1e-7)


def test_negative_determinant_head_needs_signed_pivots():
    mha, _, generator = _structured_layer(seed=1, negative=(1, 2))
    calibration = _inputs(generator, 512)
    with pytest.raises(ValueError, match="negative pivots"):
        convert_mha_attention(mha, calibration, C, signed_pivots=False)
    converted, report = convert_mha_attention(mha, calibration, C)
    assert report.heads_needing_signs >= 1
    assert (converted.lu_pivot_signs < 0).any()
    x = _inputs(generator, 2, 9)
    with torch.no_grad():
        torch.testing.assert_close(converted.eval()(x), mha(x), rtol=1e-7, atol=1e-7)


def test_gqa_reference_bounds_lu_error_for_same_groups():
    torch.manual_seed(3)
    mha = StandardMultiheadAttention(D, H, DIM, causal=True).double().eval()
    calibration = _inputs(torch.Generator().manual_seed(4), 512)
    _, lu = convert_mha_attention(mha, calibration, C, grouping="contiguous")
    gqa, reference = convert_mha_to_gqa_attention(mha, calibration, C)
    assert reference["qk_relative_error"] <= lu.qk_relative_error + 1e-9
    assert reference["ov_relative_error"] == pytest.approx(lu.ov_relative_error)
    assert gqa.num_kv_heads == C


def test_model_conversion_is_exact_exports_and_round_trips():
    generator = torch.Generator().manual_seed(5)
    model = TinyTransformerLM(
        vocab_size=17, d_model=D, num_layers=2, num_heads=H, head_dim=DIM,
        attention_type="mha", context_length=16,
    ).double().eval()
    for layer, block in enumerate(model.blocks):
        plant_gt_structure(block.attn, [[0, 1, 2], [3, 4, 5]], generator, negative=(0, 1) if layer else None)
    calibration = torch.randint(0, 17, (32, 16), generator=generator)
    student, reports = convert_mha_model(model, calibration, C)
    assert all(isinstance(block.attn, SignedPivotLUAttention) for block in student.blocks)
    assert reports[1]["heads_needing_signs"] >= 1
    ids = torch.randint(0, 17, (3, 12), generator=generator)
    with torch.no_grad():
        teacher_logits, student_logits = model(ids), student(ids)
        torch.testing.assert_close(student_logits, teacher_logits, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(export_lu_model(student)(ids), teacher_logits, rtol=1e-6, atol=1e-6)

    clone = TinyTransformerLM(
        vocab_size=17, d_model=D, num_layers=2, num_heads=H, head_dim=DIM,
        attention_type="mha", context_length=16,
    ).double()
    for block, source in zip(clone.blocks, student.blocks):
        block.attn = SignedPivotLUAttention(
            d_model=D, num_heads=H, head_dim=DIM, num_generators=0, causal=True,
            metric_mode="lu", num_base_heads=C,
        ).double()
    clone.load_state_dict(student.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(clone.eval()(ids), student_logits)

    gqa_student, gqa_reports = convert_mha_model(model, calibration, C, target="gqa")
    assert len(gqa_reports) == 2 and gqa_student.blocks[0].attn.num_kv_heads == C


def test_signed_module_trains_and_keeps_signs_frozen():
    mha, _, generator = _structured_layer(seed=1, negative=(1, 2))
    converted, _ = convert_mha_attention(mha, _inputs(generator, 256), C)
    converted.train()
    signs = converted.lu_pivot_signs.clone()
    converted(_inputs(generator, 2, 5)).square().sum().backward()
    assert converted.lu_log_diag.grad.abs().sum() > 0
    assert "lu_pivot_signs" not in dict(converted.named_parameters())
    assert torch.equal(converted.lu_pivot_signs, signs)


def test_bert_conversion_is_exact_for_planted_structure():
    transformers = pytest.importorskip("transformers")
    config = transformers.BertConfig(
        vocab_size=40, hidden_size=D, num_hidden_layers=2, num_attention_heads=H,
        intermediate_size=48, max_position_embeddings=32, attn_implementation="eager",
    )
    torch.manual_seed(0)
    model = transformers.BertForMaskedLM(config).double().eval()
    generator = torch.Generator().manual_seed(9)
    for index, layer in enumerate(model.bert.encoder.layer):
        attention = layer.attention
        plant_linears(
            attention.self.query, attention.self.key, attention.self.value,
            attention.output.dense, [[0, 2, 4], [1, 3, 5]], generator,
            negative=(1, 1) if index else None,
        )
    calibration = torch.randint(0, 40, (24, 16), generator=generator)
    ids = torch.randint(0, 40, (3, 12), generator=generator)
    mask = torch.ones_like(ids)
    mask[1, -3:] = 0
    with torch.no_grad():
        expected = model(input_ids=ids, attention_mask=mask).logits
    for target in ("lu", "gqa"):
        student, reports = convert_bert_mha(model, calibration, C, target=target)
        with torch.no_grad():
            actual = student(input_ids=ids, attention_mask=mask).logits
        if target == "lu":
            assert sorted(reports[0]["groups"]) == [[0, 2, 4], [1, 3, 5]]
            assert reports[1]["heads_needing_signs"] >= 1
            assert all(isinstance(l.attention.self, BertLUSelfAttention) for l in student.bert.encoder.layer)
            torch.testing.assert_close(actual[mask.bool()], expected[mask.bool()], rtol=1e-6, atol=1e-6)
        else:
            # GQA keeps contiguous groups, which do not match the planted ones.
            assert reports[0]["qk_relative_error"] > 0.01
    assert model.bert.encoder.layer[0].attention.self.__class__.__name__ == "BertSelfAttention"


def test_condition_cap_bounds_metrics_and_reports_its_error():
    torch.manual_seed(11)
    mha = StandardMultiheadAttention(D, H, DIM, causal=True).double().eval()
    with torch.no_grad():
        mha.q_proj.weight[:DIM] *= torch.logspace(0, -4, DIM, dtype=torch.float64)[:, None]
    calibration = _inputs(torch.Generator().manual_seed(12), 512)
    _, exact = convert_mha_attention(mha, calibration, C, grouping="contiguous")
    capped, report = convert_mha_attention(
        mha, calibration, C, grouping="contiguous", max_core_condition=10.0,
    )
    assert report.max_metric_condition <= 100.0 * (1 + 1e-6) < exact.max_metric_condition
    assert exact.qk_relative_error <= report.qk_relative_error < exact.qk_relative_error + 0.1
    metrics = capped.compute_metrics(dtype=torch.float64)
    assert float(torch.linalg.cond(metrics).max()) <= 100.0 * (1 + 1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA float64")
def test_cuda_fit_matches_cpu_fit():
    mha, _, generator = _structured_layer(seed=2, bias=True)
    calibration = _inputs(generator, 512)
    cpu, cpu_report = convert_mha_attention(mha, calibration, C)
    gpu, gpu_report = convert_mha_attention(mha, calibration, C, fit_device="cuda")
    assert cpu_report.groups == gpu_report.groups
    x = _inputs(generator, 2, 9)
    with torch.no_grad():
        torch.testing.assert_close(gpu.eval()(x), cpu.eval()(x), rtol=1e-7, atol=1e-7)
