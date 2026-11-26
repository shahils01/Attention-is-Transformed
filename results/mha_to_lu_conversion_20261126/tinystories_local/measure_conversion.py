"""Convert the MHA teacher to GT-MHA LU / GQA variants and measure val loss."""
import json, math, sys, time
from copy import deepcopy
from pathlib import Path
import torch
import torch.nn.functional as F
import lgma.mha_conversion as conv
from lgma.baselines import GroupedQueryAttention
from lgma.transformer import TinyTransformerLM

root = Path(sys.argv[1]); heal_steps = int(sys.argv[2]); C = int(sys.argv[3]) if len(sys.argv) > 3 else 2
only = set(sys.argv[4].split(',')) if len(sys.argv) > 4 else None
dev = "mps"
ckpt = torch.load(root / "teacher_mha.pt", map_location="cpu")
data = torch.load(root / "data/encoded.pt")
cfg = ckpt["config"]
teacher = TinyTransformerLM(**cfg); teacher.load_state_dict(ckpt["model"]); teacher.eval()
T = cfg["context_length"]
g = torch.Generator().manual_seed(123)
starts = torch.randint(0, len(data["train"]) - T - 1, (64,), generator=g)
calib = torch.stack([data["train"][s:s + T] for s in starts])
val = data["val"][: 128 * T + 1]
val_x = val[:-1].view(128, T); val_y = val[1:].view(128, T)

@torch.no_grad()
def val_loss(model):
    model = model.to(dev).eval(); total = 0.0
    for i in range(0, 128, 32):
        logits = model(val_x[i:i + 32].to(dev))
        total += F.cross_entropy(logits.flatten(0, 1).float(), val_y[i:i + 32].to(dev).flatten(), reduction="sum").item()
    model.cpu()
    return total / val_y.numel()

def mean_pool_gqa(model):
    student = deepcopy(model)
    for block in student.blocks:
        src = block.attn; d = src.head_dim; per = src.num_heads // C
        gqa = GroupedQueryAttention(src.d_model, src.num_heads, d, num_kv_heads=C, causal=src.causal)
        with torch.no_grad():
            gqa.q_proj.weight.copy_(src.q_proj.weight); gqa.out_proj.weight.copy_(src.out_proj.weight)
            for name in ("k_proj", "v_proj"):
                w = getattr(src, name).weight.view(C, per, d, -1).mean(1).reshape(C * d, -1)
                getattr(gqa, name).weight.copy_(w)
        block.attn = gqa.eval()
    return student

def heal(model, steps, seed=7, lu_lr_scale=1.0):
    if steps == 0: return model
    model = model.to(dev).train()
    lu = [p for n, p in model.named_parameters() if ".lu_" in n]
    rest = [p for n, p in model.named_parameters() if ".lu_" not in n]
    groups = [{"params": rest, "scale": 1.0}] + ([{"params": lu, "scale": lu_lr_scale}] if lu else [])
    opt = torch.optim.AdamW(groups, lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)
    gen = torch.Generator().manual_seed(seed); train = data["train"]
    for step in range(1, steps + 1):
        for p in opt.param_groups: p["lr"] = p["scale"] * 3e-4 * min(1, step / 50) * 0.5 * (1 + math.cos(math.pi * step / steps))
        i = torch.randint(0, len(train) - T - 1, (32,), generator=gen)
        x = torch.stack([train[j:j + T] for j in i]).to(dev); y = torch.stack([train[j + 1:j + T + 1] for j in i]).to(dev)
        _, loss = model(x, targets=y); opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    return model.cpu().eval()

out_json = root / f"conversion_results_c{C}.json"
results = json.loads(out_json.read_text()) if (only and out_json.exists()) else {"config": cfg, "num_base_heads": C, "heal_steps": heal_steps, "variants": {}}
def record(name, model, reports=None, convert_s=None, lu_lr_scale=1.0):
    t0 = time.time(); before = val_loss(model)
    healed = heal(model, heal_steps, lu_lr_scale=lu_lr_scale); after = val_loss(healed) if heal_steps else None
    entry = {"val_loss": before, "val_loss_healed": after, "convert_seconds": convert_s, "heal_seconds": time.time() - t0}
    if reports:
        keys = [k for k in ("qk_relative_error", "ov_relative_error", "contiguous_qk_relative_error") if k in reports[0]]
        entry["mean_" + "_".join(["layer"])] = None
        for k in keys: entry["mean_" + k] = sum(r[k] for r in reports) / len(reports)
        for k in ("heads_needing_signs", "negative_pivots"):
            if k in reports[0]: entry["total_" + k] = sum(r[k] for r in reports)
        if "max_factor_entry" in reports[0]:
            entry["max_factor_entry"] = max(r["max_factor_entry"] for r in reports)
            entry["max_metric_condition"] = max(r["max_metric_condition"] for r in reports)
        entry.pop("mean_layer")
        entry["layers"] = reports
    results["variants"][name] = entry
    print(name, {k: v for k, v in entry.items() if k != "layers"}, flush=True)
    (root / f"conversion_results_c{C}.json").write_text(json.dumps(results, indent=1))

if only is None:
    record("teacher_mha", teacher)
    for name, kwargs in [("lu_auto_groups", {}), ("lu_contiguous_groups", {"grouping": "contiguous"})]:
        t0 = time.time(); s, r = conv.convert_mha_model(teacher, calib, C, **kwargs); record(name, s, r, time.time() - t0)
    t0 = time.time(); s, r = conv.convert_mha_model(teacher, calib, C, target="gqa"); record("gqa_activation_aware", s, r, time.time() - t0)
    record("gqa_mean_pool", mean_pool_gqa(teacher))
    # Ablation: drop the activation statistics (weight-only subspaces).
    original = conv._whitening
    conv._whitening = lambda inputs, ridge: (torch.eye(inputs.shape[-1], dtype=torch.float64),) * 2
    t0 = time.time(); s, r = conv.convert_mha_model(teacher, calib, C); record("lu_auto_no_whitening", s, r, time.time() - t0)
    conv._whitening = original
    torch.manual_seed(0)
    scratch = TinyTransformerLM(**{**cfg, "attention_type": "gt_mha_lu", "num_base_heads": C})
    record("lu_from_scratch", scratch)

def lu_variant(name, lu_lr_scale=1.0, **kw):
    if only is not None and name not in only: return
    t0 = time.time(); m, r = conv.convert_mha_model(teacher, calib, C, **kw); record(name, m, r, time.time() - t0, lu_lr_scale)
lu_variant("lu_auto_cap100", max_core_condition=100.0)
lu_variant("lu_auto_cap30", max_core_condition=30.0)
lu_variant("lu_auto_cap100_lulr0.1", lu_lr_scale=0.1, max_core_condition=100.0)
lu_variant("lu_auto_lulr0.1", lu_lr_scale=0.1)
