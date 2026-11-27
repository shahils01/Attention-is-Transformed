"""How well do DaViT channel-attention groups share projection subspaces?

For each ChannelAttention block of X-VLA-Libero, groups g own channel slices of
width c of the fused qkv projection. With the token second moment
Sigma = E[x~ x~^T] (x~ = [x, 1] carries the bias), the whitened per-group
weights q_g = Sigma^(1/2) W~_q^g ([C+1] x c) satisfy E||Q_g||^2 = ||q_g||_F^2.
Sharing a base projection across a bucket of k groups means each q_g lies in
one c-dimensional subspace U. We report, per side (Q, K, V), the fraction of
projection-output energy a shared top-c subspace loses, and the relative error
of the expected channel-score matrix S_g = q_g^T k_g once both sides are
projected. DaViT window attention (heads of width 32) is measured identically
as a reference, since its 4-head buckets were converted and healed.
"""
import argparse, json, os, sys
from pathlib import Path
WORK = Path(os.environ.get("XVLA_LU_ROOT", "/scratch/shahils/xvla_lu"))
for p in (WORK / "X-VLA", WORK / "lgma" / "src", WORK / "scripts"):
    sys.path.insert(0, str(p))
import torch
from serve import load_model
from convert import load_records, batches

dev = "cuda"


def whitening(rows):
    x = rows.to(dev, torch.float64)
    x = torch.cat([x, x.new_ones(x.shape[0], 1)], 1)  # bias column
    sigma = x.T @ x / x.shape[0]
    vals, vecs = torch.linalg.eigh(sigma)
    vals = vals.clamp_min(vals.max() * 1e-12)
    return (vecs * vals.sqrt()) @ vecs.T


def group_weights(linear, rows, parts, groups):
    """[3][groups] whitened weights, each [C+1, c], from a fused qkv Linear."""
    C = linear.in_features
    W = torch.cat([linear.weight.detach().to(dev, torch.float64),
                   linear.bias.detach().to(dev, torch.float64)[:, None]], 1)  # [3C, C+1]
    S = whitening(rows)
    c = C // groups
    out = []
    for part in range(parts):
        block = W[part * C:(part + 1) * C]           # [C, C+1]
        out.append([S @ block[g * c:(g + 1) * c].T for g in range(groups)])
    return out, c


def share(mats, width):
    """Top-width shared subspace of a list of [D, width] matrices; energy lost and projector."""
    stack = torch.cat(mats, 1)
    u, s, _ = torch.linalg.svd(stack, full_matrices=False)
    u = u[:, :width]
    lost = 1 - float((s[:width] ** 2).sum() / (s ** 2).sum())
    return u, max(lost, 0.0)


def measure(qkv_groups, width, bucket):
    q, k, v = qkv_groups
    G = len(q)
    res = {"q_energy_lost": [], "k_energy_lost": [], "v_energy_lost": [], "score_rel_error": []}
    for start in range(0, G, bucket):
        idx = range(start, min(G, start + bucket))
        uq, lq = share([q[g] for g in idx], width)
        uk, lk = share([k[g] for g in idx], width)
        _, lv = share([v[g] for g in idx], width)
        num = den = 0.0
        for g in idx:
            s_true = q[g].T @ k[g]
            s_shared = (uq.T @ q[g]).T @ (uq.T @ uk) @ (uk.T @ k[g])
            num += float((s_true - s_shared).square().sum()); den += float(s_true.square().sum())
        res["q_energy_lost"].append(lq); res["k_energy_lost"].append(lk); res["v_energy_lost"].append(lv)
        res["score_rel_error"].append((num / den) ** 0.5)
    return {key: sum(vals) / len(vals) for key, vals in res.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--calibration", type=int, default=128)
    p.add_argument("--max_rows", type=int, default=262144)
    args = p.parse_args()
    records = load_records(WORK / "records" / "baseline")[: args.calibration]
    model = load_model(str(WORK / "checkpoints" / "X-VLA-Libero")).eval()
    targets = [(n, m) for n, m in model.named_modules() if type(m).__name__ in ("ChannelAttention", "WindowAttention")]
    captured = {n: [] for n, _ in targets}
    gen = torch.Generator().manual_seed(0)

    def hook(name):
        def fn(_m, inputs):
            x = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
            keep = torch.randperm(x.shape[0], generator=gen)[: max(1, args.max_rows // 8)].to(x.device)
            captured[name].append(x[keep].float().cpu())
        return fn

    handles = [m.register_forward_pre_hook(hook(n)) for n, m in targets]
    with torch.no_grad():
        for b in batches(records, 16):
            model.forward_vlm(b["input_ids"], b["image_input"].float(), b["image_mask"])
    for h in handles:
        h.remove()

    results = []
    for name, module in targets:
        rows = torch.cat(captured[name])[: args.max_rows]
        kind = "channel" if type(module).__name__ == "ChannelAttention" else "window"
        groups = module.groups if kind == "channel" else module.num_heads
        qkv, width = group_weights(module.qkv, rows, 3, groups)
        entry = {"module": name, "kind": kind, "dim": module.qkv.in_features, "groups_or_heads": groups,
                 "width": width, "tokens": int(rows.shape[0]),
                 "attention_params": sum(t.numel() for t in module.parameters())}
        for bucket in (2, 4, 8):
            if groups % bucket == 0:
                entry[f"bucket{bucket}"] = measure(qkv, width, bucket)
        results.append(entry)
        b4 = entry.get("bucket4", {})
        print(f"{kind:7s} C={entry['dim']:5d} g={groups:3d} | bucket4 lost q {b4.get('q_energy_lost', 0):.3f} "
              f"k {b4.get('k_energy_lost', 0):.3f} v {b4.get('v_energy_lost', 0):.3f} score {b4.get('score_rel_error', 0):.3f} "
              f"| {name}", flush=True)
    Path(args.out).write_text(json.dumps(results, indent=1))
    print("CHANNEL MEASURE DONE", flush=True)


if __name__ == "__main__":
    main()
