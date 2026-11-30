#!/usr/bin/env python3
"""Head diversity of a BERT checkpoint: LU GT-MHA, or the MHA and GQA baselines for reference.

Inputs and attention metric follow the September analysis (analyze_head_diversity.py, imported here): the first
1,000 packed WikiText-103 validation sequences with the fixed validation mask, and the pairwise Jensen-Shannon
divergence between heads' attention distributions divided by ln 2 (0 = identical, 1 = disjoint).
Heads are grouped in consecutive blocks of num_heads / 4: a base for LU, a key-value group for GQA, and an
arbitrary grouping for MHA.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=("gt_mha_lu", "gqa", "mha"), required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--validation-file", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--examples", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=16)
    return p.parse_args()


def lu_parameter_stats(module):
    """Statistics of the per-head LU maps of one layer, in float64."""
    metrics = module.compute_metrics(dtype=torch.float64).cpu()
    bases, per_base, dim = module.num_base_heads, module.generated_heads_per_base, module.base_dim
    metrics = metrics.view(bases, per_base, dim, dim)
    eye = torch.eye(dim, dtype=torch.float64)
    generated = metrics[:, 1:]
    delta = generated - eye
    flat = generated.flatten(-2)
    flat_delta = delta.flatten(-2)
    cos = torch.nn.functional.cosine_similarity
    singular = torch.linalg.svdvals(generated)
    stats = {
        # ||M - I||_F / ||I||_F for each generated head.
        "relative_distance_from_identity": (delta.flatten(-2).norm(dim=-1) / math.sqrt(dim)).flatten().tolist(),
        "cosine_generated_vs_identity": cos(flat, eye.flatten().expand_as(flat), dim=-1).flatten().tolist(),
        "condition_number": (singular[..., 0] / singular[..., -1]).flatten().tolist(),
        "pivot_min": float(module.lu_log_diag.detach().double().exp().min()),
        "pivot_max": float(module.lu_log_diag.detach().double().exp().max()),
        "lower_rms": float(module.lu_lower.detach().double().pow(2).mean().sqrt()),
        "upper_rms": float(module.lu_upper.detach().double().pow(2).mean().sqrt()),
        "log_pivot_rms": float(module.lu_log_diag.detach().double().pow(2).mean().sqrt()),
    }
    if per_base > 2:
        pairs = torch.triu_indices(per_base - 1, per_base - 1, offset=1)
        stats["cosine_between_generated_maps"] = cos(flat[:, pairs[0]], flat[:, pairs[1]], dim=-1).flatten().tolist()
        stats["cosine_between_generated_deltas"] = cos(
            flat_delta[:, pairs[0]], flat_delta[:, pairs[1]], dim=-1).flatten().tolist()
    return stats


def mean(values):
    return float(sum(values) / len(values))


def main():
    args = parse_args()
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    sys.path.insert(0, str(args.source_root / "src"))
    from analyze_head_diversity import attention_jsd_matrix, build_bert_validation_inputs, pair_masks
    from lgma.bert import replace_bert_self_attention
    from safetensors.torch import load_model
    from transformers import AutoConfig, AutoModelForMaskedLM, AutoTokenizer

    torch.manual_seed(17029)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = AutoConfig.from_pretrained(args.checkpoint_dir, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint_dir, local_files_only=True)
    model = AutoModelForMaskedLM.from_config(config)
    if args.kind == "gt_mha_lu":
        replace_bert_self_attention(
            model, attention_type="gt_mha_lu", num_base_heads=4, num_generators=0, qk_base_dim=64,
            value_head_dim=64, use_sdpa=True, fuse_base_qkv=True, sdpa_gqa_mode="native",
            initialize_from_mha=False, enforce_paper_gt_mha=False)
    elif args.kind == "gqa":
        replace_bert_self_attention(model, attention_type="gqa", num_kv_heads=4, initialize_from_mha=False)
    wrappers = [layer.attention.self for layer in model.bert.encoder.layer]
    # The freshly built model has the training initialization (LU scale 0.02), a reference for how far the maps moved.
    initial = [lu_parameter_stats(w.gt_attention) for w in wrappers] if args.kind == "gt_mha_lu" else None
    load_model(model, str(args.checkpoint_dir / "model.safetensors"), strict=True)
    model = model.to(device).eval()
    trained = [lu_parameter_stats(w.gt_attention) for w in wrappers] if args.kind == "gt_mha_lu" else None

    heads = config.num_attention_heads
    groups = 4
    per_group = heads // groups
    layers = len(wrappers)
    jsd_sum = [torch.zeros(heads, heads, dtype=torch.float64) for _ in range(layers)]
    entropy_sum = [torch.zeros(heads, dtype=torch.float64) for _ in range(layers)]
    displacement_sum = [torch.zeros(heads, dtype=torch.float64) for _ in range(layers)]
    counts = [0] * layers
    forward_check = [None] * layers

    def probabilities(wrapper, x):
        batch, time, _ = x.shape
        displacement = None
        if args.kind == "gt_mha_lu":
            module = wrapper.gt_attention
            q, k, _ = module._project(x)
            scores = module.compute_scores(q, k, apply_scale=True)
            # How far each head's LU map moves the base query: ||qM - q|| / ||q||, zero for the identity head.
            moved = module._apply_metric_to_queries(q).float()
            anchor = moved.view(batch, groups, per_group, time, -1)[:, :, :1]
            relative = (moved.view(batch, groups, per_group, time, -1) - anchor).norm(dim=-1) / anchor.norm(dim=-1)
            displacement = relative.mean(dim=-1).flatten(1).sum(0)
        else:
            dim = wrapper.attention_head_size
            key_heads = wrapper.gqa_config.num_kv_heads if args.kind == "gqa" else heads
            q = wrapper.query(x).view(batch, time, heads, dim).transpose(1, 2)
            k = wrapper.key(x).view(batch, time, key_heads, dim).transpose(1, 2)
            k = k.repeat_interleave(heads // key_heads, dim=1)
            scores = q @ k.transpose(-1, -2) / math.sqrt(dim)
        return torch.softmax(scores.float(), dim=-1), displacement

    def make_hook(index):
        def hook(wrapper, hook_args, hook_kwargs):
            x = hook_args[0] if hook_args else hook_kwargs["hidden_states"]
            attn, displacement = probabilities(wrapper, x)
            if forward_check[index] is None:
                # Compare with the attention weights the module itself reports, once per layer.
                forward_check[index] = "not compared"
                inner = getattr(wrapper, "gt_attention", None) or getattr(wrapper, "gqa_attention", None)
                if inner is not None:
                    result = inner(x, attn_mask=None, need_weights=True)
                    if isinstance(result, tuple) and result[1] is not None and result[1].shape == attn.shape:
                        forward_check[index] = float((result[1].float() - attn).abs().max())
            jsd_sum[index] += attention_jsd_matrix(attn, 0).double().sum(0).cpu()
            entropy = -(attn * attn.clamp_min(1e-12).log()).sum(-1).mean(-1) / math.log(attn.shape[-1])
            entropy_sum[index] += entropy.double().sum(0).cpu()
            if displacement is not None:
                displacement_sum[index] += displacement.double().cpu()
            counts[index] += attn.shape[0]
        return hook

    handles = [w.register_forward_pre_hook(make_hook(i), with_kwargs=True) for i, w in enumerate(wrappers)]
    inputs = build_bert_validation_inputs(tokenizer, args.examples, args.validation_file)
    with torch.inference_mode():
        for start in range(0, len(inputs), args.batch_size):
            tokens = torch.tensor(inputs[start:start + args.batch_size], dtype=torch.long, device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                model.bert(input_ids=tokens, attention_mask=torch.ones_like(tokens))
    for handle in handles:
        handle.remove()

    masks = {name: mask.cpu() for name, mask in pair_masks(heads, groups, torch.device("cpu")).items()}
    position = torch.arange(heads) % per_group
    anchor_pair = masks["within_base"] & ((position[:, None] == 0) | (position[None, :] == 0))
    generated_pair = masks["within_base"] & ~anchor_pair
    by_layer = []
    for index in range(layers):
        matrix = jsd_sum[index] / counts[index]
        row = {"layer": index + 1,
               "jsd_within_group": float(matrix[masks["within_base"]].mean()),
               "jsd_across_group": float(matrix[masks["across_base"]].mean()),
               "jsd_overall": float(matrix[masks["overall"]].mean()),
               "jsd_within_first_head_vs_others": float(matrix[anchor_pair].mean()),
               "jsd_within_between_other_heads": float(matrix[generated_pair].mean()),
               "normalized_entropy": float((entropy_sum[index] / counts[index]).mean()),
               "forward_check_max_abs_difference": forward_check[index],
               "jsd_matrix": matrix.tolist()}
        if args.kind == "gt_mha_lu":
            moved = (displacement_sum[index] / counts[index]).view(groups, per_group)[:, 1:]
            row["query_displacement_generated_heads"] = float(moved.mean())
            row["lu_trained"] = trained[index]
            row["lu_at_initialization"] = initial[index]
        by_layer.append(row)
    keys = ["jsd_within_group", "jsd_across_group", "jsd_overall", "jsd_within_first_head_vs_others",
            "jsd_within_between_other_heads", "normalized_entropy"]
    summary = {key: mean([row[key] for row in by_layer]) for key in keys}
    state = args.checkpoint_dir / "trainer_state.json"
    step = json.loads(state.read_text())["global_step"] if state.is_file() else None
    report = {"label": args.label, "kind": args.kind, "checkpoint_dir": str(args.checkpoint_dir), "global_step": step,
              "examples": counts[0], "sequence_length": 128, "device": str(device), "torch": torch.__version__,
              "metric": "pairwise Jensen-Shannon divergence of attention distributions / ln 2, mean over queries and examples",
              "grouping": f"{groups} consecutive groups of {per_group} heads",
              "all_layers": summary, "by_layer": by_layer}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1) + "\n")
    print(f"== {args.label} (step {step}, {counts[0]} examples)")
    print("layer  within  across  first-vs-others  between-others  entropy" +
          ("  q-displacement  |M-I|/|I| (init)  cos(deltas)" if args.kind == "gt_mha_lu" else ""))
    for row in by_layer:
        line = (f"{row['layer']:5d}  {row['jsd_within_group']:.4f}  {row['jsd_across_group']:.4f}  "
                f"{row['jsd_within_first_head_vs_others']:15.4f}  {row['jsd_within_between_other_heads']:14.4f}  "
                f"{row['normalized_entropy']:.3f}")
        if args.kind == "gt_mha_lu":
            line += (f"  {row['query_displacement_generated_heads']:14.4f}  "
                     f"{mean(row['lu_trained']['relative_distance_from_identity']):.4f} "
                     f"({mean(row['lu_at_initialization']['relative_distance_from_identity']):.4f})  "
                     f"{mean(row['lu_trained']['cosine_between_generated_deltas']):+.3f}")
        print(line)
    print("all    " + "  ".join(f"{summary[k]:.4f}" for k in keys), flush=True)


if __name__ == "__main__":
    main()
