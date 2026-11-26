"""BERT-Base MHA -> fixed-base LU GT-MHA conversion, measured on frozen MLM inputs.

Evaluation: the frozen WikiText-103 validation inputs (1,920 x 128 blocks, three
fixed 80/10/10 mask draws) with FP32 weights, BF16 forward and TF32 off.
Calibration and healing: the WikiText-103 test split, so validation stays held out.
"""
import argparse, json, math, time
from copy import deepcopy
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import BertForMaskedLM
import lgma.mha_conversion as conv
from lgma.bert import replace_bert_self_attention

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", required=True)
p.add_argument("--inputs", required=True)
p.add_argument("--out", required=True)
p.add_argument("--groups", type=int, default=4)
p.add_argument("--heal-steps", type=int, default=300)
p.add_argument("--heal-batch", type=int, default=32)
p.add_argument("--calibration-blocks", type=int, default=256)
p.add_argument("--variants", default="all")
args = p.parse_args()
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = "cuda"
C = args.groups
inputs = Path(args.inputs)
val = torch.load(inputs / "full_inputs.pt", weights_only=False)["mask_draws"]
test = torch.load(inputs / "test_inputs.pt", weights_only=False)["mask_draws"][0]["data"]
test_ids = torch.where(test["labels"] != -100, test["labels"], test["input_ids"])
special = torch.isin(test_ids, torch.tensor([101, 102, 0]))
calib_idx = torch.randperm(len(test_ids), generator=torch.Generator().manual_seed(0))[: args.calibration_blocks]
calib = test["input_ids"][calib_idx]  # masked, as BERT saw during pretraining
teacher = BertForMaskedLM.from_pretrained(args.checkpoint, attn_implementation="eager").to(dev).eval()
mask_id, vocab = 103, teacher.config.vocab_size

@torch.no_grad()
def evaluate(model):
    model.eval(); draws = []
    for draw in val:
        d = draw["data"]; total = correct = count = 0.0
        for i in range(0, len(d["input_ids"]), 128):
            batch = {k: v[i:i + 128].to(dev) for k, v in d.items()}
            labels = batch.pop("labels")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**batch).logits
            keep = labels != -100
            logits = logits[keep].float()
            total += F.cross_entropy(logits, labels[keep], reduction="sum").item()
            correct += (logits.argmax(-1) == labels[keep]).sum().item(); count += keep.sum().item()
        draws.append({"seed": draw["seed"], "mlm_loss": total / count, "mlm_accuracy": correct / count, "masked_tokens": int(count)})
    return {"mlm_loss": sum(x["mlm_loss"] for x in draws) / 3, "mlm_accuracy": sum(x["mlm_accuracy"] for x in draws) / 3, "draws": draws}

def mlm_mask(ids, special_mask, gen):
    x, y = ids.clone(), ids.clone()
    sel = torch.bernoulli(torch.full(ids.shape, 0.15).masked_fill(special_mask, 0.0), generator=gen).bool()
    y[~sel] = -100
    rep = torch.bernoulli(torch.full(ids.shape, 0.8), generator=gen).bool() & sel
    x[rep] = mask_id
    rnd = torch.bernoulli(torch.full(ids.shape, 0.5), generator=gen).bool() & sel & ~rep
    x[rnd] = torch.randint(vocab, ids.shape, generator=gen)[rnd]
    return x, y

def heal(model, steps, lu_lr_scale=1.0):
    model.train()
    lu = [p for n, p in model.named_parameters() if ".lu_" in n]
    rest = [p for n, p in model.named_parameters() if ".lu_" not in n]
    groups = [{"params": rest, "scale": 1.0}] + ([{"params": lu, "scale": lu_lr_scale}] if lu else [])
    opt = torch.optim.AdamW(groups, lr=1e-4, weight_decay=0.01)
    gen = torch.Generator().manual_seed(7)
    for step in range(1, steps + 1):
        for g in opt.param_groups: g["lr"] = g["scale"] * 1e-4 * min(1, step / 30) * 0.5 * (1 + math.cos(math.pi * step / steps))
        idx = torch.randint(0, len(test_ids), (args.heal_batch,), generator=gen)
        x, y = mlm_mask(test_ids[idx], special[idx], gen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=x.to(dev), attention_mask=torch.ones_like(x).to(dev), labels=y.to(dev)).loss
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    return model.eval()

out = Path(args.out)
results = json.loads(out.read_text()) if out.exists() else {
    "checkpoint": args.checkpoint, "num_base_heads": C, "heal_steps": args.heal_steps,
    "heal_batch": args.heal_batch, "calibration_blocks": len(calib),
    "evaluation": "frozen WikiText-103 validation, 1920x128, 3 fixed mask draws, FP32 weights, BF16 forward, TF32 off",
    "calibration_and_healing": "WikiText-103 test split", "gpu": torch.cuda.get_device_name(), "variants": {}}

def record(name, build, lu_lr_scale=1.0):
    if args.variants != "all" and name not in args.variants.split(","): return
    torch.cuda.synchronize(); t0 = time.time(); model, reports = build(); torch.cuda.synchronize()
    entry = {"convert_seconds": time.time() - t0, "lu_lr_scale": lu_lr_scale, **evaluate(model)}
    if args.heal_steps:
        t1 = time.time(); model = heal(model, args.heal_steps, lu_lr_scale)
        healed = evaluate(model)
        entry.update({"mlm_loss_healed": healed["mlm_loss"], "mlm_accuracy_healed": healed["mlm_accuracy"],
                      "draws_healed": healed["draws"], "heal_seconds": time.time() - t1})
    if reports and isinstance(reports[0], dict):
        for k in ("qk_relative_error", "ov_relative_error", "contiguous_qk_relative_error"):
            if k in reports[0]: entry["mean_" + k] = sum(r[k] for r in reports) / len(reports)
        for k in ("heads_needing_signs", "negative_pivots"):
            if k in reports[0]: entry["total_" + k] = sum(r[k] for r in reports)
        if "max_factor_entry" in reports[0]:
            entry["max_factor_entry"] = max(r["max_factor_entry"] for r in reports)
            entry["max_metric_condition"] = max(r["max_metric_condition"] for r in reports)
        entry["layers"] = reports
    results["variants"][name] = entry
    print(name, json.dumps({k: v for k, v in entry.items() if k not in ("layers", "draws", "draws_healed")}), flush=True)
    out.write_text(json.dumps(results, indent=1))
    del model; torch.cuda.empty_cache()

record("teacher_mha", lambda: (deepcopy(teacher), None))
record("lu_auto_groups", lambda: conv.convert_bert_mha(teacher, calib, C, fit_device=dev))
record("lu_contiguous_groups", lambda: conv.convert_bert_mha(teacher, calib, C, fit_device=dev, grouping="contiguous"))
record("gqa_activation_aware", lambda: conv.convert_bert_mha(teacher, calib, C, fit_device=dev, target="gqa"))
def mean_pool():
    m = deepcopy(teacher); replace_bert_self_attention(m, attention_type="gqa", num_kv_heads=C, initialize_from_mha=True)
    return m.eval(), None
record("gqa_mean_pool", mean_pool)
def no_whitening():
    original = conv._whitening
    conv._whitening = lambda x, ridge: (torch.eye(x.shape[-1], dtype=torch.float64, device=x.device),) * 2
    try: return conv.convert_bert_mha(teacher, calib, C, fit_device=dev)
    finally: conv._whitening = original
record("lu_auto_no_whitening", no_whitening)
record("lu_auto_cap100", lambda: conv.convert_bert_mha(teacher, calib, C, fit_device=dev, max_core_condition=100.0))
record("lu_auto_cap30", lambda: conv.convert_bert_mha(teacher, calib, C, fit_device=dev, max_core_condition=30.0))
record("lu_auto_cap100_lulr0.1", lambda: conv.convert_bert_mha(teacher, calib, C, fit_device=dev, max_core_condition=100.0), lu_lr_scale=0.1)
record("lu_auto_lulr0.1", lambda: conv.convert_bert_mha(teacher, calib, C, fit_device=dev), lu_lr_scale=0.1)
