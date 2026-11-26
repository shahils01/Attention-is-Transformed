"""Parameter counts and batch-1 action-generation latency: original vs LU X-VLA."""
import argparse, json, os, sys, time
from pathlib import Path

WORK = Path(os.environ.get("XVLA_LU_ROOT", "/scratch/shahils/xvla_lu"))
for p in (WORK / "X-VLA", WORK / "lgma" / "src", WORK / "scripts"):
    sys.path.insert(0, str(p))

import torch
from serve import load_model
from convert import load_records, KEYS


def count(model, sites):
    total = sum(p.numel() for p in model.parameters())
    by_kind = {}
    for site in sites:
        n = sum(p.numel() for p in model.get_submodule(site["path"]).parameters())
        by_kind[site["kind"]] = by_kind.get(site["kind"], 0) + n
    return {"total": total, "attention_by_kind": by_kind, "attention": sum(by_kind.values())}


@torch.no_grad()
def latency(model, batch, dtype, repeats):
    ctx = torch.autocast("cuda", dtype=dtype) if dtype is not None else torch.autocast("cuda", enabled=False)
    with ctx:
        for _ in range(5):
            model.generate_actions(**batch, steps=10)
        torch.cuda.synchronize()
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            model.generate_actions(**batch, steps=10)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
    times.sort()
    return {"median_ms": 1e3 * times[len(times) // 2], "p10_ms": 1e3 * times[len(times) // 10],
            "p90_ms": 1e3 * times[9 * len(times) // 10]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--converted", required=True)
    p.add_argument("--record_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--repeats", type=int, default=50)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    records = load_records(Path(args.record_dir))[:8]
    def make(n):
        batch = {k: torch.cat([r[k] for r in records[:n]]).cuda() for k in KEYS}
        batch["image_input"] = batch["image_input"].float()
        batch["proprio"] = batch["proprio"].float()
        return batch
    batches = {1: make(1), 8: make(8)}
    sites = torch.load(args.converted, map_location="cpu", weights_only=False)["sites"]
    ckpt = str(WORK / "checkpoints" / "X-VLA-Libero")
    result = {"gpu": torch.cuda.get_device_name()}
    from lgma.xvla_conversion import export_fast
    variants = (("original", None, None), ("lu_compact_repeatkv", False, True),
                ("lu_compact_enablegqa", False, False), ("lu_folded_repeatkv", True, True))
    for name, fold, repeat in variants:
        model = load_model(ckpt, converted=None if fold is None else args.converted).eval()
        if fold is not None:
            export_fast(model, fold_queries=fold, kv_repeat=repeat)
        result[name] = {"parameters": count(model, sites),
                        "parameters_plus_buffers": sum(p.numel() for p in model.parameters())
                        + sum(b.numel() for b in model.buffers())}
        for size, batch in batches.items():
            result[name][f"batch{size}_fp32"] = latency(model, batch, None, args.repeats)
            result[name][f"batch{size}_bf16_autocast"] = latency(model, batch, torch.bfloat16, args.repeats)
        print(name, json.dumps(result[name]), flush=True)
        del model
        torch.cuda.empty_cache()
    Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
