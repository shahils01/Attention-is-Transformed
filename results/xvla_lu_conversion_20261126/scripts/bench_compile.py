"""Latency with the policy transformer compiled (CUDA graphs), original vs LU.

The 10-step denoising loop calls the policy transformer ten times per action
chunk; at batch 1 kernel-launch overhead dominates, which CUDA graphs remove.
"""
import argparse, json, os, sys, time
from pathlib import Path
WORK = Path(os.environ.get("XVLA_LU_ROOT", "/scratch/shahils/xvla_lu"))
for p in (WORK / "X-VLA", WORK / "lgma" / "src", WORK / "scripts"):
    sys.path.insert(0, str(p))
import torch
from serve import load_model
from convert import load_records, KEYS
from bench import latency


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--converted", required=True)
    p.add_argument("--record_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--plain", action="store_true", help="time original vs converted only (baselines)")
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    records = load_records(Path(args.record_dir))[:8]
    def make(n):
        b = {k: torch.cat([r[k] for r in records[:n]]).cuda() for k in KEYS}
        b["image_input"] = b["image_input"].float(); b["proprio"] = b["proprio"].float()
        return b
    batches = {1: make(1), 8: make(8)}
    from lgma.xvla_conversion import export_fast
    ckpt = str(WORK / "checkpoints" / "X-VLA-Libero")
    result = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__}
    variants = (("original", None), ("converted", "plain")) if args.plain else \
        (("original", None), ("lu_compact_repeatkv", False), ("lu_folded_repeatkv", True))
    for name, fold in variants:
        for dtype_name, dtype in (("fp32", None), ("bf16_autocast", torch.bfloat16)):
            torch._dynamo.reset()
            model = load_model(ckpt, converted=None if fold is None else args.converted).eval()
            if fold not in (None, "plain"):
                export_fast(model, fold_queries=fold, kv_repeat=True)
            model.transformer = torch.compile(model.transformer, mode="reduce-overhead", dynamic=False)
            for size, batch in batches.items():
                t0 = time.time()
                stats = latency(model, batch, dtype, args.repeats)
                stats["warmup_and_compile_s"] = time.time() - t0
                result.setdefault(name, {})[f"batch{size}_{dtype_name}_compiled"] = stats
                print(name, dtype_name, size, json.dumps(stats), flush=True)
            del model
            torch.cuda.empty_cache()
    Path(args.out).write_text(json.dumps(result, indent=1))
    print("BENCH COMPILE DONE", flush=True)


if __name__ == "__main__":
    main()
