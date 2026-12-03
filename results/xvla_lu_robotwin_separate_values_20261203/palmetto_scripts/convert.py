"""Convert X-VLA-Libero's token attention to LU GT-MHA and measure offline action error.

Calibration and evaluation use observations recorded by ``serve.py --record_dir``
during the baseline LIBERO screen. Offline error compares the student's action
chunks with the teacher's under identical noise seeds on held-out observations.
"""
import argparse, json, os, random, sys, time
from pathlib import Path

WORK = Path(os.environ.get("XVLA_LU_ROOT", "/scratch/shahils/xvla_lu"))
sys.path.insert(0, str(WORK / "X-VLA"))
sys.path.insert(0, str(WORK / "lgma" / "src"))
sys.path.insert(0, str(WORK / "scripts"))

import torch
from serve import load_model
from lgma.xvla_conversion import convert_xvla

KEYS = ("input_ids", "image_input", "image_mask", "domain_id", "proprio")


def load_records(record_dir: Path):
    records = []
    for shard in sorted(record_dir.glob("shard_*.pt")):
        try:
            records.extend(torch.load(shard, map_location="cpu", weights_only=False))
        except Exception as error:  # a shard still being written by a live server
            print(f"skipping unreadable shard {shard.name}: {type(error).__name__}", flush=True)
    return records


def batches(records, size):
    for i in range(0, len(records), size):
        chunk = records[i:i + size]
        yield {k: torch.cat([r[k] for r in chunk]).cuda() for k in KEYS}


@torch.no_grad()
def generate(model, records, batch_size, seed):
    outputs = []
    for index, batch in enumerate(batches(records, batch_size)):
        batch["image_input"] = batch["image_input"].float()
        batch["proprio"] = batch["proprio"].float()
        torch.manual_seed(seed + index)
        outputs.append(model.generate_actions(**batch, steps=10).float().cpu())
    return torch.cat(outputs)


def action_error(student, teacher):
    diff = student - teacher
    def rel(part):
        return float(diff[..., part].norm() / teacher[..., part].norm().clamp_min(1e-12))
    return {
        "relative_l2": float(diff.norm() / teacher.norm()),
        "relative_l2_position": rel(slice(0, 3)),
        "relative_l2_rotation6d": rel(slice(3, 9)),
        "gripper_mae": float(diff[..., 9].abs().mean()),
        "mse": float(diff.pow(2).mean()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--record_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--calibration", type=int, default=256)
    p.add_argument("--heldout", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--heads_per_base", type=int, default=4)
    p.add_argument("--value_heads_per_base", type=int, default=0,
                   help="LU only: heads per value group, nested in each base (0 = one value group per base)")
    p.add_argument("--max_core_condition", type=float, default=100.0)
    p.add_argument("--kinds", default="vision,text,policy")
    p.add_argument("--target", choices=("lu", "gqa", "collaborative"), default="lu")
    p.add_argument("--max_tokens", type=int, default=131072)
    p.add_argument("--model_path", default=None, help="base X-VLA checkpoint (default: X-VLA-Libero)")
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    records = load_records(Path(args.record_dir))
    random.Random(0).shuffle(records)
    calib = records[: args.calibration]
    heldout = records[args.calibration: args.calibration + args.heldout]
    print(f"{len(records)} recorded observations; {len(calib)} calibration, {len(heldout)} held out", flush=True)

    model = load_model(args.model_path or str(WORK / "checkpoints" / "X-VLA-Libero"))
    t0 = time.time()
    teacher_heldout = generate(model, heldout, args.batch_size, seed=1000)
    teacher_repeat = generate(model, heldout, args.batch_size, seed=2000)
    noise_floor = action_error(teacher_repeat, teacher_heldout)
    print(f"teacher noise floor (different noise seeds): {noise_floor}", flush=True)

    def run_vlm(m):
        for batch in batches(calib, args.batch_size):
            m.forward_vlm(batch["input_ids"], batch["image_input"].float(), batch["image_mask"])

    def run_full(m):
        generate(m, calib, args.batch_size, seed=0)

    kinds = [k for k in args.kinds.split(",") if k]
    model, sites, reports = convert_xvla(
        model, run_vlm, run_full, heads_per_base=args.heads_per_base, kinds=kinds, target=args.target,
        value_heads_per_base=args.value_heads_per_base or None,
        max_tokens=args.max_tokens, fit_device="cuda",
        max_core_condition=None if args.max_core_condition <= 0 else args.max_core_condition,
    )
    convert_seconds = time.time() - t0
    student_heldout = generate(model, heldout, args.batch_size, seed=1000)
    error = action_error(student_heldout, teacher_heldout)
    print(f"student vs teacher (same noise): {error}", flush=True)

    attention_params = sum(p.numel() for site in sites
                           for p in model.get_submodule(site["path"]).parameters())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary = {"args": vars(args), "sites": sites, "reports": reports, "offline_error": error,
               "teacher_noise_floor": noise_floor, "convert_seconds": convert_seconds,
               "converted_attention_parameters": attention_params,
               "recorded_observations": len(records)}
    torch.save({"sites": sites, "state_dict": model.state_dict(), "summary": summary}, out)
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1))
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
