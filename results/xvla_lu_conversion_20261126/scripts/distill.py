"""Heal an LU-converted X-VLA by on-trajectory denoiser distillation.

For each recorded observation the teacher runs its own 10-step flow sampling.
At every step the student sees the same noisy action x_t, proprio, domain and
time, encodes the observation with its own (converted) VLM, and is trained to
match the teacher's denoiser output. The trajectory follows the teacher, so the
student learns exactly the inference-time distribution. No demonstrations needed.
"""
import argparse, json, math, os, random, sys, time
from pathlib import Path

WORK = Path(os.environ.get("XVLA_LU_ROOT", "/scratch/shahils/xvla_lu"))
for p in (WORK / "X-VLA", WORK / "lgma" / "src", WORK / "scripts"):
    sys.path.insert(0, str(p))

import torch
import torch.nn.functional as F
from serve import load_model
from convert import KEYS, action_error, generate, load_records


def to_cuda(chunk):
    batch = {k: torch.cat([r[k] for r in chunk]).cuda() for k in KEYS}
    batch["image_input"] = batch["image_input"].float()
    batch["proprio"] = batch["proprio"].float()
    return batch


def action_loss(pred, target, space, mode):
    """Raw MSE, or X-VLA's own loss with the teacher's gripper probabilities as soft targets."""
    pred, target = pred.float(), target.float()
    if mode == "mse":
        return F.mse_loss(pred, target)
    pos = sum(F.mse_loss(pred[..., list(i)], target[..., list(i)]) for i in (space.POS_IDX_1, space.POS_IDX_2))
    rot = sum(F.mse_loss(pred[..., list(i)], target[..., list(i)]) for i in (space.ROT_IDX_1, space.ROT_IDX_2))
    grip = sum(F.binary_cross_entropy_with_logits(pred[..., g], torch.sigmoid(target[..., g]))
               for g in space.gripper_idx) / len(space.gripper_idx)
    return pos * space.XYZ_SCALE + rot * space.ROT_SCALE + grip * space.GRIPPER_SCALE


def distill_loss(student, teacher, batch, steps=10, mode="mse", grad_steps=None, rng=None):
    B = batch["input_ids"].shape[0]
    with torch.no_grad():
        enc_t = teacher.forward_vlm(batch["input_ids"], batch["image_input"], batch["image_mask"])
    enc_s = student.forward_vlm(batch["input_ids"], batch["image_input"], batch["image_mask"])
    D = teacher.action_space.dim_action
    x1 = torch.randn(B, teacher.num_actions, D, device="cuda")
    action = torch.zeros_like(x1)
    losses = []
    # Train the student at a random subset of denoising steps to bound activation memory;
    # the teacher still runs its full trajectory without gradients.
    chosen = set(range(1, steps + 1)) if not grad_steps else set((rng or random).sample(range(1, steps + 1), grad_steps))
    for i in range(steps, 0, -1):
        t = torch.full((B,), i / steps, device="cuda")
        x_t = x1 * t.view(-1, 1, 1) + action * (1 - t).view(-1, 1, 1)
        proprio_m, x_t_m = teacher.action_space.preprocess(batch["proprio"], x_t)
        common = dict(domain_id=batch["domain_id"], action_with_noise=x_t_m, proprio=proprio_m, t=t)
        with torch.no_grad():
            target = teacher.transformer(**common, **enc_t)
        if i in chosen:
            pred = student.transformer(**common, **enc_s)
            losses.append(action_loss(pred, target, teacher.action_space, mode))
        action = target
    return torch.stack(losses).mean()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--converted", required=True)
    p.add_argument("--record_dir", required=True)
    p.add_argument("--extra_record_dirs", default="", help="comma-separated on-policy recordings added to training only")
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--lu_lr_scale", type=float, default=0.1)
    p.add_argument("--heldout", type=int, default=256)
    p.add_argument("--calibration", type=int, default=256)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--loss", choices=("mse", "xvla"), default="mse")
    p.add_argument("--grad_steps", type=int, default=0, help="train on k random denoising steps (0 = all)")
    args = p.parse_args()

    records = load_records(Path(args.record_dir))
    random.Random(0).shuffle(records)  # same split as convert.py
    heldout = records[args.calibration: args.calibration + args.heldout]
    train = records[: args.calibration] + records[args.calibration + args.heldout:]
    for extra in filter(None, args.extra_record_dirs.split(",")):
        added = load_records(Path(extra))
        print(f"added {len(added)} on-policy observations from {extra}", flush=True)
        train += added
    print(f"{len(train)} training observations, {len(heldout)} held out", flush=True)

    ckpt = WORK / "checkpoints" / "X-VLA-Libero"
    teacher = load_model(str(ckpt)).eval().requires_grad_(False)
    student = load_model(str(ckpt), converted=args.converted).train()
    teacher_heldout = generate(teacher, heldout, 16, seed=1000)

    lu = [q for n, q in student.named_parameters() if ".lu_" in n]
    rest = [q for n, q in student.named_parameters() if ".lu_" not in n]
    opt = torch.optim.AdamW([{"params": rest, "scale": 1.0}, {"params": lu, "scale": args.lu_lr_scale}],
                            lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95))
    rng = random.Random(1)
    history = []

    def evaluate(step):
        student.eval()
        err = action_error(generate(student, heldout, 16, seed=1000), teacher_heldout)
        student.train()
        history.append({"step": step, **err})
        print(f"step {step} held-out {json.dumps(err)}", flush=True)

    evaluate(0)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        warm = min(1.0, step / 100)
        cosine = 0.5 * (1 + math.cos(math.pi * step / args.steps))
        for g in opt.param_groups:
            g["lr"] = g["scale"] * args.lr * warm * max(cosine, 0.05)
        batch = to_cuda(rng.sample(train, args.batch_size))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
            loss = distill_loss(student, teacher, batch, mode=args.loss, grad_steps=args.grad_steps, rng=rng)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        if step % 50 == 0:
            print(f"step {step} loss {loss.item():.5f} {time.time() - t0:.0f}s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            evaluate(step)

    blob = torch.load(args.converted, map_location="cpu", weights_only=False)
    student.eval()
    out = Path(args.out)
    summary = {"args": vars(args), "history": history, "train_seconds": time.time() - t0,
               "conversion_summary": blob.get("summary")}
    torch.save({"sites": blob["sites"], "state_dict": student.state_dict(), "summary": summary}, out)
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1))
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
