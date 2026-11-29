"""Fine-tune X-VLA-RoboTwin2 (LU-converted or original) on the RoboTwin 2.0 expert demonstrations.

The objective is X-VLA's own training loss (XVLA.forward): flow matching to the demonstrated absolute
end-effector actions, with MSE on position and 6D rotation and BCE on the grippers. Samples are built
with X-VLA's RobotWin2Handler, so actions, proprio and image preprocessing match X-VLA's training.
The instruction is the task name with spaces, as in the evaluation client, and the domain id is 6.
--instruction dataset trains on RoboTwin's written instructions instead (a random "seen" instruction of
the episode for every sample), and --instruction mixed uses the task name for half of the samples.
Held-out error is always reported under both phrasings: the task name, and the episode's first "unseen"
written instruction (keys prefixed "text_").

Whole demonstrations are held out (the last --heldout_per_task episodes of every task); held-out
action error is measured against the expert actions, with fixed noise, every --eval_every steps.

Usage:
  finetune_expert.py --data_root DIR --out OUT.pt --converted CONV.pt      # LU model
  finetune_expert.py --data_root DIR --out OUT.pt                          # original model (control)
Both save {"sites", "state_dict", "summary"}; the original has no LU sites, so serve.py --converted OUT.pt
loads either.
"""
import argparse, glob, json, math, os, random, re, sys, time
from pathlib import Path

WORK = Path(os.environ.get("XVLA_LU_ROOT", "/scratch/shahils/xvla_lu"))
for p in (WORK / "X-VLA", WORK / "lgma" / "src", WORK / "scripts"):
    sys.path.insert(0, str(p))

import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from serve import load_model
from convert import action_error
from models.processing_xvla import XVLAProcessor
from datasets.domain_handler.simulations import RobotWin2Handler
from datasets.utils import action_slice

DOMAIN_ID = 6  # robotwin2_clean / robotwin2_abs_ee in X-VLA's domain_config, as sent by the eval client
CAMERAS = ("observation/head_camera/rgb", "observation/left_camera/rgb", "observation/right_camera/rgb")


class Handler(RobotWin2Handler):
    """X-VLA's RoboTwin 2.0 handler, reading the three cameras the eval client sends and the task name."""

    def get_image_datasets(self, f):
        return [f[k][()] for k in CAMERAS]

    def read_instruction(self, f):
        return self.meta["instruction"][f.filename]

    def index_candidates(self, T_left, training):
        frames = self.meta.get("frames")  # held-out set: a few evenly spaced frames, decoded only for those
        if training or not frames:
            return super().index_candidates(T_left, training)
        usable = max(0, T_left - 10)
        return sorted({int(i * usable / frames) for i in range(frames)}) if usable else []


def written_instructions(episode_file):
    """RoboTwin's written instructions for one episode: {"seen": [...], "unseen": [...]}."""
    episode = re.search(r"episode(\d+)\.hdf5$", episode_file).group(1)
    path = Path(episode_file).parent.parent / "instructions" / f"episode{episode}.json"
    return json.loads(path.read_text())


def find_episodes(data_root, heldout_per_task):
    train, heldout, instruction = [], [], {}
    for task_dir in sorted(Path(data_root).iterdir()):
        if not task_dir.is_dir():
            continue
        files = glob.glob(str(task_dir / "**" / "episode*.hdf5"), recursive=True)
        files = sorted(files, key=lambda s: int(re.search(r"episode(\d+)\.hdf5$", s).group(1)))
        for f in files:
            instruction[f] = task_dir.name.replace("_", " ")
        cut = len(files) - heldout_per_task
        train += files[:cut]
        heldout += files[cut:]
    return train, heldout, instruction


def image_transform(training):
    return transforms.Compose([
        transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.) if training
        else transforms.Lambda(lambda x: x),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225), inplace=True),
    ])


def samples(handler, index, num_actions, training, aug, pick=None):
    """`pick`, if given, returns the instruction for each sample in place of the task name."""
    for s in handler.iter_episode(index, num_actions=num_actions, training=training, image_aug=aug,
                                  lang_aug_map=None, action_mode="ee6d"):
        s.update(action_slice(s.pop("abs_trajectory"), s.pop("idx_for_delta", []), s.pop("idx_for_mask_proprio", [])))
        if pick is not None:
            s["language_instruction"] = pick(s["language_instruction"])
        yield s


class MixedEpisodes(IterableDataset):
    """Each worker keeps `pool` episodes open and draws every sample from a random one of them, so a
    batch mixes many demonstrations instead of consecutive frames of a single one."""

    def __init__(self, files, instruction, num_actions, pool=16, seed=0, mode="task_name"):
        self.files, self.instruction, self.num_actions, self.pool, self.seed = files, instruction, num_actions, pool, seed
        self.mode = mode

    def __iter__(self):
        info = get_worker_info()
        rng = random.Random(self.seed + (info.id if info else 0))
        random.seed(self.seed + 1000 + (info.id if info else 0))  # the handler shuffles frames with `random`
        handler = Handler(meta={"datalist": self.files, "instruction": self.instruction}, num_views=3)
        aug = image_transform(True)

        def fresh():
            index = rng.randrange(len(self.files))
            pick = None
            if self.mode != "task_name":
                seen = written_instructions(self.files[index])["seen"]

                def pick(task_name):  # a new written instruction for every sample
                    if not seen or (self.mode == "mixed" and rng.random() < 0.5):
                        return task_name
                    return rng.choice(seen)
            return samples(handler, index, self.num_actions, True, aug, pick)

        live = [fresh() for _ in range(self.pool)]
        while True:
            i = rng.randrange(self.pool)
            try:
                yield next(live[i])
            except StopIteration:
                live[i] = fresh()


def collate(items):
    out = {k: torch.stack([it[k] for it in items]) for k in ("image_input", "image_mask", "proprio", "action")}
    out["language_instruction"] = [it["language_instruction"] for it in items]
    out["domain_id"] = torch.full((len(items),), DOMAIN_ID, dtype=torch.long)
    return out


def heldout_set(files, instruction, num_actions, per_episode):
    """Deterministic held-out samples: `per_episode` evenly spaced frames of every held-out episode."""
    handler = Handler(meta={"datalist": files, "instruction": instruction, "frames": per_episode}, num_views=3)
    aug, items, text = image_transform(False), [], []
    for i in range(len(files)):
        new = list(samples(handler, i, num_actions, False, aug))
        unseen = written_instructions(files[i])["unseen"]
        text += [unseen[0] if unseen else instruction[files[i]]] * len(new)
        items += new
    held = collate(items)
    held["text_instruction"] = text  # the same frames under a written instruction never used in training
    return held


def to_inputs(batch, processor, sl=slice(None), language="language_instruction"):
    lang = processor.encode_language(batch[language][sl])
    inputs = {"input_ids": lang["input_ids"], "image_input": batch["image_input"][sl],
              "image_mask": batch["image_mask"][sl], "domain_id": batch["domain_id"][sl],
              "proprio": batch["proprio"][sl]}
    return {k: v.cuda(non_blocking=True) for k, v in inputs.items()}


@torch.no_grad()
def evaluate(model, held, processor, batch_size=32, seed=1000, language="language_instruction"):
    was_training = model.training
    model.eval()
    preds, losses = [], []
    n = held["action"].shape[0]
    for index, start in enumerate(range(0, n, batch_size)):
        sl = slice(start, start + batch_size)
        inputs = to_inputs(held, processor, sl, language)
        torch.manual_seed(seed + index)
        preds.append(model.generate_actions(**inputs, steps=10).float().cpu())
        torch.manual_seed(seed + 100000 + index)
        loss = model(**inputs, action=held["action"][sl].cuda())
        losses.append(float(sum(loss.values())))
    model.train(was_training)
    err = action_error(torch.cat(preds), held["action"].float())
    err["flow_loss"] = sum(losses) / len(losses)
    return err


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True, help="one folder per task with episode*.hdf5 inside")
    p.add_argument("--out", required=True)
    p.add_argument("--converted", default=None, help="LU-converted checkpoint; omit to fine-tune the original")
    p.add_argument("--model_path", default="/scratch/shahils/vla_research/checkpoints/X-VLA-RoboTwin2")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--accum", type=int, default=1,
                   help="batches of --batch_size accumulated per optimizer step (effective batch = batch_size * accum)")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--lu_lr_scale", type=float, default=0.1)
    p.add_argument("--heldout_per_task", type=int, default=5)
    p.add_argument("--heldout_frames", type=int, default=4, help="held-out frames per held-out episode")
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--instruction", choices=("task_name", "dataset", "mixed"), default="task_name",
                   help="training instruction: the task name, RoboTwin's written instructions, or half of each")
    args = p.parse_args()
    torch.manual_seed(args.seed)

    train_files, held_files, instruction = find_episodes(args.data_root, args.heldout_per_task)
    print(f"{len(train_files)} training and {len(held_files)} held-out demonstrations "
          f"from {len(set(instruction.values()))} tasks", flush=True)

    processor = XVLAProcessor.from_pretrained(args.model_path)
    model = load_model(args.model_path, converted=args.converted).train()
    held = heldout_set(held_files, instruction, model.num_actions, args.heldout_frames)
    print(f"{held['action'].shape[0]} held-out samples", flush=True)

    loader = DataLoader(MixedEpisodes(train_files, instruction, model.num_actions, seed=args.seed,
                                      mode=args.instruction),
                        batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate,
                        persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers else None)

    lu = [q for n, q in model.named_parameters() if ".lu_" in n]
    rest = [q for n, q in model.named_parameters() if ".lu_" not in n]
    opt = torch.optim.AdamW([{"params": rest, "scale": 1.0}, {"params": lu, "scale": args.lu_lr_scale}],
                            lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95))
    history = []

    def log_eval(step):
        err = evaluate(model, held, processor)
        text = evaluate(model, held, processor, language="text_instruction")
        err.update({"text_" + k: v for k, v in text.items()})
        history.append({"step": step, **err})
        print(f"step {step} held-out {json.dumps(err)}", flush=True)

    log_eval(0)
    t0, step, micro = time.time(), 0, 0
    opt.zero_grad(set_to_none=True)
    for batch in loader:
        inputs = to_inputs(batch, processor)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
            parts = model(**inputs, action=batch["action"].cuda(non_blocking=True))
        loss = sum(parts.values())
        (loss / args.accum).backward()
        micro += 1
        if micro % args.accum:
            continue
        step += 1
        warm = min(1.0, step / 100)
        cosine = 0.5 * (1 + math.cos(math.pi * step / args.steps))
        for g in opt.param_groups:
            g["lr"] = g["scale"] * args.lr * warm * max(cosine, 0.05)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 50 == 0:
            print(f"step {step} loss {loss.item():.5f} " + " ".join(f"{k} {v.item():.4f}" for k, v in parts.items())
                  + f" {time.time() - t0:.0f}s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            log_eval(step)
        if step >= args.steps:
            break

    model.eval()
    summary = {"args": vars(args), "history": history, "train_seconds": time.time() - t0,
               "train_demonstrations": len(train_files), "heldout_demonstrations": len(held_files)}
    out = Path(args.out)
    sites = []
    if args.converted:
        blob = torch.load(args.converted, map_location="cpu", weights_only=False)
        summary["conversion_summary"] = blob.get("summary")
        sites = blob["sites"]
    torch.save({"sites": sites, "state_dict": model.state_dict(), "summary": summary}, out)
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1))
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
