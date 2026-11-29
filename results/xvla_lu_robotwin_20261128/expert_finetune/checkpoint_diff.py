"""Compare fine-tuned checkpoints with the untouched X-VLA-RoboTwin2 weights, on CPU.

Reports every tensor that is not an optimized parameter but changed (for example normalization
statistics), the relative weight change per module group, and the modules that behave differently
in training mode. With --save_original it also writes the untouched model in the fine-tuned
checkpoint format ({"sites": [], "state_dict", "summary"}), which is the zero-step control for
serve.py --converted.

Usage: checkpoint_diff.py --out REPORT.json [--save_original OUT.pt] CHECKPOINT.pt [...]
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from serve import load_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="*")
    p.add_argument("--model_path", default="/scratch/shahils/vla_research/checkpoints/X-VLA-RoboTwin2")
    p.add_argument("--out", required=True)
    p.add_argument("--save_original", default=None)
    args = p.parse_args()

    model = load_model(args.model_path, device="cpu")
    state = {k: v.clone() for k, v in model.state_dict().items()}
    parameters = {n for n, _ in model.named_parameters()}
    report = {"tensors": len(state), "parameters": len(parameters),
              "non_parameter_tensors": sorted(k for k in state if k not in parameters)}
    mode = defaultdict(int)
    for module in model.modules():
        name = type(module).__name__
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            mode["BatchNorm:" + name] += 1
        elif isinstance(module, torch.nn.Dropout) and module.p > 0:
            mode[f"Dropout(p={module.p})"] += 1
        elif "droppath" in name.lower() and getattr(module, "drop_prob", 0):
            mode[f"{name}(max p={module.drop_prob:.3f})"] += 1
    report["training_mode_modules"] = dict(mode)
    print(json.dumps({k: (v if k != "non_parameter_tensors" else v[:40]) for k, v in report.items()}, indent=1),
          flush=True)

    if args.save_original:
        torch.save({"sites": [], "state_dict": model.state_dict(),
                    "summary": {"note": "untouched X-VLA-RoboTwin2 weights, zero fine-tuning steps"}},
                   args.save_original)
        print(f"saved {args.save_original}", flush=True)

    report["checkpoints"] = {}
    for path in args.checkpoints:
        other = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
        assert other.keys() == state.keys(), path
        groups = defaultdict(lambda: [0.0, 0.0])
        changed_buffers, largest = [], []
        for key, base in state.items():
            new = other[key]
            if not base.is_floating_point():
                if not torch.equal(base, new) and key not in parameters:
                    changed_buffers.append(key)
                continue
            delta = float((new.double() - base.double()).norm())
            norm = float(base.double().norm())
            group = ".".join(key.split(".")[:2])
            groups[group][0] += delta ** 2
            groups[group][1] += norm ** 2
            if key not in parameters and delta > 0:
                changed_buffers.append(key)
            largest.append((delta / max(norm, 1e-12), key))
        record = {"changed_non_parameter_tensors": changed_buffers,
                  "relative_change_by_group": {g: (d / max(n, 1e-24)) ** 0.5 for g, (d, n) in sorted(groups.items())},
                  "largest_relative_changes": [[k, r] for r, k in sorted(largest, reverse=True)[:15]]}
        report["checkpoints"][Path(path).name] = record
        print(Path(path).name, json.dumps(record, indent=1), flush=True)
    Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
