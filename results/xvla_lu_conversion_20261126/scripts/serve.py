"""X-VLA FastAPI server for the LU conversion study.

Same request handling as upstream ``deploy.py`` / ``XVLA._build_app``, plus:
  --converted PATH   load an LU-converted checkpoint (sites + state_dict)
  --record_dir DIR   record every processed observation for calibration/distillation
"""
import argparse, os, sys, threading, time
from pathlib import Path

WORK = Path(os.environ.get("XVLA_LU_ROOT", "/scratch/shahils/xvla_lu"))
sys.path.insert(0, str(WORK / "X-VLA"))
sys.path.insert(0, str(WORK / "lgma" / "src"))

import torch
from models.modeling_xvla import XVLA
from models.processing_xvla import XVLAProcessor


def load_model(model_path, converted=None, device="cuda", fast=False):
    model = XVLA.from_pretrained(model_path, trust_remote_code=True, torch_dtype=torch.float32)
    model = model.to(device).to(torch.float32).eval()
    if converted:
        from lgma.xvla_conversion import apply_lu_structure
        blob = torch.load(converted, map_location="cpu", weights_only=False)
        apply_lu_structure(model, blob["sites"])
        model.load_state_dict(blob["state_dict"], strict=True)
        model = model.to(device).eval()
        if fast:
            from lgma.xvla_conversion import export_fast
            export_fast(model)
    return model


class Recorder:
    def __init__(self, root: Path, shard_size: int = 256):
        self.root, self.shard_size = root, shard_size
        root.mkdir(parents=True, exist_ok=True)
        self.lock, self.buffer, self.shard = threading.Lock(), [], len(list(root.glob("shard_*.pt")))

    def add(self, inputs, action):
        record = {k: (v.detach().cpu().half() if k == "image_input" else v.detach().cpu())
                  for k, v in inputs.items()}
        record["action"] = action.detach().cpu()
        with self.lock:
            self.buffer.append(record)
            if len(self.buffer) >= self.shard_size:
                self._flush()

    def _flush(self):
        if not self.buffer:
            return
        path = self.root / f"shard_{self.shard:05d}.pt"
        torch.save(self.buffer, path)
        self.buffer, self.shard = [], self.shard + 1

    def close(self):
        with self.lock:
            self._flush()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--converted", default=None)
    p.add_argument("--record_dir", default=None)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--fast", action="store_true", help="precomputed LU inference form")
    args = p.parse_args()
    model = load_model(args.model_path, args.converted, fast=args.fast)
    processor = XVLAProcessor.from_pretrained(args.model_path)
    print(f"model loaded ({'converted ' + args.converted if args.converted else 'original'})", flush=True)
    if args.record_dir:
        recorder = Recorder(Path(args.record_dir))
        original = model.generate_actions
        lock = threading.Lock()

        def generate_and_record(**inputs):
            with lock:
                action = original(**inputs)
            recorder.add({k: v for k, v in inputs.items() if k != "steps"}, action)
            return action

        model.generate_actions = generate_and_record
        import atexit
        atexit.register(recorder.close)
        import signal
        signal.signal(signal.SIGTERM, lambda *_: (recorder.close(), sys.exit(0)))
    model.run(processor=processor, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
