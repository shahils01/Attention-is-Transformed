"""Compare server-path actions of the converted model with the original on recorded observations."""
import os, sys
from pathlib import Path
WORK = Path("/scratch/shahils/xvla_lu")
for p in (WORK / "X-VLA", WORK / "lgma" / "src", WORK / "scripts"):
    sys.path.insert(0, str(p))
import torch
from serve import load_model
from convert import load_records, generate, action_error

records = load_records(WORK / "records" / "baseline")
first = [r for r in records[:2560]][:: max(1, len(records) // 64)][:64]   # spread over episodes
ckpt = str(WORK / "checkpoints" / "X-VLA-Libero")
teacher = load_model(ckpt)
t = generate(teacher, first, 16, seed=5)
for name, kw in (("reloaded", {}), ("reloaded_fast", {"fast": True})):
    student = load_model(ckpt, converted=str(WORK / "converted" / "lu_h4_k100.pt"), **kw)
    s = generate(student, first, 16, seed=5)
    print(name, "finite:", bool(torch.isfinite(s).all()), "max|a|:", float(s.abs().max()), "teacher max|a|:", float(t.abs().max()))
    print(name, action_error(s, t))
    diff = (s - t)[..., :10].abs()
    print(name, "max abs diff per channel (pos3, rot6, grip):", [round(float(x), 4) for x in diff.amax(dim=(0, 1))])
    worst = int(diff.amax(dim=(1, 2)).argmax())
    print(name, "worst obs", worst, "teacher step0", [round(float(x), 3) for x in t[worst, 0, :10]],
          "student step0", [round(float(x), 3) for x in s[worst, 0, :10]])
    del student; torch.cuda.empty_cache()
