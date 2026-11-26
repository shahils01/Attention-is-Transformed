"""Train a small character-level MHA TinyStories teacher on Apple MPS."""
import json, math, sys, time
from pathlib import Path
import torch
from lgma.synthetic import CharTokenizer
from lgma.transformer import TinyTransformerLM

root = Path(sys.argv[1]); steps = int(sys.argv[2])
train_text = (root / "data/train.txt").read_text(encoding="utf-8", errors="ignore")
train_text = train_text[: train_text.rfind("<|endoftext|>")]
val_text = (root / "data/valid.txt").read_text(encoding="utf-8", errors="ignore")
tok = CharTokenizer(train_text + val_text)
train = tok.encode(train_text); val = tok.encode(val_text[:2_000_000])
torch.save({"itos": tok.itos, "train": train, "val": val}, root / "data/encoded.pt")
config = dict(d_model=256, num_layers=6, num_heads=8, head_dim=32, attention_type="mha", context_length=256)
torch.manual_seed(0)
dev = "mps"
model = TinyTransformerLM(vocab_size=tok.vocab_size, **config).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1)
B, T = 32, 256
g = torch.Generator().manual_seed(1)
def batch(data):
    i = torch.randint(0, len(data) - T - 1, (B,), generator=g)
    x = torch.stack([data[j:j + T] for j in i]); y = torch.stack([data[j + 1:j + T + 1] for j in i])
    return x.to(dev), y.to(dev)
t0 = time.time()
for step in range(1, steps + 1):
    lr = 1e-3 * min(1, step / 200) * 0.5 * (1 + math.cos(math.pi * step / steps))
    for p in opt.param_groups: p["lr"] = max(lr, 3e-5)
    x, y = batch(train); _, loss = model(x, targets=y)
    opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    if step % 250 == 0 or step == steps:
        print(f"step {step} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
torch.save({"config": {"vocab_size": tok.vocab_size, **config}, "model": model.state_dict()}, root / "teacher_mha.pt")
print("saved", flush=True)
