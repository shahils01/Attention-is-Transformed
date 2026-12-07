"""Check each Collaborative encoder folder before GLUE fine-tuning (CPU only).

1. gt_mha_state_dict.pt (the run-root final model, which the loader reads) matches the
   checkpoint-100000 model.safetensors tensor for tensor.
2. load_bert_sequence_classifier takes the manifest path (audit initialization "random", i.e. built
   then loaded strictly) and its encoder equals the saved state.
Usage: python check_collab_state.py REPO_DIR MODELS_DIR
"""
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

repo, models = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(repo / "src"))
from lgma.bert import load_bert_sequence_classifier  # noqa: E402

ok = True
for name in ("collaborative_s42", "collaborative_s44"):
    folder = models / name
    state = torch.load(folder / "gt_mha_state_dict.pt", map_location="cpu", weights_only=True)
    saved = load_file(folder / "model.safetensors")
    shared = sorted(set(state) & set(saved))
    only_state, only_saved = sorted(set(state) - set(saved)), sorted(set(saved) - set(state))
    max_diff = max((state[k].float() - saved[k].float()).abs().max().item() for k in shared)
    print(f"{name}: {len(shared)} shared tensors, max |diff| {max_diff:.3e}; "
          f"only in state {only_state[:4]}; only in safetensors {only_saved[:4]}")
    # tied decoder weights may appear under one name only; anything else is a mismatch
    extra = [k for k in only_state + only_saved if "decoder" not in k]
    if max_diff != 0.0 or extra:
        ok = False
    model, audit = load_bert_sequence_classifier(
        str(folder), num_labels=2, attention_type="collaborative",
        num_base_heads=4, num_generators=8,
    )
    inits = {entry["initialization"] for entry in audit}
    enc = model.bert.encoder.state_dict()
    enc_diff = max(
        (enc[k].float() - state["bert.encoder." + k].float()).abs().max().item() for k in enc
    )
    print(f"{name}: audit layers {len(audit)}, initialization {inits}, encoder vs state max |diff| {enc_diff:.3e}")
    if inits != {"random"} or len(audit) != 12 or enc_diff != 0.0:
        ok = False
print("COLLAB_STATE_OK" if ok else "COLLAB_STATE_MISMATCH")
sys.exit(0 if ok else 1)
