"""CPU check that a GQA/MQA encoder folder loads its pretrained weights for GLUE fine-tuning.

load_bert_sequence_classifier must take the manifest path (all 12 replaced layers built with
initialization "random", then loaded strictly), and the loaded encoder must equal gt_mha_state_dict.pt.
usage: check_encoder.py REPO_DIR MODEL_DIR METHOD
"""
import sys
from pathlib import Path

import torch

repo, folder, method = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, str(repo / "src"))
from lgma.bert import load_bert_sequence_classifier  # noqa: E402

extra = {"num_kv_heads": 4} if method == "gqa" else {}
model, audit = load_bert_sequence_classifier(str(folder), num_labels=2, attention_type=method, **extra)
state = torch.load(folder / "gt_mha_state_dict.pt", map_location="cpu", weights_only=True)
encoder = model.bert.encoder.state_dict()
missing = [k for k in encoder if "bert.encoder." + k not in state]
diff = max((encoder[k].float() - state["bert.encoder." + k].float()).abs().max().item() for k in encoder if k not in missing)
inits = {row["initialization"] for row in audit}
print(f"{folder.name}: audit layers {len(audit)}, initialization {inits}, missing {missing[:3]}, encoder vs state max |diff| {diff:.3e}")
ok = len(audit) == 12 and inits == {"random"} and not missing and diff == 0.0
print("ENCODER_OK" if ok else "ENCODER_MISMATCH")
sys.exit(0 if ok else 1)
