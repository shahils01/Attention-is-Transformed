"""Derive the LU-value-map TinyStories protocol from a v2_h500k source lineage (run locally, no torch).

Usage: python make_v3.py LINEAGE_DIR BRANCH_DIR OLD_ID NEW_ID
"""
import hashlib, json, re, shutil, subprocess, sys
from pathlib import Path

lineage, branch, old_id, new_id = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]


def sh(*args, cwd=lineage, **kw):
    return subprocess.run(args, cwd=cwd, check=True, text=True, capture_output=True, **kw).stdout


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def edit(path, pairs):
    p = lineage / path
    s = p.read_text()
    for old, new in pairs:
        assert s.count(old) == 1, (path, old[:80], s.count(old))
        s = s.replace(old, new)
    p.write_text(s)


# 1. Modules: copied where the lineage equals the branch's base, patched where the lineage edits them.
for path in ("src/lgma/attention.py", "src/lgma/accounting.py", "src/lgma/diagnostics.py", "src/lgma/lu_export.py",
             "tests/test_fixed_base_lu.py", "tests/test_lu_value_maps.py"):
    shutil.copy(branch / path, lineage / path)
patch = sh("git", "diff", "HEAD", "--", "src/lgma/transformer.py", "experiments/train_tinystories.py", cwd=branch)
subprocess.run(["git", "apply", "-"], cwd=lineage, input=patch, text=True, check=True)

# 2. Paired initialization: everything shared with the plain LU arm is drawn exactly as there.
edit("experiments/tinystories_protocol_training.py", [(
'''def initialize_locked_model(model_type, vocab_size: int, config: dict, seed: int):
    """Keep native query/LU initialization and share qualified backbone and K/V/O draws."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(qualified_seed(seed, f"model:{config['attention_type']}"))
        model = model_type(vocab_size=vocab_size, **config)
''',
'''def initialize_locked_model(model_type, vocab_size: int, config: dict, seed: int):
    """Keep native query/LU initialization and share qualified backbone and K/V/O draws.

    With LU value maps the model is first drawn as the plain LU arm, so every shared tensor
    (queries and query LU factors included) is identical to that arm at the same seed; the value
    factors then get their own qualified draws with the query factors' distribution.
    """
    lu_values = config.get("value_transform") == "lu"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(qualified_seed(seed, f"model:{config['attention_type']}"))
        model = model_type(vocab_size=vocab_size, **({**config, "value_transform": "none"} if lu_values else config))
''')])
edit("experiments/tinystories_protocol_training.py", [(
'''            else:
                module.reset_parameters()
    return model
''',
'''            else:
                module.reset_parameters()
        if lu_values:
            plain = model
            model = model_type(vocab_size=vocab_size, **config)
            keys = model.load_state_dict(plain.state_dict(), strict=False)
            if keys.unexpected_keys or not keys.missing_keys or any(
                ".value_lu_" not in key for key in keys.missing_keys
            ):
                raise RuntimeError(f"LU value-map model differs from the plain LU arm: {keys}")
            for name, module in model.named_modules():
                if not hasattr(module, "value_lu_lower"):
                    continue
                torch.random.default_generator.manual_seed(qualified_seed(seed, f"{name}.value_lu"))
                triangle_std = module.lu_init_scale / module.value_dim ** 0.5
                with torch.no_grad():
                    module.value_lu_lower.normal_(std=triangle_std)
                    module.value_lu_upper.normal_(std=triangle_std)
                    module.value_lu_log_diag.normal_(std=module.lu_init_scale)
    return model
''')])

# 3. Protocol JSON: new id and the LU arm's value maps.
protocols = lineage / "experiments" / "protocols"
sh("git", "mv", f"experiments/protocols/{old_id}.json", f"experiments/protocols/{new_id}.json")
sh("git", "mv", f"experiments/protocols/{old_id}_sources.json", f"experiments/protocols/{new_id}_sources.json")
edit(f"experiments/protocols/{new_id}.json", [
    (f'"protocol_id": "{old_id}"', f'"protocol_id": "{new_id}"'),
    ('''        "fuse_lu_queries": true,
        "sdpa_gqa_mode": "native"
      },''', '''        "fuse_lu_queries": true,
        "sdpa_gqa_mode": "native",
        "value_transform": "lu"
      },'''),
    ('''        "lu_log_pivot_std": 0.02,
        "trainable_generators": 0,
        "value_transform": "none"
      }''', '''        "lu_log_pivot_std": 0.02,
        "trainable_generators": 0,
        "value_transform": "one fixed identity anchor and three learned L @ diag(exp(s)) @ U value maps per base, applied after aggregation",
        "value_lu_off_diagonal_std": "0.02 / sqrt(64)",
        "value_lu_log_pivot_std": 0.02,
        "value_lu_seed": "qualified per attention module; all other tensors drawn as in the plain LU arm"
      }'''),
])

# 4. Protocol script: id, protocol hash, and the value factors in the structure check.
protocol_sha = sha(protocols / f"{new_id}.json")
script = lineage / "experiments" / "tinystories_lu_protocol.py"
s = script.read_text()
s = s.replace(f'PROTOCOL_ID = "{old_id}"', f'PROTOCOL_ID = "{new_id}"', 1)
s = re.sub(r'PROTOCOL_SHA256 = "[0-9a-f]{64}"', f'PROTOCOL_SHA256 = "{protocol_sha}"', s, count=1)
old = '''            expected_factors = {
                name: [kv_heads, query_heads // kv_heads - 1, entries]
                for name, entries in factors.items()
            }
'''
new = '''            if config["value_transform"] == "lu":
                factors.update({f"value_{name}": entries for name, entries in list(factors.items())})
            expected_factors = {
                name: [kv_heads, query_heads // kv_heads - 1, entries]
                for name, entries in factors.items()
            }
'''
assert s.count(old) == 1 and s.count(f'PROTOCOL_ID = "{new_id}"') == 1
script.write_text(s.replace(old, new))

# 5. Receipt: every listed source file, hashed as committed.
receipt_path = protocols / f"{new_id}_sources.json"
receipt = json.loads(receipt_path.read_text())
fresh = {}
for path in receipt:
    path = path.replace(old_id, new_id)
    fresh[path] = sha(lineage / path)
receipt_path.write_text(json.dumps(fresh, indent=2) + "\n")
print("receipt entries", len(fresh))
print(sh("git", "status", "--short"))
