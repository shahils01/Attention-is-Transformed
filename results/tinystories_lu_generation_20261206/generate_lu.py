"""TinyStories GPT-Eval generations for the LU GT-MHA seed-0 checkpoint under the frozen v1 protocol.

Reproduces results/tinystories_protocol_v1 exactly except for the model class:
  * prompts: main_run/prepare_prompts.py's selection, rebuilt from the same hashed data and checked
    against the 20 prefixes saved by the 2026-09-25 judge spot audit (the frozen file was purged);
  * tokenizer, development prompts and engineer.py: byte-identical copies of the frozen files;
  * sampling: engineer.generate (T=1.0, top-k 20, bf16, 512-character sliding window), cap 3,000,
    five samples per prompt, per-sample seeds from run_id 'tinystories-main-20260919-v1' and master
    seed 20260919, so every (prompt, sample) gets the same seed as the baseline generations;
  * engineering gate: engineer.parity (cached vs uncached logits, fixed tolerances) and a repeated
    generation check, run on this checkpoint before any evaluation prompt is generated.
The LU model class comes from the locked training sources on PYTHONPATH, which engineer.py imports.

Usage: python generate_lu.py {smoke|main} OUT_DIR
"""
import hashlib, json, os, random, sys, time
from pathlib import Path, PosixPath

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import torch
import engineer as eng

FROZEN_SHA256 = {
    'engineer.py': 'd383da6653a83221f30124b39c46367a12a879973cf79cdd1092ca603a6ad8da',
    'development_prompts.json': '98afaf4912ce4b2eda6183007f58fb0946941366940f6e32ae33528256a861d3',
    'tokenizer.json': '2e2e83f3586d8c15a6672a4c23be5fd5d4e41e07b276b0df5ced23e1f7a3b336',
    'known_prefixes_spot_audit.json': 'e32f31e6d31cbb0d5da58baf3d62866cd88860b64a21ac533a8adde48d4979a6',
}
CHECKPOINT = Path('/work/hdd/bicn/sshaik4/lgma_runs/tinystories_lu_gqa4_v2_h500k/gt_mha_lu/seed-0/checkpoint_final.pt')
CHECKPOINT_SHA256 = '49d931130701bd600ab6d5df9f4d6d9d9d5fbc0b7e9b0a2402872ea25b2c4d44'
DATA = Path(os.environ.get('DATA_DIR', '/work/hdd/bicn/anayak2/lgma_data/tinystories'))
MODEL_NAME = 'GT-MHA (LU)'
# Frozen main-run configuration (main_run/prepare_prompts.py).
CONFIG = {'run_id': 'tinystories-main-20260919-v1', 'samples_per_prompt': 5, 'max_new_tokens': 3000,
          'temperature': 1.0, 'top_k': 20, 'precision': 'bf16', 'context_length': 512,
          'stop_sequence': '<|endoftext|>', 'seed_master': 20260919}


def canonical_hash(s):
    return hashlib.sha256(s.strip().encode()).hexdigest()


def build_prompts(dev, token):
    """main_run/prepare_prompts.py, verbatim selection logic; also collects the character set."""
    for filename, expected in token['data_sha256'].items():
        assert eng.digest(DATA / filename) == expected, filename
    valid_text = (DATA / 'TinyStoriesV2-GPT4-valid.txt').read_text()
    stories = valid_text.split('<|endoftext|>')
    chars = set(valid_text)
    dev_hashes = {canonical_hash(stories[r['story_id']]) for r in dev['prompts']}
    candidates = {}; exclusions = {'short_or_no_boundary': 0, 'development': 0, 'validation_duplicate': 0}
    for i, s in enumerate(stories):
        cut = next((j for j in range(120, min(161, len(s))) if s[j].isspace()), None)
        if len(s) < 256 or cut is None:
            exclusions['short_or_no_boundary'] += 1; continue
        h = canonical_hash(s)
        if h in dev_hashes:
            exclusions['development'] += 1; continue
        if h in candidates:
            exclusions['validation_duplicate'] += 1; continue
        candidates[h] = (len(s), i, cut, h)
    train_matches = set(); train_count = 0
    with (DATA / 'TinyStoriesV2-GPT4-train.txt').open(encoding='utf-8') as f:
        pending = ''
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), ''):
            chars.update(chunk)
            parts = (pending + chunk).split('<|endoftext|>'); pending = parts.pop()
            for s in parts:
                train_count += 1; h = canonical_hash(s)
                if h in candidates: train_matches.add(h)
        if pending.strip():
            train_count += 1; h = canonical_hash(pending)
            if h in candidates: train_matches.add(h)
    exclusions['exact_training_overlap_after_strip'] = len(train_matches)
    eligible = sorted(r for h, r in candidates.items() if h not in train_matches)
    rng = random.Random(20260919); rows = []
    for b in range(4):
        pool = eligible[len(eligible) * b // 4:len(eligible) * (b + 1) // 4]; assert len(pool) >= 50
        for length, i, cut, h in rng.sample(pool, 50):
            s = stories[i]
            rows.append({'prompt_id': f'eval_{len(rows) + 1:03d}', 'story_id': i,
                         'story_sha256': hashlib.sha256(s.encode()).hexdigest(), 'canonical_story_sha256': h,
                         'length_quartile': b + 1, 'story_characters': length, 'prefix': s[:cut],
                         'prefix_characters': cut, 'reference_continuation': s[cut:]})
    assert len(rows) == 200 and not ({r['story_id'] for r in rows} & {r['story_id'] for r in dev['prompts']})
    assert not ({r['canonical_story_sha256'] for r in rows} & train_matches)
    record = {'dataset_hashes': token['data_sha256'], 'selection_seed': 20260919, 'train_stories_scanned': train_count,
              'eligible_stories': len(eligible), 'exclusions': exclusions,
              'overlap_note': 'Exact full-story comparison after stripping outer whitespace; no near-duplicate or prefix-overlap claim. Validation was used for checkpoint selection.',
              'prompts': rows}
    return record, chars


def main():
    mode, out = sys.argv[1], Path(sys.argv[2])
    assert mode in ('smoke', 'main')
    for name, expected in FROZEN_SHA256.items():
        assert eng.digest(ROOT / name) == expected, f'{name} differs from the frozen copy'
    token = json.loads((ROOT / 'tokenizer.json').read_text()); vocab = token['vocabulary']
    stoi = {c: i for i, c in enumerate(vocab)}
    dev = json.loads((ROOT / 'development_prompts.json').read_text())
    known = json.loads((ROOT / 'known_prefixes_spot_audit.json').read_text())
    out.mkdir(parents=True, exist_ok=True)

    # Prompts: rebuild and check against every saved frozen prefix before anything else.
    started = time.monotonic()
    record, chars = build_prompts(dev, token)
    by_id = {p['prompt_id']: p for p in record['prompts']}
    mismatched = [k for k, v in known.items() if by_id[k]['prefix'] != v]
    assert not mismatched, f'rebuilt prompts differ from the frozen prefixes: {mismatched}'
    vocab_is_sorted_charset = sorted(chars) == vocab  # recorded; the vocabulary hash is already locked
    prompt_path = out / 'evaluation_prompts.json'
    prompt_bytes = json.dumps(record, ensure_ascii=False, indent=2)
    if prompt_path.exists():
        assert prompt_path.read_text() == prompt_bytes, 'existing prompt file differs'
    else:
        prompt_path.write_text(prompt_bytes)
    print(json.dumps({'prompts_rebuilt': len(record['prompts']), 'known_prefixes_matched': len(known),
                      'vocab_is_sorted_train_valid_charset': vocab_is_sorted_charset, 'eligible_stories': record['eligible_stories'], 'exclusions': record['exclusions'],
                      'train_stories_scanned': record['train_stories_scanned'],
                      'prompt_file_sha256': eng.digest(prompt_path), 'seconds': round(time.monotonic() - started, 1)}), flush=True)

    # Model: locked LU sources, strict load, checkpoint hash checked before and after loading.
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert eng.digest(CHECKPOINT) == CHECKPOINT_SHA256
    with torch.serialization.safe_globals([PosixPath]):
        ckpt = torch.load(CHECKPOINT, map_location='cpu', mmap=True, weights_only=True)
    config = dict(ckpt['model_config']); assert config['context_length'] == 512
    model = eng.TinyTransformerLM(vocab_size=len(vocab), **config)
    model.load_state_dict(ckpt['model_state'], strict=True)
    step = ckpt['step']; del ckpt
    model = model.cuda().eval()
    lgma_dir = Path(sys.modules[eng.TinyTransformerLM.__module__].__file__).parent
    metadata = {'model': MODEL_NAME, 'checkpoint': str(CHECKPOINT), 'checkpoint_sha256': CHECKPOINT_SHA256,
                'checkpoint_step': step, 'model_config': config,
                'parameters': sum(p.numel() for p in model.parameters()), 'vocab_size': len(vocab),
                'torch_version': torch.__version__, 'gpu': torch.cuda.get_device_name(),
                'slurm_job_id': os.getenv('SLURM_JOB_ID'), 'generation_config': CONFIG,
                'frozen_file_sha256': FROZEN_SHA256, 'runner_sha256': eng.digest(Path(__file__)),
                'prompt_file_sha256': eng.digest(prompt_path),
                'model_source_sha256': {p.name: eng.digest(p) for p in sorted(lgma_dir.glob('*.py'))},
                'model_source_dir': str(lgma_dir)}

    # Engineering gate (engineer.py main): cache parity and repeated-generation reproducibility.
    p0 = dev['prompts'][0]
    checks = eng.parity(model, stoi, p0['prefix'] + p0['reference_continuation'])
    (out / f'parity_{mode}.json').write_text(json.dumps(checks, indent=2))
    assert all(r['passed'] for r in checks), 'Logit validation failed; inspect parity json'
    a = eng.generate(model, stoi, vocab, p0['prefix'], eng.seed_for(p0['prompt_id']), 64)
    b = eng.generate(model, stoi, vocab, p0['prefix'], eng.seed_for(p0['prompt_id']), 64)
    assert a == b, 'Repeated generation differed'
    print(json.dumps({'parity_passed': True, 'checks': len(checks),
                      'max_probability_error': max(r['max_probability_error'] for r in checks),
                      'reproducibility_passed': True}), flush=True)

    prompts = record['prompts']
    if mode == 'smoke':
        prompts, samples, cap = prompts[:2], 1, 64
        path = out / 'smoke_generations.jsonl'
    else:
        samples, cap = CONFIG['samples_per_prompt'], CONFIG['max_new_tokens']
        path = out / 'generations.jsonl'
        assert not path.exists(), 'Refusing to overwrite results'
    (out / f'metadata_{mode}.json').write_text(json.dumps(metadata, indent=2))
    # Warm up on the development set only, as generate_main.py does; not part of the outputs.
    eng.generate(model, stoi, vocab, p0['prefix'], 0, 32)
    with path.open('w' if mode == 'smoke' else 'x') as f:
        for p in prompts:
            for sample in range(samples):
                seed = int.from_bytes(hashlib.sha256(
                    f"{CONFIG['run_id']}:{CONFIG['seed_master']}:{p['prompt_id']}:{sample}".encode()).digest()[:4], 'big')
                torch.cuda.synchronize(); start = time.perf_counter()
                row = eng.generate(model, stoi, vocab, p['prefix'], seed, cap=cap)
                torch.cuda.synchronize(); elapsed = time.perf_counter() - start
                row.update({'run_id': CONFIG['run_id'], 'model': MODEL_NAME, 'checkpoint_sha256': CHECKPOINT_SHA256,
                            'prompt_id': p['prompt_id'], 'story_id': p['story_id'], 'prompt': p['prefix'],
                            'sample_index': sample, 'end_to_end_seconds': elapsed,
                            'operational_char_tokens_per_second': row['generated_tokens_including_stop'] / elapsed,
                            'within_context_excerpt': row['completion'][:320],
                            'excerpt_evaluator_cut': len(row['completion']) > 320,
                            'gpu': torch.cuda.get_device_name()})
                f.write(json.dumps(row, ensure_ascii=False) + '\n'); f.flush()
            print(json.dumps({'model': MODEL_NAME, 'prompts_done': int(p['prompt_id'].split('_')[1]),
                              'last_finish': row['finish_reason'], 'last_tokens': row['generated_tokens_including_stop']}), flush=True)
    if mode == 'main':
        (out / 'complete.json').write_text(json.dumps({'status': 'generation_complete', 'samples': 1000,
                                                       'judge_status': 'not run'}, indent=2))
    print('GENERATION_DONE', mode, flush=True)


if __name__ == '__main__':
    main()
