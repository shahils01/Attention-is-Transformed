# TinyStories GPT-Eval generations: LU GT-MHA seed 0 (submitted 2026-12-06)

This run generates the GT-MHA (LU, `v2_h500k`, seed 0, step 250,000, sha256 `49d93113…`) completions for the paper's generation-quality comparison. It follows the frozen protocol in `../tinystories_protocol_v1` (`main_run/generate_main.py`). Only the model class differs.

- **Copied frozen files.** `engineer.py`, `tokenizer.json` and `development_prompts.json` are byte-identical to the frozen copies, and `generate_lu.py` checks their hashes. The tokenizer's vocabulary and data hashes equal the LU protocol's locks.
- **Prompts.** The frozen `evaluation_prompts.json` and `run_manifest.json` were deleted by the Palmetto scratch purge. `generate_lu.py` rebuilds the 200 prompts with `prepare_prompts.py`'s selection code from the same hashed data. It then requires them to match the 20 frozen prefixes saved by the 2026-09-25 judge spot audit (`known_prefixes_spot_audit.json`, eval_009 to eval_172) before generating.
- **Sampling.** Generation uses `engineer.generate`: T = 1.0, top-k 20, BF16, a 512-character sliding window, a 3,000-character cap and five samples per prompt. The seeds come from run_id `tinystories-main-20260919-v1` and master seed 20260919, which is the baseline seed for each (prompt, sample).
- **Engineering gate.** Before generating, the job runs `engineer.parity` (cached against uncached logits, with fixed tolerances) and a repeated-generation check on this checkpoint.
- **Hardware.** The job runs on one GH200 on DeltaAI with torch 2.12.0, under sshaik4 and account bicn-dtai-gh. The baseline generations used an A100 40GB.

| Job | Mode | What |
|---|---|---|
| 3737985 | smoke | prompt rebuild and check, engineering gate, 2 prompts × 1 sample × 64 characters |
| 3737986 | main (afterok smoke) | 200 prompts × 5 samples |

The job directory is `/work/hdd/bicn/sshaik4/lgma_jobs/tinystories_lu_generation_20261206/`, with `code/`, `output/` and `logs/`. The model sources are `/work/hdd/bicn/sshaik4/lgma_runs/tinystories_lu_gqa4_v2_h500k/sources/src` on `PYTHONPATH`. The judge (GPT-4.1) has not been run.
