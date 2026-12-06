# LU value maps for LU GT-MHA (2026-12-05)

Question: does LU GT-MHA train better when the value side is parameterized like the query side? Each base trains one value projection, and every non-anchor head maps the base's aggregated values by its own LU map, V_h = L_h diag(exp(s_h)) U_h.

Context: BERT LU is behind MHA, GQA and the earlier generator-based GT-MHA variants on every matched seed (`../bert_lu_head_diversity_20261130/README.md`). The earlier variants carried a value transform; LU did not. A per-head linear value map folds into that head's output projection, so it adds no expressive power. It changes the parameterization the optimizer sees, which is what this tests. The generator-based pilot (`../../deltaai/bert_lu_value_pathway_20261201/`) was cancelled before it ran in favour of this LU version.

## Model

- One value projection per base (as before), so the KV cache is unchanged: one key and one value per base.
- Head 0 of each base keeps the identity; heads 1–3 apply L diag(exp(s)) U to the aggregated values before the output projection.
- Initialization equals the query factors: off-diagonal entries N(0, 0.02/√64), log pivots N(0, 0.02).
- Inference: the maps fold exactly into the output projection (`fold_lu_attention`), so the deployed model is the same GQA layer as plain LU.
- Cost per layer (d_model 1024, 16 heads of 64, 4 bases): 12 × 64² = 49,152 extra trainable parameters (1,884,160 → 1,933,312). BERT (12 heads in 4 bases of 3): 8 × 64² = 32,768 per layer.

## Code (this branch)

- `src/lgma/attention.py`: `value_transform="lu"` in LU mode (`value_lu_lower`, `value_lu_upper`, `value_lu_log_diag`; `compute_value_lu_factors`); applied after aggregation for non-anchor heads only; `compute_value_transforms` returns all 16 maps for the fold path.
- `src/lgma/transformer.py`: the `gt_mha_lu` factory accepts `value_transform` `none` or `lu`.
- `src/lgma/lu_export.py`: folds the value maps into the GQA output projection.
- `src/lgma/accounting.py`: `lu_value_parameters`, kept apart from `lu_metric_parameters`.
- `src/lgma/diagnostics.py`: gradient norm `grad_norm_lu_value_factors`, kept apart from the query factors.
- `experiments/train_tinystories.py`: `--value_transform lu`; the value factors are recorded with the initialization.
- `tests/test_lu_value_maps.py`: per-head FP64 reference (forward and all gradients, value groups 2 and 3, with and without folding), shapes, initialization, determinants, parameter and cache accounting, identity factors equal plain LU, incremental decoding, export to GQA, gradient-norm groups, factory and validation.

## Snapshots

| Run | Source | Revision | Changes (patch in `snapshots/`) |
|---|---|---|---|
| TinyStories, DeltaAI | protocol `tinystories_lu_gqa4_v3_luvalues_h500k`, from `v2_h500k` (d742a28) | `74f4edb` | the modules above, the LU arm's `value_transform: "lu"`, the structure check for value factors, the paired initialization, new receipt |
| TinyStories, Palmetto | protocol `tinystories_lu_gqa4_palmetto_v3_luvalues_h500k`, from `palmetto_v2_h500k` (4855cff) | `3731fed` | the same |
| BERT, DeltaAI | from the cancelled pilot (c0def5b) | `9b72635` | the modules above, `lu_value_maps` / `--lu-value-maps`, BERT test, launchers |

`snapshots/make_v3.py` derived both TinyStories protocols from their v2 lineages. Apart from the LU arm's value maps the protocols equal `v2_h500k`: lr 3e-4, 50k hold, 500k cosine horizon, stop at 250k, same data, batch, seeds and evaluation.

Paired initialization: the model is first drawn exactly as the plain LU arm at the same seed, so every shared tensor (backbone, Q/K/V/O and the query LU factors) equals the plain LU run's initialization; the value factors are then drawn per attention module from their own qualified seed (`tests/test_tinystories_lu_values_protocol.py` checks this tensor by tensor).

The BERT run uses the flags of `bert_base_lu_wikitext103_seed{42,43,44}_v1` plus `--lu-value-maps` (WikiText-103, 100,000 steps, lr 5e-5, 10,000 warmup, batch 32 × 4 × 2, sequence 128, BF16, fixed validation mask 17029, seed 42).

## Tests

| Job | What | Result |
|---|---|---|
| Palmetto 22130629 (`tests/test_job.sh`, CPU) | Branch: value-map, LU, export, accounting, attention and KV-cache tests (torch 2.5.1) | 131 passed, 2 skipped (CUDA) |
| | BERT snapshot: value-map, LU, attention tests and the BERT LU tests | 130 passed, 2 skipped |
| | Both TinyStories lineages (training environment, torch 2.9.0): new protocol test, value-map and LU tests, older protocol tests | 53 passed, 3 skipped; 3 failed, 1 error, none from this change (below) |
| Palmetto 22130647, 22130672 (`tests/recheck_job.sh`) | The failing older tests alone, on both new lineages and on the unchanged `palmetto_v2_h500k` source | Exposure test fails identically on v2 (it still expects the 250k schedule of v1); the resume tests pass on all three when run alone |

The error is the CUDA-guard test, which needs a GPU (the job was CPU-only). In the full run the two resume tests ran after that CUDA error and failed; alone they pass on v2 and both v3 lineages.

## Jobs

| Run | Account / cluster | Job | Hardware |
|---|---|---|---|
| TinyStories seed 0 | sshaik4, DeltaAI | 3727471 | 4 GH200; cancelled 2026-12-06 at checkpoint 16,000 (below) |
| TinyStories seed 100 | Palmetto | 22130693, then 22160178 | 4 H100 or H200; 22130693 (nodeai07, 4 H100) failed 2026-12-05 at the step-1000 checkpoint; 22160178 (nodeai07 excluded) cancelled 2026-12-06 before it started (below) |
| BERT preflight (tests on GPU, four-rank two-step run and resume) | anayak2, DeltaAI | 3727477 | 4 GH200; passed 2026-12-05 (95 tests, run and resume, attention parameters 14,979,072 = 14,585,856 + 12·8·64²) |
| BERT seed 42 training | anayak2, DeltaAI | 3727478 | 4 GH200; queued on priority after the preflight (estimated start 2026-12-06 04:00) |

All submitted 2026-12-04 (CST/EST evening).

- TinyStories DeltaAI: cohort `/work/hdd/bicn/sshaik4/lgma_runs/tinystories_lu_gqa4_v3_luvalues_h500k`, launcher and W&B uploader in `launchers/` (W&B run `ts-lu-deltaai-v3luv-h500k-s0`).
- TinyStories Palmetto: sources `/scratch/shahils/lu-training-sources/tinystories-lu-palmetto-v3-luvalues-h500k`, cohort `/scratch/shahils/lgma_runs/tinystories_lu_gqa4_palmetto_v3_luvalues_h500k` (W&B run `ts-lu-palmetto-v3luv-h500k-s100`).
- BERT: `/work/hdd/bicn/anayak2/lgma_jobs/bert_lu_value_maps_seed42_20261205`, run directory `/work/hdd/bicn/anayak2/lgma_runs/bert_base_lu_valuelu_wikitext103_seed42_v1`.

## First steps (2026-12-06)

| Step | Plain LU seed 0 (`v2_h500k`, DeltaAI) | LU values seed 0 (DeltaAI, 3727471) | Plain LU seed 100 (`palmetto_v2_h500k`) | LU values seed 100 (Palmetto, 22130693) |
|---|---|---|---|---|
| 500 | 0.965 | 0.997 | 0.986 | 0.985 |
| 1000 | 0.671 | | 0.674 | 0.677 |

- Both runs log `grad_norm_lu_value_factors` (0.0078 at step 600 on DeltaAI), so the value factors are present and training.
- Throughput on 4 GH200: 1.20M tokens/s with LU values against 1.30M for plain LU (about 8% slower), so 250k steps take about 61 hours.
- Palmetto 22130693 failed at step 1000 inside the checkpoint's RNG gather (`dist.gather_object`: `NCCL Error 1: unhandled cuda error`) on nodeai07, before writing its first checkpoint. The v3 sources leave that code unchanged from `palmetto_v2_h500k`, whose seed-100 run passed the same gather at every checkpoint on nodeai05, so the cause looks like the node. Resubmitted as 22160178 with `--exclude=nodeai07`; the launcher moves the attempt without a checkpoint to `aborted_attempts/` and starts again from the same seeded initialization.

## TinyStories runs cancelled (2026-12-06)

Both TinyStories value-map runs were cancelled at the user's request. Plain LU GT-MHA already gives the TinyStories result: full-validation NLL 0.2869 ± 0.0003 over seeds 0, 100 and 200, with 22.61M attention parameters (`../tinystories_lu_v2_h500k_eval_20261205`). The BERT value-map run decides whether value maps become part of the method. If they do, TinyStories will need them too.

- DeltaAI seed 0 (3727471) stopped at checkpoint 16,000 (training loss 0.344). Checkpoints 15,000 and 16,000 stay in `/work/hdd/bicn/sshaik4/lgma_runs/tinystories_lu_gqa4_v3_luvalues_h500k/gt_mha_lu/seed-0`, so the run can resume from there.
- Palmetto seed 100 (22160178) never started. Cancelling it also frees the Palmetto H100/H200 queue for the BERT value-map job.
- Neither run has a full-validation evaluation, so neither is a result.

Comparisons: TinyStories seeds 0 and 100 against the plain LU runs of the same seeds (`v2_h500k`) on the full-validation evaluation; BERT seed 42 against `bert_base_lu_wikitext103_seed42_v1` (2.158 at step 100,000) on the fixed validation mask.
