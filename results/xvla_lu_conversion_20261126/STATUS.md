# X-VLA-Libero → LU GT-MHA conversion (Palmetto, 2026-11-26)

Final results. The recommended checkpoint is `lu_h4_k100_distill_xvla.pt`, uploaded to [shahils/GT-MHA › X-VLA-Libero LU Checkpoints/lu_h4_k100_distill_xvla](https://huggingface.co/shahils/GT-MHA/tree/main/X-VLA-Libero%20LU%20Checkpoints/lu_h4_k100_distill_xvla) with its README, summary, source tarball and SHA-256 manifest (checkpoint SHA-256 `9d4e8099…1548a`, verified against the Hub). Workspace: `/scratch/shahils/xvla_lu`. Checkpoint: [2toINF/X-VLA-Libero](https://huggingface.co/2toINF/X-VLA-Libero), SHA-256 verified.

## What was converted

All 48 token-attention blocks were converted, with 4 heads per base everywhere and condition cap κ=100. DaViT channel attention (channels attend to channels) is left unchanged.

| Part | Layers | Heads → bases | Mean QK error | Mean OV error |
|---|---|---|---|---|
| DaViT window attention | 12 | 8/16/32/64 → 2/4/8/16 | 0.04–0.26 | 0.22–0.53 |
| Florence-2 text encoder | 12 | 16 → 4 | 0.04–0.07 | 0.14–0.19 |
| Policy transformer | 24 | 16 → 4 | 0.06–0.27 (worst in blocks 3–10) | 0.03–0.27 |

Calibration used 256 observations recorded by the X-VLA server during the baseline screen. No demonstrations were needed.

## Parameters and latency

H100 80GB, 10 denoising steps, median ms. "Compact" uses the cached LU expansion (`export_fast`); "folded" folds M into full query weights.

| Variant | Params (+buffers) | Converted attention | B1 FP32 | B8 FP32 | B1 BF16 | B8 BF16 |
|---|---|---|---|---|---|---|
| Original | 879.7M | 207.0M | 114.7 | 421.0 | 62.1 | 86.5 |
| LU compact, repeated K/V | **766.0M (−12.9%)** | **90.6M (2.3× fewer)** | **110.5 (−4%)** | **367.2 (−13%)** | 80.6 | 88.3 |
| LU compact, `enable_gqa` | 766.0M | 90.6M | 117.7 | 404.2 | 77.2 | 83.7 |
| LU folded, repeated K/V | 802.1M (−8.8%) | 129.4M | 110.7 | 385.1 (−9%) | 67.8 | 81.6 (−6%) |

FP32, the precision the X-VLA server deploys in, gets faster with LU. Eager BF16 at batch 1 is limited by kernel-launch overhead, so LU's extra kernels per layer cost more than its FLOPs save there.

The next table compiles the policy transformer, which runs 10× per action chunk, with `torch.compile(mode="reduce-overhead")` (CUDA graphs) for both models. Same H100, median ms (`bench_compile.py`).

| Variant | Params | B1 FP32 | B8 FP32 | B1 BF16 | B8 BF16 |
|---|---|---|---|---|---|
| Original, compiled | 879.7M | 96.9 | 417.1 | 44.0 | 83.9 |
| LU compact, compiled | **766.0M** | 93.3 (−4%) | **360.9 (−13%)** | 46.3 (+5%) | 76.6 (−9%) |
| LU folded, compiled | 802.1M | **92.4 (−5%)** | 380.6 (−9%) | **43.4 (−1%)** | **75.0 (−11%)** |

Once compiled, LU folded matches or beats the original in every setting, and LU compact gives the largest parameter saving and FP32 throughput gain. The gains are modest (1–13%) because only attention projections shrink. The MLPs, DaViT channel attention and the rest of the vision encoder are unchanged.

## LIBERO screens (10 trials per task, 400 episodes)

| Model | Spatial | Object | Goal | Long | Total |
|---|---|---|---|---|---|
| Original X-VLA-Libero | 95 | 100 | 98 | 96 | **389 (97.25%)** |
| LU, converted, no healing | 84 | 91 | 73 | 53 | 301 (75.25%) |
| LU + distillation (MSE, 2k steps) | 95 | 98 | 99 | 77 | **369 (92.25%)** |
| Same model, second run (on-policy recording) | 95 | 99 | 100 | 79 | 373 (93.25%) |
| **LU + on-policy round 2** (X-VLA loss, 3k steps) | **96** | **100** | **98** | **93** | **387 (96.75%)** |
| **LU + X-VLA-loss distillation only** (4k steps, no on-policy data) | **96** | **99** | **96** | **97** | **388 (97.0%)** |

The ablation shows that the loss is the main fix. Distilling with X-VLA's own training loss (position ×500, rotation ×10, gripper BCE against the original's probabilities) restores even the long-horizon suite, with no on-policy data. Plain MSE on raw outputs lets the large gripper logits dominate and under-weights the small position values that matter most over long horizons.

### Full evaluation (50 trials per task, 2,000 episodes)

| Model | GPU | Spatial | Object | Goal | Long | Total |
|---|---|---|---|---|---|---|
| Original X-VLA-Libero | L40S | 487 | 492 | 487 | 481 | **1947 (97.35%)** |
| **LU + X-VLA-loss distillation** | L40S | 486 | 492 | 488 | 477 | **1943 (97.15%)** |
| LU + on-policy round 2 | A40 | 487 | 492 | 492 | 466 | 1937 (96.85%) |

X-VLA reports a 98.1% average and notes that converting to the Hugging Face format costs about 1%.

**Conclusion:** the X-VLA-loss LU model matches the original within sampling noise. Overall it scores 97.15% against 97.35%, where one standard error of the difference is about 0.5 points. On the long suite it scores 95.4% against 96.2%, where one standard error is about 1.3 points. It does this with 12.9% fewer parameters and 2.3× smaller attention, and it is faster once compiled.

On-policy round 2 is slightly worse on long-horizon tasks (93.2%, about 2σ below the original). It started from the MSE-distilled student, so it carried over that model's errors. Per-episode tallies are in `screens/screen_tallies.tsv`.

Distillation matches the original's denoiser at every step of the original's own sampling path, on recorded observations. It restores the three short suites to baseline but leaves a long-horizon gap, which points to compounding error.

On-policy round 2 fixes most of that gap. It runs the distilled student in LIBERO, records the 2,867 states the student actually visits, and distills again on those plus the original recordings, with targets from the original model. Long-horizon success rises from 77 to 93. Held-out action error reaches 5.5%, the best of all runs (MSE-distilled: 6.8%).

## Follow-up 1: on-policy round from the X-VLA-loss model

The X-VLA-loss model was rolled out on LIBERO (that run scored 392/400, with Long at 100/100) and its 2,383 visited states were recorded. It was then distilled for 3,000 more steps on baseline plus on-policy data, using the X-VLA loss, batch 16 and gradients on 3 steps, on an A100. Held-out action error fell from 6.7% to **5.3%**, the best of any LU model.

| Full eval (2,000 episodes, L40S) | Spatial | Object | Goal | Long | Total |
|---|---|---|---|---|---|
| Original | 487 | 492 | 487 | 481 | 1947 (97.35%) |
| LU + X-VLA loss | 486 | 492 | 488 | 477 | 1943 (97.15%) |
| LU + X-VLA loss + on-policy round | **490** | **495** | **492** | 469 | **1946 (97.30%)** |

The on-policy round matches the original overall and is the best LU model on the three short suites, but it does not close the long-horizon gap: Long falls to 93.8%, about 1.7σ below the original. Both on-policy runs show this pattern. The likely reason is that the student's recorded states are dominated by situations it already handles, so the extra data sharpens common behaviour rather than fixing rare long-horizon failures.

## Follow-up 2: compression sweep (fewer bases)

The same recipe was run at each compression level: convert, then 4,000 steps of X-VLA-loss distillation (batch 16, 3 gradient steps). "Heads per base" applies to every converted layer and is capped at the layer's head count, so DaViT stage 0 (8 heads) uses 1 base from 8 heads per base upward. Parameters include buffers. Latency is H100, compiled policy, median ms.

| Heads per base | Bases (16-head layers) | Params | Converted attention | Held-out error | Screen (400) | Full eval (2,000) | Compact B8 FP32 | Folded B1 BF16 | Folded B8 BF16 |
|---|---|---|---|---|---|---|---|---|---|
| Original (MHA) | 16 | 879.7M | 207.0M | — | 97.25% | 97.35% | 417.1 | 44.0* | 83.9* |
| 4 | 4 | 766.0M (−12.9%) | 90.6M | 6.7% | 97.0% | 97.15% | 360.9 | 43.4 | 75.0 |
| 8 | 2 | 746.6M (−15.1%) | 71.2M | 6.6% | 97.0% | 97.15% | 355.0 | 42.7 | 74.4 |
| 16 | 1 | **736.9M (−16.2%)** | **61.5M** | 7.0% | 97.0% | **97.15%** | **343.8 (−18%)** | **42.5** | **74.3** |

Full-evaluation breakdown (2,000 episodes on L40S; Spatial / Object / Goal / Long):

| Heads per base | Spatial | Object | Goal | Long | Total |
|---|---|---|---|---|---|
| Original | 487 | 492 | 487 | 481 | 1947 (97.35%) |
| 4 | 486 | 492 | 488 | 477 | 1943 (97.15%) |
| 8 | 484 | 489 | 488 | 482 | 1943 (97.15%) |
| 16 | 489 | 496 | 485 | 473 | 1943 (97.15%) |

The 16-heads-per-base run was preempted during Long, so its Long suite was rerun separately at 50 trials (`full50_lu_h16_distill_xvla_long`) and combined with the three suites that had finished. Suites are evaluated independently, so the combination is valid.

\* The original has no compact or folded form; its compiled BF16 figures are shown in those columns.

Per-suite screens: h8 scored 93/99/97/99 and h16 scored 96/100/97/95. Their totals are identical, but the split varies by up to 4 points per suite, so screen noise exceeds the differences between compression levels.

**Conclusion:** accuracy is flat across compression levels. All three LU models score exactly 1943/2000, 0.2 points below the original, which is within sampling noise (SE about 0.5 points). Per-suite differences of up to 9 episodes are also within noise. The best choice is maximum compression, one shared base per 16-head layer: −16.2% parameters, 3.4× smaller attention, and −18% batch-8 FP32 latency once compiled, at no measurable accuracy cost. Pushing compression further would mean shrinking parts LU leaves untouched: the output projections, the MLPs and DaViT channel attention.

## Follow-up 3: GQA and collaborative MHA baselines

The two baselines went through the identical pipeline: the same calibration observations, activation-aware conversion of all 48 token-attention blocks, 4,000 steps of X-VLA-loss distillation (batch 16, 3 gradient steps), full 2,000-episode LIBERO evaluation on L40S, and compiled latency on H100.

- **GQA:** the shared key/value subspace per group is fitted to the whitened bilinear forms. Queries stay free per head, and values share a subspace with outputs folded per head (`fit_gqa_heads`).
- **Collaborative MHA** (Cordonnier et al.): an activation-aware CP decomposition `B_h ≈ U·diag(m_h)·Vᵀ`, fitted jointly for all heads by alternating least squares (`fit_collaborative_heads`). Values and outputs are copied exactly.

The baselines are matched to LU per compression level. GQA uses the same number of key/value groups as LU bases. Collaborative uses a shared Q/K width R equal to LU's shared projection width (bases × head dim). Both baselines keep full per-head queries (GQA) or values (collaborative), so they have more parameters than LU at every level.

| Level | Method | Params | Held-out error | Spatial | Object | Goal | Long | Full eval | Compiled B8 FP32 | Compiled B1 BF16 |
|---|---|---|---|---|---|---|---|---|---|---|
| — | Original MHA | 879.7M | — | 487 | 492 | 487 | 481 | **1947 (97.35%)** | ~417 | ~43.8 |
| 4 heads/base | LU | **766.0M** | 6.7% | 486 | 492 | 488 | 477 | **1943 (97.15%)** | **360.9** | 43.4† |
| | GQA (4 groups) | 801.8M | 6.5% | 485 | 490 | 494 | 472 | 1941 (97.05%) | 406.6 | 49.4 |
| | Collaborative (R=256) | 802.1M | 7.0% | 488 | 496 | 493 | 471 | **1948 (97.40%)** | 417.8 | 52.2 |
| 8 heads/base | LU | **746.6M** | 6.6% | 484 | 489 | 488 | 482 | 1943 (97.15%) | **355.0** | 42.7† |
| | GQA (2 groups) | 788.9M | 6.2% | 488 | 490 | 490 | 478 | **1946 (97.30%)** | 397.3 | 48.7 |
| | Collaborative (R=128) | 789.0M | 6.7% | 483 | 492 | 491 | 471 | 1937 (96.85%) | 395.2 | 50.4 |
| 16 heads/base | LU | **736.9M** | 7.0% | 489 | 496 | 485 | 473 | **1943 (97.15%)** | **343.8** | 42.5† |
| | GQA (1 group = MQA) | 782.4M | 6.6% | 491 | 493 | 490 | 465 | 1939 (96.95%) | 392.2 | 48.9 |
| | Collaborative (R=64) | 782.5M | 6.8% | 486 | 496 | 492 | 463 | 1937 (96.85%) | 376.8 | 49.7 |

† LU's folded inference form. Its compact form at batch 1 BF16 is 46.3 / 45.6 / 44.8 ms. LU's B8 FP32 column uses the compact form. Baseline parameter counts are exact counts from layer shapes; LU counts are measured and include buffers.

**Conclusion:** accuracy is statistically tied across all three methods and all compression levels. Every full evaluation lands between 96.85% and 97.40%, against 97.35% for the original, and one standard error is about 0.5 points. What separates the methods is cost.

- **Parameters:** LU uses 35–46M fewer parameters than either baseline at the same level. GQA keeps full-width per-head queries and collaborative keeps full per-head values, while LU shares both through one base projection plus per-head LU factors.
- **Speed:** LU is the fastest in every compiled setting. Both baselines are 5–8 ms slower than the original at batch 1 BF16, while LU folded is 1–3% faster than the original. Collaborative at R=256 is also the slowest at batch 8 BF16 (103.1 ms against 83.7 ms for the original), because it keeps full per-head values and adds a per-head mixing step on a wide shared Q/K.
- **Long horizons:** at maximum compression the baselines' long-horizon success drops to about 93%, against 94.6% for LU, though this is also within noise.

## DaViT channel attention: is sharing worth it?

Channel attention has the same projections as MHA: a fused `qkv` (C → 3C) and `proj` (C → C), 55.9M parameters across 12 blocks. But it attends channel to channel within groups of 32, with the score summed over the N spatial tokens, so GT-MHA's per-head metric has nowhere to act. The structure that does carry over is a shared base projection per bucket of groups, plus a 32×32 transform per group.

`scripts/measure_channel_attn.py` measured how well groups share subspaces, using 128 calibration observations and the token second moment as the metric. Window attention was measured identically as a reference. Values are parameter-weighted means over 12 blocks; full data is in `channel_attention_fit.json`.

| Bucket | Window: score error | Channel: score error | Channel Q / K / V energy lost | Channel weights saved |
|---|---|---|---|---|
| 2 | 3.9% | 22.0% | 15.9 / 13.0 / 10.6% | ~20M (2.3% of X-VLA) |
| 4 | 4.9% | 26.8% | 27.2 / 22.9 / 18.5% | ~31M (3.5%) |
| 8 | 5.0% | 28.0% | 34.1 / 29.1 / 23.4% | ~36M (4.1%) |

Channel-attention Q/K share about 5× worse than window attention, and even 2-group buckets lose 22% of the score matrix. Values share better than window attention's (18.5% vs 26.8% at bucket 4). The possible saving is small: about 3.5% of parameters, with negligible latency effect because DaViT runs once per action chunk. Full Q/K/V sharing is not recommended. If anything, value-only sharing at bucket 4 (about 10M weights) is the low-risk option.

## Checkpoints (on Palmetto, `/scratch/shahils/xvla_lu/converted/`)

| File | What it is | Held-out action error vs original |
|---|---|---|
| `lu_h4_k100.pt` | LU conversion, no healing | 8.6% |
| `lu_h4_k100_distill.pt` | + MSE distillation, 2k steps | 6.8% |
| `lu_h4_k100_distill_xvla.pt` | + X-VLA-loss distillation, 4k steps | 6.7% |
| `lu_h4_k100_dagger1.pt` | MSE model + on-policy round, X-VLA loss, 3k steps | 5.5% |
| `lu_h4_k100_xvla_dagger1.pt` | X-VLA-loss model + on-policy round, 3k steps | 5.3% |
| `lu_h8_k100_distill_xvla.pt` | 8 heads per base, X-VLA loss, 4k steps | 6.6% |
| `lu_h16_k100_distill_xvla.pt` | 16 heads per base (1 base), X-VLA loss, 4k steps — **best compression** | 7.0% |

Load any of them with `serve.py --converted <file> --fast`, or `apply_lu_structure` plus `load_state_dict`, followed by `export_fast`. `/scratch` is purge-prone, so copy the final checkpoint somewhere durable, for example your HF repo.

## Possible next steps

- On-policy round starting from the X-VLA-loss model, the best full-evaluation LU so far, to see whether it closes the remaining 0.8-point long-horizon gap.
- Fewer heads per base (more bases) on the policy only, to trade parameters for accuracy. Policy blocks 3–10 had the largest QK error.

## Infrastructure notes

- H100 EGL rendering is unreliable for LIBERO: it either stalls (10–30 s per step) or aborts. A40 and L40S render normally. See `scripts/mini_screen.sh` for the same-node original-vs-converted test that showed this.
- All compute ran inside Slurm allocations. Nothing ran on the login node except the `srun` client.
