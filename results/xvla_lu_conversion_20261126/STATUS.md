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

## Checkpoints (on Palmetto, `/scratch/shahils/xvla_lu/converted/`)

| File | What it is | Held-out action error vs original |
|---|---|---|
| `lu_h4_k100.pt` | LU conversion, no healing | 8.6% |
| `lu_h4_k100_distill.pt` | + MSE distillation, 2k steps | 6.8% |
| `lu_h4_k100_distill_xvla.pt` | + X-VLA-loss distillation, 4k steps | 6.7% |
| `lu_h4_k100_dagger1.pt` | MSE model + on-policy round, X-VLA loss, 3k steps | 5.5% |

Load any of them with `serve.py --converted <file> --fast`, or `apply_lu_structure` plus `load_state_dict`, followed by `export_fast`. `/scratch` is purge-prone, so copy the final checkpoint somewhere durable, for example your HF repo.

## Possible next steps

- On-policy round starting from the X-VLA-loss model, the best full-evaluation LU so far, to see whether it closes the remaining 0.8-point long-horizon gap.
- Fewer heads per base (more bases) on the policy only, to trade parameters for accuracy. Policy blocks 3–10 had the largest QK error.

## Infrastructure notes

- H100 EGL rendering is unreliable for LIBERO: it either stalls (10–30 s per step) or aborts. A40 and L40S render normally. See `scripts/mini_screen.sh` for the same-node original-vs-converted test that showed this.
- All compute ran inside Slurm allocations. Nothing ran on the login node except the `srun` client.
