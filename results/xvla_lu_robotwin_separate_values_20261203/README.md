# X-VLA RoboTwin 2.0: LU GT-MHA with separate value groups (2026-12-03)

## Why

In the X-VLA conversions the value side carries the largest error. Mean relative error over the 48 attention sites, from `../xvla_lu_robotwin_20261128/healing_metrics/rt2_*_k100.json`:

| Model | Query–key error | Value–output error | Attention parameters |
|---|---|---|---|
| LU 4/b | 0.111 | 0.211 | 92.6M |
| GQA 4/b | 0.067 | 0.211 | 129.4M |
| Collaborative 4/b | 0.093 | 0.000 | 129.6M |
| LU 16/b | 0.177 | 0.291 | 64.0M |
| GQA 16/b | 0.122 | 0.292 | 110.0M |
| Collaborative 16/b | 0.213 | 0.000 | 110.1M |

LU and GQA share one value projection per base; collaborative attention keeps every head's values. A value transform cannot lower this error: the converter already gives every head its own output projection fitted to the shared value subspace, and any per-head linear map on the values folds into that projection. What can lower it is a wider value subspace, so this change gives each LU base several value groups.

## Change

- `src/lgma/mha_conversion.py`: `fit_lu_heads(..., num_value_base_heads=)`. Value groups nest in the query-key bases. Within a base the anchor head stays first and greedy pairwise swaps choose which heads share a value group (maximising the captured whitened OV energy); each group gets its own top subspace and every head its own output projection. With the default (one value group per base) the fit is unchanged.
- `src/lgma/xvla_conversion.py`: `AttentionSite.num_value_base_heads`, `find_attention_sites(..., value_heads_per_base=)`, `convert_xvla(..., value_heads_per_base=)`, loading through `apply_lu_structure`, and `FastLUAttention` (the form the RoboTwin evaluation serves) with key and value group counts that differ. Checkpoints without the field load as before.
- `palmetto_scripts/convert.py`: `--value_heads_per_base` (0 = one value group per base); otherwise the Palmetto `scripts/convert.py`.
- `tests/test_xvla_conversion.py`: planted X-VLA stand-ins whose values are unshared, or shared in non-adjacent pairs, convert exactly with value groups of 1 or 2 heads (the per-base fit leaves more than 1% value error on them); reload and all four fast forms match.

Installed on Palmetto 2026-12-03 in `/scratch/shahils/xvla_lu/{lgma/src/lgma,lgma/tests,scripts}`; the files it replaced are in `/scratch/shahils/xvla_lu/sepval_20261203/backup_before_install`, hashes in `install_sha256.txt` there.

## Jobs

| Job | What | Result |
|---|---|---|
| Palmetto 22091445 | CPU tests (`test_job.sh`): `test_xvla_conversion.py`, `test_mha_conversion.py`, `test_fixed_base_lu.py` against a staged copy | 37 passed, 3 skipped (CUDA) |
| Palmetto 22091531 | Conversion only, one H100 (`convert_job.sh "4:2 4:1 16:4 16:1"`): LU 4/b with values in pairs and per head, LU 16/b with values in groups of 4 and per head; κ = 100, 256 calibration and 256 held-out recorded observations, as the earlier conversions | Completed 2026-12-03 14:20 EST in 41 min on nodeai07 |

Outputs: `/scratch/shahils/xvla_lu/converted/rt2_lu_h{H}_v{V}_k100.{pt,json}`.

## Conversion result (before distillation)

Mean relative error over the 48 sites; held-out action error is the relative L2 distance of the converted model's action chunks from the original's on 256 held-out recorded observations, same noise. The first six rows are the earlier conversions. Summaries and the job log are in `conversion/`.

| Model | Attention parameters | Query–key error | Value–output error | Held-out action error |
|---|---|---|---|---|
| LU 4/b, one value group per base | 92.6M | 0.111 | 0.211 | 6.2% |
| GQA 4/b | 129.4M | 0.067 | 0.211 | 4.3% |
| Collaborative 4/b | 129.6M | 0.093 | 0.000 | 2.0% |
| LU 16/b, one value group per base | 64.0M | 0.177 | 0.291 | 12.1% |
| GQA 16/b | 110.0M | 0.122 | 0.292 | 10.2% |
| Collaborative 16/b | 110.1M | 0.213 | 0.000 | 7.9% |
| **LU 4/b, values in pairs** (`rt2_lu_h4_v2_k100`) | 105.6M | 0.113 | 0.135 | 4.2% |
| **LU 4/b, values per head** (`rt2_lu_h4_v1_k100`) | 131.5M | 0.114 | 0.000 | 3.3% |
| **LU 16/b, values in groups of 4** (`rt2_lu_h16_v4_k100`) | 73.7M | 0.181 | 0.206 | 8.6% |
| **LU 16/b, values per head** (`rt2_lu_h16_v1_k100`) | 112.6M | 0.185 | 0.000 | 6.2% |

- Near the 110M budget of the 16/b baselines, LU 16/b with values per head (112.6M) is closer to the original than both: 6.2% against 7.9% (collaborative) and 10.2% (GQA). LU 4/b with values in pairs (105.6M) is closer still, 4.2%.
- LU 16/b with values in groups of 4 (73.7M) is closer than GQA 16/b (8.6% against 10.2%) with a third fewer attention parameters.
- At about 130M LU 4/b with values per head (3.3%) is behind collaborative 4/b (2.0%): with no value error on either side, collaborative's query–key fit is the better one at this level (0.093 against 0.114).
- The query–key errors differ slightly from the earlier LU conversions (0.113 against 0.111 at 4/b) because every layer is calibrated on the outputs of the already-converted layers before it.
- Held-out action error before distillation has not ranked RoboTwin success so far (the undistilled collaborative 4/b model had the lowest error and scored 3.1 ± 1.2 below its distilled version), so these numbers choose what to distill, not the result.

## Distillation and RoboTwin evaluation (queued 2026-12-03)

The two models near the 110M attention parameters of the 16/b baselines are distilled with the baselines' recipe, unchanged (`../xvla_lu_robotwin_20261128/palmetto_scripts/rt2_baseline_pipeline_job.sh TAG lu H`: X-VLA loss, 4,000 steps, batch 16, 3 gradient steps, lr 2e-5 and lr 5e-6; `TAG_best_distill_xvla.pt` links the lr with the lower held-out action error). The conversion step is skipped because `converted/TAG.pt` exists. Each evaluation (`rt2_eval_seed_job.sh TAG_best HALF SEED CHECKPOINT`, one L40, L40S or A40) starts only if the distillation job succeeds.

| Model | Distillation job | Seed 1 (tasks 1–25 / 26–50) | Seed 2 | Seed 3 |
|---|---|---|---|---|
| LU 16/b, values per head (`rt2_lu_h16_v1_k100`, 112.6M) | 22092603 | 22092604 / 22092605 | 22092606 / 22092607 | 22092608 / 22092609 |
| LU 4/b, values in pairs (`rt2_lu_h4_v2_k100`, 105.6M) | 22092610 | 22092611 / 22092612 | 22092613 / 22092614 | 22092615 / 22092616 |

They are compared with the pooled three-seed results of `../xvla_lu_robotwin_20261128/STATUS.md` (original 67.1, GQA 16/b 64.4, collaborative 16/b 64.7, GQA 4/b 66.1, collaborative 4/b 65.7).

### Distillation result (2026-12-03)

Both jobs completed on nodeai07 (one H100): 22092603 in 1 h 14 min, 22092610 in 1 h 12 min. The X-VLA conversion tests ran first in each job (9 passed). Held-out action error after 4,000 steps, same 256 held-out recorded observations and the same selection rule as the baselines (`../xvla_lu_robotwin_20261128/healing_metrics/*_best_distill_xvla.json`):

| Model | Attention parameters | lr 2e-5 | lr 5e-6 | Selected |
|---|---|---|---|---|
| LU 16/b, values per head | 112.6M | 8.1% | **2.8%** | 5e-6 |
| LU 4/b, values in pairs | 105.6M | 6.8% | **2.8%** | 5e-6 |
| LU 16/b, one value group per base | 64.0M | 4.8% | 3.5% | 5e-6 |
| LU 4/b, one value group per base | 92.6M | 6.9% | 3.8% | 5e-6 (hand-picked) |
| GQA 16/b | 110.0M | 4.7% | 4.3% | 5e-6 |
| Collaborative 16/b | 110.1M | 6.0% | 3.8% | 5e-6 |
| GQA 4/b | 129.4M | 5.0% | 3.5% | 5e-6 |
| Collaborative 4/b | 129.6M | 5.4% | 2.6% | 5e-6 |

- After distillation both new models are closer to the original than the 16/b baselines at the same size (2.8% against 3.8% and 4.3%), and about level with collaborative 4/b (2.6%), which has 15–24% more attention parameters.
- lr 2e-5 is worse for both new models than for any baseline (6.8–8.1%); every model selects 5e-6.
- As before, held-out error is a proxy and has not ranked RoboTwin success; the evaluation below decides.

Records and job logs are in `distillation/`. The selected checkpoints are `/scratch/shahils/xvla_lu/converted/rt2_lu_h{16_v1,4_v2}_k100_lr5e6_distill_xvla.pt`, linked as `..._best_distill_xvla.pt`.

The dependent evaluations started as the distillations finished. At 16:00 EST, LU 16/b seed 1 a/b and seed 2 a ran on L40 (vnode001–003), seed 2 b and seed 3 a on L40S (node0498); the other seven were waiting for GPUs.

## RoboTwin 2.0 Easy result (seeds 1–3, completed 2026-12-04)

50 tasks × 20 episodes per seed, the unseen-scene seeds 1–3 of `../xvla_lu_robotwin_20261128/STATUS.md`. Each (seed, task) is a unit of 20 scene-paired episodes; ± is one paired standard error over the 150 task-seeds. Computed by `../xvla_lu_robotwin_20261128/analyze.py` (the two models added as `lu_h16_v1` and `lu_h4_v2`); output in `robotwin/`.

Every model in this table has all 50 tasks on each of seeds 1, 2 and 3 (150 task-seeds).

| Model | Attention parameters | Success (%) | vs original (± 1 SE) | vs original by seed (1, 2, 3) |
|---|---|---|---|---|
| Original X-VLA (pooled runs) | | 67.1 | | |
| **LU 4/b, values in pairs** | 105.6M | **66.2** | −0.9 ± 0.7 | −0.8, −0.3, −1.6 |
| **LU 16/b, values per head** | 112.6M | **65.9** | −1.2 ± 0.7 | −2.3, −1.4, +0.1 |
| GQA 4/b | 129.4M | 66.1 | −1.0 ± 0.7 | −0.7, −2.4, +0.1 |
| Collaborative 4/b | 129.6M | 65.7 | −1.4 ± 0.7 | −0.6, −2.3, −1.2 |
| LU 4/b, one value group per base | 92.6M | 65.5 | −1.5 ± 0.7 | −1.0, −2.6, −1.0 |
| Collaborative 16/b | 110.1M | 64.7 | −2.4 ± 0.7 | −2.2, −2.6, −2.3 |
| GQA 16/b | 110.0M | 64.4 | −2.7 ± 0.7 | −3.8, −2.6, −1.7 |
| LU 16/b, one value group per base | 64.0M | 64.1 | −3.0 ± 0.7 | −3.1, −4.3, −1.5 |

Paired differences (percentage points, ± 1 SE; per-seed differences for seeds 1, 2, 3):

| Comparison | LU 16/b, values per head | LU 4/b, values in pairs |
|---|---|---|
| vs GQA 16/b (110.0M) | +1.5 ± 0.7 (+1.5, +1.2, +1.8) | +1.8 ± 0.7 (+3.0, +2.3, +0.1) |
| vs collaborative 16/b (110.1M) | +1.2 ± 0.7 (−0.1, +1.2, +2.4) | +1.5 ± 0.7 (+1.4, +2.3, +0.7) |
| vs GQA 4/b (129.4M) | −0.2 ± 0.7 (−1.6, +1.0, +0.0) | +0.1 ± 0.7 (−0.1, +2.1, −1.7) |
| vs collaborative 4/b (129.6M) | +0.2 ± 0.7 (−1.7, +0.9, +1.3) | +0.5 ± 0.7 (−0.2, +2.0, −0.4) |
| vs the same LU without separate values | +1.8 ± 0.7 (+0.8, +2.9, +1.6), vs LU 16/b | +0.6 ± 0.7 (+0.2, +2.3, −0.6), vs LU 4/b |

- At the 110M budget of the 16/b baselines both models are above GQA and collaborative attention, by 1.2 to 1.8 points (about 2 SE), on every seed but one per-seed difference (−0.1).
- Both are level with the 4/b baselines, which have 15–23% more attention parameters.
- Separate values helped LU 16/b clearly (+1.8 ± 0.7, all seeds positive) and LU 4/b less (+0.6 ± 0.7). The LU 16/b gain is the larger because its single shared value subspace had the larger error (0.291 against 0.211).
- These two models were chosen before evaluation (the two separate-value settings nearest 110M). The other two settings were added afterwards and evaluated whatever they scored (below). The comparisons above are the ones planned; no seeds or tasks were added or dropped.
- An interim read with 131 of 150 LU 4/b task-seeds showed 68.2 on that subset; the 19 task-seeds that finished last lowered the full figure to 66.2.

Hardware: LU 16/b ran on L40 (vnode001–003, vnode005) and L40S (node0498); LU 4/b on L40 (vnode004, vnode006, vnode007), L40S (node0498) and, for seed 1 and seed 3 tasks 1–25, A40 (node0424, about 8.4 h each instead of 4.5 h). The original's seed 2 and 3 runs were on A40 and the baselines on L40/L40S, so a small hardware effect is not ruled out.

## The other two settings (queued 2026-12-04)

Decided before any of their results: LU 16/b with values in groups of 4 (`rt2_lu_h16_v4_k100`, 73.7M) and LU 4/b with values per head (`rt2_lu_h4_v1_k100`, 131.5M) are distilled and evaluated with the same scripts, recipe and seeds as the two above, and reported whatever they score, so all four separate-value settings appear in the results. Before distillation the 131.5M model was behind collaborative 4/b on held-out action error (3.3% against 2.0%), so it may land below the 4/b baselines.

| Model | Distillation job | Seed 1 (tasks 1–25 / 26–50) | Seed 2 | Seed 3 |
|---|---|---|---|---|
| LU 16/b, values in groups of 4 (73.7M) | 22128316 | 22128317 / 22128318 | 22128319 / 22128320 | 22128321 / 22128322 |
| LU 4/b, values per head (131.5M) | 22128323 | 22128324 / 22128325 | 22128326 / 22128327 | 22128328 / 22128329 |

The job scripts and the installed converter have the same SHA-256 as the recorded copies and this branch (checked at submission).

### Distillation of the other two settings (2026-12-04)

Both jobs completed on nodeai07 (one H100): 22128316 in 1 h 12 min, 22128323 in 1 h 13 min; the X-VLA conversion tests passed first in each (9 passed). Same recipe and selection rule as above:

| Model | Attention parameters | lr 2e-5 | lr 5e-6 | Selected |
|---|---|---|---|---|
| LU 16/b, values in groups of 4 | 73.7M | 6.7% | **3.1%** | 5e-6 |
| LU 4/b, values per head | 131.5M | 7.6% | **4.3%** | 5e-6 |

- LU 16/b with values in groups of 4 (73.7M) is closer to the original than both 16/b baselines (3.8% collaborative, 4.3% GQA), which have 49% more attention parameters.
- LU 4/b with values per head (131.5M) is the farthest of all distilled models from the original, behind collaborative 4/b (2.6%) and GQA 4/b (3.5%) at about the same size and behind LU 4/b with values in pairs (2.8%), although before distillation it was closer than values in pairs (3.3% against 4.2%). It is reported in the evaluation either way, as committed above.

Records and logs are in `distillation/`. At 23:30 EST the six evaluations of LU 16/b with values in groups of 4 ran on A40 (node0424: seed 1) and L40S (node0498: seeds 2 and 3); the six of LU 4/b with values per head were waiting for GPUs.

### RoboTwin result of the other two settings (completed 2026-12-05)

Same evaluation, seeds and analysis as above (`analyze.py`, models `lu_h16_v4` and `lu_h4_v1`); every model has all 150 task-seeds. Output in `robotwin/summary_all_four.json` and `robotwin/comparisons_other_two.txt`; the earlier comparison lines (`robotwin/comparisons.txt`) reproduce unchanged.

All ten models, pooled over seeds 1–3:

| Model | Attention parameters | Success (%) | vs original (± 1 SE) | vs original by seed (1, 2, 3) |
|---|---|---|---|---|
| Original X-VLA (pooled runs) | | 67.1 | | |
| LU 4/b, values in pairs | 105.6M | 66.2 | −0.9 ± 0.7 | −0.8, −0.3, −1.6 |
| GQA 4/b | 129.4M | 66.1 | −1.0 ± 0.7 | −0.7, −2.4, +0.1 |
| LU 16/b, values per head | 112.6M | 65.9 | −1.2 ± 0.7 | −2.3, −1.4, +0.1 |
| Collaborative 4/b | 129.6M | 65.7 | −1.4 ± 0.7 | −0.6, −2.3, −1.2 |
| LU 4/b, one value group per base | 92.6M | 65.5 | −1.5 ± 0.7 | −1.0, −2.6, −1.0 |
| **LU 4/b, values per head** | 131.5M | **65.4** | −1.6 ± 0.7 | −2.7, −1.1, −1.1 |
| **LU 16/b, values in groups of 4** | 73.7M | **65.0** | −2.1 ± 0.7 | −3.0, −2.1, −1.2 |
| Collaborative 16/b | 110.1M | 64.7 | −2.4 ± 0.7 | −2.2, −2.6, −2.3 |
| GQA 16/b | 110.0M | 64.4 | −2.7 ± 0.7 | −3.8, −2.6, −1.7 |
| LU 16/b, one value group per base | 64.0M | 64.1 | −3.0 ± 0.7 | −3.1, −4.3, −1.5 |

Paired differences (percentage points, ± 1 SE; seeds 1, 2, 3):

| Comparison | LU 16/b, values in groups of 4 (73.7M) | LU 4/b, values per head (131.5M) |
|---|---|---|
| vs GQA 16/b (110.0M) | +0.6 ± 0.7 (+0.8, +0.5, +0.5) | +1.1 ± 0.7 (+1.1, +1.5, +0.6) |
| vs collaborative 16/b (110.1M) | +0.3 ± 0.8 (−0.8, +0.5, +1.1) | +0.7 ± 0.7 (−0.5, +1.5, +1.2) |
| vs GQA 4/b (129.4M) | −1.1 ± 0.7 (−2.3, +0.3, −1.3) | −0.6 ± 0.7 (−2.0, +1.3, −1.2) |
| vs collaborative 4/b (129.6M) | −0.7 ± 0.7 (−2.4, +0.2, +0.0) | −0.3 ± 0.7 (−2.1, +1.2, +0.1) |
| vs the same LU with one value group per base | +0.9 ± 0.7 (+0.1, +2.2, +0.3), vs LU 16/b | −0.1 ± 0.7 (−1.7, +1.5, −0.1), vs LU 4/b |
| vs LU 16/b, values per head (112.6M) | −0.9 ± 0.7 (−0.7, −0.7, −1.3) | −0.4 ± 0.7 (−0.4, +0.3, −1.2) |
| vs LU 4/b, values in pairs (105.6M) | −1.2 ± 0.7 (−2.2, −1.8, +0.4) | −0.7 ± 0.7 (−1.9, −0.8, +0.5) |

- LU 16/b with values in groups of 4 (73.7M) is level with both 16/b baselines (+0.6 and +0.3, within 1 SE) with 33% fewer attention parameters. Its lower held-out error after distillation (3.1% against 3.8–4.3%) did not turn into a higher success rate.
- LU 4/b with values per head (131.5M) is level with the 4/b baselines of the same size (−0.6 and −0.3) and no better than LU 4/b with one value group (−0.1) or with values in pairs (−0.7). As its held-out error suggested, widening the values beyond pairs does not help at 4/b.
- Across the four separate-value settings success rises from 73.7M to about 110M and not beyond: the two settings near 110M (66.2 and 65.9) remain the best LU models and the only ones above the 16/b baselines by about 2 SE.
- Seed 1 was the weakest seed for both new models (−3.0 and −2.7 against the original).

Hardware: LU 16/b with values in groups of 4 ran seed 1 on A40 (node0424, 8.4 and 9.3 h) and seeds 2 and 3 on L40S (node0498, 4.3–4.6 h); LU 4/b with values per head ran all six halves on L40 (vnode001–006, 4.5–4.8 h). As above, a small hardware effect is not ruled out.
