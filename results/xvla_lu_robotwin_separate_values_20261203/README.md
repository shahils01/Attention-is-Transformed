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
| Palmetto 22091531 | Conversion only, one H100 (`convert_job.sh "4:2 4:1 16:4 16:1"`): LU 4/b with values in pairs and per head, LU 16/b with values in groups of 4 and per head; κ = 100, 256 calibration and 256 held-out recorded observations, as the earlier conversions | Pending when this was written |

Outputs: `/scratch/shahils/xvla_lu/converted/rt2_lu_h{H}_v{V}_k100.{pt,json}`. Distillation and RoboTwin evaluation follow once the conversion errors are known.
