# BERT LU GT-MHA with the residual value pathway (pilot, 2026-12-01; cancelled 2026-12-04, not run)

Question: does LU GT-MHA on BERT close its validation-loss gap when heads also get a per-head value map, as the earlier GT-MHA variants had? Background is in `results/bert_lu_head_diversity_20261130/README.md`: LU is behind MHA, GQA and the earlier GT-MHA variants on every matched seed, and the earlier variants transform values while LU transforms only queries.

## Model

Same as `bert_base_lu_wikitext103_seed{42,43,44}_v1` (12 heads in 4 bases of 3, LU query maps with init scale 0.02, one identity head per base) plus the value pathway of the earlier BERT recipe, unchanged:

- 8 value generators of 64×64 per layer, shared by all heads, entries N(0, 0.02/√64).
- Per-head coordinates on a sphere of radius 0.02, mixed through a softmax, so every head starts near the mean of the generators.
- Head value map V_h = I + Σ_m w_hm G_m, applied after the attention sum. The cache still holds one key and one value per base.
- The coordinates get no weight decay, as in the earlier recipe.

| | Attention parameters |
|---|---|
| LU GT-MHA | 14,585,856 |
| LU GT-MHA with the value pathway | 14,980,224 |
| GT-MHA identity-QK (values only) | 14,587,008 |
| GQA, 4 KV heads | 18,917,376 |
| MHA | 28,366,848 |

The pilot differs from the finished LU runs only by the value pathway, and from identity-QK only by the LU query maps (and by using SDPA, as the LU runs do).

## Training

Identical to the LU runs: WikiText-103, 100,000 steps, lr 5e-5, 10,000 warmup steps, batch 32 × 4 GH200 × accumulation 2, sequence length 128, BF16, fixed validation mask (seed 17029), evaluation every 1,000 steps, seed 42.

## Code

The BERT LU training code is not on this branch; it is revision `8786bfa` of the cohort source on DeltaAI (`/work/hdd/bicn/anayak2/lgma_jobs/bert_base_lu_wikitext103_seed42_v1/cohort-source`). The executed snapshot is that revision plus:

- `src/lgma/attention.py` and `tests/test_fixed_base_lu.py` of this branch (the cohort's copies were byte-identical to this branch before the change): LU mode accepts `value_transform="lie_residual"` with `num_value_generators`.
- `changes_from_parent_snapshot.diff`: the edits to `src/lgma/bert.py`, `experiments/train_bert_mlm.py` and `tests/test_bert_integration.py`; the edited files are here in full.
- `launch/`: shared settings, the preflight and the training launcher.

Snapshot on DeltaAI: `/work/hdd/bicn/anayak2/lgma_jobs/bert_lu_value_pathway_seed42_20261201/source`, revision `c0def5b9e968cd89a10c44ea4c9b4835ef9ca8fb` of its own small repository. The earlier revisions `c5c29b0` and `f82df6a` are kept beside it as `source-c5c29b0` and `source-f82df6a`; the three differ only in how the preflight finds pytest.

## Jobs

| Job | What | Result |
|---|---|---|
| Palmetto 22027822 | CPU tests of the attention module | 121 passed, 5 skipped (CUDA); 1 failure unrelated to the change (`test_lu_export` needs `experiments/export_fixed_base_lu.py`, which was not staged) |
| DeltaAI 3707868 | Preflight (revision `c5c29b0`): LU and BERT tests on GPU, four-rank two-step run and resume on the smoke data | Failed 2026-12-02 01:29 CST after 10 s, before any test ran: the training environment `lgma-clean` has no pytest. Training job 3707869, which depended on it, was cancelled |
| DeltaAI 3712059 | Preflight (revision `f82df6a`): the same checks, with pytest linked from the miniforge module while torch and transformers still come from `lgma-clean` | Failed 2026-12-03 16:13 CST after 7 min, at `import pytest` before any test ran: pytest 9.1.1 imports `py`, a one-file module (`py.py`) it installs beside its packages, which was not linked. Training job 3712060 was cancelled |
| DeltaAI 3720568 | Preflight (revision `c0def5b`): the same checks, also linking `py.py` and importing pytest before the tests | Passed 2026-12-04 02:51 CST in 16 min on gh021: pytest 9.1.1 from the linked directory; LU and attention tests 85 passed, BERT integration 2 passed; four-rank two-step run and resume (eval loss 8.962 straight, 8.964 resumed); 14,980,224 attention-block parameters |
| DeltaAI 3720569 | Seed 42 training (`launch/train_bert_mlm_lu_value_pathway_anayak2_gh200x4.slurm`), released by 3720568 | Cancelled 2026-12-04 before it started: the value pathway is to use LU maps on the base values, like the query side, rather than the earlier generator recipe |

Run directory: `/work/hdd/bicn/anayak2/lgma_runs/bert_base_lu_valueres_g8_wikitext103_seed42_v1`.
