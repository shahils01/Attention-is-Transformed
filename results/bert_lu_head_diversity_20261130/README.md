# BERT LU GT-MHA: head diversity (2026-11-30, seeds 43 and 44 added 2026-12-01)

Question: is the LU GT-MHA BERT run behind on validation loss because heads within a base attend alike?

Runs: `bert_base_lu_wikitext103_seed{42,43,44}_v1` (DeltaAI, anayak2), each at its final checkpoint, step 100,000. 12 heads in 4 bases of 3; one head per base keeps the base query and the other two apply an LU map to it.

## Method

`head_diversity.py` follows the September analysis (`analyze_head_diversity.py`): the first 1,000 packed WikiText-103 validation sequences with the fixed validation mask, and the Jensen-Shannon divergence between two heads' attention distributions divided by ln 2 (0 = identical, 1 = disjoint), averaged over queries, examples and head pairs. Heads are grouped in consecutive threes: a base for LU, a key-value group for GQA, an arbitrary grouping for MHA. The attention computed in the hook equals the attention the module itself reports (maximum difference 0.0) for LU and GQA.

| DeltaAI job | Launcher | Models |
|---|---|---|
| 3702709 | `head_diversity_anayak2.slurm` | LU seed 42, MHA seed 42, GQA seed 42 |
| 3706057 | `head_diversity_lu_seed_anayak2.slurm` | LU seed 43 |
| 3706248 | `head_diversity_lu_seed_anayak2.slurm` | LU seed 44 |

## Result

Mean over the 12 layers:

| Model (step 100,000) | Divergence within a group | Divergence across groups |
|---|---|---|
| LU GT-MHA, seed 42 | 0.034 | 0.476 |
| LU GT-MHA, seed 43 | 0.043 | 0.450 |
| LU GT-MHA, seed 44 | 0.034 | 0.486 |
| GQA, 4 KV heads, seed 42 | 0.347 | 0.403 |
| MHA, seed 42 | 0.431 | 0.437 |
| Residual GT-MHA, seed 44 (September job 3201677) | 0.000004 | 0.404 |

- Heads within an LU base attend almost alike on all three seeds: 0.034 to 0.043 against 0.35 for GQA heads that share keys and values.
- By layer the within-base divergence runs from 0.003–0.004 (layers 1 to 3) to 0.064 (seed 42, layer 11), 0.139 (seed 43, layer 7) and 0.120 (seed 44, layer 11).
- The anchor head differs from a generated head by 0.022 / 0.030 / 0.026 (seeds 42 / 43 / 44) and the two generated heads from each other by 0.058 / 0.069 / 0.049.
- The LU maps did move. Their relative distance from the identity grew from 0.028 at initialization to a layer mean of 0.08–0.19, and they displace the base query by 12% to 51% of its norm (13–35%, 12–45% and 12–51% for seeds 42, 43 and 44).
- Every map stays close to the identity: cosine with the identity 0.96–0.998 over all maps and seeds.
- The two maps of a base mostly do not move together. Over the 48 bases of a model, the cosine between their deviations from the identity has mean 0.04 / 0.04 / 0.11 and mean absolute value 0.27; about 30 of 48 bases are within ±0.3. Five or six bases per model are above +0.5 (two bases of layer 8 reach 0.84–0.96 on every seed) and two to four are below −0.5.

## Validation loss at step 100,000 (fixed validation mask)

| Model | Attention parameters | Seed 42 | Seed 43 | Seed 44 |
|---|---|---|---|---|
| LU GT-MHA | 14.6M | 2.158 | 2.183 | 2.159 |
| MHA | 28.4M | 2.113 | 2.155 | not run |
| GQA, 4 KV heads | 18.9M | 2.145 | not run | 2.150 |
| Collaborative | 15.4M | not run | not run | 2.200 |
| GT-MHA identity-QK, 4 bases, 8 generators | 14.6M | 2.106 | 2.125 | 2.144 |
| GT-MHA residual, 4 bases, 8 generators | not recorded | not run | not run | 2.096 |

LU minus the reference on the same seed:

| Reference | Seed 42 | Seed 43 | Seed 44 |
|---|---|---|---|
| MHA | +0.045 | +0.028 | |
| GQA, 4 KV heads | +0.013 | | +0.009 |
| GT-MHA identity-QK | +0.052 | +0.058 | +0.015 |
| Collaborative | | | −0.041 |
| GT-MHA residual | | | +0.063 |

## Reading

- Low diversity within a base is confirmed on three seeds.
- LU is behind MHA, GQA and the older GT-MHA variants on every matched seed, by 0.01 to 0.06, and ahead of collaborative attention by 0.04. With one seed the gap looked like seed spread; with three it is consistent in sign.
- Low diversity is not shown to be the cause. The residual GT-MHA run has no diversity within a base at all (0.000004) and the lowest loss of any run here. The September pilot that added a transform-diversity term to a residual model for 1,000 steps left the loss unchanged (2.145 to 2.148, `bert_transform_diversity_pilot_20260924`).
- A penalty on the cosine between the two maps of a base would act on few bases: most pairs of deviations are already near-orthogonal. The maps are alike because both are close to the identity, so the magnitude of the deviation is what is small.

Files: one JSON per model with per-layer values, the 12×12 divergence matrices and the LU map statistics at initialization and after training.
