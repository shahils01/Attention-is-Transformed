# BERT LU GT-MHA: head diversity (2026-11-30)

Question: is the LU GT-MHA BERT run behind on validation loss because heads within a base attend alike?

Run: `bert_base_lu_wikitext103_seed42_v1` (DeltaAI, anayak2), checkpoint at step 100,000. 12 heads in 4 bases of 3; one head per base keeps the base query and the other two apply an LU map to it.

## Method

`head_diversity.py` (DeltaAI job 3702709, `head_diversity_anayak2.slurm`) follows the September analysis (`analyze_head_diversity.py`): the first 1,000 packed WikiText-103 validation sequences with the fixed validation mask, and the Jensen-Shannon divergence between two heads' attention distributions divided by ln 2 (0 = identical, 1 = disjoint), averaged over queries, examples and head pairs. Heads are grouped in consecutive threes: a base for LU, a key-value group for GQA, an arbitrary grouping for MHA. The attention computed in the hook equals the attention the module itself reports (maximum difference 0.0) for LU and GQA.

## Result

Mean over the 12 layers:

| Model (seed 42, step 100,000) | Divergence within a group | Divergence across groups |
|---|---|---|
| LU GT-MHA | 0.034 | 0.476 |
| GQA, 4 KV heads | 0.347 | 0.403 |
| MHA | 0.431 | 0.437 |
| Residual GT-MHA, seed 44 (September job 3201677) | 0.000004 | 0.404 |

- Heads within an LU base attend almost alike: 0.034 against 0.35 for GQA heads that share keys and values. The layer range is 0.004 (layer 1) to 0.064 (layer 11).
- The LU maps did move. Their relative distance from the identity grew from 0.028 at initialization to 0.085–0.169, and they displace the base query by 13% to 35% of its norm.
- The two maps of a base do not move together: the cosine between their deviations from the identity is near 0 in 10 of 12 layers (+0.35 in layer 8, −0.43 in layer 12). The maps are alike because both are close to the identity (cosine with the identity 0.988–0.996), not because they copy each other.

## Validation loss at step 96,000 (fixed validation mask)

| Model | Attention parameters | Loss |
|---|---|---|
| LU GT-MHA, seed 42 | 14.6M | 2.161 |
| MHA, seeds 42 / 43 | 28.4M | 2.115 / 2.159 |
| GQA, 4 KV heads, seeds 42 / 44 | 18.9M | 2.148 / 2.153 |
| Collaborative, seed 44 | 15.4M | 2.203 |
| GT-MHA identity-QK, 4 bases, 8 generators, seeds 42 / 43 / 44 | 14.6M | 2.108 / 2.129 / 2.148 |
| GT-MHA residual, 4 bases, 8 generators, seed 44 | not recorded | 2.100 |

At step 100,000 the losses are 2.158 (LU), 2.113 / 2.155 (MHA), 2.145 / 2.150 (GQA), 2.200 (collaborative), 2.106 / 2.125 / 2.144 (identity-QK) and 2.096 (residual).

## Reading

- Low diversity within a base is confirmed.
- It is not shown to be the cause of the loss gap. The residual GT-MHA run has no diversity within a base at all (0.000004) and the lowest loss of any run here. The September pilot that added a transform-diversity term to a residual model for 1,000 steps left the loss unchanged (2.145 to 2.148, `bert_transform_diversity_pilot_20260924`).
- The LU run is one seed, and its gap to the other runs (0.01 to 0.05) is the size of the seed spread (0.04 for MHA and for identity-QK).

Files: one JSON per model with per-layer values, the 12×12 divergence matrices and the LU map statistics at initialization and after training.
