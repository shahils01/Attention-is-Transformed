# TinyStories LU GT-MHA (`v2_h500k`): full-validation evaluation of seeds 0, 100, 200

Evaluated 2026-12-05/06 after seed 200 finished. Each final checkpoint (step 250,000) was scored with the protocol's own evaluator, `experiments/evaluate_lu_protocol.py evaluate`. Every endpoint ran on one GH200 with torch 2.12.0+cu130 and triton 3.7.0, in BF16 autocast with FP32 cross-entropy and deterministic algorithms. The scoring covers 27,631 validation stories and 22,106,566 next-character targets, using story-isolated, nonoverlapping contexts of up to 512 characters with separators excluded. This is the same definition as the paper's TinyStories table.

## Result

| Seed | Trained on | Protocol (sources) | NLL | PPL | Checkpoint sha256 | Eval job |
|---|---|---|---|---|---|---|
| 0 | DeltaAI, 4 GH200 (sshaik4) | `tinystories_lu_gqa4_v2_h500k` (d742a28) | 0.28704 | 1.33248 | 49d93113… | 3729533 (sshaik4) |
| 100 | Palmetto, 4 H100 (torch 2.9.0+cu128) | `tinystories_lu_gqa4_palmetto_v2_h500k` (4855cff) | 0.28658 | 1.33187 | 31499c30… | 3729533 (sshaik4) |
| 200 | DeltaAI, 4 GH200 (arai3) | `tinystories_lu_gqa4_v2_h500k` | 0.28716 | 1.33263 | 24a1c08e… | 3729534 (arai3) |
| **Mean ± sample SD** | | | **0.28693 ± 0.00031** | **1.33233 ± 0.00041** | | |

All three endpoints give the same story-ID hash (`60c9af02…`) and target-count hash (`ec196459…`). Seed 100 was copied from Palmetto and its hashes were checked before evaluation (`seed100_transfer_sha256.txt`). The evaluator files are identical for seeds 0 and 200. Seed 100 uses the Palmetto lineage, whose `train_tinystories.py`, `tinystories_lu_protocol.py`, `src/lgma/transformer.py` and protocol file differ by hash from the DeltaAI lineage. The difference is the relaxed training-runtime check; the evaluator file itself, `evaluate_lu_protocol.py`, is not among the differing files. Training hardware differs for seed 100 (H100 rather than GH200); evaluation hardware does not.

## Against the paper's baselines (same full-validation definition)

| Method | Attn. params (M) | NLL | PPL | Seeds |
|---|---|---|---|---|
| MHA | 50.33 | 0.2879 ± 0.0012 | 1.3336 ± 0.0016 | 0, 100, 200 |
| GQA (4 KV heads) | 31.46 | 0.2905 | 1.3370 | 0 |
| Collaborative MHA | 26.75 | 0.2896 | 1.3359 | 0 |
| MQA | 26.74 | 0.2957 | 1.3441 | 0 |
| **GT-MHA (LU)** | **22.61** | **0.2869 ± 0.0003** | **1.3323 ± 0.0004** | 0, 100, 200 |

- GT-MHA has the lowest NLL in the table: 0.0010 below the MHA mean. At seed 0, GT-MHA (0.2870) is 0.0026 below collaborative MHA and 0.0035 below GQA. It uses 45% of MHA's attention parameters and 72% of GQA's.
- The GT-MHA seed spread (SD 0.0003) is a quarter of MHA's (SD 0.0012). The MHA mean lies about 3 GT-MHA SDs above the GT-MHA mean, but with three seeds per arm this is not a formal test.
- Seed for seed, GT-MHA seed 0 (0.28704) is 0.0023 below the MHA seed-0 checkpoint evaluated by job 3158800 (0.28930, `results/tinystories_ci_full/completed_3158800/report.md`). That MHA checkpoint's metadata says step 266,000, which is the provenance issue behind the planned MHA seed-0 redo.
- Attention parameters for GT-MHA are counted from the checkpoint's shapes: per layer Q, K, V of 256 × 1024 each, O of 1024 × 1024, and the LU factors 4 × 3 × (2 × 2016 + 64). That gives 1,884,160 per layer, or 22.61M over 12 layers. With the rest of the GQA model unchanged, the total is about 124.38M. The baselines' parameter counts come from the paper table.
- The baselines other than MHA have one seed each. Their extra seeds and the MHA seed-0 redo are planned but not started.

## Files

- `evaluate_endpoint.slurm`, `specs.txt`: the evaluation job and its per-endpoint specs. The job checks the checkpoint sha256 before scoring.
- `seed100_transfer_sha256.txt`: hashes of the seed-100 run files after the Palmetto-to-DeltaAI copy.
- `results/gt_mha_lu_seed{0,100,200}.json.gz`: the evaluator's full output, with per-story NLL sums for paired comparisons. The uncompressed sha256 values are 3c55a521… (seed 0), 2d8bfba9… (seed 100) and ca656ca3… (seed 200). The originals are on DeltaAI under `lgma_jobs/tinystories_lu_v2_h500k_eval_20261205/` of sshaik4 (seeds 0, 100) and arai3 (seed 200).
- The protocol's `aggregate` command was not used, because it also requires the GQA arm under this protocol, which has not been run.
