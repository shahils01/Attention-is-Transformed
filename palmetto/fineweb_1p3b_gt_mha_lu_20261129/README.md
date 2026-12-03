# FineWeb-Edu 1.3B: LU GT-MHA on Palmetto

LU GT-MHA arm of the 1.3B FineWeb-Edu comparison (24 layers, width 2048, 16 heads of 128, context 2048, GPT-2 BPE), run on Palmetto because DeltaAI nodes were hard to get.

## What is matched to the MHA baseline

The MHA baseline is DeltaAI run `fineweb_1p3b_mha_30b_seed0_gh200x4_20261107` (source snapshot `source_5b31a37282068adc`).

- **Trainer.** This snapshot (`source_afb9e77d903786d7`) extends Palmetto snapshot `source_6e94ff004ccc32c4`, which is the MHA snapshot plus the GQA, MLA and Talking-Heads arms. The MHA and GQA code paths are byte-identical to that parent.
- **Data.** Same frozen dataset, fingerprint `07c49c4c…f1d46e`, at `/scratch/shahils/lgma_data/fineweb_edu_gpt2_30b_20261106_v1/export`.
- **Training settings.** The `training` and `data` config sections equal the MHA baseline's except the data path: 4 GPUs, micro-batch 4, gradient accumulation 16 (256 sequences, 524,288 targets per update), lr 3e-4 to 3e-5 cosine over 30B targets, 300M-target warmup, BF16, seed 0.
- **Endpoint.** 38,147 updates (20B targets) of the 30B schedule, as the GQA and MLA arms.
- **Hardware differs.** MHA ran on 4 GH200 (ARM, torch 2.8.0+cu129); this run uses 4 H200 (x86, torch 2.8.0+cu126).

## Model

`attention_type: gt_mha_lu`: 4 bases of 4 heads. Each base shares its query, key and value projections (width 128), keeps one head as an identity anchor, and gives the other three an LU map. There is no value transform, so the KV cache equals GQA with 4 KV heads. LU factors start near the identity (scale 0.02), as in the TinyStories LU protocol.

| | Total parameters | Attention parameters |
|---|---|---|
| MHA | 1,315,526,656 | 402,653,184 |
| GQA, 4 KV heads | 1,164,531,712 | 251,658,240 |
| LU GT-MHA, 4 bases | 1,093,752,832 | 180,879,360 |

## Files

Only the files this port adds or changes are here; `source_manifest.json` lists the SHA-256 of every file of the executed snapshot.

- `changes_from_parent_snapshot.diff`: the edits to `src/lgma/pretraining.py` and `experiments/pretrain_fineweb.py`.
- `src/lgma/pretraining.py`, `experiments/pretrain_fineweb.py`: the edited files in full.
- The snapshot's `src/lgma/lu_attention.py` and `src/lgma/lu_kernel.py` are byte copies of this repo's `src/lgma/attention.py` and `src/lgma/lu_kernel.py` at commit d41fa5d.
- `tests/test_pretraining_lu.py`: LU tests (per-head reference forward and gradients, initialization, parameter count, causality and cache, trainer resume and DDP contract).
- `config/gt_mha_lu_seed0.json`, `launch/`: config, Slurm launchers, and the CPU, GPU and launch-identity gates.

## Jobs

Task directory: `/scratch/shahils/lgma_jobs/fineweb_1p3b_gt_mha_lu_20b_h200x4_20261129`. Run directory: `/scratch/shahils/lgma_runs/fineweb_1p3b_gt_mha_lu_c4_seed0_h200x4_20b_20261129`.

| Job | What | Result |
|---|---|---|
| 21974925 | CPU gate (`launch/cpu_tests.slurm`) | Passed: 42 tests, parameter count 1,093,752,832 |
| 21974926 | 4×H200 preflight (`train.slurm` with `PREFLIGHT_ONLY=1`) | Passed 2026-12-01 on nodeai09: fused LU kernel active, BF16 output within 0.8% of the FP64 reference, 154,901 targets/s over 5 updates, peak memory 38.3 GiB on the first GPU |
| 21975533 | Seed 0 training (`train.slurm`), starts after the preflight passes | Started 2026-12-01 09:23 EST on nodeai09. At update 168: loss 6.44, 154,600 targets/s (3.39 s per update), which puts the 38,147 updates at about 36 hours before evaluation and checkpoint time. W&B run `63a519314633480d9758bd6497093670` in `i2rLAB/lgma-fineweb-edu`. Completed 2026-12-02 21:52 EST after 36 h 29 min in one allocation, with no restart: 38,147 updates, 20,000,014,336 targets |

The training job checkpoints every 1,000 updates and resubmits itself from the last checkpoint if its allocation ends or is preempted.

## Result

Loss on the full validation split (20,971,520 targets):

| Targets | Updates | Validation loss |
|---|---|---|
| 10B | 19,074 | 2.748 |
| 20B | 38,147 | 2.605 |

On the fixed validation subset (1,048,576 targets) the loss at update 38,000 is 2.632.

Final checkpoint `checkpoints/step_000038147.pt` (SHA-256 `8defaf5a…e7e27e`); milestones at 5B, 10B and 20B targets are in `milestones/`.

### Against the DeltaAI runs (read 2026-12-03)

Same data, schedule and seed 0; one run per model. Loss is from each run's `metrics.jsonl`.

| Model | Total parameters | Full validation, 10B | Full validation, 20B | Fixed subset, update 38,000 |
|---|---|---|---|---|
| MHA (`fineweb_1p3b_mha_30b_seed0_gh200x4_20261107`) | 1,315,526,656 | 2.718 | 2.575 | 2.602 |
| GQA, 4 KV heads (`fineweb_1p3b_gqa_kv4_30b_seed0_gh200x4_20261109`) | 1,164,531,712 | 2.731 | 2.589 | 2.617 |
| Residual GT-MHA, 4 bases, 8 generators (`fineweb_1p3b_gt_mha_c4g8_30b_seed0_gh200x4_20261106`) | 1,095,331,840 | 2.747 | 2.604 | 2.633 |
| LU GT-MHA, 4 bases (this run) | 1,093,752,832 | 2.748 | 2.605 | 2.632 |

- At 20B targets LU GT-MHA is 0.030 above MHA and 0.016 above GQA, with 16.9% and 6.1% fewer parameters. The gaps at 10B are the same size (0.030 and 0.017).
- LU GT-MHA and the earlier residual GT-MHA are equal to three decimals at both milestones (2.6046 against 2.6044 at 20B).
- The three DeltaAI runs used 4 GH200 and this run 4 H200; each model has one seed, so there is no estimate of seed spread at this scale.
- Talking-Heads has no 20B result: the `arai3` run stopped at 5.37B targets with a full-validation loss of 5.69 at 5B, and the `anayak2` run stopped at 1.30B. No MLA run directory was found under the three DeltaAI accounts or on Palmetto.
