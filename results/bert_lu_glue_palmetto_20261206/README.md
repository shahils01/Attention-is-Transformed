# GLUE fine-tuning of the three plain LU GT-MHA BERT encoders on Palmetto (submitted 2026-12-06)

The encoders are `bert_base_lu_wikitext103_seed{42,43,44}_v1` (anayak2, DeltaAI) at step 100,000. Each run root's `model.safetensors` is byte-identical to `checkpoint-100000/model.safetensors`, and the run root also holds the `bert_gt_mha_manifest.json` and `gt_mha_state_dict.pt` that the GLUE loader reads.

**Which encoder the paper table uses.** The paper protocol selects the encoder with the lowest MLM validation loss: seed 42 (2.158), against 2.183 for seed 43 and 2.159 for seed 44. This choice was fixed before any GLUE result existed. Seeds 43 and 44 give a pretraining-seed spread that the baselines do not have.

## Protocol (paper appendix; the baselines' sweeps)

- **Code.** `experiments/finetune_bert_glue.py` and `select_glue_learning_rates.py` of the LU cohort source 8786bfa. These are byte-identical to the baselines' copies (`/work/hdd/bifg/arai3/lgma_jobs/finetune_bert_glue_hivar_sweep.py`, `select_glue_learning_rates.py`). The repository borrows git objects from DeltaAI, so every job checks the code by sha256 (`code_sha256.txt`, 23 files).
- **Common settings.** Maximum length 128, batch 32 × 4 accumulation steps (effective 128), evaluation batch 64, weight decay 0.01, warm-up ratio 0.1, BF16, evaluation and save every epoch, and the best epoch is restored using the task metric.
- **Epochs and selection metric per task:**
  - CoLA: 8 epochs, Matthews correlation.
  - MRPC and STS-B: 8 epochs, combined score.
  - RTE: 8 epochs, accuracy.
  - MNLI, QNLI and SST-2: 4 epochs, accuracy.
  - QQP: 4 epochs, combined score.
- **Grid.** Learning rates {2, 3, 5}×10⁻⁵ × fine-tuning seeds 42–44 for each encoder and task (`grid_big.txt`, `grid_small.txt`).
- **Selection.** The learning rate with the highest mean over seeds 42–44 is kept, with ties going to the smaller rate. Seeds 45 and 46 then run at that rate (`select_and_finals.slurm`).
- **WNLI.** A fixed run: learning rate 2×10⁻⁵, seed 42, 4 epochs, accumulation 1.
- **Hardware and environment.** One A100 per run (40 GB or 80 GB), using the venv of `../bert_lu_value_maps_palmetto_20261206` (the DeltaAI `lgma-clean` versions). The baselines were fine-tuned on GH200.
- **Data.** The GLUE data (prepared Arrow files and the hub snapshot) and the `evaluate` glue metric module were copied from DeltaAI's HF cache and are read offline.

## Jobs

| Job | What | Result |
|---|---|---|
| 22168560 | prep (first attempt) | failed: offline `datasets` also needs the prepared Arrow files; the dependent jobs were cancelled |
| 22168602 | prep (CPU) | passed. For all three seeds, the 238 tensors the loader reads equal step 100,000; the attention is `gt_mha_lu` with plain values (14,585,856 attention parameters); the glue metric loads offline |
| 22168603 | smoke: RTE, encoder 42, lr 2e-5, seed 42 (a grid run) | 55.23% validation accuracy, 8 epochs in 64 s |
| 22168604 | grid: MNLI, QQP, QNLI (81 runs) | queued |
| 22168605 | grid: SST-2, CoLA, MRPC, STS-B, RTE, WNLI (138 runs) | queued |
| 22168606 | selection, then 48 final runs (seeds 45, 46) | 219 grid runs completed; final array 22174368: 48 completed |
| 22176553 | official test package for encoder 42 (`official/`), after 22174368 | failed after 16 s. Selection worked; reloading stopped on the LU module's `_lu_lower_indices`/`_lu_upper_indices`. These are non-persistent buffers, so they stay on the meta device after loading. Fixed by rebuilding them exactly as `lgma/attention.py` does, in `materialize_transformers_meta_buffers` |
| 22180340 | official test package, resubmitted with that fix | completed in 4 min 40 s on an A100. Every reloaded checkpoint reproduced its trainer validation score (STS-B within 4.5e-5, the rest exact; `VALIDATION_REPRODUCED`). All 11 TSV files have the expected line counts. Zip sha256 `dad9f331…97e0` |

The outputs are in `/scratch/shahils/bert_lu_glue_palmetto_20261206/runs/glue_lu_papersweep_v1_<task>_gt_mha_lu_s<seed>_lr<lr>_seed<ft>_<grid|final|fixed>`. The official GLUE test submission (test predictions from the best checkpoint per task) is a later step.

## Pretraining protocol versus the MHA baseline (checked 2026-12-06)

**Correction.** The MHA encoder in the paper's GLUE table is seed 44 (`arai3/lgma_runs/bert_base_mha_random_seed44_fixedval_v2`), not seed 42. Its saved arguments were checked on 2026-12-06. Apart from the seed, they match the LU seed-42 encoder's on every training setting, as listed below for the seed-42 MHA run of the same series. It also ends at 27.90957 epochs. It read a local copy of `wikitext-103-raw-v1` (`arai3/lgma_data`).

The seed-42 MHA run's saved arguments (`anayak2/lgma_runs/bert_base_mha_random_seed42_fixedval_v2`) match the LU seed-42 encoder's on every training setting:

- 100,000 steps; learning rate 5e-5; 10,000 warm-up steps; weight decay 0.01.
- 32 sequences per device × 2 accumulation steps; 128 tokens; MLM probability 0.15.
- BF16 with gradient checkpointing.
- WikiText-103 raw train/validation splits; validation mask seed 17029.
- Initialization seed 42; random initialization from the bert-base-uncased configuration.

Both report exactly 27.90957 epochs at step 100,000. That means the same packed training set (917,209 rows) and the same global batch of 256, so four ranks in both runs.

What differs:

- **Attention kernel.** MHA used eager attention; LU used SDPA with fused base QKV.
- **Data-loader workers.** 4 for MHA, 0 for LU.
- **Dataset source.** MHA loaded `wikitext` from the hub; LU loaded a local copy of the same configuration.
- **Logging.** MHA logged to W&B.

The final MLM validation losses are 2.113 for seed-42 MHA and 2.158 for LU. `hf_README.md` gives 2.0972 for the seed-44 MHA encoder used in GLUE.

Wall-clock times are not comparable: 3.7 h for MHA versus 17.4 h for LU, on unrecorded or different nodes and loader settings.

## Official GLUE test package (`official/`)

`package_official.slurm` follows the baseline submission procedure:

1. `resolve_lu_checkpoints.py` picks, per task, the best-validation run among fine-tuning seeds 42–46 at the selected rate (ties go to the smaller seed). WNLI uses the fixed run.
2. `verify_validation.py` reloads each chosen checkpoint and requires its recomputed validation score to be within 0.005 of the trainer's.
3. `generate_official_glue_submission.py` writes the 11 TSV files (MNLI's checkpoint also predicts AX) and the zip.

`generate_official_glue_submission.py` is anayak2's `official_glue_identity_qk_20260909_v1` copy (sha256 af67caf9…). The changes are the method name, the WNLI provenance note, and rebuilding the LU index buffers in `materialize_transformers_meta_buffers`. Compared with the copy the baselines used (`arai3/lgma_jobs`, sha256 6e9821b4…), that version only adds checks: non-finite logits, the architecture and task in each checkpoint's manifest, and a parameter audit. Tokenization, BF16 inference and the label and STS-B formatting are identical.

**Output.** `official/predictions/` holds the zip (`GT-MHA_GLUE_official_gt_mha_lu.zip`, sha256 `dad9f3310ac5f7ac29d9fc3f4a8b34d3b4991840dea21eb35580e88c8e4497e0`), its provenance JSON and `selected_checkpoints.json`. The checkpoints chosen are listed below.

| Task | lr | Fine-tuning seed | Validation |
|---|---|---|---|
| MNLI (also AX) | 5e-5 | 42 | 0.7726 |
| QQP | 5e-5 | 46 | 0.8751 |
| QNLI | 3e-5 | 44 | 0.8558 |
| SST-2 | 3e-5 | 43 | 0.8796 |
| CoLA | 5e-5 | 43 | 0.3390 |
| MRPC | 3e-5 | 43 | 0.8203 |
| STS-B | 5e-5 | 44 | 0.8416 |
| RTE | 5e-5 | 44 | 0.5957 |
| WNLI (fixed) | 2e-5 | 42 | 0.5634 |

The zip was uploaded to gluebenchmark.com by hand (private submission, 2026-12-07). **Official GLUE test score: 70.2.** The paper's baselines, same procedure: MHA 70.3, GQA 70.3, MQA 69.0, Collaborative MHA 68.9.

Q/K/V attention parameters per layer. MHA, Collaborative and LU come from the replacement audits. GQA is computed (Q 768×768, K and V 768×256, with biases) and not yet checked against an audit:

| Method | Per layer |
|---|---|
| MHA | 1,771,776 |
| GQA (4 KV heads) | 984,320 |
| Collaborative MHA | 689,792 |
| GT-MHA (LU) | 623,360 |

The submitted 2-class model has 95,702,786 parameters in total. The baselines' official scores in the paper are MHA 70.3, GQA 70.3, MQA 69.0 and Collaborative MHA 68.9.

## Validation results (five fine-tuning seeds, 42–46, at the selected rate)

Scores are on a 0–100 scale. Each cell is the mean ± sample SD over fine-tuning seeds 42–46. The 8-task mean leaves out WNLI.

| Encoder | CoLA | SST-2 | MRPC | STS-B | QQP | MNLI | QNLI | RTE | WNLI | 8-task mean |
|---|---|---|---|---|---|---|---|---|---|---|
| LU s42 (paper) | 30.88 ± 2.73 | 87.45 ± 0.44 | 81.21 ± 0.77 | 83.89 ± 0.17 | 87.32 ± 0.11 | 77.01 ± 0.16 | 85.37 ± 0.18 | 56.17 ± 1.99 | 56.34 | 73.66 |
| LU s43 | 31.17 ± 2.49 | 87.50 ± 0.67 | 82.66 ± 0.75 | 82.29 ± 0.63 | 86.90 ± 0.15 | 76.73 ± 0.19 | 85.24 ± 0.19 | 59.71 ± 1.82 | 56.34 | 74.02 |
| LU s44 | 30.31 ± 2.37 | 87.64 ± 0.45 | 81.50 ± 1.30 | 84.12 ± 0.34 | 87.15 ± 0.11 | 76.84 ± 0.14 | 85.05 ± 0.58 | 55.60 ± 1.42 | 56.34 | 73.52 |
| MHA (`../glue_validation_audit`) | 32.09 ± 2.35 | 87.50 ± 0.23 | 82.40 ± 1.00 | 84.75 ± 0.52 | 87.66 ± 0.11 | 77.23 ± 0.23 | 86.12 ± 0.27 | 55.45 ± 1.29 | 56.34 | 74.15 |

The mean of the best seed per task is 74.74 for LU s42, 74.93 for s43 and 74.63 for s44. These best-seed checkpoints are the ones submitted to the test server.

## Baseline encoders in the paper's GLUE table

Each method's encoder is the one with the lowest MLM validation loss among its pretraining seeds (`hf_README.md`):

| Method | Encoder seed | MLM eval loss |
|---|---|---|
| MHA | 44 | 2.0972 |
| GQA | 42 | 2.1450 |
| MQA | 42 | 2.2177 |
| Collaborative MHA | 43 | 2.1196 |
| GT-MHA residual (old) | 44 | 2.0961 |
| GT-MHA LU (this run) | 42 | 2.158 |

## Baseline encoders at step 100,000 on DeltaAI (checked 2026-12-06)

| Method | Seed 42 | Seed 43 | Seed 44 |
|---|---|---|---|
| MHA (`fixedval_v2`) | anayak2 | anayak2 | arai3 (GLUE) |
| GQA (`kv4`) | anayak2 (GLUE) | not found | anayak2 |
| MQA (`kv1h12`) | arai3 (GLUE) | not found | not found |
| Collaborative (`h12`) | arai3 | arai3 (GLUE) | anayak2 |

"Not found" means it was absent from the anayak2, sshaik4 and arai3 run folders.
