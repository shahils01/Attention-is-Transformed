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
| 22168606 | selection, then 48 final runs (seeds 45, 46) | queued |

The outputs are in `/scratch/shahils/bert_lu_glue_palmetto_20261206/runs/glue_lu_papersweep_v1_<task>_gt_mha_lu_s<seed>_lr<lr>_seed<ft>_<grid|final|fixed>`. The official GLUE test submission (test predictions from the best checkpoint per task) is a later step.
