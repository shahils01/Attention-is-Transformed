# GLUE for the non-selected MHA and Collaborative MHA encoders on Palmetto (submitted 2026-12-06)

**Purpose.** These runs add a validation comparison averaged over three pretraining seeds × five fine-tuning seeds per method, alongside the single-encoder official test table. This statistic was chosen on 2026-12-06, before any of these runs, and is reported whatever it shows. GQA and MQA are left out because their other encoders do not exist: GQA seed 43 and MQA seeds 43 and 44 were never found.

## Encoders

| Method | Pretraining seed | Source | MLM eval loss at 100k | Role |
|---|---|---|---|---|
| MHA | 42 | `anayak2/lgma_runs/bert_base_mha_random_seed42_fixedval_v2` | 2.1127 | new here |
| MHA | 43 | `anayak2/lgma_runs/bert_base_mha_random_seed43_fixedval_v2` | 2.1553 | new here |
| MHA | 44 | `arai3/.../bert_base_mha_random_seed44_fixedval_v2` | 2.0972 | paper encoder; existing GH200 sweep |
| Collaborative | 42 | `arai3/lgma_runs/bert_base_collaborative_h12_random_seed42_v1` | 2.1575 | new here |
| Collaborative | 43 | `arai3/.../bert_base_collaborative_h12_random_seed43` | 2.1196 | paper encoder; existing GH200 sweep |
| Collaborative | 44 | `anayak2/lgma_runs/bert_base_collaborative_h12_random_seed44_v1` | 2.2001 | new here |

**Pretraining settings.** The saved pretraining arguments of MHA 42 and 43 and Collaborative 42 and 44 match MHA seed 44's except for the seed (and, for Collaborative, the attention type). Every run ends at 27.90957 epochs. Collaborative seed 43 has no run-root manifest, so its arguments are unchecked.

**Copying.** Each `checkpoint-100000` was copied to `$G2/models/<method>_s<seed>` without the optimizer, scheduler, RNG or `training_args.bin` files. The `model.safetensors` sha256 values match the DeltaAI originals (`encoders_sha256.txt` on Palmetto).

**Collaborative manifest (fixed 2026-12-07).** `load_bert_sequence_classifier` takes the non-MHA path only when the model folder contains `bert_gt_mha_manifest.json`. That path builds the Collaborative module and loads the pretrained weights strictly; its audit says `initialization: random`. Without the file, the loader treats the folder as a plain BERT checkpoint. It then initialises Collaborative attention from freshly random query/key/value weights (audit: `mean_teacher_query_key_copy_value`), which discards the pretrained attention. For seeds 42 and 44 the manifest sits in the run root, not in `checkpoint-100000`, so the first copy lacked it and the first Collaborative smoke run fell back this way. Its RTE accuracy (0.563) is invalid and was moved to `$G2/runs_invalid/`. The run-root manifests are now in `models/collaborative_s42` and `models/collaborative_s44` (sha256 `7dc2d335…7c10` and `f33b3f8e…818c`, matching the DeltaAI files). The paper's Collaborative seed-43 sweep was not affected: its audit says `initialization: random`. MHA needs no manifest; the MHA smoke run's only newly initialised weights are the pooler and classifier.

## Protocol

Same as `../bert_lu_glue_palmetto_20261206`: the same code (cohort source 8786bfa, which the baselines' trainer is byte-identical to), venv, offline GLUE data, grid, selection and finals. Only the attention flags differ, and they are the baselines' own, read from their runs' `bert_glue_manifest.json`:

- **MHA:** `--attention-type mha`
- **Collaborative MHA:** `--attention-type collaborative --num-base-heads 4 --num-generators 8`

Both use eager attention (no SDPA), as in the original sweeps.

**Grid.** 73 runs per encoder: 8 tasks × 3 learning rates × fine-tuning seeds 42–44, plus the fixed WNLI run. That gives `grid_big.txt` (108: MNLI, QQP, QNLI) and `grid_small.txt` (184).

**Selection and finals.** `select_and_finals.slurm` then submits seeds 45 and 46 at each selected rate (64 runs).

**Hardware.** The new runs use A100s on Palmetto; the paper encoders' sweeps used GH200 on DeltaAI.

## Jobs

| Job | What | Result |
|---|---|---|
| 22180296 | smoke: RTE, lr 2e-5, seed 42, for MHA s42 and Collaborative s42 (two grid runs) | MHA 0.5307, loaded correctly. Collaborative invalid (random attention; see above) |
| 22180297 | grid: MNLI, QQP, QNLI (108), after the smoke | running; Collaborative tasks (54–107) start after the manifest fix |
| 22180298 | grid: SST-2, CoLA, MRPC, STS-B, RTE, WNLI (184), after the smoke | running; Collaborative tasks (92–183) start after the manifest fix |
| 22180299 | selection, then final runs (seeds 45, 46) | queued |
| 22182411 | smoke 2: the same Collaborative RTE grid run (index 128) with the manifest in place | queued |
