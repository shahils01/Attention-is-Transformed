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

**Collaborative manifest (fixed 2026-12-07).** `load_bert_sequence_classifier` takes the non-MHA path only when the model folder contains `bert_gt_mha_manifest.json`. That path builds the Collaborative module and loads the pretrained weights strictly; its audit says `initialization: random`. Without the file, the loader treats the folder as a plain BERT checkpoint. It then initialises Collaborative attention from freshly random query/key/value weights (audit: `mean_teacher_query_key_copy_value`), which discards the pretrained attention. For seeds 42 and 44 the manifest sits in the run root, not in `checkpoint-100000`, so the first copy lacked it and the first Collaborative smoke run fell back this way. Its RTE accuracy (0.563) is invalid and was moved to `$G2/runs_invalid/`. The run-root manifests are now in `models/collaborative_s42` and `models/collaborative_s44` (sha256 `7dc2d335…7c10` and `f33b3f8e…818c`, matching the DeltaAI files). That alone was not enough. The manifest path loads every weight from `gt_mha_state_dict.pt`, not from `model.safetensors`, and that file also sits in the run root. The second smoke run (22182411) stopped with `FileNotFoundError` before training. So did the Collaborative grid tasks that started before the state files arrived: `22180297` tasks 54–65 and `22180298` tasks 92–99, each within about 35 s. The run-root `gt_mha_state_dict.pt` files were then streamed to the model folders (sha256 `6025f258…3a6a` for seed 42 and `d5f44558…91eb` for seed 44, matching DeltaAI). Before any fine-tuning result is used, `check_collab_state.py` (CPU job) checks two things: each state file must equal the `checkpoint-100000` safetensors tensor for tensor, and loading must take the manifest path with an encoder equal to the saved state. The paper's seed-43 checkpoint folder holds both files itself, which is why its sweep was not affected: its audit says `initialization: random`. MHA needs no manifest; the MHA smoke run's only newly initialised weights are the pooler and classifier.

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
| 22180297 | grid: MNLI, QQP, QNLI (108), after the smoke | running. Tasks 54–65 (Collaborative) failed at load, before the state files arrived; rerun in 22182549 |
| 22180298 | grid: SST-2, CoLA, MRPC, STS-B, RTE, WNLI (184), after the smoke | running. Tasks 92–99 (Collaborative) failed at load; rerun in 22182550 |
| 22180299 | selection, then final runs | cancelled while pending, replaced by 22182551 so selection also waits for the reruns (Palmetto does not let users change a job's dependency) |
| 22182411 | smoke 2: the same Collaborative RTE grid run (index 128) with the manifest in place | failed at load: `gt_mha_state_dict.pt` missing |
| 22182546 | CPU check of both Collaborative folders (`check_collab_state.slurm`) | `COLLAB_STATE_OK`. Both state files equal `checkpoint-100000` on all 214 shared tensors (max diff 0; the state adds only the tied decoder entries). The loader takes the manifest path on all 12 layers, and the encoder equals the saved state |
| 22182547 | smoke 3: the same Collaborative RTE run, after 22182546 succeeds | 0.5632, best at epoch 2. No attention weights newly initialised; audit `initialization: random` on 12 layers. The invalid run's best epoch scored the same 156/277, but its losses differ throughout (final train loss 0.51 here vs 0.64 there) |
| 22182549 / 22182550 | reruns of the failed Collaborative grid tasks (big 54–65, small 92–99), after 22182547 succeeds | queued |
| 22182551 | selection, then final runs (seeds 45, 46), after all four grid arrays | queued |
