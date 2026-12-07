# GLUE fine-tuning of the GQA and MQA encoders on Palmetto (started 2026-12-07)

**Purpose.** These sweeps give every GQA and MQA encoder the same five-seed GLUE sweep as the others. MQA seed 42 is included (the user asked for it on 2026-12-07) because no fine-tuning runs from the paper's MQA submission were found on DeltaAI (arai3, anayak2, sshaik4), so its official 69.0 cannot be traced to checkpoints, for official test scores over three pretraining seeds (`../glue_official_multiseed_20261207`). They cover GQA seed 44 (encoder exists, never fine-tuned), plus GQA seed 43 and MQA seeds 43 and 44 once pretraining finishes (`../bert_gqa_mqa_pretrain_palmetto_20261207`).

**Protocol.** Identical to `../bert_baseline_glue_palmetto_20261206` (code, venv, offline GLUE data, grid, selection, finals). `run_glue.slurm` and `select_and_finals.slurm` are copies with this folder's paths. The selection job takes its encoder list from `ENCODERS` and writes `finals_<job>.txt`. The attention flags come from the paper GQA sweep's `bert_glue_manifest.json`: `--attention-type gqa --num-kv-heads 4`, eager attention, accumulation 4. For MQA they are `--attention-type mqa`.

**Encoder folders** are complete run roots: manifest, `gt_mha_state_dict.pt`, config and tokenizer. This avoids the missing-manifest problem found with the Collaborative copies. `check_encoder.py`, run as a CPU job, must pass before any grid run starts. It checks that the loader builds all 12 layers with `initialization: random`, and that the loaded encoder equals the saved state.

| Encoder | Source | Files |
|---|---|---|
| GQA seed 44 | `anayak2/lgma_runs/bert_base_gqa_kv4_random_seed44_v1` (run root), MLM eval loss 2.1501 at 100k | sha256 equal to DeltaAI for all 9 files (state `0e12b191…`) |
| MQA seed 42 | `arai3/lgma_runs/bert_base_mqa_kv1h12_random_seed42_v1` (run root), MLM eval loss 2.2177 at 100k | sha256 equal to DeltaAI for all 9 files (state `62c3b51a…`) |
| GQA seed 43 | Palmetto pretraining 22197886 (`../bert_gqa_mqa_pretrain_palmetto_20261207`), MLM eval loss 2.1618 at 100k | the same 9 run-root files, sha256 equal to the run (state `f8cd4ef7…`) |

## Jobs

| Job | What | Result |
|---|---|---|
| 22197901 | CPU encoder check, GQA seed 44 | `ENCODER_OK`: 12 layers with `initialization: random`; encoder equals the saved state (max diff 0) |
| 22197902 | grid: MNLI, QQP, QNLI (27), after the check | queued |
| 22197903 | grid: SST-2, CoLA, MRPC, STS-B, RTE, WNLI (46), after the check | queued |
| 22197904 | selection, then finals (seeds 45, 46), after both grids | queued |
| 22198871 | CPU encoder check, MQA seed 42 | `ENCODER_OK`: 12 layers with `initialization: random`; encoder equals the saved state (max diff 0) |
| 22198872 | grid: MNLI, QQP, QNLI (27), after the check | queued |
| 22198873 | grid: SST-2, CoLA, MRPC, STS-B, RTE, WNLI (46), after the check | queued |
| 22198874 | selection, then finals (seeds 45, 46), after both grids | queued |
| 22199685 | CPU encoder check, GQA seed 43 | queued |
| 22199686 | grid: MNLI, QQP, QNLI (27), after the check | queued |
| 22199687 | grid: SST-2, CoLA, MRPC, STS-B, RTE, WNLI (46), after the check | queued |
| 22199688 | selection, then finals (seeds 45, 46), after both grids | queued |
