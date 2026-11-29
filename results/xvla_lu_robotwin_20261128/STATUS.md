# X-VLA RoboTwin 2.0: GT-MHA (LU) conversion

This directory covers converting the public X-VLA RoboTwin 2.0 checkpoint (bimanual, 3 cameras) with the LIBERO recipe:
- activation-aware LU conversion with κ=100;
- 4,000 steps of healing with X-VLA's action loss, run on the original model's recorded RoboTwin observations.

It also covers evaluation on RoboTwin 2.0 Easy (`demo_clean`): all 50 tasks, 20 episodes per task, under X-VLA's 300-step cap.

## Models

| Model | Healing lr | Held-out action error (step 0 → 4000) |
|---|---|---|
| LU 16 heads/base | 2e-5 | 12.1% → 4.8% |
| LU 4 heads/base | 2e-5 | 6.2% → 6.9% (healing made it worse) |
| LU 4 heads/base | 5e-6 | 6.2% → 3.8% (the selected 4/b model, chosen by held-out error, not success) |

## Data overlap

The healing records come from the original model's seed-0 evaluation rollouts, so the seed-0 numbers are measured on the scenes that supplied the healing data. To get scenes healing never saw, every model is also evaluated at seed 1. Seed `s` uses scenes from 2000·(1+s), so the two seeds share no scenes.

## Seed 0 (A40), healing scenes

All 50 tasks, 20 episodes each (the original's `place_cans_plasticbox` comes from the 20-episode rerun, job 21964279). ± is 1 SE paired by scene.

| Model | Success | Diff vs original | Tasks better / worse |
|---|---|---|---|
| Original X-VLA | 64.6 | — | — |
| LU 16/b | 64.2 | −0.4 ± 1.2 | 12 / 11 |
| LU 4/b, lr 2e-5 | 63.8 | −0.8 ± 1.3 | 11 / 16 |
| LU 4/b, lr 5e-6 | 64.3 | −0.3 ± 1.2 | 13 / 14 |

## Seed 1 (L40 for all models), unseen scenes — final

All 50 tasks, 20 episodes each. ± is 1 SE paired by scene (episode i is the same scene for every model); the unpaired SE is 1.4.

| Model | Success | Diff vs original | Tasks better / worse | Jobs (tasks 1–25 / 26–50) |
|---|---|---|---|---|
| Original X-VLA | 67.9 | — | — | 21964250 / 21964276 |
| LU 16/b | 63.8 | −4.1 ± 1.2 | 8 / 22 | 21964274 / 21964277 |
| LU 4/b, lr 5e-6 | 65.8 | −2.1 ± 1.2 | 12 / 17 | 21964275 / 21964278 |

On seed 0 (the healing scenes) the same models are within noise of the original, so the conversion loss shows up only on unseen scenes.

## Fine-tuning on the expert demonstrations (seed 1, L40)

Instead of distilling from the original's rollouts, these models are fine-tuned with X-VLA's own training loss on the RoboTwin 2.0 expert demonstrations (`aloha-agilex_clean_50`: 2,250 demonstrations for training, the last 5 per task held out; demonstration scenes do not overlap the evaluation scenes). All three use 4,000 steps, batch 16, lr 5e-6 (chosen by held-out action error against the expert) and the task name as instruction. The original is fine-tuned the same way as a control.

| Model | Held-out action error (step 0 → 4000) | Success | Diff vs untouched original | Diff vs fine-tuned original |
|---|---|---|---|---|
| Untouched original | — | 67.9 | — | — |
| Fine-tuned original | 1.12% → 0.94% | 62.1 | −5.8 ± 1.2 | — |
| Fine-tuned LU 16/b | 11.54% → 3.28% | 62.6 | −5.3 ± 1.3 | +0.5 ± 1.4 |
| Fine-tuned LU 4/b | 5.25% → 1.69% | 63.4 | −4.5 ± 1.2 | +1.3 ± 1.2 |

All 50 tasks, 20 episodes each; ± is 1 SE paired by scene. Jobs 21972917–21972922.

- Conversion costs nothing under this recipe: both LU models match the original fine-tuned the same way.
- The recipe itself costs the original 5.8 points, so no fine-tuned model beats distillation healing (LU 4/b at 65.8).
- The untouched original already predicts the expert actions to 1.12% with task-name instructions, so it was trained on this data with that phrasing. The official X-VLA evaluation client also sends the task name.

Recipe checks on the original, queued 2026-11-29 (fine-tune jobs 21975523–21975525, evaluations 21975527–21975532, all evaluated with the task-name instruction):
- `rt2_ft_orig_lr5e6_text`: RoboTwin's written instructions in place of the task name.
- `rt2_ft_orig_lr5e6_mixed`: task name for half of the samples, written instruction for the rest.
- `rt2_ft_orig_lr1e6`: task names at lr 1e-6.

Files: `expert_finetune/` (script, job scripts, per-model fine-tuning JSON) and `summary_expert_finetune.json` (`analyze.py` output including these models).

## Parameters and latency

Job 21964346 measured these on one H100 NVL, using the LIBERO benchmark scripts (the LIBERO runs used an H100 80GB HBM3). Latency is the compiled median per action chunk.

| | Original | LU 16/b | LU 4/b (lr 5e-6) |
|---|---|---|---|
| Total parameters | 879.5M | 733.9M (−16.6%) | 763.0M (−13.2%) |
| B8 FP32, compact form | 545.1 / 555.9 ms | 447.9 ms (−17.8%) | 473.7 ms (−14.8%) |
| B8 BF16, best form | 99.6 / 100.0 ms | 83.7 ms compact (−16.0%) | 85.3 ms folded (−14.7%) |
| B1 FP32, compact form | 111.3 / 111.4 ms | 103.8 ms (−6.7%) | 104.6 ms (−6.1%) |
| B1 BF16, folded form | 42.8 / 41.0 ms | 40.5 ms (−5.4%) | 41.6 ms (+1.5%) |

The Original column has two numbers because the original was re-timed in each model's run, 16/b first and 4/b second. Raw files: `*.bench_compiled.json`, `*.bench_eager.json`.

## Scripts

Copies of the Palmetto scripts (`/scratch/shahils/xvla_lu/scripts/`) are in `palmetto_scripts/`:
- `rt2_pipeline_job.sh`: convert, then heal at the default lr 2e-5 (the 16/b and 4/b lr 2e-5 models).
- `rt2_eval_job.sh` and `rt2_eval.sh`: seed 0 evaluation.
- `rt2_eval_seed_job.sh` and `rt2_eval_seed.sh`: evaluation at any seed (`EVAL_SEED`); used for seed 1 and for the original's `place_cans_plasticbox` seed-0 rerun.
- `rt2_bench_job.sh`: latency benchmark.

The 4/b lr 5e-6 model was healed from the same converted checkpoint by job 21943731:

```
python -u scripts/distill.py --model_path .../X-VLA-RoboTwin2 --converted converted/rt2_lu_h4_k100.pt \
  --record_dir records/robotwin_easy --out converted/rt2_lu_h4_k100_lr5e6_distill_xvla.pt \
  --loss xvla --steps 4000 --batch_size 16 --grad_steps 3 --bf16 --lr 5e-6
```

`healing_metrics/` has the conversion and healing JSON for every model: arguments, per-layer conversion error, and held-out action error every 500 steps.

Analysis runs locally:
- `analyze.py ROOT --json summary.json`: per-task table and differences (unpaired and scene-paired SE).
- `make_tex.py summary.json > table_rows.tex`: LaTeX rows for the paper table.
- `summary.json` and `table_rows.tex` are the final outputs. ROOT is a local copy of the `shard_*/results.json` episode records, which stay on Palmetto under `/scratch/shahils/xvla_lu/robotwin_evals/` and `/scratch/shahils/vla_research/evals/`.
