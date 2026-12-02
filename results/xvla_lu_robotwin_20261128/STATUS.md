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

All 50 tasks, 20 episodes each. ± is 1 SE paired by scene (episode i is the same scene for every model); the unpaired SE is 1.4 to 1.5.

The evaluation is not repeatable run to run, so the untouched original was run three times on these scenes. The reference is the three runs pooled per scene.

| Run of the untouched original | Success | Jobs (tasks 1–25 / 26–50) |
|---|---|---|
| First run | 67.9 | 21964250 / 21964276 |
| Second run (`rt2_xvla_original_rep2`) | 65.6 | 21978866 / 21978868 |
| Untouched weights saved in the fine-tuned checkpoint format and served with `--converted` (`rt2_ft_orig_steps0`) | 67.0 | 21978865 / 21978867 |
| Pooled | 66.8 | — |

- The same weights on the same scenes differ by up to 2.3 ± 1.1 points between runs, and only about half of the tasks get the same score in two runs.
- The `--converted` serving path does not change the result: its run is between the other two.

| Model | Success | Diff vs pooled original | Diff vs first run only | Tasks better / worse (vs pooled) | Jobs (tasks 1–25 / 26–50) |
|---|---|---|---|---|---|
| LU 16/b | 63.8 | −3.0 ± 1.1 | −4.1 ± 1.2 | 12 / 23 | 21964274 / 21964277 |
| LU 4/b, lr 5e-6 | 65.8 | −1.0 ± 1.0 | −2.1 ± 1.2 | 16 / 19 | 21964275 / 21964278 |

On seed 0 (the healing scenes) the same models are within noise of the original. On unseen scenes LU 4/b is within noise of the pooled original and LU 16/b is 3 points below it. Seed 0 has one run of the original.

## Fine-tuning on the expert demonstrations (seed 1, L40)

Instead of distilling from the original's rollouts, these models are fine-tuned with X-VLA's own training loss on the RoboTwin 2.0 expert demonstrations (`aloha-agilex_clean_50`: 2,250 demonstrations for training, the last 5 per task held out; demonstration scenes do not overlap the evaluation scenes). All three use 4,000 steps, batch 16, lr 5e-6 (chosen by held-out action error against the expert) and the task name as instruction. The original is fine-tuned the same way as a control.

| Model | Held-out action error (step 0 → 4000) | Success | Diff vs pooled original (66.8) | Diff vs fine-tuned original |
|---|---|---|---|---|
| Fine-tuned original | 1.12% → 0.94% | 62.1 | −4.7 ± 1.0 | — |
| Fine-tuned LU 16/b | 11.54% → 3.28% | 62.6 | −4.2 ± 1.2 | +0.5 ± 1.4 |
| Fine-tuned LU 4/b | 5.25% → 1.69% | 63.4 | −3.4 ± 1.1 | +1.3 ± 1.2 |

All 50 tasks, 20 episodes each; ± is 1 SE paired by scene. Jobs 21972917–21972922. The pooled original is the three runs in the seed-1 section.

- Conversion costs nothing under this recipe: both LU models match the original fine-tuned the same way.
- The recipe itself costs the original 4.7 points, so no fine-tuned model beats distillation healing (LU 4/b at 65.8).
- The untouched original already predicts the expert actions to 1.12% with task-name instructions, so it was trained on this data with that phrasing. The official X-VLA evaluation client also sends the task name.

### Recipe checks on the original (seed 1, same 1,000 scenes)

Three more fine-tunes of the original, each changing one thing from the recipe above. All are evaluated with the task-name instruction, as the official client does. Fine-tune jobs 21975523–21975525, evaluations 21975527–21975532.

| Fine-tune of the original | Held-out error, task name (step 0 → 4000) | Held-out error, written instruction | Success | Diff vs pooled original (66.8) | Diff vs fine-tuned original |
|---|---|---|---|---|---|
| Task names, lr 5e-6 (recipe above) | 1.12% → 0.94% | — | 62.1 | −4.7 ± 1.0 | — |
| Written instructions, lr 5e-6 (`rt2_ft_orig_lr5e6_text`) | 1.12% → 1.06% | 3.53% → 1.33% | 63.4 | −3.4 ± 1.0 | +1.3 ± 1.3 |
| Half task name, half written (`rt2_ft_orig_lr5e6_mixed`) | 1.12% → 0.94% | 3.53% → 1.57% | 63.0 | −3.8 ± 1.1 | +0.9 ± 1.3 |
| Task names, lr 1e-6 (`rt2_ft_orig_lr1e6`) | 1.12% → 0.93% | 3.53% → 3.37% | 63.1 | −3.7 ± 1.1 | +1.0 ± 1.2 |

- No recipe recovers the untouched original. The four fine-tunes of the original average 62.9, against 66.8 for the three runs of the untouched original.
- Instruction wording is not the cause. Training on written instructions changes success by +1.3 ± 1.3.
- The untouched original is three times worse on written instructions (3.53% against 1.12%), so it was trained with task names.
- The loss does not shrink with the learning rate: lr 1e-6 loses as much as lr 5e-6. The loss is also spread over many tasks, not a few.
- Fine-tuning changed only the optimized weights, by 0.1% (lr 1e-6) to 0.3–0.4% (lr 5e-6) in relative norm (`expert_finetune/rt2_ft_orig_checkpoint_diff.json`, CPU job 21978864). The model has no normalization statistics that training could shift.
- The serving path is not the cause: the zero-step control scores 67.0.
- Not explained: why a 0.1% weight change that lowers held-out action error costs about 4 points of success.

Files: `expert_finetune/` (script, job scripts, per-model fine-tuning JSON) and `summary_expert_finetune.json` (`analyze.py` output including these models, the repeat runs of the original and the pooled reference). `summary.json` and `table_rows.tex` predate the repeat runs and still use the first run (67.9) as the seed-1 reference.

## Queued 2026-11-29: matched baselines and a batch-128 fine-tune

Baselines (seed 1 only). GQA and collaborative MHA are converted from X-VLA-RoboTwin2 at the two LU compression levels and distilled with the LU recipe (`palmetto_scripts/rt2_baseline_pipeline_job.sh`: X-VLA loss, 4,000 steps, batch 16, 3 gradient steps, on the same recorded observations). Each is distilled at lr 2e-5 and lr 5e-6, and the one with the lower held-out action error is evaluated.

| Model | Convert and distill job | Evaluation jobs (tasks 1–25 / 26–50) |
|---|---|---|
| GQA, matches LU 4/b (`rt2_gqa_h4_k100`) | 21985403 | 21985404 / 21985405 |
| GQA, matches LU 16/b (`rt2_gqa_h16_k100`) | 21985406 | 21985407 / 21985408 |
| Collaborative, matches LU 4/b (`rt2_collab_h4_k100`) | 21985409 | 21985410 / 21985411 |
| Collaborative, matches LU 16/b (`rt2_collab_h16_k100`) | 21985412 | 21985413 / 21985414 |

- LU 4/b had the same two-lr selection (lr 5e-6 was selected). LU 16/b was only distilled at lr 2e-5, so job 21985415 distills it at lr 5e-6 for the same selection; it is evaluated only if it has the lower held-out error.

Fine-tune at X-VLA's batch size. X-VLA's RoboTwin 2.0 fine-tune used batch 128 for 60K steps at lr 1e-4 (paper, Table 9 and Appendix H); the fine-tunes above used batch 16. `rt2_ft_orig_lr5e6_b128` (job 21985416, evaluations 21985417 / 21985418) repeats the task-name fine-tune of the original at lr 5e-6 for 4,000 steps with an effective batch of 128 (`--accum 8`, 8 accumulated batches of 16).

### Distillation and fine-tuning finished 2026-11-29

Held-out action error against the original's actions (256 held-out recorded observations; the original's own sampling noise is 0.43%):

| Model | Attention parameters | Converted, no distillation | Distilled lr 2e-5 | Distilled lr 5e-6 | Evaluated |
|---|---|---|---|---|---|
| LU 4/b | 92.6M | 6.16% | 6.88% | 3.81% | lr 5e-6 |
| GQA, matches 4/b | 129.4M | 4.31% | 5.03% | 3.47% | lr 5e-6 |
| Collaborative, matches 4/b | 129.6M | 1.99% | 5.35% | 2.61% | lr 5e-6, and no distillation |
| LU 16/b | 64.0M | 12.07% | 4.79% | 3.46% | lr 2e-5 and lr 5e-6 |
| GQA, matches 16/b | 110.0M | 10.20% | 4.68% | 4.33% | lr 5e-6 |
| Collaborative, matches 16/b | 110.1M | 7.90% | 5.98% | 3.83% | lr 5e-6 |

- lr 5e-6 gave the lower held-out error for every model, including LU 16/b, whose seed-1 evaluation so far used lr 2e-5. Its lr 5e-6 model is also evaluated (`lu_h16_lr5e-6` in `analyze.py`).
- Distillation raised the collaborative 4/b model's held-out error (1.99% to 2.61%). The selection rule only compared the two distilled models, so the undistilled conversion is also evaluated (`collab_h4_nodistill`).
- The held-out error moves by about a point between checkpoints at lr 2e-5 (see the JSON histories), so differences of a few tenths between models are not meaningful.

Evaluation jobs. All seven L40s were held by another user's 3-day jobs, and Palmetto does not let users modify pending jobs, so the 14 L40-only evaluations (21985404–21985418, 21990035–21990040) were cancelled before starting and resubmitted with `--gpus=1 --constraint="gpu_l40|gpu_l40s|gpu_a40"`. Earlier seed-1 evaluations all ran on L40s and the seed-0 ones on the A40 node; `sacct` records the node of each job.

| Model | Evaluation jobs (tasks 1–25 / 26–50) |
|---|---|
| `gqa_h4` | 21990395 / 21990396 |
| `lu_h16_lr5e-6` | 21990397 / 21990398 |
| `collab_h4` | 21990399 / 21990400 |
| `gqa_h16` | 21990401 / 21990402 |
| `collab_h16` | 21990403 / 21990404 |
| `ft_orig_b128` | 21990405 / 21990406 |
| `collab_h4_nodistill` | 21990407 / 21990408 |

Batch-128 fine-tune of the original (job 21985416, 9,046 s): held-out action error against the expert went from 1.12% to 0.81% (batch 16: 0.94%). On written instructions it went from 3.53% to 2.98%.

### Results 2026-11-30: matched baselines and the batch-128 fine-tune (seed 1)

All 14 evaluations completed on L40 nodes (vnode001–007), the same GPU type as every earlier seed-1 run. All 50 tasks, 20 episodes each; ± is 1 SE paired by scene. One run per model; the untouched original moves by up to 2.3 points between runs.

| Model | Attention parameters | Distillation | Success | Diff vs pooled original (66.8) | Tasks better / worse |
|---|---|---|---|---|---|
| LU 4/b | 92.6M | lr 5e-6 | 65.8 | −1.0 ± 1.0 | 16 / 19 |
| GQA, matches 4/b | 129.4M | lr 5e-6 | 66.1 | −0.7 ± 1.0 | 17 / 20 |
| Collaborative, matches 4/b | 129.6M | lr 5e-6 | 66.2 | −0.6 ± 1.1 | 14 / 22 |
| Collaborative, matches 4/b | 129.6M | none | 63.1 | −3.7 ± 1.0 | 14 / 23 |
| LU 16/b | 64.0M | lr 5e-6 | 63.7 | −3.1 ± 1.1 | 13 / 28 |
| LU 16/b | 64.0M | lr 2e-5 | 63.8 | −3.0 ± 1.1 | 12 / 23 |
| GQA, matches 16/b | 110.0M | lr 5e-6 | 63.0 | −3.8 ± 1.1 | 9 / 26 |
| Collaborative, matches 16/b | 110.1M | lr 5e-6 | 64.6 | −2.2 ± 1.1 | 17 / 20 |

| LU against a baseline (same scenes) | Difference |
|---|---|
| LU 4/b vs GQA | −0.3 ± 1.2 |
| LU 4/b vs collaborative | −0.4 ± 1.2 |
| LU 16/b (lr 5e-6) vs GQA | +0.7 ± 1.3 |
| LU 16/b (lr 5e-6) vs collaborative | −0.9 ± 1.3 |
| LU 16/b (lr 5e-6) vs LU 16/b (lr 2e-5) | −0.1 ± 1.3 |
| LU 16/b (lr 5e-6, 64.0M) vs GQA at the 4/b level (129.4M) | −2.4 ± 1.3 |
| Collaborative 4/b: distilled vs not distilled | +3.1 ± 1.2 |

- At each compression level the three methods are within noise of each other. LU does this with fewer attention parameters: 92.6M against 129.4M and 129.6M, and 64.0M against 110.0M and 110.1M.
- The baselines are matched to LU by heads per base, not by parameter count. No baseline was built at LU's parameter count, so this run does not compare the methods at equal size.
- The lower level costs all three methods about the same: 2 to 4 points below the original, against 1 point or less at the higher level.
- The distillation learning rate does not matter for LU 16/b (63.7 against 63.8).
- Held-out action error does not rank success. The undistilled collaborative model has the lowest error of any converted model (1.99%) and scores 3.1 ± 1.2 below its distilled version (2.61%).

| Fine-tune of the original | Held-out error (step 0 → 4000) | Success | Diff vs pooled original (66.8) | Diff vs batch-16 fine-tune |
|---|---|---|---|---|
| Batch 16 (recipe above) | 1.12% → 0.94% | 62.1 | −4.7 ± 1.0 | — |
| Batch 128 (`rt2_ft_orig_lr5e6_b128`) | 1.12% → 0.81% | 63.0 | −3.8 ± 1.1 | +0.9 ± 1.2 |

- Batch 128 does not recover the untouched original either. The five fine-tunes of the original now span 62.1 to 63.4. The GT-MHA models were not fine-tuned at batch 128.

## Queued 2026-12-02: seeds 2 and 3 for the distilled models

Why: at matched heads per base the three methods are tied, and the comparison across sizes is suggestive but rests on one seed. On the seed-1 scenes (± 1 SE paired by scene):

| LU against a larger baseline | Attention parameters | Success | Difference |
|---|---|---|---|
| LU 4/b vs GQA 16/b | 92.6M vs 110.0M | 65.8 vs 63.0 | +2.8 ± 1.3 |
| LU 4/b vs collaborative 16/b | 92.6M vs 110.1M | 65.8 vs 64.6 | +1.2 ± 1.3 |
| LU 16/b (lr 5e-6) vs GQA 16/b | 64.0M vs 110.0M | 63.7 vs 63.0 | +0.7 ± 1.3 |

Two more seeds (scenes from 6000 and 8000, disjoint from seeds 0 and 1) triple the unseen-scene episodes per model to 3,000. No model is retrained; the checkpoints and scripts are the ones used for seed 1 (`rt2_eval_seed_job.sh NAME HALF SEED [CHECKPOINT]`, submitted with `--gpus=1 --constraint="gpu_l40|gpu_l40s|gpu_a40"`).

| Model | Seed 2 jobs (tasks 1–25 / 26–50) | Seed 3 jobs (tasks 1–25 / 26–50) |
|---|---|---|
| Original X-VLA (`rt2_xvla_original`) | 22063586 / 22063587 | 22063600 / 22063601 |
| LU 4/b, lr 5e-6 | 22063588 / 22063589 | 22063602 / 22063603 |
| GQA, matches 16/b | 22063590 / 22063591 | 22063604 / 22063605 |
| Collaborative, matches 16/b | 22063592 / 22063593 | 22063606 / 22063607 |
| GQA, matches 4/b | 22063594 / 22063595 | 22063608 / 22063609 |
| Collaborative, matches 4/b | 22063596 / 22063597 | 22063610 / 22063611 |
| LU 16/b, lr 5e-6 | 22063598 / 22063599 | 22063612 / 22063613 |

- The original is run once per new seed; on seed 1 it was run three times and pooled.
- `analyze.py` does not yet read seeds 2 and 3 or pool seeds; that is added when the results are in.
- All 28 jobs were pending when this was written: the 13 eligible GPUs were held by other users' jobs with about 6 hours left.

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
