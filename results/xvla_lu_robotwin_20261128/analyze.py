"""Per-task RoboTwin 2.0 Easy success for original X-VLA vs GT-MHA (LU) conversions.

Reads the episode records (shard_*/results.json, one {"sim/<task>": 0|1} line per episode) copied from
Palmetto into ROOT, keeps for each (model, seed, task) the latest job with all 20 episodes (or the
longest one if none is complete), and reports means over the tasks that every compared model has in
full, with a binomial standard error of the difference (unpaired, and paired by scene: episode i of a task
is the same scene for every model at a given seed).

Usage: python analyze.py ROOT [--json OUT]
"""
import argparse, collections, glob, json, math, os

EPISODES = 20
MODELS = {  # name -> {seed: glob of eval dirs relative to ROOT}
    "original": {0: "vla_research/evals/xvla_rt2_demo_clean_ep20_*",
                 1: "xvla_lu/robotwin_evals/rt2_xvla_original_seed1_*",
                 2: "xvla_lu/robotwin_evals/rt2_xvla_original_seed2_*",
                 3: "xvla_lu/robotwin_evals/rt2_xvla_original_seed3_*"},
    "lu_h16": {0: "xvla_lu/robotwin_evals/rt2_lu_h16_k100_distill_xvla_[ab]",
               1: "xvla_lu/robotwin_evals/rt2_lu_h16_k100_distill_xvla_seed1_*"},
    "lu_h4_lr2e-5": {0: "xvla_lu/robotwin_evals/rt2_lu_h4_k100_distill_xvla_[ab]"},
    "lu_h4_lr5e-6": {0: "xvla_lu/robotwin_evals/rt2_lu_h4_k100_lr5e6_distill_xvla_[ab]",
                     1: "xvla_lu/robotwin_evals/rt2_lu_h4_k100_lr5e6_distill_xvla_seed1_*",
                     2: "xvla_lu/robotwin_evals/rt2_lu_h4_k100_lr5e6_distill_xvla_seed2_*",
                     3: "xvla_lu/robotwin_evals/rt2_lu_h4_k100_lr5e6_distill_xvla_seed3_*"},
    # Fine-tuned on the RoboTwin 2.0 expert demonstrations with X-VLA's training loss (lr 5e-6, 4000 steps).
    "ft_orig": {1: "xvla_lu/robotwin_evals/rt2_ft_orig_lr5e6_seed1_*"},
    "ft_lu_h16": {1: "xvla_lu/robotwin_evals/rt2_ft_h16_lr5e6_seed1_*"},
    "ft_lu_h4": {1: "xvla_lu/robotwin_evals/rt2_ft_h4_lr5e6_seed1_*"},
    # Fine-tuning recipe checks on the original model (all evaluated with the task-name instruction):
    # RoboTwin's written instructions, half written and half task name, and task names at lr 1e-6.
    "ft_orig_text": {1: "xvla_lu/robotwin_evals/rt2_ft_orig_lr5e6_text_seed1_*"},
    "ft_orig_mixed": {1: "xvla_lu/robotwin_evals/rt2_ft_orig_lr5e6_mixed_seed1_*"},
    "ft_orig_lr1e-6": {1: "xvla_lu/robotwin_evals/rt2_ft_orig_lr1e6_seed1_*"},
    # Task names at lr 5e-6 with an effective batch of 128 (8 accumulated batches of 16), X-VLA's batch size.
    "ft_orig_b128": {1: "xvla_lu/robotwin_evals/rt2_ft_orig_lr5e6_b128_seed1_*"},
    # GQA and collaborative-MHA conversions at the LU compression levels, distilled with the LU recipe;
    # "best" is the healing lr (2e-5 or 5e-6) with the lower held-out action error.
    "gqa_h4": {s: f"xvla_lu/robotwin_evals/rt2_gqa_h4_k100_best_seed{s}_*" for s in (1, 2, 3)},
    "gqa_h16": {s: f"xvla_lu/robotwin_evals/rt2_gqa_h16_k100_best_seed{s}_*" for s in (1, 2, 3)},
    "collab_h4": {s: f"xvla_lu/robotwin_evals/rt2_collab_h4_k100_best_seed{s}_*" for s in (1, 2, 3)},
    "collab_h16": {s: f"xvla_lu/robotwin_evals/rt2_collab_h16_k100_best_seed{s}_*" for s in (1, 2, 3)},
    # The collaborative 4/b conversion without distillation: its held-out error (1.99%) is below both distilled ones.
    "collab_h4_nodistill": {1: "xvla_lu/robotwin_evals/rt2_collab_h4_k100_nodistill_seed1_*"},
    # LU 16/b distilled at lr 5e-6, which has the lower held-out error (3.46% vs 4.79% at lr 2e-5).
    "lu_h16_lr5e-6": {s: f"xvla_lu/robotwin_evals/rt2_lu_h16_k100_lr5e6_distill_xvla_seed{s}_*" for s in (1, 2, 3)},
    # LU with separate value groups (../xvla_lu_robotwin_separate_values_20261203): 16/b with values per head
    # (112.6M attention parameters) and 4/b with values in pairs (105.6M), distilled with the baselines' recipe.
    "lu_h16_v1": {s: f"xvla_lu/robotwin_evals/rt2_lu_h16_v1_k100_best_seed{s}_*" for s in (1, 2, 3)},
    "lu_h4_v2": {s: f"xvla_lu/robotwin_evals/rt2_lu_h4_v2_k100_best_seed{s}_*" for s in (1, 2, 3)},
    # The other two separate-value settings: 16/b with values in groups of 4 (73.7M) and 4/b with values per
    # head (131.5M).
    "lu_h16_v4": {s: f"xvla_lu/robotwin_evals/rt2_lu_h16_v4_k100_best_seed{s}_*" for s in (1, 2, 3)},
    "lu_h4_v1": {s: f"xvla_lu/robotwin_evals/rt2_lu_h4_v1_k100_best_seed{s}_*" for s in (1, 2, 3)},
    # Repeat runs of the untouched original on the seed-1 scenes: the evaluation is not repeatable run to run.
    # rep2 is a second run; steps0 serves the untouched weights from the fine-tuned checkpoint format.
    "original_rep2": {1: "xvla_lu/robotwin_evals/rt2_xvla_original_rep2_seed1_*"},
    "original_steps0": {1: "xvla_lu/robotwin_evals/rt2_ft_orig_steps0_seed1_*"},
}
# Runs of the untouched original that are averaged per scene into the reference "original_pooled".
# Seeds 2 and 3 have one run of the original each.
POOLED = {1: ("original", "original_rep2", "original_steps0"), 2: ("original",), 3: ("original",)}
# Seeds of unseen scenes that the multi-seed comparisons pool (seed 0 holds the scenes the models were distilled on).
POOL_SEEDS = (1, 2, 3)
DISTILLED = ("lu_h4_lr5e-6", "lu_h16_lr5e-6", "gqa_h4", "gqa_h16", "collab_h4", "collab_h16")
# Multi-seed comparisons: every distilled model against the original, and every LU model against every baseline.
POOLED_PAIRS = ([(m, "original_pooled") for m in DISTILLED]
                + [(lu, base) for lu in DISTILLED[:2] for base in DISTILLED[2:]]
                + [("lu_h4_lr5e-6", "lu_h16_lr5e-6")]
                + [(sep, m) for sep in ("lu_h16_v1", "lu_h4_v2", "lu_h16_v4", "lu_h4_v1") for m in ("original_pooled",) + DISTILLED]
                + [(a, b) for a in ("lu_h16_v4", "lu_h4_v1") for b in ("lu_h16_v1", "lu_h4_v2")])
# Extra comparisons beyond "every model vs original": (model, reference).
EXTRA_PAIRS = [("ft_lu_h16", "ft_orig"), ("ft_lu_h4", "ft_orig"),
               ("ft_orig_text", "ft_orig"), ("ft_orig_mixed", "ft_orig"), ("ft_orig_lr1e-6", "ft_orig"),
               ("original_rep2", "original_steps0"), ("ft_orig_b128", "ft_orig"),
               ("lu_h4_lr5e-6", "gqa_h4"), ("lu_h4_lr5e-6", "collab_h4"), ("lu_h16", "gqa_h16"), ("lu_h16", "collab_h16"),
               ("lu_h4_lr5e-6", "collab_h4_nodistill"), ("lu_h16_lr5e-6", "lu_h16"),
               ("lu_h16_lr5e-6", "gqa_h16"), ("lu_h16_lr5e-6", "collab_h16"),
               ("collab_h4", "collab_h4_nodistill"), ("lu_h16_lr5e-6", "gqa_h4"), ("lu_h16_lr5e-6", "collab_h4")]
# The original's seed-0 record for one task has only 4 episodes; a 20-episode rerun goes here.
FILL = {("original", 0): "xvla_lu/robotwin_evals/rt2_xvla_original_seed0_sel"}


def load(root, pattern):
    episodes = collections.defaultdict(lambda: collections.defaultdict(list))
    for path in sorted(glob.glob(os.path.join(root, pattern, "job-*", "shard_*", "results.json"))):
        job = int(path.split("/job-")[1].split("/")[0])
        for line in open(path):
            if line.strip():
                for key, value in json.loads(line).items():
                    episodes[key[len("sim/"):]][job].append(int(value))
    chosen = {}
    for task, by_job in episodes.items():
        full = [job for job, values in by_job.items() if len(values) >= EPISODES]
        job = max(full) if full else max(by_job, key=lambda j: len(by_job[j]))
        chosen[task] = by_job[job][:EPISODES] if full else by_job[job]
    return chosen


def summarize(results, a, b, seed):
    ra, rb = results[a].get(seed), results[b].get(seed)
    if not ra or not rb:
        return None
    tasks = sorted(t for t in ra if t in rb and len(ra[t]) >= EPISODES and len(rb[t]) >= EPISODES)
    pa = {t: sum(ra[t]) / len(ra[t]) for t in tasks}
    pb = {t: sum(rb[t]) / len(rb[t]) for t in tasks}
    n = len(tasks)
    var = sum(pa[t] * (1 - pa[t]) / EPISODES + pb[t] * (1 - pb[t]) / EPISODES for t in tasks) / n ** 2
    # Episode i of a task is the same scene for every model, so the difference can also be paired by scene.
    paired = 0.0
    for t in tasks:
        d = [x - y for x, y in zip(ra[t][:EPISODES], rb[t][:EPISODES])]
        m = sum(d) / EPISODES
        paired += sum((v - m) ** 2 for v in d) / (EPISODES - 1) / EPISODES
    paired /= n ** 2
    return {"seed": seed, "model": a, "reference": b, "tasks": n,
            "model_success": 100 * sum(pa.values()) / n, "reference_success": 100 * sum(pb.values()) / n,
            "difference": 100 * (sum(pa.values()) - sum(pb.values())) / n, "difference_se": 100 * math.sqrt(var),
            "difference_se_paired": 100 * math.sqrt(paired),
            "tasks_better": sum(pa[t] > pb[t] for t in tasks), "tasks_worse": sum(pa[t] < pb[t] for t in tasks)}


def summarize_seeds(results, a, b, seeds):
    """The comparison of summarize() over several seeds: every (seed, task) is one unit of 20 paired scenes."""
    units = []
    for seed in seeds:
        ra, rb = results[a].get(seed), results[b].get(seed)
        if not ra or not rb:
            return None
        units += [(seed, t, ra[t][:EPISODES], rb[t][:EPISODES]) for t in sorted(ra)
                  if t in rb and len(ra[t]) >= EPISODES and len(rb[t]) >= EPISODES]
    n = len(units)
    mean_a = sum(sum(x) for _, _, x, _ in units) / EPISODES / n
    mean_b = sum(sum(y) for _, _, _, y in units) / EPISODES / n
    paired = 0.0
    by_task = collections.defaultdict(float)
    for _, t, x, y in units:
        d = [u - v for u, v in zip(x, y)]
        m = sum(d) / EPISODES
        paired += sum((v - m) ** 2 for v in d) / (EPISODES - 1) / EPISODES
        by_task[t] += m
    per_seed = {s: summarize(results, a, b, s)["difference"] for s in seeds}
    return {"seeds": list(seeds), "model": a, "reference": b, "units": n,
            "model_success": 100 * mean_a, "reference_success": 100 * mean_b,
            "difference": 100 * (mean_a - mean_b), "difference_se_paired": 100 * math.sqrt(paired) / n,
            "difference_by_seed": per_seed,
            "tasks_better": sum(v > 1e-9 for v in by_task.values()), "tasks_worse": sum(v < -1e-9 for v in by_task.values())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("--json")
    args = p.parse_args()
    results = {m: {s: load(args.root, g) for s, g in seeds.items()} for m, seeds in MODELS.items()}
    for (model, seed), pattern in FILL.items():
        for task, values in load(args.root, pattern).items():
            if len(values) >= EPISODES:
                results[model][seed][task] = values
    results["original_pooled"] = {}
    for seed, runs in POOLED.items():
        runs = [results[m][seed] for m in runs if results[m].get(seed)]
        tasks = [t for t in runs[0] if all(len(r.get(t, ())) >= EPISODES for r in runs)]
        # Per scene, the fraction of the runs that succeeded.
        results["original_pooled"][seed] = {t: [sum(v) / len(runs) for v in zip(*(r[t][:EPISODES] for r in runs))]
                                            for t in tasks}
    columns = [(m, s) for m in MODELS for s in sorted(MODELS[m]) if results[m][s]]
    tasks = sorted({t for m, s in columns for t in results[m][s]})
    print(f"{'task':28s}" + "".join(f"{m + ' s' + str(s):>18s}" for m, s in columns))
    for t in tasks:
        row = f"{t:28s}"
        for m, s in columns:
            v = results[m][s].get(t)
            row += f"{'':>18s}" if v is None else f"{100 * sum(v) / len(v):>12.1f} ({len(v):2d})"
        print(row)
    print()
    summary = []
    pairs = [(m, "original") for m in MODELS if m != "original"] + EXTRA_PAIRS
    pairs += [(m, "original_pooled") for m in MODELS if not m.startswith("original")]
    for m, ref in pairs:
        for s in sorted(MODELS[m]):
            r = summarize(results, m, ref, s)
            if r:
                summary.append(r)
                print(f"seed {s} {m:15s} vs {ref} on {r['tasks']} full tasks: {r['model_success']:.1f} vs "
                      f"{r['reference_success']:.1f} = {r['difference']:+.1f} +/- {r['difference_se']:.1f} (1 SE; paired {r['difference_se_paired']:.1f}); "
                      f"better on {r['tasks_better']}, worse on {r['tasks_worse']}")
    print()
    pooled = []
    for m, ref in POOLED_PAIRS:
        r = summarize_seeds(results, m, ref, POOL_SEEDS)
        if r:
            pooled.append(r)
            by_seed = ", ".join(f"{v:+.1f}" for v in r["difference_by_seed"].values())
            print(f"seeds {r['seeds']} {m:15s} vs {ref} on {r['units']} task-seeds: {r['model_success']:.1f} vs "
                  f"{r['reference_success']:.1f} = {r['difference']:+.1f} +/- {r['difference_se_paired']:.1f} (1 SE, paired); "
                  f"by seed {by_seed}; tasks better {r['tasks_better']}, worse {r['tasks_worse']}")
    if args.json:
        per_task = {f"{m}/seed{s}": {t: {"successes": sum(v), "episodes": len(v)} for t, v in results[m][s].items()}
                    for m, s in columns}
        with open(args.json, "w") as f:
            json.dump({"summary": summary, "pooled_seeds": pooled, "per_task": per_task}, f, indent=1)


if __name__ == "__main__":
    main()
