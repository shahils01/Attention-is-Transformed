"""LaTeX rows of the per-task RoboTwin 2.0 Easy table (mean success over seeds 1-3) for the paper.

Reads the analyze.py --json output. The original is pooled as in analyze.py: on seed 1 its three runs are
averaged per task. Each cell is the mean over the three seeds of the task's success (60 episodes).

Usage: python make_tex_three_seeds.py summary_three_seeds.json
"""
import json, sys

SEEDS = (1, 2, 3)
POOLED = {1: ("original", "original_rep2", "original_steps0"), 2: ("original",), 3: ("original",)}
COLUMNS = ["original_pooled", "gqa_h16", "collab_h16", "lu_h16_lr5e-6", "lu_h16_v1",
           "gqa_h4", "collab_h4", "lu_h4_lr5e-6", "lu_h4_v2"]


def task_success(per_task, model, seed, task):
    runs = POOLED[seed] if model == "original_pooled" else (model,)
    values = []
    for run in runs:
        r = per_task[f"{run}/seed{seed}"][task]
        assert r["episodes"] == 20, (run, seed, task, r)
        values.append(100 * r["successes"] / r["episodes"])
    return sum(values) / len(values)


def main():
    per_task = json.load(open(sys.argv[1]))["per_task"]
    tasks = sorted(per_task["original/seed1"])
    means = {m: [] for m in COLUMNS}
    for task in tasks:
        cells = []
        for m in COLUMNS:
            v = sum(task_success(per_task, m, s, task) for s in SEEDS) / len(SEEDS)
            means[m].append(v)
            cells.append(f"{v:.0f}")
        print(task.replace("_", r"\_") + " & " + " & ".join(cells) + r" \\")
    print(r"\midrule")
    print(r"\textbf{Mean} & " + " & ".join(f"{sum(v) / len(v):.1f}" for v in means.values()) + r" \\")


if __name__ == "__main__":
    main()
