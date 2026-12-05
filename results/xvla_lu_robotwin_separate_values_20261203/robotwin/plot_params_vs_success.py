"""RoboTwin 2.0 Easy success against attention parameters for every distilled X-VLA conversion.

Reads the pooled three-seed comparisons against the original (summary_all_four.json, written by
../../xvla_lu_robotwin_20261128/analyze.py) and draws one point per model: success over seeds 1-3
(150 task-seeds, 3,000 episodes) with +/- 1 paired SE of its difference from the original. The dashed
line is the original X-VLA; the thin blue line joins the LU models that no smaller LU model beats.
GQA and collaborative points are drawn 0.7M left and right of their true size so their error bars do not overlap.

Usage: python plot_params_vs_success.py summary_all_four.json OUT_PREFIX  (writes OUT_PREFIX.pdf/.png)
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Attention parameters (M) from the conversion records (README); label is the direct label on the point.
MODELS = {
    "lu_h16_lr5e-6": ("lu", 16, 64.0, "v×16"),
    "lu_h16_v4": ("lu", 16, 73.7, "v×4"),
    "lu_h4_lr5e-6": ("lu", 4, 92.6, "v×4"),
    "lu_h4_v2": ("lu", 4, 105.6, "v×2"),
    "lu_h16_v1": ("lu", 16, 112.6, "v×1"),
    "lu_h4_v1": ("lu", 4, 131.5, "v×1"),
    "gqa_h16": ("gqa", 16, 110.0, "GQA"),
    "gqa_h4": ("gqa", 4, 129.4, "GQA"),
    "collab_h16": ("collab", 16, 110.1, "Collab."),
    "collab_h4": ("collab", 4, 129.6, "Collab."),
}
# Direct-label offsets in points (dx, dy, horizontal alignment), placed by hand to avoid collisions.
OFFSETS = {
    "lu_h16_lr5e-6": (6, -2, "left"), "lu_h16_v4": (6, -2, "left"), "lu_h4_lr5e-6": (-6, 4, "right"),
    "lu_h4_v2": (-6, 4, "right"), "lu_h16_v1": (6, 3, "left"), "lu_h4_v1": (5, -9, "left"),
    "gqa_h16": (-6, -8, "right"), "collab_h16": (6, -3, "left"),
    "gqa_h4": (-6, 3, "right"), "collab_h4": (-6, -9, "right"),
}
# Categorical slots 1-3 of the reference palette (validated all-pairs, light mode).
COLORS = {"lu": "#2a78d6", "gqa": "#eb6834", "collab": "#1baf7a"}
NAMES = {"lu": "LU GT-MHA", "gqa": "GQA", "collab": "Collaborative"}
MARKERS = {4: "o", 16: "s"}
# GQA and collaborative sit within 0.2M of each other; draw them 0.7M apart so both error bars show.
DODGE = {"gqa": -0.7, "collab": 0.7, "lu": 0.0}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def main():
    summary = json.load(open(sys.argv[1]))
    rows = {r["model"]: r for r in summary["pooled_seeds"]
            if r["reference"] == "original_pooled" and r["seeds"] == [1, 2, 3] and r["model"] in MODELS}
    missing = set(MODELS) - set(rows)
    assert not missing, missing
    assert all(r["units"] == 150 for r in rows.values())
    original = {round(r["reference_success"], 6) for r in rows.values()}
    assert len(original) == 1, original
    original = original.pop()

    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral"],
        "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    })
    fig, ax = plt.subplots(figsize=(3.25, 2.35))
    ax.axhline(original, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(62, original + 0.12, f"original X-VLA ({original:.1f})", color=MUTED, fontsize=7, va="bottom")

    # LU models that no LU model with fewer attention parameters beats.
    lu = sorted((MODELS[m][2], rows[m]["model_success"]) for m in MODELS if MODELS[m][0] == "lu")
    frontier, best = [], -1
    for x, y in lu:
        if y > best:
            frontier.append((x, y))
            best = y
    ax.plot(*zip(*frontier), color=COLORS["lu"], lw=1, alpha=0.45, zorder=2)

    for model, (method, heads, params, label) in MODELS.items():
        row = rows[model]
        y, se = row["model_success"], row["difference_se_paired"]
        params = params + DODGE[method]
        ax.errorbar(params, y, yerr=se, fmt="none", ecolor=COLORS[method], elinewidth=1, capsize=0,
                    alpha=0.6, zorder=3)
        ax.plot(params, y, MARKERS[heads], ms=5.5 if heads == 4 else 5, color=COLORS[method],
                mec="white", mew=0.8, zorder=4)
        dx, dy, ha = OFFSETS[model]
        ax.annotate(label, (params, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.5,
                    color=INK, ha=ha, va="center")

    ax.set_xlabel("Attention parameters (M)")
    ax.set_ylabel("RoboTwin success (%)")
    ax.set_xlim(58, 138)
    ax.set_ylim(62.6, 68.2)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2.5, width=0.6)

    handles = [Line2D([], [], ls="", marker="o", ms=5, color=COLORS[m], mec="white", mew=0.8, label=NAMES[m])
               for m in ("lu", "gqa", "collab")]
    handles += [Line2D([], [], ls="", marker=MARKERS[h], ms=5, color=MUTED, mec="white", mew=0.8,
                       label=f"{h} heads / base") for h in (4, 16)]
    ax.legend(handles=handles, loc="lower right", fontsize=6.5, frameon=False, handletextpad=0.2,
              borderaxespad=0.2, labelspacing=0.3)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(f"{sys.argv[2]}.{ext}", dpi=300)
    for model in MODELS:
        print(model, MODELS[model][2], round(rows[model]["model_success"], 2),
              round(rows[model]["difference_se_paired"], 2))
    print("frontier", frontier)


if __name__ == "__main__":
    main()
