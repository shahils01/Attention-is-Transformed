"""LaTeX per-task table for the paper from analyze.py --json output.  Usage: python make_tex.py summary.json"""
import json, sys

COLUMNS = [("original/seed1", "Orig."), ("lu_h16/seed1", "16/b"), ("lu_h4_lr5e-6/seed1", "4/b"),
           ("original/seed0", "Orig."), ("lu_h16/seed0", "16/b"), ("lu_h4_lr2e-5/seed0", r"4/b$^\ast$"),
           ("lu_h4_lr5e-6/seed0", "4/b")]


def main():
    data = json.load(open(sys.argv[1]))["per_task"]
    cols = [(k, h) for k, h in COLUMNS if k in data]
    tasks = sorted({t for k, _ in cols for t in data[k]})
    print(r"\textbf{Task} & " + " & ".join(h for _, h in cols) + r" \\")
    print(r"\midrule")
    totals = {k: [] for k, _ in cols}
    for t in tasks:
        cells = []
        for k, _ in cols:
            r = data[k].get(t)
            if r is None:
                cells.append("--")
                continue
            pct = 100 * r["successes"] / r["episodes"]
            cells.append(f"{pct:.0f}" if r["episodes"] == 20 else f"{pct:.0f}$^{{{r['episodes']}}}$")
            if r["episodes"] == 20:
                totals[k].append(pct)
        print(t.replace("_", r"\_") + " & " + " & ".join(cells) + r" \\")
    print(r"\midrule")
    print(r"\textbf{Mean} & " + " & ".join(f"{sum(v) / len(v):.1f}" if v else "--" for v in totals.values()) + r" \\")


if __name__ == "__main__":
    main()
