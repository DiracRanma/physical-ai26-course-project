#!/usr/bin/env python3
"""Tables and the green-yaw figure for results/2026-12-23_yaw25-eval/, from the amendment analysis result.

Input:  yaw25_result.json written by `e2/yaw25_eval/yaw25_tools.py analyze` (aggregates only).
Output (in --out):
  runs.csv            per model: successes, Wilson 95% interval, sustained lift per colour, first block without a sustained lift
  comparisons.csv     R65 and R66 vs R64 FT5K: paired 2 x 2 table, b, c, exact McNemar p, preregistered label
  green_yaw_bins.csv  successes by green bridge yaw at the start (descriptive, every episode of each run)
  figures/green-yaw-bins.png

Usage:
  uv run --no-sync python -I scripts/analysis/yaw25_eval_tables.py \
      --result results/2026-12-23_yaw25-eval/raw/yaw25_result.json --out results/2026-12-23_yaw25-eval
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

MODELS = ("R64-FT5K", "R65", "R66")
LABEL = {"R64-FT5K": "R64 FT5K (control)", "R65": "R65 (primary)", "R66": "R66 (secondary)"}
COLOR = {"R64-FT5K": "#257de0", "R65": "#f47230", "R66": "#00b894"}   # categorical slots 1-3, in order
MARKER = {"R64-FT5K": "o", "R65": "s", "R66": "^"}                     # secondary encoding (not colour alone)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def closed_last(b: str, bins: list[str]) -> str:
    """yaw25_tools.py counts the upper edge (+25 deg) in the last bin, so label that bin as closed."""
    return b[:-1] + "]" if b == bins[-1] and b.endswith(")") else b


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--result", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = json.loads(a.result.read_text())
    a.out.mkdir(parents=True, exist_ok=True)

    runs = []
    for m in MODELS:
        r = res["runs"][m]
        fw = r["first_without_sustained_lift"]
        runs.append({"model": m, "successes": r["successes"], "episodes": r["episodes"], "rate": round(r["rate"], 4),
                     "wilson95_lo": round(r["wilson_lo"], 4), "wilson95_hi": round(r["wilson_hi"], 4),
                     **{f"{c}_sustained_lift": r["sustained_lift"][c] for c in ("green", "blue", "red")},
                     **{f"first_without_lift_{c}": fw.get(c, 0) for c in ("green", "blue", "red")}})
    write_csv(a.out / "runs.csv", runs)

    comps = []
    for key, x in res["comparisons"].items():
        s, d = x["success"], x["decision"]
        comps.append({"comparison": key, "role": x["role"], "paired_scenes": x["paired"], "both_succeeded": s["both"],
                      "only_new_b": s["only_new_b"], "only_control_c": s["only_control_c"], "both_failed": s["neither"],
                      "b_minus_c": s["b_minus_c"], "mcnemar_p_exact": round(s["mcnemar_p"], 4), "label": d["decision"]})
    write_csv(a.out / "comparisons.csv", comps)

    bins = list(res["green_yaw_bins"])
    rows = []
    for b in bins:
        row = {"green_yaw_deg": closed_last(b, bins)}
        for m in MODELS:
            k, n = res["green_yaw_bins"][b][m]
            row[f"{m}_successes"], row[f"{m}_episodes"] = k, n
        rows.append(row)
    write_csv(a.out / "green_yaw_bins.csv", rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=200)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    offs = {m: o for m, o in zip(MODELS, (-0.22, 0.0, 0.22))}
    for m in MODELS:
        xs, ys, los, his = [], [], [], []
        for i, b in enumerate(bins):
            k, n = res["green_yaw_bins"][b][m]
            lo, hi = wilson(k, n)
            xs.append(i + offs[m]); ys.append(100 * k / n); los.append(100 * (k / n - lo)); his.append(100 * (hi - k / n))
        ax.errorbar(xs, ys, yerr=[los, his], fmt=MARKER[m], color=COLOR[m], ecolor=COLOR[m], elinewidth=2, capsize=0,
                    markersize=8, markeredgecolor="white", markeredgewidth=1.5, label=LABEL[m], zorder=3)
    ns = [res["green_yaw_bins"][b][MODELS[0]][1] for b in bins]
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels([f"{closed_last(b, bins).replace(',', ', ')}\nn = {n}" for b, n in zip(bins, ns)], color=INK)
    ax.set_xlabel("green bridge yaw at the start (degrees)", color=INK)
    ax.set_ylabel("episodes succeeded (%)", color=INK)
    ax.set_ylim(-5, 108)
    ax.set_yticks(range(0, 101, 25))
    ax.set_title("±25° evaluation: success by green bridge yaw (48 scenes per model, dots: rate, bars: Wilson 95%)",
                 color=INK, fontsize=9.5, loc="left")
    ax.legend(loc="lower left", frameon=False, fontsize=8.5, labelcolor=INK, ncol=3, bbox_to_anchor=(0.0, 0.0))
    fig.text(0.01, 0.01, "Descriptive, not paired; same 48 starts for every model. Source: YAW25_EVAL analysis (yaw25_result.json).",
             color=INK2, fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    (a.out / "figures").mkdir(exist_ok=True)
    fig.savefig(a.out / "figures/green-yaw-bins.png")
    print(f"wrote {a.out}/runs.csv, comparisons.csv, green_yaw_bins.csv, figures/green-yaw-bins.png")


if __name__ == "__main__":
    main()
