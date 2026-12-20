"""Numbers for results/2026-12-17_eval-E1-E1d/EVAL_SUMMARY_20261217.md: success rates with Wilson 95% CI, pairwise
Fisher exact p, and where the green block starts in the training dataset (same bins as
factor_success.py).

Usage:
  uv run python scripts/analysis/eval_summary_stats.py \
      --logs outputs/rollout/ella-eval --dataset datasets/glows/toy-blocks-merged-62-20261212
"""
import argparse
import glob
import json
import os
import sys
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from factor_success import NOMINAL, POS_EDGES, bin_of, fisher  # noqa: E402

RUNS = ["E1-A10k-48", "E1b-A10k-TE-48", "E1c-A10k-TE-lightID-48", "E1d-A50k-TE-48"]
PAIRS = [("E1-A10k-48", "E1b-A10k-TE-48"), ("E1b-A10k-TE-48", "E1c-A10k-TE-lightID-48"),
         ("E1b-A10k-TE-48", "E1d-A50k-TE-48")]


def wilson(k, n, z=1.959963984540054):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def load(path):
    lines = [json.loads(l) for l in open(path) if l.strip()]
    eps = [r for r in lines if r.get("type") == "episode"]
    return lines[0], eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", type=Path, default=Path("outputs/rollout/ella-eval"))
    ap.add_argument("--dataset", type=Path, default=Path("datasets/glows/toy-blocks-merged-62-20261212"))
    args = ap.parse_args()

    print("== success rate, Wilson 95% CI")
    counts = {}
    for run in RUNS:
        header, eps = load(args.logs / f"{run}.jsonl")
        k, n = sum(e["status"] == "succeeded" for e in eps), len(eps)
        counts[run] = (k, n)
        lo, hi = wilson(k, n)
        print(f"  {run:24s} ckpt={header['checkpoint']:20s} seed={header['seed']} {k}/{n} = {100 * k / n:.1f}%"
              f"  CI {100 * lo:.1f}-{100 * hi:.1f}%")

    print("== pairwise two-sided Fisher exact")
    for a, b in PAIRS:
        (k1, n1), (k2, n2) = counts[a], counts[b]
        print(f"  {a} {k1}/{n1} vs {b} {k2}/{n2}: p = {fisher(k1, n1, k2, n2):.4g}")

    print("== start positions differ between runs? (green/blue/red XY vs the first run, mm)")
    pos = {}
    for run in RUNS:
        _, eps = load(args.logs / f"{run}.jsonl")
        pos[run] = np.array([[e["factors"]["object_position"][b][:2] for b in NOMINAL]
                             for e in sorted(eps, key=lambda e: e["episode"])])
    for run in RUNS[1:]:
        d = np.abs(pos[run] - pos[RUNS[0]]) * 1000
        print(f"  {run}: median {np.median(d):.1f}, max {d.max():.1f}")

    print("== success split by green block dy band -30..-10 mm (the band found by factor_success.py)")
    for run in RUNS:
        _, eps = load(args.logs / f"{run}.jsonl")
        ny = NOMINAL["green_block"][1]
        band = [e for e in eps if bin_of(round((e["factors"]["object_position"]["green_block"][1] - ny) * 1000, 1), POS_EDGES) == 0]
        rest = [e for e in eps if e not in band]
        a, n1 = sum(e["status"] == "succeeded" for e in band), len(band)
        c, n2 = sum(e["status"] == "succeeded" for e in rest), len(rest)
        print(f"  {run:24s} in band {a}/{n1}  rest {c}/{n2}  Fisher p = {fisher(a, n1, c, n2):.4g}")

    print("== green block start in training dataset (first frame of each episode), mm from nominal")
    files = sorted(glob.glob(os.path.join(args.dataset, "data/**/*.parquet"), recursive=True))
    cols = ["episode_index", "frame_index", "object_position.green_block"]
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in files]).sort_values(["episode_index", "frame_index"])
    first = df.groupby("episode_index").first()
    g = np.stack(first["object_position.green_block"].values)
    nx, ny = NOMINAL["green_block"]
    # round to 0.1 mm like factor_success.load(); float32 edge values (+-30 mm) otherwise fall outside the bins
    dx, dy = np.round((g[:, 0] - nx) * 1000, 1), np.round((g[:, 1] - ny) * 1000, 1)
    print(f"  episodes={len(g)}  dx range {dx.min():.1f}..{dx.max():.1f}  dy range {dy.min():.1f}..{dy.max():.1f}")
    out_of_area = sum(bin_of(x, POS_EDGES) is None or bin_of(y, POS_EDGES) is None for x, y in zip(dx, dy))
    print(f"  outside +-30 mm: {out_of_area}")
    for axis, v in (("dy", dy), ("dx", dx)):
        per = [sum(bin_of(x, POS_EDGES) == i for x in v) for i in range(3)]
        print(f"  {axis} bins " + ", ".join(f"{POS_EDGES[i]:+d}..{POS_EDGES[i + 1]:+d}: {per[i]}" for i in range(3)))
    print("  3x3 grid (rows dy high->low, cols dx low->high)")
    for j in (2, 1, 0):
        row = [sum(bin_of(x, POS_EDGES) == i and bin_of(y, POS_EDGES) == j for x, y in zip(dx, dy)) for i in range(3)]
        print(f"    dy {POS_EDGES[j]:+d}..{POS_EDGES[j + 1]:+d}: " + " ".join(f"{c:4d}" for c in row))


if __name__ == "__main__":
    main()
