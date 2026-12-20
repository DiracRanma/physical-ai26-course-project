"""Preview the E2 scene list without Isaac Sim.

Runs the scene block of e2/collect_e2_green_rows.py (between the BEGIN/END E2 SCENES markers), so the
list printed here is exactly the list the collector uses. Checks min distance, jitter, ranges and grid
cells, and draws the planned green positions next to merged-62 on the eval 3x3 grid.

Usage (repository root):
  python e2/preview_scenes.py [--dataset datasets/glows/toy-blocks-merged-62-20261212] [--out e2/scenes_preview.png]
"""
import argparse
import glob
import hashlib
import json
import math
import random
from collections import Counter
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
EDGES = [-30, -10, 10, 30]              # mm, same as scripts/analysis/factor_success.py
ROW_NAMES = {0: "low", 1: "mid", 2: "high"}
BLUE, ORANGE, GREY, INK, INK2, GRID = "#257de0", "#f47230", "#9c9c9c", "#1f1f1f", "#6b6b6b", "#e4e4e4"


def load_scene_block(path):
    src = Path(path).read_text()
    begin = src.index("# --- BEGIN E2 SCENES")
    end = src.index("# --- END E2 SCENES ---")
    ns = {"math": math, "random": random, "combinations": combinations}
    exec(compile(src[begin:end], str(path), "exec"), ns)
    return ns


def bin_of(v):
    for i in range(3):
        if EDGES[i] - 1e-6 <= v <= EDGES[i + 1] + 1e-6:
            return i
    return None


def merged62_green(dataset):
    files = sorted(glob.glob(str(Path(dataset) / "data/**/*.parquet"), recursive=True))
    if not files:
        return None
    import pandas as pd
    df = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "object_position.green_block"])
                    for f in files]).sort_values(["episode_index", "frame_index"])
    first = df.groupby("episode_index").first()["object_position.green_block"]
    return [(round((p[0] - 3.45) * 1000, 1), round((p[1] - 0.82) * 1000, 1)) for p in first]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collector", default=HERE / "collect_e2_green_rows.py")
    ap.add_argument("--dataset", default="datasets/glows/toy-blocks-merged-62-20261212")
    ap.add_argument("--out", default=HERE / "scenes_preview.png")
    args = ap.parse_args()

    ns = load_scene_block(args.collector)
    scenes, center = ns["SCENES"], ns["EVAL_CENTER"]
    again = ns["make_scenes"](ns["E2_SEED"])
    digest = hashlib.sha256(json.dumps(scenes).encode()).hexdigest()[:12]
    problems = []
    if again != scenes:
        problems.append("make_scenes(seed) is not reproducible")

    print(f"E2 scenes: {len(scenes)}  seed {ns['E2_SEED']}  sha256[:12] {digest}")
    print(f"{'#':>2} {'label':24s} {'yaw':>3} {'green dx,dy mm':>16} {'blue dx,dy mm':>16} {'red dx,dy mm':>16} {'min dist m':>10}  cell")
    cells, rows = Counter(), Counter()
    for i, (label, yaw, off) in enumerate(scenes):
        mm = {n: (off[n][0] * 1000, off[n][1] * 1000) for n in off}
        world = {n: (center[n][0] + off[n][0], center[n][1] + off[n][1]) for n in off}
        dmin = min(math.dist(world[a], world[b]) for a, b in combinations(world, 2))
        gx, gy = mm["green_block"]
        col, row = bin_of(gx), bin_of(gy)
        cells[(col, row)] += 1
        rows[ROW_NAMES.get(row)] += 1
        _, row_tag, dx_tag, dy_tag, _ = label.split("-")
        target_dx = int(dx_tag[2:].replace("m", "-").replace("p", "") or 0)
        target_dy = int(dy_tag[2:].replace("m", "-").replace("p", "") or 0)
        if dmin < ns["MIN_DISTANCE_M"]:
            problems.append(f"{label}: min distance {dmin:.4f} m")
        if yaw != 0:
            problems.append(f"{label}: yaw {yaw}")
        if abs(gx - target_dx) > ns["JITTER_MM"] + 1e-6 or abs(gy - target_dy) > ns["JITTER_MM"] + 1e-6:
            problems.append(f"{label}: green jitter outside +-{ns['JITTER_MM']} mm")
        if ROW_NAMES.get(row) != row_tag:
            problems.append(f"{label}: green dy {gy:.1f} mm is in row {ROW_NAMES.get(row)}, not {row_tag}")
        for n in ("blue_block", "red_block"):
            if max(abs(v) for v in mm[n]) > ns["OTHER_RANGE_MM"] + 1e-6:
                problems.append(f"{label}: {n} outside +-{ns['OTHER_RANGE_MM']} mm")
        print(f"{i:2d} {label:24s} {yaw:3d} {gx:+7.1f},{gy:+7.1f} {mm['blue_block'][0]:+7.1f},{mm['blue_block'][1]:+7.1f}"
              f" {mm['red_block'][0]:+7.1f},{mm['red_block'][1]:+7.1f} {dmin:10.4f}  "
              f"dx{EDGES[col]:+d}..{EDGES[col + 1]:+d} dy{EDGES[row]:+d}..{EDGES[row + 1]:+d}")

    print("\nAttempts per cell (rows dy high->low, cols dx low->high):")
    for r in (2, 1, 0):
        print(f"  dy {EDGES[r]:+d}..{EDGES[r + 1]:+d}: " + " ".join(f"{cells[(c, r)]:3d}" for c in range(3)))
    print("Attempts per row:", dict(rows))
    first24 = Counter(lbl.split("-")[1] for lbl, _, _ in scenes[:24])
    print(f"If every attempt succeeds, the 24-demo stop keeps the first 24 scenes: {dict(first24)}")

    try:
        train = merged62_green(args.dataset)
    except ImportError:
        train = None
    train_rows = Counter(bin_of(dy) for _, dy in train) if train else None
    if train:
        t = [train_rows[i] for i in range(3)]
        print(f"merged-62 green rows low/mid/high: {t[0]}/{t[1]}/{t[2]}"
              f"  -> with 24 E2 demos split as above: {t[0]}/{t[1] + first24['mid']}/{t[2] + first24['high']}")
    else:
        print(f"merged-62 not found at {args.dataset}; left panel skipped")
    print("\nCHECKS:", "PASS" if not problems else "FAIL")
    for p in problems:
        print("  -", p)

    try:
        plot(scenes, train, train_rows, first24, args.out)
        print(f"Wrote {args.out}")
    except ImportError as exc:  # e.g. on the VM without matplotlib: the list and checks above still count
        print(f"Plot skipped ({exc})")
    return 0 if not problems else 1


def grid(ax, title):
    for e in EDGES:
        ax.axhline(e, color=GRID, lw=1, zorder=0)
        ax.axvline(e, color=GRID, lw=1, zorder=0)
    ax.set_xlim(-34, 34)
    ax.set_ylim(-34, 34)
    ax.set_aspect("equal")
    ax.set_xticks(EDGES)
    ax.set_yticks(EDGES)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("green dx from eval centre (mm)", color=INK2, fontsize=9)
    ax.set_ylabel("green dy from eval centre (mm)", color=INK2, fontsize=9)
    ax.set_title(title, color=INK, fontsize=10, loc="left")


def cell_counts(ax, pts):
    c = Counter((bin_of(x), bin_of(y)) for x, y in pts)
    for (i, j), n in c.items():
        ax.text(EDGES[i] + 1.5, EDGES[j + 1] - 1.5, str(n), ha="left", va="top", fontsize=8, color=INK2)


def plot(scenes, train, train_rows, first24, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), gridspec_kw=dict(width_ratios=[1, 1, 0.8]))
    ax = axes[0]
    grid(ax, "merged-62: green start (62 episodes)")
    if train:
        ax.scatter(*zip(*train), s=36, color=GREY, edgecolor="white", linewidth=1, zorder=3)
        cell_counts(ax, train)
        for r in range(3):
            ax.text(36, (EDGES[r] + EDGES[r + 1]) / 2, f"{ROW_NAMES[r]}\n{train_rows[r]}", ha="left", va="center",
                    fontsize=8, color=INK, clip_on=False)

    ax = axes[1]
    grid(ax, f"E2 plan: green start ({len(scenes)} attempts)")
    ax.axhspan(-30, -10, color="#f4f4f4", zorder=0)
    ax.text(0, -20, "low row: not collected", ha="center", va="center", fontsize=8, color=INK2)
    for row, color, marker in (("mid", BLUE, "o"), ("high", ORANGE, "^")):
        pts = [(o["green_block"][0] * 1000, o["green_block"][1] * 1000) for lbl, _, o in scenes if lbl.split("-")[1] == row]
        ax.scatter(*zip(*pts), s=40, color=color, marker=marker, edgecolor="white", linewidth=1, zorder=3,
                   label=f"{row} row ({len(pts)})")
    cell_counts(ax, [(o["green_block"][0] * 1000, o["green_block"][1] * 1000) for _, _, o in scenes])
    ax.legend(loc="lower right", fontsize=8, frameon=False)

    ax = axes[2]
    names = ["low\n-30..-10", "mid\n-10..+10", "high\n+10..+30"]
    base = [train_rows[i] for i in range(3)] if train else [0, 0, 0]
    add = [0, first24["mid"], first24["high"]]
    xs = range(3)
    ax.bar(xs, base, width=0.6, color=GREY, label="merged-62")
    ax.bar(xs, add, width=0.6, bottom=[b + 0.4 if a else b for a, b in zip(add, base)], color=[GREY, BLUE, ORANGE],
           label="+ E2 (24 demos)")
    for x, b, a in zip(xs, base, add):
        ax.text(x, b + a + 1, f"{b}" + (f" + {a} = {b + a}" if a else ""), ha="center", fontsize=8, color=INK)
    ax.set_xticks(list(xs), names, fontsize=8, color=INK2)
    ax.set_ylim(0, max(b + a for a, b in zip(add, base)) * 1.2)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("episodes per green dy row", color=INK, fontsize=10, loc="left")
    ax.set_ylabel("episodes", color=INK2, fontsize=9)
    fig.text(0.01, 0.035, "Points exactly on a line are counted in the lower bin, as in scripts/analysis/factor_success.py "
             "(merged-62 green positions lie on a 10 mm grid, so many sit on the dy = -10 / +10 lines).", fontsize=7.5, color=INK2)
    fig.text(0.01, 0.01, "Right panel assumes all 24 E2 demos succeed in scene order (12 mid + 12 high); "
             "actual split depends on which attempts succeed.", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out, dpi=150)


if __name__ == "__main__":
    raise SystemExit(main())
