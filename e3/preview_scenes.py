"""Preview the T2 (recovery demo) scene list without Isaac Sim.

Runs the scene block of e3/collect_t2_recovery.py (between the BEGIN/END T2 SCENES markers), so the list
printed here is exactly the list the collector uses, then checks it and draws e3/scenes_preview.png.

Checks:
  - make_scenes(seed) is reproducible
  - every block of 9 consecutive scenes covers all 9 green cells and all 9 lighting cells
  - green inside +-30 mm (1 mm inside its cell), blue / red within +-25 mm, yaw 0, pairwise distance >= 0.08 m
  - lighting inside the evaluation range (2500-8000, 3000-6500 K)
  - every 21 consecutive scenes use each of the 21 miss points once; jitter within +-3 mm; hand yaw 104 +- 5 deg
  - MISS_POINTS equals the first-close, green-targeted rows of e3/miss_offsets.csv (when the CSV is present)

Usage (repository root):
  python e3/preview_scenes.py [--collector e3/collect_t2_recovery.py] [--miss-csv e3/miss_offsets.csv]
                              [--dataset datasets/glows/toy-blocks-merged-62-20261212] [--out e3/scenes_preview.png]
"""
import argparse
import csv
import glob
import hashlib
import json
import math
import random
from collections import Counter
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
EDGES = [-30, -10, 10, 30]   # mm, scripts/analysis/factor_success.py
INK, INK2, GRID, GREY = "#1f1f1f", "#6b6b6b", "#e4e4e4", "#9c9c9c"
BLUE, ORANGE, RED, GREEN = "#257de0", "#f47230", "#d62728", "#2ca02c"


def load_scene_block(path):
    src = Path(path).read_text()
    begin, end = src.index("# --- BEGIN T2 SCENES"), src.index("# --- END T2 SCENES ---")
    ns = {"math": math, "random": random, "combinations": combinations}
    exec(compile(src[begin:end], str(path), "exec"), ns)
    return ns


def bin_of(v, edges=EDGES):
    for i in range(3):
        if edges[i] - 1e-6 <= v <= edges[i + 1] + 1e-6:
            return i
    return None


def scene_hash(scenes, lights, misses):
    return hashlib.sha256(json.dumps([scenes, lights, misses]).encode()).hexdigest()[:12]


def csv_points(path):
    """First-close, green-targeted rows of miss_offsets.csv, rounded like MISS_POINTS."""
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["first_close"] == "True" and r["green_targeted"] == "True" and r["dx_mm"]:
                rows.append((r["source"], r["checkpoint"], r["episode"],
                             round(float(r["dx_mm"]), 1), round(float(r["dy_mm"]), 1), round(float(r["dz_mm"]), 1)))
    return sorted(rows)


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
    ap.add_argument("--collector", default=HERE / "collect_t2_recovery.py")
    ap.add_argument("--miss-csv", default=HERE / "miss_offsets.csv")
    ap.add_argument("--dataset", default="datasets/glows/toy-blocks-merged-62-20261212")
    ap.add_argument("--out", default=HERE / "scenes_preview.png")
    ap.add_argument("--target", type=int, default=16, help="successful demos wanted (for the coverage note)")
    args = ap.parse_args()

    ns = load_scene_block(args.collector)
    scenes, lights, misses = ns["SCENES"], ns["LIGHTS"], ns["MISSES"]
    center, points = ns["EVAL_CENTER"], ns["MISS_POINTS"]
    problems = []
    if ns["make_scenes"](ns["T2_SEED"], ns["N_SCENES"]) != (scenes, lights, misses):
        problems.append("make_scenes(seed) is not reproducible")
    if not (len(scenes) == len(lights) == len(misses) == ns["N_SCENES"]):
        problems.append("SCENES, LIGHTS, MISSES differ in length")
    digest = scene_hash(scenes, lights, misses)
    ie = [ns["LIGHT_INTENSITY"][0] + k * (ns["LIGHT_INTENSITY"][1] - ns["LIGHT_INTENSITY"][0]) / 3 for k in range(4)]
    te = [ns["LIGHT_TEMPERATURE_K"][0] + k * (ns["LIGHT_TEMPERATURE_K"][1] - ns["LIGHT_TEMPERATURE_K"][0]) / 3 for k in range(4)]
    jit, (yaw0, yaw_r) = ns["MISS_JITTER_MM"], ns["MISS_YAW_DEG"]

    print(f"T2 scenes: {len(scenes)}  seed {ns['T2_SEED']}  sha256[:12] {digest}")
    print(f"{'#':>2} {'label':28s} {'green dx,dy':>13} {'blue dx,dy':>13} {'red dx,dy':>13} {'dist m':>6} "
          f"{'light':>13} {'miss dx,dy,dz mm':>19} {'yaw':>5}  source")
    gcells, lcells = [], []
    for k, ((label, yaw, off), light, m) in enumerate(zip(scenes, lights, misses)):
        mm = {n: (off[n][0] * 1000, off[n][1] * 1000) for n in off}
        world = {n: (center[n][0] + off[n][0], center[n][1] + off[n][1]) for n in off}
        dmin = min(math.dist(world[a], world[b]) for a, b in combinations(world, 2))
        gx, gy = mm["green_block"]
        gc = (bin_of(gx), bin_of(gy))
        gcells.append(gc)
        lcells.append(light[2])
        if yaw != 0:
            problems.append(f"{label}: yaw {yaw}")
        if None in gc or min(abs(gx - e) for e in EDGES) < ns["CELL_MARGIN_MM"] - 1e-6 \
                or min(abs(gy - e) for e in EDGES) < ns["CELL_MARGIN_MM"] - 1e-6:
            problems.append(f"{label}: green {gx:.1f},{gy:.1f} mm outside +-30 or on a cell edge")
        for n in ("blue_block", "red_block"):
            if max(abs(v) for v in mm[n]) > ns["OTHER_RANGE_MM"] + 1e-6:
                problems.append(f"{label}: {n} outside +-{ns['OTHER_RANGE_MM']} mm")
        if dmin < ns["MIN_DISTANCE_M"]:
            problems.append(f"{label}: min distance {dmin:.4f} m")
        i, j = bin_of(light[0], ie), bin_of(light[1], te)
        if i is None or j is None or f"I{i}T{j}" != light[2]:
            problems.append(f"{label}: light {light} not in its cell / outside the eval range")
        p = points[m["point"]]
        if max(abs(m["dx_mm"] - p[3]), abs(m["dy_mm"] - p[4]), abs(m["dz_mm"] - p[5])) > jit + 0.051:
            problems.append(f"{label}: miss jitter beyond +-{jit} mm")
        if abs(m["yaw_deg"] - yaw0) > yaw_r + 0.051:
            problems.append(f"{label}: hand yaw {m['yaw_deg']} outside {yaw0} +- {yaw_r}")
        print(f"{k:2d} {label:28s} {gx:+6.1f},{gy:+6.1f} {mm['blue_block'][0]:+6.1f},{mm['blue_block'][1]:+6.1f}"
              f" {mm['red_block'][0]:+6.1f},{mm['red_block'][1]:+6.1f} {dmin:6.3f} {light[0]:6.0f}/{light[1]:4.0f}K"
              f" {m['dx_mm']:+6.1f},{m['dy_mm']:+6.1f},{m['dz_mm']:+6.1f} {m['yaw_deg']:5.1f}  {m['source']}")
    for k in range(0, len(scenes) - 8, 9):
        if len(set(gcells[k:k + 9])) != 9:
            problems.append(f"scenes {k}-{k + 8}: green cells not all 9")
        if len(set(lcells[k:k + 9])) != 9:
            problems.append(f"scenes {k}-{k + 8}: lighting cells not all 9")
    used = [m["point"] for m in misses]
    for k in range(0, len(used) - len(points) + 1, len(points)):
        if sorted(used[k:k + len(points)]) != list(range(len(points))):
            problems.append(f"scenes {k}-{k + len(points) - 1}: miss points not each used once")
    if Path(args.miss_csv).exists():
        want = csv_points(args.miss_csv)
        if sorted(points) != want:
            problems.append(f"MISS_POINTS != first-close green-targeted rows of {args.miss_csv}")
        else:
            print(f"\nMISS_POINTS = the {len(want)} first-close, green-targeted rows of {args.miss_csv}")
    else:
        print(f"\n{args.miss_csv} not found; MISS_POINTS not compared")

    rows = Counter(c[1] for c in gcells)
    print("Green scenes per cell (rows dy high->low, cols dx low->high):")
    gc = Counter(gcells)
    for r in (2, 1, 0):
        print(f"  dy {EDGES[r]:+d}..{EDGES[r + 1]:+d}: " + " ".join(f"{gc[(c, r)]:3d}" for c in range(3)))
    lc = Counter(lcells)
    print("Lighting scenes per cell (rows intensity thirds, cols temperature thirds):")
    for i in range(3):
        print("  " + " ".join(f"{lc[f'I{i}T{j}']:3d}" for j in range(3)))
    n = args.target + 2
    print(f"If every attempt succeeds, the trial (2) + main run stop after scene {n - 1}: "
          f"green rows low/mid/high {[sum(1 for c in gcells[:n] if c[1] == r) for r in range(3)]}, "
          f"lighting cells {len(set(lcells[:n]))}/9, miss points {len(set(used[:n]))}/{len(points)}")
    print(f"All {len(scenes)} scenes: green rows low/mid/high {[rows[r] for r in range(3)]}; "
          f"miss dx {min(m['dx_mm'] for m in misses):+.1f}..{max(m['dx_mm'] for m in misses):+.1f}, "
          f"dy {min(m['dy_mm'] for m in misses):+.1f}..{max(m['dy_mm'] for m in misses):+.1f}, "
          f"dz {min(m['dz_mm'] for m in misses):+.1f}..{max(m['dz_mm'] for m in misses):+.1f} mm, "
          f"yaw {min(m['yaw_deg'] for m in misses):.1f}..{max(m['yaw_deg'] for m in misses):.1f} deg")

    print("\nCHECKS:", "PASS" if not problems else "FAIL")
    for p in problems:
        print("  -", p)
    try:
        train = merged62_green(args.dataset)
    except ImportError:
        train = None
    try:
        plot(scenes, lights, misses, points, train, ie, te, args.out)
        print(f"Wrote {args.out}")
    except ImportError as exc:   # e.g. on the VM without matplotlib: the list and checks above still count
        print(f"Plot skipped ({exc})")
    return 0 if not problems else 1


def style(ax, title):
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, color=INK, fontsize=10, loc="left")


def plot(scenes, lights, misses, points, train, ie, te, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 4, figsize=(19, 4.9), gridspec_kw=dict(width_ratios=[1, 1, 1.15, 0.9]))
    a = ax[0]
    for e in EDGES:
        a.axhline(e, color=GRID, lw=1, zorder=0)
        a.axvline(e, color=GRID, lw=1, zorder=0)
    if train:
        a.scatter(*zip(*train), s=22, color=GREY, alpha=0.6, edgecolor="white", linewidth=0.6, zorder=2,
                  label=f"merged-62 ({len(train)})")
    g = [(o["green_block"][0] * 1000, o["green_block"][1] * 1000) for _, _, o in scenes]
    a.scatter(*zip(*g), s=34, color=GREEN, edgecolor="white", linewidth=0.8, zorder=3, label=f"T2 plan ({len(g)})")
    for k, (x, y) in enumerate(g[:18]):
        a.text(x + 0.8, y + 0.8, str(k), fontsize=6, color=INK2, zorder=4)
    a.set_xlim(-34, 34)
    a.set_ylim(-34, 34)
    a.set_aspect("equal")
    a.set_xticks(EDGES)
    a.set_yticks(EDGES)
    a.set_xlabel("green dx from eval centre (mm)", color=INK2, fontsize=9)
    a.set_ylabel("green dy from eval centre (mm)", color=INK2, fontsize=9)
    a.legend(fontsize=7.5, loc="lower right", frameon=False)
    style(a, "Green start (numbers: scenes 0-17 = trial + 16)")

    a = ax[1]
    for e in ie:
        a.axhline(e, color=GRID, lw=1, zorder=0)
    for e in te:
        a.axvline(e, color=GRID, lw=1, zorder=0)
    a.scatter([l[1] for l in lights], [l[0] for l in lights], s=34, color=ORANGE, edgecolor="white", linewidth=0.8, zorder=3)
    a.set_xlabel("colour temperature (K)", color=INK2, fontsize=9)
    a.set_ylabel("RectLight intensity", color=INK2, fontsize=9)
    style(a, "Lighting (eval range, 3x3 stratified)")

    a = ax[2]
    a.scatter([p[3] for p in points], [p[4] for p in points], s=90, facecolor="none", edgecolor=INK, linewidth=1,
              zorder=2, label="21 source points (first empty closes)")
    a.scatter([m["dx_mm"] for m in misses], [m["dy_mm"] for m in misses], s=22, color=RED, zorder=3,
              label=f"T2 miss plan ({len(misses)}, +-3 mm jitter)")
    a.scatter([1.4], [-4.4], marker="*", s=200, color=INK, zorder=4, label="demo grasp point")
    a.axhline(0, color=GRID, lw=1, zorder=0)
    a.axvline(0, color=GRID, lw=1, zorder=0)
    a.set_aspect("equal", adjustable="datalim")
    a.set_xlabel("miss dx = TCP x - green x (mm)", color=INK2, fontsize=9)
    a.set_ylabel("miss dy (mm)", color=INK2, fontsize=9)
    a.legend(fontsize=7.5, loc="upper right", frameon=False)
    style(a, "Miss offset (horizontal)")

    a = ax[3]
    a.hist([m["dz_mm"] for m in misses], bins=range(-32, 8, 2), color=RED, alpha=0.85, label="miss dz plan")
    a.axvline(-3.8, color=INK, ls="--", lw=1, label="demo grasp height")
    a.set_xlabel("miss dz = TCP z - green z (mm)", color=INK2, fontsize=9)
    a.set_ylabel("scenes", color=INK2, fontsize=9)
    a.legend(fontsize=7.5, frameon=False, loc="upper left")
    ins = a.inset_axes([0.58, 0.55, 0.38, 0.38])
    ins.hist([m["yaw_deg"] for m in misses], bins=10, color=BLUE)
    ins.set_title("hand yaw (deg)", fontsize=7, color=INK2)
    ins.tick_params(labelsize=6, colors=INK2, length=0)
    style(a, "Miss height and hand yaw")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
