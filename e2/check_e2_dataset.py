"""Check a recorded E2 LeRobot dataset without Isaac Sim (pyarrow/pandas only).

Complements Cloud's scripts/datagen/verify_two_view_batch.py (episode/video consistency) with E2 checks:
  - schema (features, dtypes, shapes, fps, robot type, codebase version) equals merged-62, so the
    two datasets can be merged later
  - lighting, --lighting fixed (default, E2): the first frame is the fixed_light() value 5000 / 5600 K
    (as 56 of 62 merged-62 episodes)
  - lighting, --lighting grid9 (T1, e2/collect_t1.py): every frame of an episode has the same light, inside
    the evaluation range (intensity 2500-8000, 3000-6500 K); with --attempts, it equals the light planned for
    that scene; the 3x3 lighting grid (thirds of each range) is printed, and with --require-cells N fewer
    than N covered cells is a FAIL (run_t1_on_vm.sh uses 9 for the main part)
  - green block starts in the mid (-10..+10 mm) or high (+10..+30 mm) row, within +-30 mm in x
  - blue / red start within +-30 mm of their centres; pairwise centre distance
  - episode length (merged-62 batch-style episodes are 2575 frames)
With --attempts, each episode is matched to its scene label through saved_episode_index.

Usage:
  python e2/check_e2_dataset.py datasets/glows/<e2 dataset> [--attempts $GREEN_RESULT/attempts.jsonl] [--json out.json]
         [--lighting fixed|grid9] [--require-cells N]
Exit code 0 = all checks pass, 1 = a check failed.
"""
import argparse
import glob
import json
import math
from itertools import combinations
from pathlib import Path

import pandas as pd

CENTER = {"green_block": (3.45, 0.82), "blue_block": (3.33, 0.82), "red_block": (3.39, 0.72)}
FIXED_LIGHT = (5000.0, 5600.0)
EVAL_INTENSITY = (2500.0, 8000.0)          # eval/toy_blocks_collection_eval.py
EVAL_TEMPERATURE = (3000.0, 6500.0)
INT_EDGES = [2500.0, 4333.33, 6166.67, 8000.0]   # thirds, as scripts/analysis/factor_success.py
TEMP_EDGES = [3000.0, 4166.67, 5333.33, 6500.0]
MERGED62_LENGTH = 2575
# meta/info.json "features" of toy-blocks-merged-62-20261212: name -> (dtype, shape)
EXPECTED_FEATURES = {
    "action": ("float32", [8]), "observation.state": ("float32", [9]),
    "observation.images.wrist": ("video", [480, 640, 3]), "observation.images.front": ("video", [480, 640, 3]),
    "object_position.green_block": ("float32", [3]), "object_position.blue_block": ("float32", [3]),
    "object_position.red_block": ("float32", [3]), "lighting.rect_light": ("float32", [2]),
    "object_color.green_block": ("float32", [3]), "object_color.blue_block": ("float32", [3]),
    "object_color.red_block": ("float32", [3]), "timestamp": ("float32", [1]), "frame_index": ("int64", [1]),
    "episode_index": ("int64", [1]), "index": ("int64", [1]), "task_index": ("int64", [1]),
}
EXPECTED_META = {"codebase_version": "v3.0", "robot_type": "franka_panda", "fps": 60}


def row_of(dy_mm):
    if -10 < dy_mm <= 10:
        return "mid"
    if 10 < dy_mm <= 30:
        return "high"
    return "low" if -30 <= dy_mm <= -10 else "outside"


def light_cell(light):
    """'I<i>T<j>' of the 3x3 lighting grid, or None outside the evaluation range."""
    def third(v, edges):
        for k in range(3):
            if edges[k] - 1e-3 <= v <= edges[k + 1] + 1e-3:
                return k
        return None
    i, j = third(light[0], INT_EDGES), third(light[1], TEMP_EDGES)
    return None if i is None or j is None else f"I{i}T{j}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--attempts", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--lighting", choices=("fixed", "grid9"), default="fixed",
                    help="fixed: E2 (5000 / 5600 K); grid9: T1 (eval range, 3x3 grid)")
    ap.add_argument("--require-cells", type=int, default=0,
                    help="grid9: FAIL if fewer lighting cells than this hold an episode")
    args = ap.parse_args()
    fails, warns = [], []

    info = json.loads((args.dataset / "meta/info.json").read_text())
    for k, v in EXPECTED_META.items():
        if info.get(k) != v:
            fails.append(f"meta {k} = {info.get(k)!r}, expected {v!r}")
    feats = {k: (v.get("dtype"), v.get("shape")) for k, v in info["features"].items()}
    if feats != EXPECTED_FEATURES:
        missing = set(EXPECTED_FEATURES) - set(feats)
        extra = set(feats) - set(EXPECTED_FEATURES)
        changed = {k for k in set(feats) & set(EXPECTED_FEATURES) if feats[k] != EXPECTED_FEATURES[k]}
        fails.append(f"features differ from merged-62: missing {sorted(missing)}, extra {sorted(extra)}, changed {sorted(changed)}")

    labels, planned = {}, {}
    if args.attempts:
        for line in args.attempts.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("success") and r.get("saved_episode_index") is not None:
                    labels[r["saved_episode_index"]] = r["scene_id"]
                    light = r.get("lighting") or {}
                    if isinstance(light, dict) and "planned" in light:   # T1 summaries
                        planned[r["saved_episode_index"]] = tuple(light["planned"])

    cols = ["episode_index", "frame_index", "lighting.rect_light"] + [f"object_position.{b}" for b in CENTER]
    files = sorted(glob.glob(str(args.dataset / "data/**/*.parquet"), recursive=True))
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in files]).sort_values(["episode_index", "frame_index"])
    lengths = df.groupby("episode_index").size()
    # largest change of the recorded light within each episode (0 when the light is constant)
    light_span = df.groupby("episode_index")["lighting.rect_light"].apply(
        lambda s: max(max(abs(float(v[0]) - float(s.iloc[0][0])), abs(float(v[1]) - float(s.iloc[0][1]))) for v in s))
    first = df.groupby("episode_index").first()
    rows = []
    for ep, r in first.iterrows():
        pos = {b: r[f"object_position.{b}"] for b in CENTER}
        # round to 0.1 mm like factor_success.py; float32 values at +-30 mm otherwise read as 30.00001
        off = {b: (round((pos[b][0] - CENTER[b][0]) * 1000, 1), round((pos[b][1] - CENTER[b][1]) * 1000, 1)) for b in CENTER}
        dmin = min(math.dist(pos[a][:2], pos[b][:2]) for a, b in combinations(CENTER, 2))
        light = tuple(float(x) for x in r["lighting.rect_light"])
        gx, gy = off["green_block"]
        row = dict(episode=int(ep), scene=labels.get(int(ep)), frames=int(lengths[ep]),
                   green_dx_mm=round(gx, 1), green_dy_mm=round(gy, 1), green_row=row_of(gy),
                   blue_dxy_mm=[round(v, 1) for v in off["blue_block"]], red_dxy_mm=[round(v, 1) for v in off["red_block"]],
                   min_dist_m=round(dmin, 4), light=light, light_cell=light_cell(light),
                   light_span=round(float(light_span[ep]), 3))
        rows.append(row)
        tag = f"episode {ep}" + (f" ({row['scene']})" if row["scene"] else "")
        if row["green_row"] not in ("mid", "high") or abs(gx) > 30:
            fails.append(f"{tag}: green start dx {gx:.1f} dy {gy:.1f} mm not in the mid/high rows")
        if row["scene"] and row["scene"].split("-")[1] != row["green_row"]:
            warns.append(f"{tag}: planned row {row['scene'].split('-')[1]}, settled in {row['green_row']}")
        for b in ("blue_block", "red_block"):
            if max(abs(v) for v in off[b]) > 30:
                fails.append(f"{tag}: {b} start {off[b][0]:.1f}, {off[b][1]:.1f} mm outside +-30 mm")
        if dmin < 0.075:
            fails.append(f"{tag}: blocks {dmin:.4f} m apart at the first frame")
        elif dmin < 0.08:
            warns.append(f"{tag}: blocks {dmin:.4f} m apart at the first frame (plan was >= 0.08 m)")
        if args.lighting == "fixed":
            if any(abs(a - b) > 1 for a, b in zip(light, FIXED_LIGHT)):
                fails.append(f"{tag}: lighting {light}, expected {FIXED_LIGHT}")
        else:
            if row["light_cell"] is None:
                fails.append(f"{tag}: lighting {light} outside the eval range {EVAL_INTENSITY} x {EVAL_TEMPERATURE} K")
            if row["light_span"] > 1:
                fails.append(f"{tag}: lighting changes by {row['light_span']} within the episode")
            want = planned.get(int(ep))
            if args.attempts and want is None:
                fails.append(f"{tag}: no planned light in attempts.jsonl")
            elif want is not None and any(abs(a - b) > 1 for a, b in zip(light, want)):
                fails.append(f"{tag}: lighting {light}, planned {want}")
        if row["frames"] != MERGED62_LENGTH:
            warns.append(f"{tag}: {row['frames']} frames (merged-62 batch episodes have {MERGED62_LENGTH})")
    if args.attempts and sorted(labels) != sorted(int(e) for e in first.index):
        fails.append(f"attempts.jsonl saved_episode_index {sorted(labels)} != dataset episodes {sorted(first.index.tolist())}")

    print(f"{'ep':>3} {'scene':24s} {'frames':>6} {'green dx,dy mm':>15} {'row':>5} {'min dist':>8}  light")
    for r in rows:
        print(f"{r['episode']:3d} {str(r['scene']):24s} {r['frames']:6d} {r['green_dx_mm']:+6.1f},{r['green_dy_mm']:+6.1f}"
              f" {r['green_row']:>5} {r['min_dist_m']:8.4f}  {r['light'][0]:.0f}/{r['light'][1]:.0f}")
    count = {k: sum(r["green_row"] == k for r in rows) for k in ("low", "mid", "high", "outside")}
    print(f"\nepisodes {len(rows)}  frames {int(lengths.sum())}  green rows {count}")
    cells = None
    if args.lighting == "grid9":
        cells = {f"I{i}T{j}": sum(r["light_cell"] == f"I{i}T{j}" for r in rows) for i in range(3) for j in range(3)}
        print("lighting 3x3 (rows: intensity thirds 2500-4333 / 4333-6167 / 6167-8000; "
              "columns: 3000-4167 / 4167-5333 / 5333-6500 K)")
        for i in range(3):
            print("  " + "  ".join(f"{cells[f'I{i}T{j}']:3d}" for j in range(3)))
        covered = sum(v > 0 for v in cells.values())
        print(f"LIGHT_CELLS covered {covered}/9")
        if args.require_cells and covered < args.require_cells:
            fails.append(f"lighting covers {covered} of 9 cells, required {args.require_cells}")
    for w in warns:
        print("WARN", w)
    for f in fails:
        print("FAIL", f)
    ok = not fails
    print("E2_CHECK", "PASS" if ok else "FAIL")
    if args.json:
        args.json.write_text(json.dumps(dict(passed=ok, episodes=len(rows), rows=count, lighting=args.lighting,
                                             light_cells=cells, fails=fails, warns=warns,
                                             per_episode=rows), indent=2) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
