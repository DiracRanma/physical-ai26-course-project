"""Check a recorded T2 (recovery demo) LeRobot dataset without Isaac Sim (pyarrow/pandas only).

Complements Cloud's scripts/datagen/verify_two_view_batch.py (episode / video consistency) with T2 checks:
  - schema (features, dtypes, shapes, fps, robot type, codebase version) equals merged-62, so the datasets
    can be merged for training (T2 training data = E2/T1 training data + these recovery demos)
  - recovery start: frame 0 has finger opening (observation.state[7] + [8]) < 12 mm and action[7] > 0
    (the gripper is shut on nothing and the first action opens it)
  - green starts inside +-30 mm of the eval centre (all three rows allowed); blue / red within +-30 mm
    (planned +-25 mm, settling adds a little); pairwise distance at frame 0
  - lighting: every frame of an episode has the same light, inside the evaluation range; with --attempts it
    equals the light planned for that scene; the 3x3 lighting grid and the green 3x3 grid are printed;
    --require-cells N: fewer than N covered lighting cells is a FAIL
  - episode length: T2 episodes are 2520 frames (2430 controller steps + 90 settle); other lengths warn
  - with --attempts: dataset episodes = successful attempts (saved_episode_index), and each saved attempt
    passed the collection-time checks (miss ok, first_frame_w_mm < 12, recovery_success)
Prints a per-episode table with the actual miss offset from attempts.jsonl.

Usage:
  python e3/check_t2_dataset.py datasets/glows/<t2 dataset> [--attempts $GREEN_RESULT/attempts.jsonl]
         [--json out.json] [--require-cells N]
Exit code 0 = all checks pass, 1 = a check failed.
"""
import argparse
import glob
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

CENTER = {"green_block": (3.45, 0.82), "blue_block": (3.33, 0.82), "red_block": (3.39, 0.72)}
POS_EDGES = [-30.0, -10.0, 10.0, 30.0]            # mm, scripts/analysis/factor_success.py
INT_EDGES = [2500.0, 4333.33, 6166.67, 8000.0]    # thirds of the eval ranges (eval/toy_blocks_collection_eval.py)
TEMP_EDGES = [3000.0, 4166.67, 5333.33, 6500.0]
SHUT_M = 0.012
T2_LENGTH = 2520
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


def third(v, edges):
    for k in range(3):
        if edges[k] - 1e-3 <= v <= edges[k + 1] + 1e-3:
            return k
    return None


def light_cell(light):
    i, j = third(light[0], INT_EDGES), third(light[1], TEMP_EDGES)
    return None if i is None or j is None else f"I{i}T{j}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--attempts", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--require-cells", type=int, default=0, help="FAIL if fewer lighting cells hold an episode")
    args = ap.parse_args()
    fails, warns = [], []

    info = json.loads((args.dataset / "meta/info.json").read_text())
    for k, v in EXPECTED_META.items():
        if info.get(k) != v:
            fails.append(f"meta {k} = {info.get(k)!r}, expected {v!r}")
    feats = {k: (v.get("dtype"), v.get("shape")) for k, v in info["features"].items()}
    if feats != EXPECTED_FEATURES:
        missing, extra = set(EXPECTED_FEATURES) - set(feats), set(feats) - set(EXPECTED_FEATURES)
        changed = {k for k in set(feats) & set(EXPECTED_FEATURES) if feats[k] != EXPECTED_FEATURES[k]}
        fails.append(f"features differ from merged-62: missing {sorted(missing)}, extra {sorted(extra)}, changed {sorted(changed)}")

    attempts = {}
    if args.attempts:
        for line in args.attempts.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("success") and r.get("saved_episode_index") is not None:
                    attempts[r["saved_episode_index"]] = r

    cols = (["episode_index", "frame_index", "action", "observation.state", "lighting.rect_light"]
            + [f"object_position.{b}" for b in CENTER])
    files = sorted(glob.glob(str(args.dataset / "data/**/*.parquet"), recursive=True))
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in files]).sort_values(["episode_index", "frame_index"])
    rows = []
    for ep, e in df.groupby("episode_index"):
        ep = int(ep)
        first = e.iloc[0]
        state0, action0 = np.asarray(first["observation.state"]), np.asarray(first["action"])
        w0 = float(state0[7] + state0[8])
        lights = np.stack(e["lighting.rect_light"].values)
        light = tuple(float(x) for x in lights[0])
        span = float(np.abs(lights - lights[0]).max())
        pos = {b: np.asarray(first[f"object_position.{b}"]) for b in CENTER}
        off = {b: (round((pos[b][0] - CENTER[b][0]) * 1000, 1), round((pos[b][1] - CENTER[b][1]) * 1000, 1)) for b in CENTER}
        dmin = min(math.dist(pos[a][:2], pos[b][:2]) for a, b in combinations(CENTER, 2))
        a = attempts.get(ep)
        miss = (a or {}).get("miss") or {}
        gx, gy = off["green_block"]
        row = dict(episode=ep, scene=(a or {}).get("scene_id"), frames=len(e), first_w_mm=round(w0 * 1000, 2),
                   first_action_gripper=round(float(action0[7]), 3), green_dx_mm=gx, green_dy_mm=gy,
                   green_cell=f"x{third(gx, POS_EDGES)}y{third(gy, POS_EDGES)}",
                   min_dist_m=round(dmin, 4), light=light, light_cell=light_cell(light), light_span=round(span, 3),
                   miss_mm=[round(miss.get(k, float("nan")), 1) for k in ("actual_dx_mm", "actual_dy_mm", "actual_dz_mm")]
                   if miss else None, dz_reached=miss.get("dz_reached"),
                   recovery_success=(a or {}).get("recovery_success"))
        rows.append(row)
        tag = f"episode {ep}" + (f" ({row['scene']})" if row["scene"] else "")
        if w0 >= SHUT_M:
            fails.append(f"{tag}: frame 0 finger opening {w0 * 1000:.1f} mm >= {SHUT_M * 1000:g} mm (not a recovery start)")
        if action0[7] <= 0:
            fails.append(f"{tag}: frame 0 gripper action {action0[7]:.2f} is not 'open'")
        if max(abs(gx), abs(gy)) > 30:
            fails.append(f"{tag}: green start {gx:.1f}, {gy:.1f} mm outside +-30 mm")
        for b in ("blue_block", "red_block"):
            if max(abs(v) for v in off[b]) > 30:
                fails.append(f"{tag}: {b} start {off[b][0]:.1f}, {off[b][1]:.1f} mm outside +-30 mm")
        if dmin < 0.075:
            fails.append(f"{tag}: blocks {dmin:.4f} m apart at the first frame")
        elif dmin < 0.08:
            warns.append(f"{tag}: blocks {dmin:.4f} m apart at the first frame (plan was >= 0.08 m)")
        if row["light_cell"] is None:
            fails.append(f"{tag}: lighting {light} outside the eval range")
        if span > 1:
            fails.append(f"{tag}: lighting changes by {span:.1f} within the episode")
        if args.attempts:
            if a is None:
                fails.append(f"{tag}: no successful attempt with this saved_episode_index")
            else:
                want = tuple((a.get("lighting") or {}).get("planned") or ())
                if not want or any(abs(x - y) > 1 for x, y in zip(light, want)):
                    fails.append(f"{tag}: lighting {light}, planned {want}")
                if not miss.get("ok") or not a.get("recovery_success") or (a.get("first_frame_w_mm") or 99) >= SHUT_M * 1000:
                    fails.append(f"{tag}: attempt summary does not show a passed miss / recovery")
                if a.get("expected_saved_frames") not in (None, len(e)):
                    fails.append(f"{tag}: {len(e)} frames, collector expected {a.get('expected_saved_frames')}")
        if len(e) != T2_LENGTH:
            warns.append(f"{tag}: {len(e)} frames (T2 episodes have {T2_LENGTH})")
    if args.attempts and sorted(attempts) != [r["episode"] for r in rows]:
        fails.append(f"attempts.jsonl saved_episode_index {sorted(attempts)} != dataset episodes {[r['episode'] for r in rows]}")

    print(f"{'ep':>3} {'scene':28s} {'frames':>6} {'w0 mm':>6} {'act0':>5} {'green dx,dy':>13} {'light':>11}  miss dx,dy,dz (reached)")
    for r in rows:
        m = r["miss_mm"]
        print(f"{r['episode']:3d} {str(r['scene']):28s} {r['frames']:6d} {r['first_w_mm']:6.2f} {r['first_action_gripper']:+5.1f}"
              f" {r['green_dx_mm']:+6.1f},{r['green_dy_mm']:+6.1f} {r['light'][0]:5.0f}/{r['light'][1]:4.0f}"
              + (f"  {m[0]:+.1f},{m[1]:+.1f},{m[2]:+.1f} ({r['dz_reached']})" if m else ""))
    gcells = {f"x{i}y{j}": sum(r["green_cell"] == f"x{i}y{j}" for r in rows) for i in range(3) for j in range(3)}
    lcells = {f"I{i}T{j}": sum(r["light_cell"] == f"I{i}T{j}" for r in rows) for i in range(3) for j in range(3)}
    print(f"\nepisodes {len(rows)}  frames {len(df)}")
    print("green 3x3 (rows dy high -> low, cols dx low -> high):")
    for j in (2, 1, 0):
        print("  " + "  ".join(f"{gcells[f'x{i}y{j}']:3d}" for i in range(3)))
    print("lighting 3x3 (rows: intensity thirds, cols: colour temperature thirds):")
    for i in range(3):
        print("  " + "  ".join(f"{lcells[f'I{i}T{j}']:3d}" for j in range(3)))
    covered = sum(v > 0 for v in lcells.values())
    print(f"LIGHT_CELLS covered {covered}/9  GREEN_ROWS low/mid/high "
          f"{[sum(gcells[f'x{i}y{j}'] for i in range(3)) for j in range(3)]}")
    if args.require_cells and covered < args.require_cells:
        fails.append(f"lighting covers {covered} of 9 cells, required {args.require_cells}")
    for w in warns:
        print("WARN", w)
    for f in fails:
        print("FAIL", f)
    ok = not fails
    print("T2_CHECK", "PASS" if ok else "FAIL")
    if args.json:
        args.json.write_text(json.dumps(dict(passed=ok, episodes=len(rows), green_cells=gcells, light_cells=lcells,
                                             fails=fails, warns=warns, per_episode=rows), indent=2) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
