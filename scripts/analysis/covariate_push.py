"""Where is the green bridge pushed when a grasp fails? (Ella's 8 recorded E1b-style episodes)

Reads outputs/ella-videos-E1b/videos-E1b/episode-NN/block-positions.json (every 0.25 s, storage-box
frame) and the close events from results/2026-12-18_gripper-behavior/ella_events.csv.

Box frame -> world: the storage box sits at (3.0, 0.8, 0.36348) with yaw +90 deg, so
  world_x = 3.0 - box_y,  world_y = 0.8 + box_x,  world_z = 0.36348 + box_z
(checked: episode-01's first sample equals E1b episode 0's start position in the rollout log to 0.2 mm).

A push = consecutive samples in which the green bridge moves > MOVE_MM in xy while staying on the table
(z within LIFT_MM of its settled height); runs separated by < MERGE_S are merged.

Two readings of a failed grasp are compared:
  fixed world point   the gripper goes to the same world spot whatever the start; the block ends near
                      that spot, so end positions cluster (end-vs-start slope ~0) and the push vector
                      changes with the start position (slope ~ -1)
  fixed relative offset  the gripper goes to start + constant offset; the push vector is constant
                      (slope ~0) and end positions spread like the start positions (slope ~1)

Also derives the front camera's image axes from the task config (opengl convention) to check what
"left in the front view" means in world coordinates.

Usage (repository root):
  python scripts/analysis/covariate_push.py --out results/2026-12-18_covariate-check
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

BOX_POS = (3.0, 0.8, 0.36348)
NOMINAL_GREEN = (3.45, 0.82)
MOVE_MM, LIFT_MM, MERGE_S = 1.0, 10.0, 0.75
FRONT_CAM = {"pos": (3.3, 2.55, 1.1), "rot_wxyz": (0.0, 0.0, -0.58292, -0.81253)}  # toy_blocks_collection_env_cfg.py


def world(p):
    return np.array([BOX_POS[0] - p[1], BOX_POS[1] + p[0], BOX_POS[2] + p[2]])


def camera_axes():
    w, x, y, z = FRONT_CAM["rot_wxyz"]
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    # opengl camera: +X image right, +Y image up, looks along -Z
    return {"image_right": R[:, 0], "image_up": R[:, 1], "forward": -R[:, 2]}


def load_events(path):
    ev = {}
    for r in csv.DictReader(open(path)):
        ev.setdefault(r["episode"], []).append(r)
    return ev


def pushes(t, g, settled):
    """Runs of xy motion of the green bridge on the table."""
    step = np.r_[0, np.linalg.norm(np.diff(g[:, :2], axis=0), axis=1)] * 1000
    on_table = np.abs(g[:, 2] - settled[2]) * 1000 < LIFT_MM
    moving = (step > MOVE_MM) & on_table & np.r_[False, on_table[:-1]]
    runs, cur = [], None
    for i in np.where(moving)[0]:
        if cur and t[i] - t[cur[1]] <= MERGE_S:
            cur[1] = i
        else:
            if cur:
                runs.append(cur)
            cur = [i - 1, i]
    if cur:
        runs.append(cur)
    return runs


def slope(xs, ys):
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if len(xs) < 3 or np.std(xs) == 0:
        return float("nan")
    return float(np.polyfit(xs, ys, 1)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", type=Path, default=Path("outputs/ella-videos-E1b/videos-E1b"))
    ap.add_argument("--events", type=Path, default=Path("results/2026-12-18_gripper-behavior/ella_events.csv"))
    ap.add_argument("--out", type=Path, default=Path("results/2026-12-18_covariate-check"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    events = load_events(args.events)
    rows, lines = [], ["== 7. Green-bridge pushes in Ella's 8 recorded episodes (A10k-te, TE horizon 1)"]
    for ep_dir in sorted(args.videos.glob("episode-*")):
        d = json.load(open(ep_dir / "block-positions.json"))
        t = np.array([s["sim_seconds"] for s in d["samples"]])
        g = np.array([world(s["box_frame_m"]["green_block"]) for s in d["samples"]])
        settled = g[min(2, len(g) - 1)]  # 0.5 s: after the spawn drop
        sx, sy = (settled[0] - NOMINAL_GREEN[0]) * 1000, (settled[1] - NOMINAL_GREEN[1]) * 1000
        row_name = "low" if sy <= -10 else ("mid" if sy <= 10 else "high")
        ev = events.get(ep_dir.name, [])
        lifted_green = next((float(e["t_close"]) for e in ev if e["block"] == "green"), None)
        lines.append(f"\n-- {ep_dir.name} {d['status']}: green start dx {sx:+.1f} dy {sy:+.1f} mm ({row_name} row);"
                     f" closes at {', '.join(e['t_close'] + ' s ' + e['outcome'] + ('/' + e['block'] if e['block'] else '') for e in ev)}")
        for k, (i0, i1) in enumerate(pushes(t, g, settled)):
            if lifted_green is not None and t[i0] >= lifted_green - 0.25:
                continue  # motion after the green grasp is carrying, not pushing
            v = (g[i1, :2] - g[i0, :2]) * 1000
            near = [e for e in ev if abs(float(e["t_close"]) - t[i1]) <= 1.5]
            rec = {"episode": ep_dir.name, "status": d["status"], "start_dx_mm": round(sx, 1), "start_dy_mm": round(sy, 1),
                   "row": row_name, "push": k + 1, "t_from": t[i0], "t_to": t[i1],
                   "from_dx_mm": round((g[i0, 0] - NOMINAL_GREEN[0]) * 1000, 1),
                   "from_dy_mm": round((g[i0, 1] - NOMINAL_GREEN[1]) * 1000, 1),
                   "push_dx_mm": round(v[0], 1), "push_dy_mm": round(v[1], 1), "push_mm": round(float(np.hypot(*v)), 1),
                   "angle_deg": round(math.degrees(math.atan2(v[1], v[0])), 0),
                   "to_dx_mm": round((g[i1, 0] - NOMINAL_GREEN[0]) * 1000, 1),
                   "to_dy_mm": round((g[i1, 1] - NOMINAL_GREEN[1]) * 1000, 1),
                   "dz_mm": round((g[i1, 2] - settled[2]) * 1000, 1),
                   "nearest_close": "; ".join(f"{e['t_close']} s {e['outcome']}" for e in near),
                   "before_green_lift": lifted_green is None or t[i1] < lifted_green}
            rows.append(rec)
            lines.append(f"   push {k + 1}: t {t[i0]:.2f}-{t[i1]:.2f} s  vector ({v[0]:+.1f}, {v[1]:+.1f}) mm = {rec['push_mm']:.0f} mm"
                         f" at {rec['angle_deg']:+.0f} deg  -> ends at dx {rec['to_dx_mm']:+.1f} dy {rec['to_dy_mm']:+.1f}"
                         f"  (close nearby: {rec['nearest_close'] or 'none'})")
    with open(args.out / "push_events.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    big = [r for r in rows if r["push_mm"] >= 10]
    first_big = {}
    for r in big:
        first_big.setdefault(r["episode"], r)
    fb = list(first_big.values())
    lines.append(f"\n-- first push >= 10 mm per episode (before any green lift): {len(fb)} episodes")
    early = {r["episode"] for r in fb if r["t_to"] < 3.5}  # pushed before 3.5 s: an early close, before the arm reached the block
    for label, sel in (("all", fb), ("failed episodes only", [r for r in fb if r["status"] == "failed"]),
                       (f"failed, without pushes before 3.5 s ({', '.join(sorted(early)) or 'none'})",
                        [r for r in fb if r["status"] == "failed" and r["episode"] not in early])):
        if not sel:
            continue
        px, py = np.array([r["push_dx_mm"] for r in sel]), np.array([r["push_dy_mm"] for r in sel])
        fx, fy = np.array([r["from_dx_mm"] for r in sel]), np.array([r["from_dy_mm"] for r in sel])
        tx, ty = np.array([r["to_dx_mm"] for r in sel]), np.array([r["to_dy_mm"] for r in sel])
        lines.append(f"   {label} (n={len(sel)}): push vector mean ({px.mean():+.1f}, {py.mean():+.1f}) mm,"
                     f" sd ({px.std(ddof=1):.1f}, {py.std(ddof=1):.1f}); angles {sorted(int(r['angle_deg']) for r in sel)} deg")
        lines.append(f"      start sd ({fx.std(ddof=1):.1f}, {fy.std(ddof=1):.1f}) mm  ->  end sd ({tx.std(ddof=1):.1f}, {ty.std(ddof=1):.1f}) mm")
        lines.append(f"      slope end~start: x {slope(fx, tx):+.2f}, y {slope(fy, ty):+.2f}"
                     f"   slope push~start: x {slope(fx, px):+.2f}, y {slope(fy, py):+.2f}"
                     "   (fixed world point: end slope ~0, push slope ~-1; fixed offset: end slope ~1, push slope ~0)")

    ax = camera_axes()
    lines.append("\n== Front camera axes in world coordinates (opengl convention, from the task config)")
    for k, v in ax.items():
        lines.append(f"   {k:12s} ({v[0]:+.3f}, {v[1]:+.3f}, {v[2]:+.3f})")
    lines.append("   -> image left = world +x; image down / toward the camera = world +y; the camera looks along -y,"
                 " so a world -y offset shows mainly as depth, not as left/right")
    text = "\n".join(lines) + "\n"
    (args.out / "push_summary.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
