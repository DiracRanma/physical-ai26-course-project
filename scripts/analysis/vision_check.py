"""Does the ACT policy's grasp position follow the green bridge's start position?

For each rollout, take the TCP (point between the fingers) at the first gripper
close command and compare it with the green bridge's start XY. If the policy
localises the block from the image, TCP XY should track the block XY across
scenes (regression slope ~1). If it ignores the image, TCP XY stays put (slope ~0).

TCP comes from forward kinematics (Franka Panda, Craig modified DH) on the
measured joint angles, placed in the scene with the robot base pose read from
the task config. The FK is validated first on the scripted demonstrations, whose
grasps are aligned with the block by construction; if the demo offsets are not
small and consistent, the script stops before the rollout analysis.

Usage (general env, repo root):
  python scripts/analysis/vision_check.py \
      --dataset datasets/glows/toy-blocks-merged-62-20261212 \
      --evidence evidence/outputs/course/20261212-act120/eval-results \
      --out results/2026-12-16_vision-check
  Add --validate-only to run only the demonstration check.
"""
import argparse
import ast
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

TASK_CFG = "packages/simulator/src/simulator/tasks/toy_blocks_collection/toy_blocks_collection_env_cfg.py"
CHECKPOINTS = {"D-010000": "A10K", "D-020000": "A20K", "D-050000": "A50K"}
SCENES = ["D01", "D02", "D03", "D04", "D05", "D06"]

# Franka Panda, Craig modified DH: rows are joints 1..7 then the flange (theta = 0).
DH_A = [0, 0, 0, 0.0825, -0.0825, 0, 0.088, 0]
DH_D = [0.333, 0, 0.316, 0, 0.384, 0, 0, 0.107]
DH_ALPHA = [0, -np.pi / 2, np.pi / 2, np.pi / 2, -np.pi / 2, np.pi / 2, np.pi / 2, 0]
TCP_OFFSET_M = 0.1034  # flange -> midpoint between the fingers, along flange z

# Validation gate on the demonstrations (mm).
MAX_DEMO_MEAN_MM = 10.0
MAX_DEMO_STD_MM = 10.0


def read_base_pose(path=TASK_CFG):
    """Robot base pos and rot (w, x, y, z) as set in the task config's __post_init__."""
    text = open(path).read()
    pos = re.search(r"self\.scene\.robot\.init_state\.pos\s*=\s*(\([^)]*\))", text)
    rot = re.search(r"self\.scene\.robot\.init_state\.rot\s*=\s*(\([^)]*\))", text)
    if not pos or not rot:
        sys.exit(f"Could not find robot init_state pos/rot in {path}")
    return np.array(ast.literal_eval(pos.group(1)), float), np.array(ast.literal_eval(rot.group(1)), float)


def quat_wxyz_to_matrix(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _mdh(a, d, alpha, theta):
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
    return np.array([
        [ct, -st, 0, a],
        [st * ca, ct * ca, -sa, -d * sa],
        [st * sa, ct * sa, ca, d * ca],
        [0, 0, 0, 1],
    ])


def tcp_in_scene(q7, base_pos, base_rot):
    """TCP position (m) in the scene frame for 7 joint angles."""
    T = np.eye(4)
    thetas = list(q7) + [0.0]
    for a, d, alpha, th in zip(DH_A, DH_D, DH_ALPHA, thetas):
        T = T @ _mdh(a, d, alpha, th)
    p_base = (T @ np.array([0, 0, TCP_OFFSET_M, 1]))[:3]
    return base_pos + quat_wxyz_to_matrix(base_rot) @ p_base


def first_close(cmd):
    idx = np.where(np.asarray(cmd) < 0)[0]
    return int(idx[0]) if len(idx) else None


def demo_offsets(dataset, base_pos, base_rot):
    fps = json.load(open(os.path.join(dataset, "meta/info.json")))["fps"]
    files = sorted(glob.glob(os.path.join(dataset, "data/**/*.parquet"), recursive=True))
    cols = ["episode_index", "frame_index", "action", "observation.state", "object_position.green_block"]
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in files]).sort_values(["episode_index", "frame_index"])
    rows = []
    for ep, e in df.groupby("episode_index"):
        action = np.stack(e["action"].values)
        k = first_close(action[:, 7])
        if k is None:
            sys.exit(f"Demo episode {ep}: no gripper close command found")
        q = np.stack(e["observation.state"].values)[k, :7]
        green = np.stack(e["object_position.green_block"].values)[k]
        tcp = tcp_in_scene(q, base_pos, base_rot)
        rows.append({
            "episode": int(ep), "close_step": k, "close_s": round(k / fps, 3),
            "green_x_mm": green[0] * 1000, "green_y_mm": green[1] * 1000, "green_z_mm": green[2] * 1000,
            "tcp_x_mm": tcp[0] * 1000, "tcp_y_mm": tcp[1] * 1000, "tcp_z_mm": tcp[2] * 1000,
        })
    t = pd.DataFrame(rows)
    t["dx_mm"] = t["tcp_x_mm"] - t["green_x_mm"]
    t["dy_mm"] = t["tcp_y_mm"] - t["green_y_mm"]
    t["dz_mm"] = t["tcp_z_mm"] - t["green_z_mm"]
    t["dxy_mm"] = np.hypot(t["dx_mm"], t["dy_mm"])
    return t


def rollout_offsets(evidence, base_pos, base_rot, hz=60):
    rows = []
    for ckpt, label in CHECKPOINTS.items():
        for scene in SCENES:
            d = os.path.join(evidence, ckpt, scene)
            z = np.load(os.path.join(d, "trace.npz"))
            start = json.load(open(os.path.join(d, "start.json")))
            green = np.array(start["object_position"]["green_block"], float)
            k = first_close(z["commands"][:, 7])
            row = {"checkpoint": label, "ckpt_dir": ckpt, "scene": scene,
                   "green_x_mm": green[0] * 1000, "green_y_mm": green[1] * 1000, "green_z_mm": green[2] * 1000}
            if k is None:
                row.update(close_step=np.nan, close_s=np.nan, tcp_x_mm=np.nan, tcp_y_mm=np.nan, tcp_z_mm=np.nan)
            else:
                tcp = tcp_in_scene(z["joint_pos"][k, :7], base_pos, base_rot)
                row.update(close_step=k, close_s=round(k / hz, 3),
                           tcp_x_mm=tcp[0] * 1000, tcp_y_mm=tcp[1] * 1000, tcp_z_mm=tcp[2] * 1000)
            rows.append(row)
    t = pd.DataFrame(rows)
    t["dx_mm"] = t["tcp_x_mm"] - t["green_x_mm"]
    t["dy_mm"] = t["tcp_y_mm"] - t["green_y_mm"]
    t["dz_mm"] = t["tcp_z_mm"] - t["green_z_mm"]
    t["dxy_mm"] = np.hypot(t["dx_mm"], t["dy_mm"])
    return t


def regress(x, y):
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return float(slope), float(intercept), (1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def offset_stats(t):
    return {f"{k}_{s}": float(getattr(t[k], s)(**({"ddof": 1} if s == "std" else {})))
            for k in ("dx_mm", "dy_mm", "dxy_mm") for s in ("mean", "std")}


def checkpoint_stats(t):
    out = []
    for label in CHECKPOINTS.values():
        g = t[t["checkpoint"] == label].dropna(subset=["tcp_x_mm"])
        sx, ix, r2x = regress(g["green_x_mm"].values, g["tcp_x_mm"].values)
        sy, iy, r2y = regress(g["green_y_mm"].values, g["tcp_y_mm"].values)
        out.append({
            "checkpoint": label, "n": len(g),
            "slope_x": sx, "r2_x": r2x, "slope_y": sy, "r2_y": r2y,
            "green_std_x_mm": g["green_x_mm"].std(ddof=1), "green_std_y_mm": g["green_y_mm"].std(ddof=1),
            "tcp_std_x_mm": g["tcp_x_mm"].std(ddof=1), "tcp_std_y_mm": g["tcp_y_mm"].std(ddof=1),
            **offset_stats(g),
            "close_s_mean": g["close_s"].mean(),
        })
    return pd.DataFrame(out)


def plot(t, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = list(CHECKPOINTS.values())
    allx = np.r_[t["green_x_mm"], t["tcp_x_mm"]]
    ally = np.r_[t["green_y_mm"], t["tcp_y_mm"]]
    pad = 10
    xlim = (np.nanmin(allx) - pad, np.nanmax(allx) + pad)
    ylim = (np.nanmin(ally) - pad, np.nanmax(ally) + pad)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharex=True, sharey=True)
    for ax, label in zip(axes, labels):
        g = t[t["checkpoint"] == label]
        for _, r in g.iterrows():
            ax.plot([r["green_x_mm"], r["tcp_x_mm"]], [r["green_y_mm"], r["tcp_y_mm"]], color="#9a9a9a", lw=0.7, zorder=1)
            ax.scatter(r["green_x_mm"], r["green_y_mm"], s=36, color="#2ca02c", zorder=2)
            ax.scatter(r["tcp_x_mm"], r["tcp_y_mm"], s=40, marker="x", color="#333333", zorder=3)
            ax.annotate(r["scene"], (r["green_x_mm"], r["green_y_mm"]), xytext=(4, 4),
                        textcoords="offset points", fontsize=8, color="#2c6e2c")
        ckpt_dir = g["ckpt_dir"].iloc[0]
        ax.set_title(f"{label} ({ckpt_dir})", fontsize=11)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x (mm)")
        ax.grid(color="#e6e6e6", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("y (mm)")
    handles = [plt.Line2D([], [], marker="o", ls="", color="#2ca02c", label="green bridge start"),
               plt.Line2D([], [], marker="x", ls="", color="#333333", label="TCP at first close command")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150)


def fmt(v, nd=1):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


def write_summary(path, base_pos, base_rot, demo, demo_s, roll, ck):
    L = ["# Vision check: does the ACT grasp position follow the green bridge?", "",
         "Draft by Claude Code; not yet human-reviewed.", "",
         "Question: when the ACT policy (A model, checkpoints A10K / A20K / A50K) first commands the gripper to close, "
         "does the gripper (TCP) sit where the green bridge started, and does it move when the bridge moves between scenes?", "",
         "## Method", "",
         "- Green bridge start XY: `start.json` → `object_position.green_block`.",
         "- Close moment: first control step where the gripper command is negative "
         "(rollouts: `trace.npz` `commands[:, 7]`, 60 Hz; demos: `action[7]`).",
         "- TCP: Franka Panda forward kinematics (Craig modified DH), flange + 0.1034 m along z, "
         "on the measured joint angles (rollouts: `trace.npz` `joint_pos[:, :7]`; demos: `observation.state[:7]`).",
         f"- Robot base in the scene: pos = {tuple(base_pos.tolist())}, rot (w, x, y, z) = {tuple(base_rot.tolist())}, "
         f"read from `{TASK_CFG}`.",
         "- Offset = TCP XY − green XY. Standard deviations are sample std (ddof = 1).", "",
         "## 1. Validation on the scripted demonstrations", "",
         f"62 demos, TCP at the first close vs `object_position.green_block` at that same frame:", "",
         "| | mean (mm) | std (mm) |", "| --- | --- | --- |",
         f"| dx | {fmt(demo_s['dx_mm_mean'])} | {fmt(demo_s['dx_mm_std'])} |",
         f"| dy | {fmt(demo_s['dy_mm_mean'])} | {fmt(demo_s['dy_mm_std'])} |",
         f"| \\|dxy\\| | {fmt(demo_s['dxy_mm_mean'])} | {fmt(demo_s['dxy_mm_std'])} |",
         f"| dz (TCP − block centre) | {fmt(demo['dz_mm'].mean())} | {fmt(demo['dz_mm'].std(ddof=1))} |", "",
         f"Max \\|dxy\\| over the 62 demos: {fmt(demo['dxy_mm'].max())} mm. "
         f"Gate: mean and std of dx, dy each below {MAX_DEMO_MEAN_MM:g} mm → passed, so the FK and frame transform are used below.", "",
         "## 2. Rollouts: does TCP follow the bridge?", "",
         "Regression of TCP position on green bridge start position, per checkpoint (6 scenes each). "
         "Slope ≈ 1: the grasp follows the block. Slope ≈ 0: the policy closes at the same place regardless of the block.", "",
         "| checkpoint | slope x | R² x | slope y | R² y | green std x / y (mm) | TCP std x / y (mm) |",
         "| --- | --- | --- | --- | --- | --- | --- |"]
    for _, r in ck.iterrows():
        L.append(f"| {r['checkpoint']} | {fmt(r['slope_x'], 2)} | {fmt(r['r2_x'], 2)} | {fmt(r['slope_y'], 2)} | {fmt(r['r2_y'], 2)} | "
                 f"{fmt(r['green_std_x_mm'])} / {fmt(r['green_std_y_mm'])} | {fmt(r['tcp_std_x_mm'])} / {fmt(r['tcp_std_y_mm'])} |")
    L += ["", "## 3. Offsets (TCP − green start)", "",
          "| group | n | dx mean ± std (mm) | dy mean ± std (mm) | \\|dxy\\| mean ± std (mm) |",
          "| --- | --- | --- | --- | --- |"]
    for _, r in ck.iterrows():
        L.append(f"| {r['checkpoint']} | {r['n']} | {fmt(r['dx_mm_mean'])} ± {fmt(r['dx_mm_std'])} | "
                 f"{fmt(r['dy_mm_mean'])} ± {fmt(r['dy_mm_std'])} | {fmt(r['dxy_mm_mean'])} ± {fmt(r['dxy_mm_std'])} |")
    L.append(f"| demos (control) | {len(demo)} | {fmt(demo_s['dx_mm_mean'])} ± {fmt(demo_s['dx_mm_std'])} | "
             f"{fmt(demo_s['dy_mm_mean'])} ± {fmt(demo_s['dy_mm_std'])} | {fmt(demo_s['dxy_mm_mean'])} ± {fmt(demo_s['dxy_mm_std'])} |")
    L += ["", "Per-rollout values: `rollout_offsets.csv`; per-demo values: `demo_offsets.csv`; figure: `tcp_vs_green.png`.", "",
          "## Limitations", "",
          "- Only 6 scenes per checkpoint, so each slope and R² rests on 6 points; one odd scene can move them a lot.",
          "- The green start positions span only a few centimetres across the 6 scenes "
          "(see the green std column), which limits how precisely a slope can be estimated.",
          "- The close *command* time is not the moment the fingers touch anything. The arm can still be moving at that step, "
          "and the policy's command is continuous (about ±1.4), so the first negative step is a threshold choice.",
          "- The TCP comes from textbook Panda DH parameters plus a fixed 0.1034 m flange-to-fingertip offset. "
          "It is an approximation of the simulated robot, checked only through the demo offsets above.",
          "- `trace.npz` `block_xyz` is in a different frame from `start.json` (x differs by ±7.5 m, alternating by scene); "
          "it is not used here.",
          "- Only the first close is analysed. Later re-grasps (e.g. the A50K retries) are not.",
          "- `start.json` z (450 mm) is the spawn height before the block drops onto the table "
          f"(settled height in the demos: {fmt(demo['green_z_mm'].mean())} mm). "
          "So the rollout `dz_mm` column is relative to the spawn height, not the settled block. "
          "Only XY is used in the analysis.",
          ]
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--evidence", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--validate-only", action="store_true")
    args = ap.parse_args()

    base_pos, base_rot = read_base_pose()
    print(f"Robot base from {TASK_CFG}: pos={tuple(base_pos.tolist())} rot(wxyz)={tuple(base_rot.tolist())}")

    demo = demo_offsets(args.dataset, base_pos, base_rot)
    ds = offset_stats(demo)
    print(f"\nDemo validation ({len(demo)} episodes, TCP at first close vs green at that frame):")
    print(f"  dx   = {ds['dx_mm_mean']:7.2f} ± {ds['dx_mm_std']:.2f} mm")
    print(f"  dy   = {ds['dy_mm_mean']:7.2f} ± {ds['dy_mm_std']:.2f} mm")
    print(f"  |dxy|= {ds['dxy_mm_mean']:7.2f} ± {ds['dxy_mm_std']:.2f} mm  (max {demo['dxy_mm'].max():.2f})")
    print(f"  dz   = {demo['dz_mm'].mean():7.2f} ± {demo['dz_mm'].std(ddof=1):.2f} mm (TCP minus block centre)")
    ok = all(abs(ds[f"{k}_mean"]) < MAX_DEMO_MEAN_MM and ds[f"{k}_std"] < MAX_DEMO_STD_MM for k in ("dx_mm", "dy_mm"))
    if not ok:
        print("\nVALIDATION FAILED: demo offsets are not small and consistent; the frame transform or FK is likely wrong. Stopping.")
        return 2
    print("  -> validation passed")
    if args.validate_only:
        return 0

    os.makedirs(args.out, exist_ok=True)
    demo.round(3).to_csv(os.path.join(args.out, "demo_offsets.csv"), index=False)
    roll = rollout_offsets(args.evidence, base_pos, base_rot)
    roll.drop(columns=["ckpt_dir"]).round(3).to_csv(os.path.join(args.out, "rollout_offsets.csv"), index=False)
    ck = checkpoint_stats(roll)
    pd.set_option("display.width", 200)
    print("\nPer checkpoint:")
    print(ck.round(3).T.to_string(header=False))
    plot(roll, os.path.join(args.out, "tcp_vs_green.png"))
    write_summary(os.path.join(args.out, "summary.md"), base_pos, base_rot, demo, ds, roll, ck)
    print(f"\nWrote {args.out}/rollout_offsets.csv, demo_offsets.csv, tcp_vs_green.png, summary.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
