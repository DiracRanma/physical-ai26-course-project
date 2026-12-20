"""Demonstration quality check for Toy Blocks Collection (LeRobot v3 dataset).

Reads only meta/ and data/ (no videos). For every episode it reports:
  - duration and idle time at the start
  - gripper close commands, and which block each close actually lifted
  - empty closes (gripper closed but no block rose > LIFT_M): a re-grasp sign
  - per block: close time, how far the block was pushed before the grasp, lift height
  - action smoothness: largest per-step joint target change, number of spikes
Episodes outside simple rules are flagged so they can be inspected or removed.

Usage (general env, repo root):
  python scripts/analysis/demo_quality.py \
      --dataset datasets/glows/toy-blocks-merged-62-20261212 \
      --out results/2026-12-16_demo-quality-62
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

BLOCKS = ["green_block", "blue_block", "red_block"]
LIFT_M = 0.02          # a close "lifts" a block if it rises > 2 cm while closed
PUSH_FLAG_MM = 5.0     # block moved > 5 mm before its grasp -> pushed
SPIKE_RAD = 0.05       # joint target change > 0.05 rad in one control step -> spike


def robust_outlier(s, k=3.0):
    med = s.median()
    mad = (s - med).abs().median() or 1e-9
    return (s - med).abs() > k * 1.4826 * mad


def analyse_episode(e, fps):
    a = np.stack(e["action"].values)              # (T, 8): 7 joint targets + gripper (+1 open / -1 close)
    joints, grip = a[:, :7], a[:, 7]
    pos = {b: np.stack(e[f"object_position.{b}"].values) for b in BLOCKS}
    T = len(a)
    row = {"episode": int(e["episode_index"].iloc[0]), "duration_s": T / fps}

    moved = np.where(np.abs(a - a[0]).max(axis=1) > 1e-4)[0]
    row["idle_start_s"] = (moved[0] if len(moved) else T) / fps

    step = np.abs(np.diff(joints, axis=0)).max(axis=1)
    row["max_joint_step_rad"] = float(step.max()) if len(step) else 0.0
    row["n_spikes"] = int((step > SPIKE_RAD).sum())

    closed = grip < 0
    starts = np.where(closed & ~np.r_[False, closed[:-1]])[0]
    ends = np.where(closed & ~np.r_[closed[1:], False])[0]
    row["n_close_cmds"] = len(starts)
    empty = 0
    first = {}
    for s, t in zip(starts, ends):
        rise = {b: pos[b][s:t + 1, 2].max() - pos[b][s, 2] for b in BLOCKS}
        b = max(rise, key=rise.get)
        if rise[b] < LIFT_M:
            empty += 1
            continue
        if b not in first:
            first[b] = (s, rise[b])
    row["n_empty_closes"] = empty
    for b in BLOCKS:
        k = b.split("_")[0]
        if b in first:
            s, lift = first[b]
            row[f"{k}_close_s"] = s / fps
            row[f"{k}_push_mm"] = float(np.linalg.norm(pos[b][s, :2] - pos[b][0, :2]) * 1000)
            row[f"{k}_lift_mm"] = float(lift * 1000)
        else:
            row[f"{k}_close_s"] = np.nan
            row[f"{k}_push_mm"] = np.nan
            row[f"{k}_lift_mm"] = np.nan
    order = sorted(first, key=lambda b: first[b][0])
    row["pick_order"] = ">".join(b.split("_")[0] for b in order)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    fps = json.load(open(os.path.join(args.dataset, "meta/info.json")))["fps"]
    files = sorted(glob.glob(os.path.join(args.dataset, "data/**/*.parquet"), recursive=True))
    cols = ["episode_index", "frame_index", "action"] + [f"object_position.{b}" for b in BLOCKS]
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in files])
    df = df.sort_values(["episode_index", "frame_index"])

    rows = [analyse_episode(e, fps) for _, e in df.groupby("episode_index")]
    t = pd.DataFrame(rows)

    reasons = {i: [] for i in t.index}
    def flag(mask, why):
        for i in t.index[mask.fillna(False)]:
            reasons[i].append(why)
    flag(t["n_close_cmds"] != 3, "close_count!=3")
    flag(t["n_empty_closes"] > 0, "empty_close(regrasp)")
    flag(t["pick_order"] != "green>blue>red", "missing_or_reordered_pick")
    flag(robust_outlier(t["max_joint_step_rad"]) & (t["max_joint_step_rad"] > t["max_joint_step_rad"].median()), "largest_jump_outlier")
    flag(robust_outlier(t["n_spikes"]) & (t["n_spikes"] > t["n_spikes"].median()), "many_spikes")
    flag(robust_outlier(t["duration_s"]), "duration_outlier")
    for k in ("green", "blue", "red"):
        flag(t[f"{k}_push_mm"] > PUSH_FLAG_MM, f"{k}_pushed>{PUSH_FLAG_MM:g}mm")
    t["flags"] = [";".join(reasons[i]) for i in t.index]

    os.makedirs(args.out, exist_ok=True)
    t.round(3).to_csv(os.path.join(args.out, "per_episode.csv"), index=False)

    lines = [f"Dataset: {args.dataset}", f"Episodes: {len(t)}  (fps {fps})", ""]
    num = t.select_dtypes("number").drop(columns=["episode"])
    lines.append(num.describe().loc[["mean", "50%", "min", "max"]].round(2).T.to_string())
    lines += ["", f"Episodes with at least one joint-target jump > {SPIKE_RAD} rad/step: "
              f"{(t['n_spikes'] > 0).sum()} / {len(t)} (scripted phase changes; flagged only if unusual)"]
    lines += ["", f"Flagged episodes: {(t['flags'] != '').sum()} / {len(t)}"]
    for _, r in t[t["flags"] != ""].iterrows():
        lines.append(f"  episode {r['episode']}: {r['flags']}")
    txt = "\n".join(lines)
    open(os.path.join(args.out, "summary.txt"), "w").write(txt + "\n")
    print(txt)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
        for ax, (col, title) in zip(axes, [("duration_s", "Episode duration (s)"),
                                           ("n_close_cmds", "Gripper close commands"),
                                           ("max_joint_step_rad", "Largest joint step (rad)")]):
            ax.bar(t["episode"], t[col], color="#257de0", width=0.8)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("episode", fontsize=9)
            ax.spines[["top", "right"]].set_visible(False)
        axes[1].axhline(3, color="#666666", lw=1, ls="--")
        axes[2].axhline(SPIKE_RAD, color="#666666", lw=1, ls="--")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "demo_quality.png"), dpi=150)
        fig2, ax = plt.subplots(figsize=(5.5, 3.2))
        data = [t[f"{k}_push_mm"].dropna() for k in ("green", "blue", "red")]
        ax.boxplot(data)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(["green bridge", "blue cylinder", "red triangle"])
        ax.axhline(PUSH_FLAG_MM, color="#666666", lw=1, ls="--")
        ax.set_ylabel("block moved before grasp (mm)")
        ax.spines[["top", "right"]].set_visible(False)
        fig2.tight_layout()
        fig2.savefig(os.path.join(args.out, "push_before_grasp.png"), dpi=150)
        print(f"\nWrote {args.out}/per_episode.csv, summary.txt, demo_quality.png, push_before_grasp.png")
    except ImportError:
        print(f"\nWrote {args.out}/per_episode.csv, summary.txt (matplotlib not installed: no figures)")


if __name__ == "__main__":
    main()
