"""Gripper behaviour in Cloud's evaluation rollouts (no temporal ensembling, 30 actions per chunk).

Reads trace.npz of the D-scene rollouts (A10K / A20K / A50K x D01-D06):
  commands  (3600, 8)  policy output at 60 Hz; [:, 7] = gripper command (>0 open, <0 close)
  joint_pos (3600, 9)  measured joints; [:, 7] + [:, 8] = finger opening w (0.080 open)
  block_xyz (3600, 3, 3) block positions; only z is used (x/y are in another frame)

Outputs (in --out; derived from Cloud's private HF dataset toy-blocks-eval-evidence-20261212-13,
revision 3c9d53bf, so they are git-ignored and not in the repository):
  cloud_episodes.csv     per-episode metrics on the trace sampled every 0.5 s (same grid as
                         the video analysis), plus the same metrics at full 60 Hz (suffix _60hz)
  cloud_events.csv       one row per close event (0.5 s grid)
  cloud_timeseries.csv   0.5 s grid: t, w, gripper command, block z (for the timeline figure)
  cloud_chunk_profile.csv gripper command by position inside a 30-step chunk, while the
                         gripper is shut on nothing (tests "each new chunk re-decides the phase")
  cloud_cmd_flips.csv    every sign flip of the gripper command and its position in the chunk

Usage (repo root):
  python scripts/analysis/gripper_trace_cloud.py \
      --evidence evidence/outputs/course/20261212-act120/eval-results \
      --out results/2026-12-18_gripper-behavior
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gripper_common import SHUT_M, OPEN_M, episode_metrics  # noqa: E402
from vision_check import read_base_pose, tcp_in_scene  # noqa: E402  (FK, unchanged)

CHECKPOINTS = {"D-010000": "A10K", "D-020000": "A20K", "D-050000": "A50K"}
SCENES = ["D01", "D02", "D03", "D04", "D05", "D06"]
HZ = 60
CHUNK = 30          # actions executed per inference in Cloud's run (boundaries every 30 steps)
GRID_S = 0.5
BOX_XY = np.array([3.0, 0.8])  # storage_box pos in the scene frame (rollout header fixed_objects)
BOX_NEAR_M = 0.15              # TCP within this XY distance of the box centre = over the box


def arm_after_close(z, k, base_pos, base_rot, horizon_s=7.2):
    """TCP rise and XY travel in the demo's closed-phase length after control step k."""
    q = z["joint_pos"]
    end = min(len(q), k + int(horizon_s * HZ))
    idx = range(k, end, 6)
    p = np.array([tcp_in_scene(q[i, :7], base_pos, base_rot) for i in idx])
    return float((p[:, 2] - p[0, 2]).max()), float(np.hypot(*(p[:, :2] - p[0, :2]).T).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence", default="evidence/outputs/course/20261212-act120/eval-results")
    ap.add_argument("--out", default="results/2026-12-18_gripper-behavior")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    base_pos, base_rot = read_base_pose()

    ep_rows, ev_rows, ts_rows, chunk_rows, flip_rows = [], [], [], [], []
    for ckpt, label in CHECKPOINTS.items():
        for scene in SCENES:
            z = np.load(os.path.join(args.evidence, ckpt, scene, "trace.npz"))
            cmd = z["commands"][:, 7]
            w = z["joint_pos"][:, 7] + z["joint_pos"][:, 8]
            bz = z["block_xyz"][:, :, 2]
            t = np.arange(len(w)) / HZ
            g = np.arange(0, len(w), int(GRID_S * HZ))

            m, ev = episode_metrics(t[g], w[g], bz[g])
            m60, _ = episode_metrics(t, w, bz)
            row = {"group": "Cloud (no TE, 30-step chunks)", "checkpoint": label, "episode": scene, **m}
            for key in ("n_close", "n_empty", "n_empty_reopened", "n_partial_reopen", "last_close_hold_s"):
                row[f"{key}_60hz"] = m60[key]
            row["n_cmd_sign_changes"] = int(np.sum(np.diff(np.sign(cmd)) != 0))
            # does the arm keep following the demo routine (lift + move to box) after an empty close?
            first_empty = next((e for e in ev if e["outcome"] == "empty"), None)
            if first_empty:
                k = int(round(first_empty["t_close"] * HZ))
                row["tcp_rise_after_empty_m"], row["tcp_xy_travel_after_empty_m"] = arm_after_close(z, k, base_pos, base_rot)
            else:
                row["tcp_rise_after_empty_m"] = row["tcp_xy_travel_after_empty_m"] = np.nan
            ep_rows.append(row)
            tcp = np.array([tcp_in_scene(z["joint_pos"][i, :7], base_pos, base_rot) for i in g])
            dbox = np.hypot(*(tcp[:, :2] - BOX_XY).T)
            tg = t[g]
            for e in ev:
                end = e["t_reopen"] if e["reopened"] else tg[-1]
                inside = (tg >= e["t_close"]) & (tg <= end)
                e["min_tcp_box_dist_m"] = float(dbox[inside].min())
                e["visited_box"] = bool(e["min_tcp_box_dist_m"] < BOX_NEAR_M)
                e["reopen_over_box"] = bool(e["reopened"] and dbox[np.argmin(np.abs(tg - end))] < BOX_NEAR_M)
            empty = [e for e in ev if e["outcome"] == "empty"]
            row["n_empty_visited_box"] = sum(e["visited_box"] for e in empty)
            row["n_empty_reopened_over_box"] = sum(e["reopen_over_box"] for e in empty)
            for e in ev:
                ev_rows.append({"group": row["group"], "checkpoint": label, "episode": scene, **e})
            for i in g:
                ts_rows.append({"checkpoint": label, "episode": scene, "t": t[i], "w_m": w[i], "cmd": cmd[i],
                                "z_green": bz[i, 0], "z_blue": bz[i, 1], "z_red": bz[i, 2]})
            # every sign flip of the gripper command, with its position inside the 30-step chunk
            for k in np.where(np.diff(np.sign(cmd)) != 0)[0] + 1:
                flip_rows.append({"checkpoint": label, "episode": scene, "step": int(k), "t": k / HZ,
                                  "direction": "close->open" if cmd[k] > 0 else "open->close",
                                  "pos_in_chunk": int(k % CHUNK)})
            # gripper command by position inside each chunk while shut on nothing
            for c0 in range(0, len(cmd) - CHUNK + 1, CHUNK):
                if w[c0] < SHUT_M and w[c0:c0 + CHUNK].max() < OPEN_M:
                    seg = cmd[c0:c0 + CHUNK]
                    chunk_rows.append({"checkpoint": label, "episode": scene, "chunk_start_s": c0 / HZ,
                                       "cmd_first": seg[0], "cmd_last": seg[-1],
                                       "cmd_prev_last": cmd[c0 - 1] if c0 else np.nan,
                                       "crosses_zero": bool((seg > 0).any() and (seg < 0).any()),
                                       **{f"p{j:02d}": seg[j] for j in range(CHUNK)}})

    pd.DataFrame(ep_rows).to_csv(os.path.join(args.out, "cloud_episodes.csv"), index=False)
    pd.DataFrame(ev_rows).to_csv(os.path.join(args.out, "cloud_events.csv"), index=False)
    pd.DataFrame(ts_rows).to_csv(os.path.join(args.out, "cloud_timeseries.csv"), index=False)
    ch = pd.DataFrame(chunk_rows)
    ch.to_csv(os.path.join(args.out, "cloud_chunk_profile.csv"), index=False)

    fl = pd.DataFrame(flip_rows)
    fl.to_csv(os.path.join(args.out, "cloud_cmd_flips.csv"), index=False)
    ep = pd.DataFrame(ep_rows)
    cols = ["checkpoint", "episode", "n_close", "n_lift", "n_pinch", "n_empty", "n_empty_reopened",
            "first_close_s", "last_close_hold_s", "ends_closed", "n_partial_reopen_60hz",
            "n_cmd_sign_changes", "tcp_rise_after_empty_m", "tcp_xy_travel_after_empty_m"]
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(ep[cols].round(3).to_string(index=False))
        if len(ch):
            print("\nWhile shut on nothing: gripper command at chunk start vs end (mean), share of chunks crossing 0")
            print(ch.groupby("checkpoint").agg(n=("cmd_first", "size"), cmd_prev_last=("cmd_prev_last", "mean"),
                                               cmd_first=("cmd_first", "mean"), cmd_last=("cmd_last", "mean"),
                                               crosses_zero=("crosses_zero", "mean")).round(3).to_string())
        print(f"\nGripper command flips by position in the {CHUNK}-step chunk (uniform would put "
              f"{100 / CHUNK:.1f}% at step 0)")
        print(fl.groupby(["checkpoint", "direction"]).agg(
            n=("pos_in_chunk", "size"), at_step0=("pos_in_chunk", lambda x: int((x == 0).sum())),
            steps0_4=("pos_in_chunk", lambda x: int((x < 5).sum())),
            median_pos=("pos_in_chunk", "median")).to_string())


if __name__ == "__main__":
    main()
