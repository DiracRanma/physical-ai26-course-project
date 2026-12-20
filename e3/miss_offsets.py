"""E3 step 2: where is the gripper when it closes on nothing? (miss-offset distribution)

For every empty close (fingers fully shut, no block lifted; rules of
scripts/analysis/gripper_common.py, 0.5 s grid, same events as GRIPPER_REPORT.md)
this computes the offset of the gripper centre (TCP) from the green bridge centre
at the moment the fingers are shut:  d = TCP - green root position, world/scene
frame, metres -> mm.  dx, dy horizontal, dz = height of the TCP above the green
block's root.  Demo reference (fingers closed on the block): (+1.4, -4.4, -3.8) mm.

Two sources:
  Cloud (no TE; A10K/A20K/A50K x D01-D06): exact.  TCP by forward kinematics on
      trace.npz joint_pos (scripts/analysis/vision_check.py, unchanged); green
      position from trace.npz block_xyz (world frame; the env origin offset is
      removed with start.json).  60 Hz.
  Ella E1b (TE, 8 episodes): estimated from the wrist video.  block-positions.json
      has block positions only (no hand pose), so the hand position relative to
      the green block is estimated from the green silhouette in wrist.mp4:
        - pinhole camera from the task config (single_arm_franka_cfg.py `wrist`:
          on panda_hand at (0.04, 0, 0), rot (0.707, 0, 0, 0.707) ros,
          focal 24 mm, horizontal aperture 38.11 mm, 640 x 480)
        - depth: log-linear regression on the silhouette size (area, short side of
          the min-area rectangle) and its image position, fitted on Cloud wrist frames
        - centroid -> block-root bias fitted on Cloud wrist frames
        - hand assumed pointing straight down, yaw = median hand yaw of Cloud's
          empty closes (the image angle is too noisy to estimate yaw)
      The whole estimator is validated on Cloud wrist frames against FK truth,
      leave-one-checkpoint-out (written to miss_offsets_validation.csv).

Outputs (in --out, default e3/):
  miss_offsets.csv             one row per empty close (both sources)
  miss_offsets_validation.csv  wrist-image estimate vs FK truth on Cloud frames (per-frame data of Cloud's
                               private dataset: git-ignored, not in the repository)
  miss_offsets.png             distribution figure

Usage (repo root, general env with numpy/pandas/opencv/matplotlib):
  python e3/miss_offsets.py --cloud-wrist <dir with D-0x0000/D0y/wrist.mp4>
Without --cloud-wrist the Cloud part still runs, the Ella estimate is skipped.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts", "analysis"))
from gripper_common import SHUT_M, episode_metrics  # noqa: E402
from vision_check import (DH_A, DH_ALPHA, DH_D, TCP_OFFSET_M, _mdh,  # noqa: E402
                          quat_wxyz_to_matrix, read_base_pose)

CHECKPOINTS = {"D-010000": "A10K", "D-020000": "A20K", "D-050000": "A50K"}
SCENES = ["D01", "D02", "D03", "D04", "D05", "D06"]
BLOCKS = ("green", "blue", "red")
HZ = 60
GRID_S = 0.5
CLOUD_WRIST_FPS = 30
# demo grasp point: TCP - green root once the fingers have closed on the block (close command + 15..29
# frames), mean of the 62 demos in datasets/glows/toy-blocks-merged-62-20261212, same FK (sd 0.5/1.1/0.2 mm;
# hand yaw 116 +- 5 deg). At the close command itself it is (-0.8, -7.7, -1.5) (results/2026-12-16_vision-check).
DEMO_GRASP_MM = np.array([1.4, -4.4, -3.8])

# wrist camera (packages/simulator/src/simulator/tasks/template/single_arm_franka_cfg.py, Cloud branch)
CAM_POS_HAND = np.array([0.04, 0.0, 0.0])
FX = 24.0 / 38.11 * 640       # px; square pixels
CX, CY = 320.0, 240.0
HAND_FROM_FLANGE_RAD = -np.pi / 4   # panda_hand is the flange rotated -45 deg about z (checked on Cloud frames)


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


R_CAM_IN_HAND = Rz(np.pi / 2)              # quat (0.707, 0, 0, 0.707), ros: z forward, x right, y down
R_DOWN = np.diag([1.0, -1.0, -1.0])        # hand z pointing at the table


def hand_pose(q7, base_pos, base_rot):
    """panda_hand origin and rotation in the scene frame (same DH as vision_check.tcp_in_scene)."""
    T = np.eye(4)
    for a, d, alpha, th in zip(DH_A, DH_D, DH_ALPHA, list(q7) + [0.0]):
        T = T @ _mdh(a, d, alpha, th)
    Rb = quat_wxyz_to_matrix(base_rot)
    return base_pos + Rb @ T[:3, 3], Rb @ T[:3, :3] @ Rz(HAND_FROM_FLANGE_RAD)


def tcp_from_hand(p, R):
    return p + R @ np.array([0.0, 0.0, TCP_OFFSET_M])


def yaw_of(R):
    return float(np.arctan2(R[1, 0], R[0, 0]))


def green_mask(img_bgr):
    """Largest green component (thresholds of vision_block_probe.block_mask, index 0)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = ((h >= 38) & (h < 95) & (s >= 80) & (v >= 65)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return lab == k


def mask_features(m):
    """centroid, area, short side; touches = silhouette cut by the image border."""
    r, c = np.where(m)
    if len(r) < 200:
        return None
    (_, _), (w, h), _ = cv2.minAreaRect(np.column_stack((c, r)).astype(np.float32))
    touches = bool(r.min() <= 1 or r.max() >= m.shape[0] - 2 or c.min() <= 1 or c.max() >= m.shape[1] - 2)
    return dict(u=float(c.mean()), v=float(r.mean()), area=float(len(r)), short=float(min(w, h)), touches=touches)


def read_frame(path, idx):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, img = cap.read()
    cap.release()
    return img if ok else None


# ---------------------------------------------------------------- wrist-image estimator
class WristEstimator:
    """Green root position relative to the TCP from one wrist frame."""

    @staticmethod
    def _features(u, v, area, short):
        """log-depth regressors: silhouette size, and where it sits in the image (oblique views
        show the bridge's side faces, which inflates the size off-centre)."""
        u, v, area, short = (np.atleast_1d(np.asarray(x, float)) for x in (u, v, area, short))
        r = np.hypot(u - CX, v - CY) / CX
        return np.column_stack([np.ones_like(u), np.log(area), np.log(short), r, r ** 2, (v - CY) / CY, (u - CX) / CX])

    def fit(self, cal):
        """cal: rows with u, v, area, short and the true block position in camera coords (xc, yc, zc)."""
        X = self._features(cal.u, cal.v, cal.area, cal.short)
        self.coef = np.linalg.lstsq(X, np.log(cal.zc.to_numpy()), rcond=None)[0]
        est = np.array([self.camera_xyz(r, bias=False) for _, r in cal.iterrows()])
        true = cal[["xc", "yc", "zc"]].to_numpy()
        # silhouette centroid vs block root: a fixed offset in camera coords (root is the mesh origin)
        self.bias = np.median(true - est, axis=0)
        return self

    def depth(self, f):
        return float(np.exp(self._features(f["u"], f["v"], f["area"], f["short"]) @ self.coef)[0])

    def camera_xyz(self, f, bias=True):
        z = self.depth(f)
        p = np.array([(f["u"] - CX) * z / FX, (f["v"] - CY) * z / FX, z])
        return p + self.bias if bias else p

    def offset_world(self, f, yaw):
        """TCP - green root in the world frame, hand assumed straight down with this yaw."""
        p_hand = R_CAM_IN_HAND @ self.camera_xyz(f) + CAM_POS_HAND       # block in hand frame
        tcp_minus_block_hand = np.array([0.0, 0.0, TCP_OFFSET_M]) - p_hand
        return Rz(yaw) @ R_DOWN @ tcp_minus_block_hand


def cloud_wrist_frames(evidence, wrist_dir, base_pos, base_rot, every=5):
    """Every `every`-th wrist frame with an unclipped green silhouette, with FK truth."""
    rows = []
    for ckpt, label in CHECKPOINTS.items():
        for scene in SCENES:
            z = np.load(os.path.join(evidence, ckpt, scene, "trace.npz"))
            q, g_xyz = z["joint_pos"], z["block_xyz"][:, 0]
            origin = origin_offset(evidence, ckpt, scene, z)
            cap = cv2.VideoCapture(os.path.join(wrist_dir, ckpt, scene, "wrist.mp4"))
            fi = -1
            while True:
                ok, img = cap.read()
                fi += 1
                if not ok:
                    break
                k = fi * HZ // CLOUD_WRIST_FPS
                if fi % every or k >= len(q):
                    continue
                m = green_mask(img)
                f = mask_features(m) if m is not None else None
                if f is None or f["touches"]:
                    continue
                p, R = hand_pose(q[k, :7], base_pos, base_rot)
                g = g_xyz[k] - origin
                cam = p + R @ CAM_POS_HAND
                pc = (R @ R_CAM_IN_HAND).T @ (g - cam)
                tcp = tcp_from_hand(p, R)
                rows.append(dict(checkpoint=label, scene=scene, frame=fi, step=k, **f,
                                 xc=pc[0], yc=pc[1], zc=pc[2], yaw_deg=np.degrees(yaw_of(R)),
                                 tilt_deg=np.degrees(np.arccos(min(1.0, -R[2, 2]))),
                                 w_mm=1000 * (q[k, 7] + q[k, 8]),
                                 true_dx_mm=1000 * (tcp[0] - g[0]), true_dy_mm=1000 * (tcp[1] - g[1]),
                                 true_dz_mm=1000 * (tcp[2] - g[2])))
            cap.release()
    return pd.DataFrame(rows)


def validate(frames, yaw_assumed):
    """Leave-one-checkpoint-out: fit on two checkpoints, estimate on the third."""
    out = []
    for label in CHECKPOINTS.values():
        est = WristEstimator().fit(frames[frames.checkpoint != label])
        test = frames[frames.checkpoint == label]
        for _, r in test.iterrows():
            d = 1000 * est.offset_world(r, np.radians(yaw_assumed))
            d_true_yaw = 1000 * est.offset_world(r, np.radians(r.yaw_deg))
            out.append(dict(r, est_dx_mm=d[0], est_dy_mm=d[1], est_dz_mm=d[2],
                            est_trueyaw_dx_mm=d_true_yaw[0], est_trueyaw_dy_mm=d_true_yaw[1]))
    v = pd.DataFrame(out)
    for a in ("dx", "dy", "dz"):
        v[f"err_{a}_mm"] = v[f"est_{a}_mm"] - v[f"true_{a}_mm"]
    return v


# ---------------------------------------------------------------- Cloud (exact)
def origin_offset(evidence, ckpt, scene, z):
    """block_xyz is in the world frame; start.json in the scene frame. Difference = env origin."""
    start = json.load(open(os.path.join(evidence, ckpt, scene, "start.json")))["object_position"]
    off = z["block_xyz"][0, 0] - np.array(start["green_block"])
    off[2] = 0.0
    return off


def cloud_misses(evidence, base_pos, base_rot):
    rows = []
    for ckpt, label in CHECKPOINTS.items():
        for scene in SCENES:
            z = np.load(os.path.join(evidence, ckpt, scene, "trace.npz"))
            q = z["joint_pos"]
            w = q[:, 7] + q[:, 8]
            origin = origin_offset(evidence, ckpt, scene, z)
            blocks = z["block_xyz"] - origin
            t = np.arange(len(w)) / HZ
            g = np.arange(0, len(w), int(GRID_S * HZ))
            _, events = episode_metrics(t[g], w[g], z["block_xyz"][g, :, 2])
            green_lifted_at = next((e["t_close"] for e in events if e["outcome"] == "lift" and e.get("block") == "green"), None)
            for n, e in enumerate(events):
                if e["outcome"] != "empty":
                    continue
                k0 = int(round(e["t_close"] * HZ)) - int(GRID_S * HZ)   # the grid sample before "closed"
                shut = np.where(w[max(k0, 0):] < SHUT_M)[0]
                k = max(k0, 0) + int(shut[0])
                p, R = hand_pose(q[k, :7], base_pos, base_rot)
                tcp = tcp_from_hand(p, R)
                d = tcp - blocks[k]                          # (3 blocks, xyz)
                target = BLOCKS[int(np.argmin(np.hypot(d[:, 0], d[:, 1])))]
                gd = 1000 * d[0]
                rows.append(dict(
                    source="cloud", method="fk", checkpoint=label, episode=scene, close_index=n,
                    first_close=n == 0, t_close_s=e["t_close"], t_shut_s=round(k / HZ, 3),
                    nearest_block=target,
                    green_targeted=bool(target == "green" and (green_lifted_at is None or e["t_close"] < green_lifted_at)),
                    dx_mm=gd[0], dy_mm=gd[1], dz_mm=gd[2], dxy_mm=float(np.hypot(gd[0], gd[1])),
                    hand_yaw_deg=np.degrees(yaw_of(R)), hand_tilt_deg=np.degrees(np.arccos(min(1.0, -R[2, 2]))),
                    green_moved_mm=1000 * float(np.hypot(*(blocks[k, 0, :2] - blocks[int(HZ), 0, :2]))),
                    est_err_xy_mm=0.0, est_err_z_mm=0.0))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Ella (estimated)
def ella_misses(results, videos, est, yaw_deg, err):
    ev = pd.read_csv(os.path.join(results, "ella_events.csv"))
    ts = pd.read_csv(os.path.join(results, "ella_timeseries.csv"))
    rows = []
    for ep, e_ep in ev.groupby("episode"):
        e_ep = e_ep.sort_values("t_close").reset_index(drop=True)
        lifts = e_ep[(e_ep.outcome == "lift") & (e_ep.block == "green")]
        green_lifted_at = float(lifts.t_close.min()) if len(lifts) else None
        path = os.path.join(videos, ep, "wrist.mp4")
        fps = cv2.VideoCapture(path).get(cv2.CAP_PROP_FPS)
        for n, e in e_ep.iterrows():
            if e.outcome != "empty":
                continue
            s = ts[(ts.episode == ep) & (ts.t >= e.t_close) & (ts.w_m < SHUT_M)]
            t_shut = float(s.t.min()) if len(s) else float(e.t_close) + 0.5
            img = read_frame(path, round(t_shut * fps))
            m = green_mask(img) if img is not None else None
            f = mask_features(m) if m is not None else None
            row = dict(source="ella", method="wrist-image estimate", checkpoint="A10K-te", episode=ep, close_index=n,
                       first_close=n == 0, t_close_s=e.t_close, t_shut_s=t_shut,
                       green_visible=f is not None, green_clipped=bool(f and f["touches"]),
                       hand_yaw_deg=yaw_deg, est_err_xy_mm=err["xy"], est_err_z_mm=err["z"])
            green_before = green_lifted_at is None or e.t_close < green_lifted_at
            if f is not None and not f["touches"]:
                d = 1000 * est.offset_world(f, np.radians(yaw_deg))
                # green counts as the target when it is the block under the gripper: TCP within 6 cm
                target = "green" if np.hypot(d[0], d[1]) < 60 else "other"
                row.update(nearest_block=target, green_targeted=bool(target == "green" and green_before),
                           dx_mm=d[0], dy_mm=d[1], dz_mm=d[2], dxy_mm=float(np.hypot(d[0], d[1])),
                           green_px_from_centre=float(np.hypot(f["u"] - CX, f["v"] - CY)))
            else:
                row.update(nearest_block="unknown", green_targeted=False)
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figure
def plot(df, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"A10K": "#1f77b4", "A20K": "#2ca02c", "A50K": "#ff7f0e", "A10K-te": "#d62728"}
    names = {"A10K": "Cloud A10K (no TE)", "A20K": "Cloud A20K (no TE)", "A50K": "Cloud A50K (no TE)",
             "A10K-te": "Ella E1b (TE), estimated"}
    use = df[df.green_targeted & df.dx_mm.notna()]
    other = df[~df.green_targeted & df.dx_mm.notna()]
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
    a = ax[0]
    for ck, d in use.groupby("checkpoint"):
        mk = "o" if ck != "A10K-te" else "D"
        first, later = d[d.first_close], d[~d.first_close]
        a.scatter(first.dx_mm, first.dy_mm, s=40, color=colors[ck], marker=mk, edgecolor="k", linewidth=0.5,
                  zorder=3, label=f"{names[ck]}: first close (n={len(first)})")
        if len(later):
            a.scatter(later.dx_mm, later.dy_mm, s=26, facecolor="none", edgecolor=colors[ck], marker=mk,
                      linewidth=1.0, zorder=3, label=f"{names[ck]}: later close (n={len(later)})")
        if ck == "A10K-te":
            a.errorbar(d.dx_mm, d.dy_mm, xerr=d.est_err_xy_mm, yerr=d.est_err_xy_mm, fmt="none",
                       ecolor=colors[ck], alpha=0.35, zorder=2)
    if len(other):
        a.scatter(other.dx_mm, other.dy_mm, s=14, color="0.6", marker="x",
                  label=f"not green-targeted (n={len(other)}, excluded)", zorder=1)
    a.scatter(*DEMO_GRASP_MM[:2], marker="*", s=220, color="k", label="demo grasp point", zorder=4)
    a.axhline(0, color="0.85", lw=0.8)
    a.axvline(0, color="0.85", lw=0.8)
    a.set_xlabel("dx = TCP x - green x (mm)")
    a.set_ylabel("dy = TCP y - green y (mm)")
    a.set_title("Horizontal offset at the empty close")
    a.set_aspect("equal", adjustable="datalim")
    a.legend(fontsize=6.5, loc="upper left")
    a = ax[1]
    bins = np.arange(-40, max(60, np.nanmax(use.dz_mm) + 10), 5)
    a.hist([use[use.source == "cloud"].dz_mm, use[use.source == "ella"].dz_mm], bins=bins, stacked=True,
           color=["#7f7f7f", colors["A10K-te"]], label=["Cloud (FK)", "Ella (estimate)"])
    a.axvline(DEMO_GRASP_MM[2], color="k", ls="--", lw=1, label="demo (fingers closed on block)")
    a.set_xlabel("dz = TCP z - green z (mm)")
    a.set_ylabel("empty closes")
    a.set_title("Height at the empty close")
    a.legend(fontsize=8)
    a = ax[2]
    a.hist([use[use.source == "cloud"].dxy_mm, use[use.source == "ella"].dxy_mm], bins=np.arange(0, 85, 5),
           stacked=True, color=["#7f7f7f", colors["A10K-te"]], label=["Cloud (FK)", "Ella (estimate)"])
    a.axvline(np.hypot(*DEMO_GRASP_MM[:2]), color="k", ls="--", lw=1, label="demo |dxy|")
    a.set_xlabel("|dxy| (mm)")
    a.set_title("Horizontal distance")
    a.legend(fontsize=8)
    fig.suptitle("E3: gripper centre vs green bridge centre at empty closes (green-targeted only)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence", default=os.path.join(ROOT, "evidence/outputs/course/20261212-act120/eval-results"))
    ap.add_argument("--results", default=os.path.join(ROOT, "results/2026-12-18_gripper-behavior"))
    ap.add_argument("--ella-videos", default=os.path.join(ROOT, "outputs/ella-videos-E1b/videos-E1b"))
    ap.add_argument("--cloud-wrist", default=None, help="dir with D-0x0000/D0y/wrist.mp4 (Cloud HF evidence repo)")
    ap.add_argument("--out", default=os.path.join(ROOT, "e3"))
    args = ap.parse_args()
    base_pos, base_rot = read_base_pose(os.path.join(
        ROOT, "packages/simulator/src/simulator/tasks/toy_blocks_collection/toy_blocks_collection_env_cfg.py"))

    cloud = cloud_misses(args.evidence, base_pos, base_rot)
    n_empty = len(cloud)
    print(f"Cloud empty closes: {n_empty} (GRIPPER_REPORT.md: 46)")
    yaw = float(np.median(cloud[cloud.green_targeted].hand_yaw_deg))
    yaw_sd = float(np.std(cloud[cloud.green_targeted].hand_yaw_deg, ddof=1))
    print(f"hand yaw at Cloud green-targeted empty closes: median {yaw:.1f} deg, sd {yaw_sd:.1f}")

    parts = [cloud]
    if args.cloud_wrist:
        frames = cloud_wrist_frames(args.evidence, args.cloud_wrist, base_pos, base_rot)
        val = validate(frames, yaw)
        val.to_csv(os.path.join(args.out, "miss_offsets_validation.csv"), index=False)
        # miss-like frames: hand yaw within 25 deg of the assumed yaw, TCP < 60 mm above the block
        yaw_gap = np.abs((val.yaw_deg - yaw + 180) % 360 - 180)
        near = val[(yaw_gap < 25) & (val.true_dz_mm < 60)]
        err = dict(xy=float(np.sqrt(np.mean(near.err_dx_mm ** 2 + near.err_dy_mm ** 2) / 2)),
                   z=float(np.sqrt(np.mean(near.err_dz_mm ** 2))))
        print(f"wrist-image estimator, leave-one-checkpoint-out, {len(near)} miss-like Cloud frames "
              f"(yaw within 25 deg, dz < 60 mm; {len(val)} frames in all):")
        for a in ("dx", "dy", "dz"):
            e = near[f"err_{a}_mm"]
            print(f"  {a}: bias {e.mean():+.1f} mm, MAE {e.abs().mean():.1f} mm, RMSE {np.sqrt((e**2).mean()):.1f} mm, "
                  f"p90 |err| {e.abs().quantile(.9):.1f} mm")
        e = np.hypot(near.est_trueyaw_dx_mm - near.true_dx_mm, near.est_trueyaw_dy_mm - near.true_dy_mm)
        print(f"  (with the true hand yaw instead of the assumed one: horizontal MAE {e.mean():.1f} mm)")
        est = WristEstimator().fit(frames)
        print(f"  final fit on all {len(frames)} frames: log-depth coef {np.round(est.coef, 3).tolist()}, "
              f"bias (cam xyz, mm) {np.round(1000 * est.bias, 1).tolist()}")
        parts.append(ella_misses(args.results, args.ella_videos, est, yaw, err))
    else:
        print("no --cloud-wrist: Ella estimate skipped")

    df = pd.concat(parts, ignore_index=True)
    df["dx_from_demo_grasp_mm"] = df.dx_mm - DEMO_GRASP_MM[0]
    df["dy_from_demo_grasp_mm"] = df.dy_mm - DEMO_GRASP_MM[1]
    df["dz_from_demo_grasp_mm"] = df.dz_mm - DEMO_GRASP_MM[2]
    num = df.select_dtypes("number").columns
    df[num] = df[num].round(2)
    df.to_csv(os.path.join(args.out, "miss_offsets.csv"), index=False)
    plot(df, os.path.join(args.out, "miss_offsets.png"))

    use = df[df.green_targeted & df.dx_mm.notna()]
    print(f"\nrows: {len(df)}; green-targeted with an offset: {len(use)}")
    for (src, ck), d in use.groupby(["source", "checkpoint"]):
        print(f"  {src:5s} {ck:8s} n={len(d):2d}  dx {d.dx_mm.median():+6.1f} [{d.dx_mm.min():+.0f},{d.dx_mm.max():+.0f}]  "
              f"dy {d.dy_mm.median():+6.1f} [{d.dy_mm.min():+.0f},{d.dy_mm.max():+.0f}]  "
              f"dz {d.dz_mm.median():+6.1f} [{d.dz_mm.min():+.0f},{d.dz_mm.max():+.0f}]  |dxy| med {d.dxy_mm.median():.1f}")
    first = use[use.first_close]
    print(f"first closes only (one per episode): n={len(first)}  dx med {first.dx_mm.median():+.1f} "
          f"IQR [{first.dx_mm.quantile(.25):+.1f},{first.dx_mm.quantile(.75):+.1f}]  dy med {first.dy_mm.median():+.1f} "
          f"IQR [{first.dy_mm.quantile(.25):+.1f},{first.dy_mm.quantile(.75):+.1f}]  dz med {first.dz_mm.median():+.1f} "
          f"[{first.dz_mm.min():+.0f},{first.dz_mm.max():+.0f}]  |dxy| med {first.dxy_mm.median():.1f} "
          f"[{first.dxy_mm.min():.0f},{first.dxy_mm.max():.0f}]")
    print("wrote", ", ".join(os.path.join(args.out, f) for f in ("miss_offsets.csv", "miss_offsets.png")))


if __name__ == "__main__":
    main()
