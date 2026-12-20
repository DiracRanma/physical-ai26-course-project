"""Gripper open/closed from wrist.mp4, for rollouts that have no gripper numbers.

Copy of scripts/analysis/gripper_video_ella.py (2026-12-18) for the evaluation VM: the detector and the
event rules (gripper_common.py, copied next to this file) are unchanged. Added: --diag mode, which runs
the default Ella analysis on any rollout_four_recorded.py diagnostics directory, writes CSV only (no
contact sheets, no videos), labels the rows with --label, and records an episode whose detector fails
(e.g. pads not distinct under extreme light) in the error column instead of stopping:
  python e2/gripper_wrist.py --diag outputs/E2b-lighting86-TE001-48-diag --label E2b --out <dir>
  -> <dir>/gripper_episodes.csv, gripper_events.csv, gripper_timeseries.csv

Method (one frame at a time)
1. White-balance the frame with the grey bar at the bottom of the wrist image
   (rows 420-470; same material as the fingers), so the light colour temperature
   of the scene does not change the thresholds.
2. In the fingertip band (rows 345-388) mark
     dark     V / bar brightness < threshold  (the dark fingertip pads)
     occluded saturated block colour          (a block in front of the pads: unknown)
     neutral  everything else                 (wood, finger body, box ...)
3. Pad template: the two pads in this video's own first seconds, when the gripper
   is still open (the policy never closes before ~5 s): the pads' fixed rectangles,
   and a per-video dark threshold set between the pad and its surroundings
   (see PadDetector), replacing a fixed cut that failed in warm / bright lighting.
4. Fingers move symmetrically and horizontally, so one parameter q (each finger's
   joint, 0..0.04 m) places both pads: shift = K_PX_PER_M x (0.04 - q), left pad
   moves right and right pad left. Score(q) = pad pixels on dark - pad pixels on
   neutral - ring-around-pad pixels on dark + finger-body pixels on bright - finger-body
   pixels on dark (the body term keeps the fit right over dark floor / box interior).
   Opening w = 2 q at the best score.
5. If no pad is visible anywhere (best score < 0.1 of the pad area) and the pads at
   the "holding a block" position would be behind block colour, the gripper is
   closed around a block: w = NaN ("hold, pads hidden").
K_PX_PER_M = 3600 was measured on Cloud's wrist videos against the true finger joints.

Modes
  --validate  run the detector on Cloud's wrist.mp4 (same camera) and compare with
              joint_pos[:, 7:9] from trace.npz -> video_validation.csv, contact sheet
              (both hold Cloud's private data: git-ignored, not in the repository)
  default     Ella's episodes -> ella_episodes.csv, ella_events.csv, ella_timeseries.csv,
              contact sheets for a visual check. Also marks frames where the wrist camera
              looks into the storage box (box_fraction), to tell whether an empty gripper
              was carried to the box.

Usage (repo root):
  python scripts/analysis/gripper_video_ella.py --validate \
      --cloud-wrist <dir with D-0x0000/Dxx/wrist.mp4> \
      --evidence evidence/outputs/course/20261212-act120/eval-results --out results/2026-12-18_gripper-behavior
  python scripts/analysis/gripper_video_ella.py \
      --videos outputs/ella-videos-E1b/videos-E1b --out results/2026-12-18_gripper-behavior
Cloud wrist.mp4 come from HF dataset physical-ai26-toy-blocks/toy-blocks-eval-evidence-20261212-13
(outputs/course/20261212-act120/eval-results/D-0{1,2,5}0000/D0{1..6}/wrist.mp4).
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gripper_common import OPEN_M, SHUT_M, episode_metrics  # noqa: E402

Y0, Y1 = 345, 388          # fingertip band
BAR = slice(420, 470)       # grey bar used as the white / brightness reference
K_PX_PER_M = 3600.0
Q_MAX = 0.04
Q_GRID = np.linspace(0, Q_MAX, 81)
Q_HOLD = 0.0145             # per-finger joint when holding a block in the demos (w = 0.029)
STEP_S = 0.5
SKIP_S = 0.5   # frame 0 of each wrist video still shows the previous episode's reset pose
TEMPLATE_S = (0.5, 3.0)


def read_frames(path, step_s=STEP_S, t_max=None):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    every = max(1, int(round(step_s * fps)))
    out, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        t = i / fps
        if t_max is not None and t > t_max + 1e-6:
            break
        if i % every == 0:
            out.append((t, f))
        i += 1
    return out


def white_balance(f):
    ref = f[BAR].reshape(-1, 3).astype(np.float32).mean(0)
    return np.clip(f.astype(np.float32) * (ref.mean() / np.maximum(ref, 1)), 0, 255).astype(np.uint8)


LEFT_PAD = (118, 172, 359, 384)   # x0, x1, y0, y1 of the open left pad's solid core
RIGHT_PAD = (468, 522, 359, 384)  # mirror image (fingers are symmetric about x = 320)
LEFT_BODY = (80, 112, 372, 385)   # light-grey finger body just outside the open left pad
RIGHT_BODY = (528, 560, 372, 385)
BRIGHT = 0.7                      # body: brightness / bar brightness above this
BODY_W = 2                        # weight of the finger-body term (decisive on dark backgrounds)
THR_MAX = 0.6
PAD_MARGIN = 0.20


def ratio_map(f):
    """Brightness / bar brightness, and saturation, in the fingertip band (after white balance)."""
    hsv = cv2.cvtColor(white_balance(f), cv2.COLOR_BGR2HSV).astype(np.float32)
    vbar = np.median(hsv[BAR, :, 2])
    return hsv[Y0:Y1, :, 2] / max(vbar, 1.0), hsv[Y0:Y1, :, 1]


def features(f, thr):
    r, s = ratio_map(f)
    dark = r < thr
    occ = (s > 100) & (r > 0.25) & ~dark
    bright = (r > BRIGHT) & (s < 60)
    return dark, occ, ~dark & ~occ, bright


def _rect(box):
    m = np.zeros((Y1 - Y0, 640), bool)
    x0, x1, y0, y1 = box
    m[y0 - Y0:y1 - Y0, x0:x1] = True
    return m


def _shift(m, dx):
    out = np.zeros_like(m)
    if dx > 0:
        out[:, dx:] = m[:, :-dx]
    elif dx < 0:
        out[:, :dx] = m[:, -dx:]
    else:
        out[:] = m
    return out


class PadDetector:
    """Pad template = two fixed rectangles. The dark threshold is set per video (lighting is
    fixed within an episode) from the first seconds, while the gripper is open:
    min(pad level + PAD_MARGIN, halfway between pad level and the level just around the pads,
    THR_MAX). Levels are medians of brightness / bar brightness."""

    def __init__(self, open_frames):
        self.TL, self.TR = _rect(LEFT_PAD), _rect(RIGHT_PAD)
        self.BL, self.BR = _rect(LEFT_BODY), _rect(RIGHT_BODY)
        pads = self.TL | self.TR
        k = np.ones((15, 15), np.uint8)
        around = cv2.dilate(pads.astype(np.uint8), k).astype(bool) & ~cv2.dilate(pads.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        rs = np.array([ratio_map(f)[0] for f in open_frames])
        self.pad_level = float(np.median(rs[:, pads]))
        self.around_level = float(np.median(rs[:, around]))
        if self.around_level - self.pad_level < 0.12:
            raise RuntimeError(f"pads not distinct in template frames (pad {self.pad_level:.2f}, around {self.around_level:.2f})")
        self.thr = min(THR_MAX, self.pad_level + PAD_MARGIN, (self.pad_level + self.around_level) / 2)
        ring = lambda m: cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & ~m
        self.RL, self.RR = ring(self.TL), ring(self.TR)
        self.npad = int(self.TL.sum() + self.TR.sum())
        self.pad_cx = ((LEFT_PAD[0] + LEFT_PAD[1]) / 2, (RIGHT_PAD[0] + RIGHT_PAD[1]) / 2)

    def place(self, q):
        d = int(round(K_PX_PER_M * (Q_MAX - q)))
        P = _shift(self.TL, d) | _shift(self.TR, -d)
        R = (_shift(self.RL, d) | _shift(self.RR, -d)) & ~P
        B = _shift(self.BL, d) | _shift(self.BR, -d)
        return P, R, B

    def measure(self, f):
        dark, occ, neu, bright = features(f, self.thr)
        sc = []
        for q in Q_GRID:
            P, R, B = self.place(q)
            sc.append(int((P & dark).sum()) - int((P & neu).sum()) - int((R & dark).sum())
                      + BODY_W * (int((B & bright).sum()) - int((B & dark).sum())))
        sc = np.array(sc, float)
        i = int(np.argmax(sc))
        conf = sc[i] / self.npad
        P_hold = self.place(Q_HOLD)[0]
        hidden_frac = float((P_hold & occ).sum() / P_hold.sum())
        if conf < 0.1 and hidden_frac > 0.6:
            return np.nan, conf, hidden_frac
        return 2 * Q_GRID[i], conf, hidden_frac


BOX_FRAC = 0.25  # wrist view over the storage box: >= this share of the upper image is dark box interior


def box_fraction(f):
    """Share of the upper wrist image (rows 0-330) that is dark and unsaturated (the box interior).
    0.43-0.61 at every block release over the box, 0.00 at every close over the table, <= 0.13 in
    the first seconds; episode-05 at 17.5 s reads 0.28 and front-018s.jpg shows it over the box."""
    hsv = cv2.cvtColor(white_balance(f), cv2.COLOR_BGR2HSV).astype(np.float32)
    r = hsv[:330, :, 2] / max(np.median(hsv[BAR, :, 2]), 1.0)
    return float(((r < 0.55) & (hsv[:330, :, 1] < 60)).mean())


def state_of(w):
    if np.isnan(w):
        return "hold (pads hidden)"
    return "open" if w >= OPEN_M else ("hold" if w >= SHUT_M else "shut")


def detector_for(path):
    frames = read_frames(path, STEP_S, t_max=TEMPLATE_S[1])
    return PadDetector([f for t, f in frames if t >= TEMPLATE_S[0]])


# ---------------------------------------------------------------- contact sheet
def tile(frame, det, w, text, ok=None):
    crop = frame[150:400].copy()
    if not np.isnan(w):
        d = int(round(K_PX_PER_M * (Q_MAX - w / 2)))
        for cx, sgn in zip(det.pad_cx, (1, -1)):
            x = int(cx + sgn * d)
            cv2.line(crop, (x, Y0 - 150 - 20), (x, Y1 - 150), (255, 0, 255), 3)
    crop = cv2.resize(crop, (400, 156))
    bar = np.full((44, 400, 3), 255, np.uint8)
    color = (0, 0, 0) if ok is None else ((0, 110, 0) if ok else (0, 0, 200))
    for k, line in enumerate(text.split("\n")):
        cv2.putText(bar, line, (6, 18 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return np.vstack([bar, crop, np.full((4, 400, 3), 255, np.uint8)])


def sheet(tiles, cols, path, title):
    blank = np.full_like(tiles[0], 255)
    tiles = tiles + [blank] * (-len(tiles) % cols)
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    img = np.vstack(rows)
    head = np.full((40, img.shape[1], 3), 255, np.uint8)
    cv2.putText(head, title, (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(path, np.vstack([head, img]))


def pick(df, per_state, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for s, g in df.groupby("state"):
        idx = rng.choice(len(g), size=min(per_state, len(g)), replace=False)
        out.append(g.iloc[np.sort(idx)])
    return pd.concat(out)


# ---------------------------------------------------------------- validation on Cloud
def validate(args):
    rows, store = [], {}
    for ckpt in ("D-010000", "D-020000", "D-050000"):
        for scene in ("D01", "D02", "D03", "D04", "D05", "D06"):
            vid = os.path.join(args.cloud_wrist, ckpt, scene, "wrist.mp4")
            gt = np.load(os.path.join(args.evidence, ckpt, scene, "trace.npz"))["joint_pos"][:, 7:9].sum(1)
            det = detector_for(vid)
            for t, f in read_frames(vid, STEP_S):
                w, conf, hid = det.measure(f)
                g = gt[min(int(round(t * 60)), len(gt) - 1)]
                rows.append({"checkpoint": ckpt, "episode": scene, "t": t, "w_true_m": g, "w_est_m": w,
                             "conf": conf, "hidden_frac": hid, "state_true": state_of(g), "state_est": state_of(w)})
                store[(ckpt, scene, round(t, 2))] = (f, det)
    df = pd.DataFrame(rows)
    df["state_est3"] = df.state_est.replace({"hold (pads hidden)": "hold"})
    df["closed_true"] = df.w_true_m < OPEN_M
    df["closed_est"] = ~(df.w_est_m >= OPEN_M)
    df.to_csv(os.path.join(args.out, "video_validation.csv"), index=False)
    print("frames:", len(df))
    print("open vs closed accuracy: %.4f" % (df.closed_true == df.closed_est).mean())
    print("3-state accuracy (open / hold / shut): %.4f" % (df.state_true == df.state_est3).mean())
    print(pd.crosstab(df.state_true, df.state_est, margins=True))
    vis = df.dropna(subset=["w_est_m"])
    print("MAE of opening where pads visible: %.2f mm (n=%d)" % (1000 * (vis.w_est_m - vis.w_true_m).abs().mean(), len(vis)))
    df["state"] = df.state_true
    sel = pick(df, 6, seed=1)
    tiles = []
    for _, r in sel.iterrows():
        f, det = store[(r.checkpoint, r.episode, round(r.t, 2))]
        ok = r.state_true == r.state_est3
        txt = f"{r.checkpoint} {r.episode} t={r.t:.1f}s  true w={1000 * r.w_true_m:.1f}mm ({r.state_true})\n" \
              f"est: {r.state_est}" + ("" if np.isnan(r.w_est_m) else f" w={1000 * r.w_est_m:.1f}mm")
        tiles.append(tile(f, det, r.w_est_m, txt, ok))
    sheet(tiles, 3, os.path.join(args.out, "video_check_cloud_vs_truth.png"),
          "Detector vs true finger joints (Cloud wrist.mp4). Magenta = est. pad centres. Green = correct, red = wrong.")


# ---------------------------------------------------------------- Ella's episodes
def load_blocks(path):
    d = json.load(open(path))
    s = d["samples"]
    t = np.array([x["sim_seconds"] for x in s])
    z = np.array([[x["box_frame_m"][k][2] for k in ("green_block", "blue_block", "red_block")] for x in s])
    if len(z) > 1:
        z[0] = z[1]  # sample 0 is the spawn height before the blocks drop
    return d["status"], t, z


def run_ella(args):
    ep_rows, ev_rows, ts_rows, store = [], [], [], {}
    for ep_dir in sorted(glob.glob(os.path.join(args.videos, "episode-*"))):
        ep = os.path.basename(ep_dir)
        status, tb, zb = load_blocks(os.path.join(ep_dir, "block-positions.json"))
        vid = os.path.join(ep_dir, "wrist.mp4")
        det = detector_for(vid)
        frames = [x for x in read_frames(vid, args.step, t_max=tb[-1]) if x[0] >= SKIP_S - 1e-6]
        t = np.array([x[0] for x in frames])
        meas = [det.measure(f) for _, f in frames]
        w = np.array([m[0] for m in meas])
        z = zb[np.abs(tb[None, :] - t[:, None]).argmin(1)]
        box = np.array([box_fraction(f) for _, f in frames])
        m, ev = episode_metrics(t, w, z)
        for e in ev:
            end = e["t_reopen"] if e["reopened"] else t[-1]
            inside = (t >= e["t_close"]) & (t <= end)
            e["visited_box"] = bool((box[inside] >= BOX_FRAC).any())
            e["reopen_over_box"] = bool(e["reopened"] and box[np.argmin(np.abs(t - end))] >= BOX_FRAC)
        empty = [e for e in ev if e["outcome"] == "empty"]
        ep_rows.append({"group": "Ella E1b (TE, horizon 1)", "checkpoint": "A10K-te", "episode": ep,
                        "status": status, **m, "frames_pads_hidden": int(np.isnan(w).sum()),
                        "n_empty_visited_box": sum(e["visited_box"] for e in empty),
                        "n_empty_reopened_over_box": sum(e["reopen_over_box"] for e in empty)})
        for e in ev:
            ev_rows.append({"group": "Ella E1b (TE, horizon 1)", "checkpoint": "A10K-te", "episode": ep, **e})
        for (ti, f), wi, (_, conf, hid), zi, bi in zip(frames, w, meas, z, box):
            ts_rows.append({"episode": ep, "t": ti, "w_m": wi, "state": state_of(wi), "conf": conf,
                            "hidden_frac": hid, "box_frac": bi, "z_green": zi[0], "z_blue": zi[1], "z_red": zi[2]})
            store[(ep, round(ti, 2))] = (f, det)
        print(f"{ep} {status:9s} closes={m['n_close']} lift={m['n_lift']} pinch={m['n_pinch']} empty={m['n_empty']} "
              f"empty_reopened={m['n_empty_reopened']} first_close={m['first_close_s']} "
              f"last_hold={m['last_close_hold_s']:.1f}s ends_closed={m['ends_closed']} times={m['close_times_s']} "
              f"outcomes={m['close_outcomes']}")
    sfx = "" if args.step == STEP_S else f"_step{args.step:g}"
    pd.DataFrame(ep_rows).to_csv(os.path.join(args.out, f"ella_episodes{sfx}.csv"), index=False)
    pd.DataFrame(ev_rows).to_csv(os.path.join(args.out, f"ella_events{sfx}.csv"), index=False)
    ts = pd.DataFrame(ts_rows)
    ts.to_csv(os.path.join(args.out, f"ella_timeseries{sfx}.csv"), index=False)
    if args.step != STEP_S:
        return
    sel = pick(ts, 8, seed=2)
    tiles = []
    for n, (_, r) in enumerate(sel.iterrows(), 1):
        f, det = store[(r.episode, round(r.t, 2))]
        wtxt = "" if np.isnan(r.w_m) else f" w={1000 * r.w_m:.1f}mm"
        tiles.append(tile(f, det, r.w_m, f"#{n:02d} {r.episode} t={r.t:.1f}s\nest: {r.state}{wtxt}"))
    sel.assign(tile=range(1, len(sel) + 1))[["tile", "episode", "t", "state", "w_m", "conf", "hidden_frac"]] \
        .to_csv(os.path.join(args.out, "video_check_ella_tiles.csv"), index=False)
    sheet(tiles, 4, os.path.join(args.out, "video_check_ella.png"),
          "Ella E1b wrist frames, detector output (8 random frames per detected state). Magenta = estimated pad centres.")
    # every close event: frame before the close, settled close (+1 s), and the reopen (or last frame)
    tiles = []
    for e in ev_rows:
        keys = sorted(k for k in store if k[0] == e["episode"])
        times = np.array([k[1] for k in keys])
        t_end = e["t_reopen"] if e["reopened"] else times.max()
        for label, tt in (("before", e["t_close"] - 0.5), ("close+1s", min(e["t_close"] + 1.0, t_end)),
                          ("reopen" if e["reopened"] else "last frame", t_end)):
            k = keys[int(np.abs(times - tt).argmin())]
            f, det = store[k]
            r = ts[(ts.episode == k[0]) & (np.isclose(ts.t, k[1]))].iloc[0]
            wtxt = "" if np.isnan(r.w_m) else f" w={1000 * r.w_m:.0f}mm"
            tiles.append(tile(f, det, r.w_m, f"{e['episode']} close@{e['t_close']:.1f}s -> {e['outcome']}\n"
                                             f"{label} t={k[1]:.1f}s est: {r.state}{wtxt}"))
    sheet(tiles, 3, os.path.join(args.out, "video_check_ella_events.png"),
          "Every close event in Ella E1b: before / +1 s / reopen. Magenta = estimated pad centres.")


def run_diag(args):
    """--diag: every episode-NN/ of a diagnostics directory; CSV only; per-episode errors are recorded."""
    ep_rows, ev_rows, ts_rows = [], [], []
    for ep_dir in sorted(glob.glob(os.path.join(args.diag, "episode-*"))):
        ep = os.path.basename(ep_dir)
        try:
            status, tb, zb = load_blocks(os.path.join(ep_dir, "block-positions.json"))
            vid = os.path.join(ep_dir, "wrist.mp4")
            det = detector_for(vid)
            frames = [x for x in read_frames(vid, args.step, t_max=tb[-1]) if x[0] >= SKIP_S - 1e-6]
            t = np.array([x[0] for x in frames])
            meas = [det.measure(f) for _, f in frames]
            w = np.array([m[0] for m in meas])
            z = zb[np.abs(tb[None, :] - t[:, None]).argmin(1)]
            box = np.array([box_fraction(f) for _, f in frames])
            m, ev = episode_metrics(t, w, z)
        except Exception as exc:  # one unreadable episode must not stop the others
            ep_rows.append({"group": args.label, "episode": ep, "error": f"{type(exc).__name__}: {exc}"})
            print(f"{ep} ERROR {type(exc).__name__}: {exc}", flush=True)
            continue
        for e in ev:
            end = e["t_reopen"] if e["reopened"] else t[-1]
            inside = (t >= e["t_close"]) & (t <= end)
            e["visited_box"] = bool((box[inside] >= BOX_FRAC).any())
            e["reopen_over_box"] = bool(e["reopened"] and box[np.argmin(np.abs(t - end))] >= BOX_FRAC)
        empty = [e for e in ev if e["outcome"] == "empty"]
        ep_rows.append({"group": args.label, "episode": ep, "status": status, **m,
                        "frames_pads_hidden": int(np.isnan(w).sum()),
                        "n_empty_visited_box": sum(e["visited_box"] for e in empty),
                        "n_empty_reopened_over_box": sum(e["reopen_over_box"] for e in empty),
                        "pad_threshold": round(det.thr, 3), "error": ""})
        for e in ev:
            ev_rows.append({"group": args.label, "episode": ep, **e})
        for (ti, f), wi, (_, conf, hid), zi, bi in zip(frames, w, meas, z, box):
            ts_rows.append({"group": args.label, "episode": ep, "t": ti, "w_m": wi, "state": state_of(wi),
                            "conf": conf, "hidden_frac": hid, "box_frac": bi,
                            "z_green": zi[0], "z_blue": zi[1], "z_red": zi[2]})
        print(f"{ep} {status:9s} closes={m['n_close']} lift={m['n_lift']} pinch={m['n_pinch']} empty={m['n_empty']} "
              f"empty_reopened={m['n_empty_reopened']} first_close={m['first_close_s']} "
              f"ends_closed={m['ends_closed']} times={m['close_times_s']}", flush=True)
    pd.DataFrame(ep_rows).to_csv(os.path.join(args.out, "gripper_episodes.csv"), index=False)
    pd.DataFrame(ev_rows).to_csv(os.path.join(args.out, "gripper_events.csv"), index=False)
    pd.DataFrame(ts_rows).to_csv(os.path.join(args.out, "gripper_timeseries.csv"), index=False)
    ok = sum(not r.get("error") for r in ep_rows)
    print(f"GRIPPER_DONE {args.label}: {ok}/{len(ep_rows)} episodes analysed, {len(ev_rows)} close events", flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--diag", default="", help="diagnostics directory with episode-NN/wrist.mp4 (CSV only)")
    ap.add_argument("--label", default="", help="--diag: value of the group column")
    ap.add_argument("--cloud-wrist", default="")
    ap.add_argument("--evidence", default="evidence/outputs/course/20261212-act120/eval-results")
    ap.add_argument("--videos", default="outputs/ella-videos-E1b/videos-E1b")
    ap.add_argument("--step", type=float, default=STEP_S, help="sampling step in s (default 0.5)")
    ap.add_argument("--out", default="results/2026-12-18_gripper-behavior")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.diag:
        return run_diag(args)
    if args.validate:
        validate(args)
    else:
        run_ella(args)


if __name__ == "__main__":
    raise SystemExit(main())
