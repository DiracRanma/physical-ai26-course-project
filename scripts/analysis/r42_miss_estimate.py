"""Estimated miss offsets of R42's first (empty) closes, for results/2026-12-21_new-data-verify.

R42 = E2d (`toy-blocks-ella-eval/E2d-cloud-decoder2-50k-TE001-48`), the 7 starts that failed in both R42 runs
(results/2026-12-19_failure-data-gap). E2d has no hand pose, so the offset TCP - green root at the moment the
fingers shut is estimated from the wrist video with the method of e3/miss_offsets.py, unchanged:
  - shut time: first gripper_timeseries.csv sample at or after the first close's t_close with w < 12 mm
  - green silhouette in that wrist frame -> depth by the log-linear regression -> camera xyz -> world offset,
    hand assumed straight down with the median hand yaw of Cloud's green-targeted empty closes
  - the estimator is refitted on the same 2,102 Cloud wrist frames as e3's final fit, read from
    e3/miss_offsets_validation.csv (u, v, area, short, xc, yc, zc), so Cloud's wrist videos are not needed
    (that file is not in the repository: regenerate it with e3/miss_offsets.py --cloud-wrist)
  - check: the refit estimator re-estimates the 12 Ella E1b closes of e3/miss_offsets.csv (needs the E1b wrist
    videos locally); the max difference is reported
  - error: leave-one-checkpoint-out error on the miss-like Cloud frames (as e3), from the validation CSV

Usage (repo root, general env with numpy/pandas/opencv):
  python scripts/analysis/r42_miss_estimate.py \
      --videos outputs/ella-videos-E2d-fail/eval-videos/E2d-cloud-decoder2-50k-TE001-48-diag \
      --out results/2026-12-21_new-data-verify
Writes <out>/r42_miss_offsets.csv, <out>/r42_miss_estimate.json and <out>/figures/r42-first-close-frames.png.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "e3"))
import miss_offsets as mo  # noqa: E402  (e3/miss_offsets.py; also puts scripts/analysis on sys.path)

E2D = ROOT / "datasets/physical-ai26-toy-blocks/toy-blocks-ella-eval/E2d-cloud-decoder2-50k-TE001-48-diag"
FAILGAP = ROOT / "results/2026-12-19_failure-data-gap/episodes.csv"


def both_failed() -> list[dict]:
    rows = list(csv.DictReader(open(FAILGAP)))
    cloud = {r["episode"]: r for r in rows if r["run"] == "R42-Cloud"}
    out = []
    for r in rows:
        if r["run"] == "R42-Ella" and r["status"] == "failed":
            c = cloud.get(r["paired_with_cloud_episode"]) if r["paired_with_cloud_episode"] else None
            if c is not None and c["status"] == "failed":
                out.append({"episode": int(r["episode"]), "start_dx_mm": float(r["green_dx_mm"]), "start_dy_mm": float(r["green_dy_mm"])})
    return out


def estimate(videos: Path, ev: pd.DataFrame, ts: pd.DataFrame, ep: str, est, yaw: float, first_only=True) -> list[dict]:
    """e3/miss_offsets.ella_misses for one episode (same steps), from a given events / timeseries table."""
    import cv2
    e_ep = ev[ev.episode == ep].sort_values("t_close").reset_index(drop=True)
    path = str(videos / ep / "wrist.mp4")
    fps = cv2.VideoCapture(path).get(cv2.CAP_PROP_FPS)
    rows = []
    for n, e in e_ep.iterrows():
        if first_only and n > 0:
            break
        if e.outcome != "empty":
            rows.append(dict(episode=ep, close_index=n, outcome=e.outcome))
            continue
        s = ts[(ts.episode == ep) & (ts.t >= e.t_close) & (ts.w_m < mo.SHUT_M)]
        t_shut = float(s.t.min()) if len(s) else float(e.t_close) + 0.5
        img = mo.read_frame(path, round(t_shut * fps))
        m = mo.green_mask(img) if img is not None else None
        f = mo.mask_features(m) if m is not None else None
        row = dict(episode=ep, close_index=n, outcome=e.outcome, t_close_s=float(e.t_close), t_shut_s=t_shut,
                   frame=round(t_shut * fps), fps=fps, green_visible=f is not None, green_clipped=bool(f and f["touches"]))
        if f is not None and not f["touches"]:
            d = 1000 * est.offset_world(f, np.radians(yaw))
            row.update(dx_mm=float(d[0]), dy_mm=float(d[1]), dz_mm=float(d[2]), dxy_mm=float(np.hypot(d[0], d[1])),
                       green_px_from_centre=float(np.hypot(f["u"] - mo.CX, f["v"] - mo.CY)), green_area_px=f["area"])
        rows.append(row)
    return rows


def sheet(videos: Path, rows: list, path: Path) -> None:
    """Wrist frames used for the estimate, one tile per episode."""
    import cv2
    tiles = []
    for r in rows:
        img = cv2.resize(mo.read_frame(str(videos / r["episode"] / "wrist.mp4"), r["frame"]), (320, 240))
        txt = f"start {r['r42_episode']}: dx {r['dx_mm']:+.0f} dy {r['dy_mm']:+.0f} dz {r['dz_mm']:+.0f}"
        cv2.putText(img, txt, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(img, txt, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(img)
    while len(tiles) % 4:
        tiles.append(np.full_like(tiles[0], 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", type=Path, required=True, help="dir with episode-XX/wrist.mp4 of E2d")
    ap.add_argument("--e1b-videos", type=Path, default=ROOT / "outputs/ella-videos-E1b/videos-E1b")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    val = pd.read_csv(ROOT / "e3/miss_offsets_validation.csv")
    est = mo.WristEstimator().fit(val)
    prev = pd.read_csv(ROOT / "e3/miss_offsets.csv")
    cl = prev[(prev.source == "cloud") & prev.green_targeted.astype(bool)]
    yaw = float(np.median(cl.hand_yaw_deg))
    yaw_gap = np.abs((val.yaw_deg - yaw + 180) % 360 - 180)
    near = val[(yaw_gap < 25) & (val.true_dz_mm < 60)]
    err = {ax: {"bias_mm": float(near[f"err_{ax}_mm"].mean()), "mae_mm": float(near[f"err_{ax}_mm"].abs().mean()),
                "rmse_mm": float(np.sqrt((near[f"err_{ax}_mm"] ** 2).mean()))} for ax in ("dx", "dy", "dz")}

    # reproduction check on e3's own Ella E1b closes
    repro = None
    if a.e1b_videos.exists():
        rd = ROOT / "results/2026-12-18_gripper-behavior"
        ev1, ts1 = pd.read_csv(rd / "ella_events.csv"), pd.read_csv(rd / "ella_timeseries.csv")
        old = prev[(prev.source == "ella") & prev.dx_mm.notna()]
        diffs = []
        for _, r in old.iterrows():
            new = [x for x in estimate(a.e1b_videos, ev1, ts1, r.episode, est, yaw, first_only=False) if x["close_index"] == r.close_index]
            if new and "dx_mm" in new[0]:
                diffs.append(max(abs(new[0][k] - r[k]) for k in ("dx_mm", "dy_mm", "dz_mm")))
        repro = {"closes_compared": len(diffs), "of": len(old), "max_abs_diff_mm": float(max(diffs)) if diffs else None}

    ev = pd.read_csv(E2D / "gripper/gripper_events.csv")
    ts = pd.read_csv(E2D / "gripper/gripper_timeseries.csv")
    rows = []
    for f in both_failed():
        ep = f"episode-{f['episode'] + 1:02d}"
        r = estimate(a.videos, ev, ts, ep, est, yaw)[0]
        rows.append({"r42_episode": f["episode"], **f, **r})
    df = pd.DataFrame(rows)
    num = df.select_dtypes("number").columns
    df[num] = df[num].round(2)
    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "r42_miss_offsets.csv", index=False)
    meta = {"assumed_hand_yaw_deg": yaw, "calibration_frames": int(len(val)), "miss_like_frames": int(len(near)),
            "error_miss_like_cloud_frames": err, "e1b_reproduction": repro,
            "coef": est.coef.tolist(), "bias_cam_mm": (1000 * est.bias).tolist()}
    (a.out / "r42_miss_estimate.json").write_text(json.dumps(meta, indent=1) + "\n")
    sheet(a.videos, rows, a.out / "figures/r42-first-close-frames.png")
    print(df.to_string(index=False))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
