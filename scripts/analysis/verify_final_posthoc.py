"""Post hoc analyses of the VERIFY_FINAL evaluations, for results/2026-12-21_verify-final.

None of this was preregistered (VERIFY_FINAL/PREREGISTRATION.md covers only V1's verdicts and V2's McNemar decision).

  retry   Do retries move the gripper toward the green bridge? Every failed episode with >= 2 empty closes in
          V1-R53, V1-R64, V2-R42, V2-E2t2. Each empty close is estimated from wrist.mp4 with e3/miss_offsets.py's
          method, through scripts/analysis/r42_miss_estimate.estimate (unchanged; refit on
          e3/miss_offsets_validation.csv, hand yaw = median of Cloud's green-targeted empty closes;
          that file is not in the repository: regenerate it with e3/miss_offsets.py --cloud-wrist).
  rerun   Same model, run twice: V1-R64 (ours) vs Cloud's R64 FT5K seed 42, paired by the three block starts and
          lighting (0.1 mm / 1, as 12/19); set next to 12/19's two R42 runs (results/2026-12-19_failure-data-gap).
  tables  V1 with Wilson 95% intervals (+ Cloud's FT5K / FT10K seed 42), V2 R42 vs E2t2 recomputed from the
          JSONLs, and the post hoc pairings R42 vs R53 and E2t2 vs R53 (R53 = Cloud's evaluation-48.jsonl).

Usage (repo root):
  uv run python scripts/analysis/verify_final_posthoc.py all \
      --ella outputs/verify-final/ella-eval --cloud-r64 outputs/verify-final/r64-5132382 \
      --r53 outputs/verify-final/r53-18426f0 --out results/2026-12-21_verify-final
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import r42_miss_estimate as rme  # noqa: E402  (imports e3/miss_offsets.py as rme.mo)

mo = rme.mo
GROUPS = {  # label -> (VERIFY_FINAL name, model, has re-grasp training)
    "V1-R53": ("V1-R53-50k-seed42-48", "R53 50K", False),
    "V1-R64": ("V1-R64-ft5k-seed42-48", "R64 FT5K", True),
    "V2-R42": ("V2-R42-50k-fixed48", "R42 50K", False),
    "V2-E2t2": ("V2-E2t2-50k-fixed48", "E2t2 50K", False),
}
B3 = ("green_block", "blue_block", "red_block")
POS_TOL_MM, LIGHT_TOL = 0.1, 1.0
LIFT_M = 0.02          # lift rule of the preregistration (z above the first sample)
GREEN_NEAR_MM = 60.0   # e3/miss_offsets.py: an empty close is green-targeted when |dxy| < 60 mm
CAL_DZ_MM = 60.0       # the 7-8 mm error was measured on Cloud frames with dz < 60 mm (r42_miss_estimate)


# --------------------------------------------------------------------------------------------- helpers
def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def binom_two_sided(b: int, c: int) -> float:
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def read_eps(path: Path) -> list[dict]:
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return [r for r in rows if r.get("type", "episode") == "episode"]


def start_of(r: dict) -> dict:
    f = r["factors"]
    return {"pos": {b: f["object_position"][b] for b in B3}, "light": f["lighting"]["rect_light"]}


def start_diff(x: dict, y: dict) -> tuple[float, float]:
    mm = max(abs(x["pos"][b][i] - y["pos"][b][i]) for b in B3 for i in range(3)) * 1000
    li = max(abs(x["light"][i] - y["light"][i]) for i in range(2))
    return mm, li


def pair_by_start(a: list[dict], b: list[dict]) -> tuple[list[tuple[dict, dict, float, float]], list, list]:
    """One-to-one pairing by starts (tolerances as 12/19); returns pairs, unpaired a, unpaired b."""
    used, pairs = set(), []
    for x in a:
        best = None
        for j, y in enumerate(b):
            if j in used:
                continue
            mm, li = start_diff(start_of(x), start_of(y))
            if mm <= POS_TOL_MM and li <= LIGHT_TOL and (best is None or mm < best[1]):
                best = (j, mm, li)
        if best is not None:
            used.add(best[0])
            pairs.append((x, b[best[0]], best[1], best[2]))
    pa = {id(p[0]) for p in pairs}
    return pairs, [x for x in a if id(x) not in pa], [y for j, y in enumerate(b) if j not in used]


def scene_id(r: dict) -> str:
    seed, slot = (r["seed"], r["episode"]) if "batch" in r else (r["seed"], r["slot"])
    return f"batch-{seed - 532900:02d}-{slot + 1}"


# --------------------------------------------------------------------------------------------- retry
VIEW_PX = 400          # a block counts as "in view" with at least this many pixels (640 x 480 frame)


def wrist_sees(img) -> dict:
    """Pixels of each block colour and of the dark storage box in a wrist frame, above the gripper strip."""
    import cv2
    hsv = cv2.cvtColor(img[:420], cv2.COLOR_BGR2HSV)
    h, s_, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    px = {"green": int(((h >= 38) & (h < 95) & (s_ >= 80) & (v >= 65)).sum()),     # e3 green_mask thresholds
          "blue": int(((h >= 105) & (h < 140) & (s_ >= 80) & (v >= 50)).sum()),
          "red": int((((h < 8) | (h >= 170)) & (s_ >= 120) & (v >= 50)).sum()),
          "box": int(((v < 90) & (s_ < 60)).sum())}
    seen = [k for k in ("green", "blue", "red") if px[k] >= VIEW_PX] + (["box"] if px["box"] >= 0.05 * h.size else [])
    return {"wrist_sees": "+".join(seen) if seen else "table only", **{f"px_{k}": v for k, v in px.items()}}


def lifted_before(bp: dict, block: str, t: float) -> bool:
    s = bp["samples"]
    z0 = s[0]["box_frame_m"][block][2]
    return any(x["box_frame_m"][block][2] - z0 > LIFT_M for x in s if x["sim_seconds"] < t)


def lifted_after(bp: dict, block: str, t: float) -> bool:
    s = bp["samples"] + [bp["final_pre_reset"]]
    z0 = bp["samples"][0]["box_frame_m"][block][2]
    return any(x["box_frame_m"][block][2] - z0 > LIFT_M for x in s if x["sim_seconds"] > t)


def cmd_retry(a) -> dict:
    val = pd.read_csv(ROOT / "e3/miss_offsets_validation.csv")
    est = mo.WristEstimator().fit(val)
    prev = pd.read_csv(ROOT / "e3/miss_offsets.csv")
    yaw = float(np.median(prev[(prev.source == "cloud") & prev.green_targeted.astype(bool)].hand_yaw_deg))
    yaw_gap = np.abs((val.yaw_deg - yaw + 180) % 360 - 180)
    near = val[(yaw_gap < 25) & (val.true_dz_mm < CAL_DZ_MM)]
    err = {ax: {"bias_mm": float(near[f"err_{ax}_mm"].mean()), "mae_mm": float(near[f"err_{ax}_mm"].abs().mean())}
           for ax in ("dx", "dy", "dz")}

    closes, episodes, context = [], [], {}
    for label, (name, model, regrasp) in GROUPS.items():
        diag = a.ella / "VERIFY_FINAL" / f"{name}-diag"
        videos = a.ella / "eval-videos" / f"{name}-diag"
        gep = pd.read_csv(diag / "gripper/gripper_episodes.csv")
        ev = pd.read_csv(diag / "gripper/gripper_events.csv")
        ts = pd.read_csv(diag / "gripper/gripper_timeseries.csv")

        # context over all 48 episodes: first close empty (missed green) and green lifted later
        first = ev.sort_values("t_close").groupby("episode").first()
        miss = [ep for ep, r in first.iterrows() if r.outcome == "empty"]
        rec_eps = [ep for ep in miss if lifted_after(json.loads((diag / ep / "block-positions.json").read_text()),
                                                     "green_block", float(first.loc[ep].t_close))]
        st = gep.set_index("episode").status
        context[label] = {"episodes": int(len(gep)), "successes": int((gep.status == "succeeded").sum()),
                          "first_close_empty": len(miss), "first_close_empty_episodes": miss,
                          "first_close_empty_then_green_lifted": len(rec_eps), "recovered_episodes": rec_eps,
                          "recovered_and_succeeded": int(sum(st[e] == "succeeded" for e in rec_eps)),
                          "failed": int((gep.status != "succeeded").sum()),
                          "failed_with_2plus_empty": int(((gep.status != "succeeded") & (gep.n_empty >= 2)).sum())}

        sel = gep[(gep.status != "succeeded") & (gep.n_empty >= 2)]
        for _, g in sel.iterrows():
            ep = g.episode
            bp = json.loads((diag / ep / "block-positions.json").read_text())
            rows = rme.estimate(videos, ev, ts, ep, est, yaw, first_only=False)
            e_ep = ev[ev.episode == ep].sort_values("t_close").reset_index(drop=True)
            k_empty, empties = 0, []
            for r in rows:
                e = e_ep.iloc[r["close_index"]]
                r.update(group=label, model=model, t_close_s=float(e.t_close), block=e.block if isinstance(e.block, str) else "")
                r["green_lifted_before"] = lifted_before(bp, "green_block", float(e.t_close))
                if r["outcome"] == "empty":
                    k_empty += 1
                    r["empty_index"] = k_empty
                    img = mo.read_frame(str(videos / ep / "wrist.mp4"), int(r["frame"]))
                    r.update(wrist_sees(img))
                    has = "dx_mm" in r
                    r["above_cal_range"] = bool(has and r["dz_mm"] > CAL_DZ_MM)
                    r["green_targeted"] = bool(has and not r["green_lifted_before"] and r["dxy_mm"] < GREEN_NEAR_MM)
                    r["kind"] = ("green, estimated" if r["green_targeted"]
                                 else "green already lifted" if r["green_lifted_before"]
                                 else "green cut by image border" if r.get("green_clipped")
                                 else "green not in view" if not has
                                 else "green in view but > 60 mm")
                    empties.append(r)
                closes.append(r)
            ge = [r for r in empties if r["green_targeted"]]
            later = empties[1:]
            rec = {"group": label, "model": model, "episode": ep, "n_close": int(g.n_close), "n_empty": int(g.n_empty),
                   "blocks_lifted": g.blocks_lifted if isinstance(g.blocks_lifted, str) else "",
                   "close_outcomes": g.close_outcomes,
                   "first_empty_t_s": empties[0]["t_close_s"], "first_empty_kind": empties[0]["kind"],
                   "first_dx_mm": empties[0].get("dx_mm") if empties[0]["green_targeted"] else None,
                   "first_dy_mm": empties[0].get("dy_mm") if empties[0]["green_targeted"] else None,
                   "first_dxy_mm": empties[0].get("dxy_mm") if empties[0]["green_targeted"] else None,
                   "first_above_cal_range": empties[0]["above_cal_range"],
                   "later_empty": len(later),
                   "later_empty_t_s": ";".join(f"{r['t_close_s']:g}" for r in later),
                   "later_green_estimated": sum(r["green_targeted"] for r in later),
                   "later_green_in_view": sum(r["px_green"] >= VIEW_PX for r in later),
                   "later_wrist_sees": ";".join(r["wrist_sees"] for r in later),
                   "later_kinds": ";".join(r["kind"] for r in later),
                   "green_lifted_in_episode": lifted_after(bp, "green_block", 0.0)}
            if len(ge) >= 2:
                rec["last_dxy_mm"] = ge[-1]["dxy_mm"]
                rec["closer_last_vs_first_mm"] = ge[0]["dxy_mm"] - ge[-1]["dxy_mm"]   # > 0 = last is closer
            episodes.append(rec)

    cdf = pd.DataFrame(closes)
    edf = pd.DataFrame(episodes)
    cols = ["group", "model", "episode", "close_index", "empty_index", "outcome", "block", "t_close_s", "t_shut_s", "frame",
            "green_lifted_before", "wrist_sees", "px_green", "px_blue", "px_red", "px_box", "green_visible", "green_clipped",
            "dx_mm", "dy_mm", "dz_mm", "dxy_mm", "above_cal_range", "green_targeted", "kind"]
    cdf = cdf[[c for c in cols if c in cdf.columns]]
    for d in (cdf, edf):
        num = d.select_dtypes("number").columns
        d[num] = d[num].round(2)
    cdf.to_csv(a.out / "retry_closes.csv", index=False)
    edf.to_csv(a.out / "retry_episodes.csv", index=False)

    by = {}
    for label, (name, model, regrasp) in GROUPS.items():
        e = edf[edf.group == label]
        c = cdf[(cdf.group == label) & (cdf.outcome == "empty")]
        first = e[e.first_empty_kind == "green, estimated"]
        later = c[c.empty_index > 1]
        by[label] = {
            "model": model, "regrasp_training": regrasp, "episodes": int(len(e)),
            "empty_closes": int(len(c)), "first_empty_green_estimated": int(len(first)),
            "first_dxy_mm": [float(x) for x in first.first_dxy_mm],
            "first_dxy_median_mm": float(first.first_dxy_mm.median()) if len(first) else None,
            "first_above_cal_range": int(first.first_above_cal_range.sum()) if len(first) else 0,
            "later_empty_closes": int(len(later)),
            "later_green_estimated": int(later.green_targeted.sum()),
            "later_green_in_view": int((later.px_green >= VIEW_PX).sum()),
            "later_by_kind": {k: int(v) for k, v in later.kind.value_counts().items()},
            "later_by_wrist_view": {k: int(v) for k, v in later.wrist_sees.value_counts().items()},
            "later_close_times_s": sorted(float(x) for x in later.t_close_s),
            "episodes_with_two_green_estimates": int(e.closer_last_vs_first_mm.notna().sum()) if "closer_last_vs_first_mm" in e else 0,
            "episodes_green_lifted_first_try": int((e.first_empty_kind == "green already lifted").sum()),
        }
    sheet(a, cdf)
    return {"assumed_hand_yaw_deg": yaw, "error_miss_like_cloud_frames": err, "miss_like_frames": int(len(near)),
            "rules": {"green_estimated": f"green not lifted before t_close (block-positions, > {LIFT_M * 100:.0f} cm), green "
                                         f"silhouette in view and not cut by the border, |dxy| < {GREEN_NEAR_MM:.0f} mm",
                      "above_cal_range": f"dz > {CAL_DZ_MM:.0f} mm",
                      "in_view": f">= {VIEW_PX} px of the colour above the gripper strip (rows 0-419); box: >= 5% dark grey px"},
            "by_group": by, "context_all_episodes": context}


def sheet(a, cdf: pd.DataFrame) -> None:
    """Wrist frame at every empty close of the selected episodes, one row per episode."""
    import cv2
    rows = []
    for (g, ep), d in cdf[cdf.outcome == "empty"].groupby(["group", "episode"], sort=False):
        tiles = []
        for _, r in d.iterrows():
            img = mo.read_frame(str(a.ella / "eval-videos" / f"{GROUPS[g][0]}-diag" / ep / "wrist.mp4"), int(r.frame))
            img = cv2.resize(img, (224, 168))
            est = f"dxy {r.dxy_mm:.0f} dz {r.dz_mm:+.0f}" + (" >cal" if r.above_cal_range else "") if r.green_targeted else r.kind
            for i, txt in enumerate([f"{g} {ep.replace('episode-', 'ep')} empty#{int(r.empty_index)} t{r.t_close_s:g}", est]):
                cv2.putText(img, txt, (4, 14 + 15 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 3)
                cv2.putText(img, txt, (4, 14 + 15 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
            tiles.append(img)
        rows.append(tiles)
    w = max(len(t) for t in rows)
    blank = np.full_like(rows[0][0], 255)
    out = np.vstack([np.hstack(t + [blank] * (w - len(t))) for t in rows])
    (a.out / "figures").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.out / "figures/retry-close-frames.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 85])


# --------------------------------------------------------------------------------------------- rerun
def cmd_rerun(a) -> dict:
    ours = read_eps(a.ella / "VERIFY_FINAL/V1-R64-ft5k-seed42-48.jsonl")
    cloud = read_eps(a.cloud_r64 / "evaluations/official-seed42/r64-ft5k/rollout.jsonl")
    pairs, uo, uc = pair_by_start(ours, cloud)
    cat = {"both_succeeded": 0, "only_ours": 0, "only_cloud": 0, "both_failed": 0}
    rows = []
    for x, y, mm, li in pairs:
        sx, sy = x["status"] == "succeeded", y["status"] == "succeeded"
        k = "both_succeeded" if sx and sy else "both_failed" if not (sx or sy) else "only_ours" if sx else "only_cloud"
        cat[k] += 1
        rows.append({"ours_episode": x["episode"], "cloud_episode": y["episode"], "ours": x["status"], "cloud": y["status"],
                     "category": k, "block_max_diff_mm": round(mm, 4), "light_max_diff": round(li, 3)})
    for x in uo:
        rows.append({"ours_episode": x["episode"], "ours": x["status"], "category": "unpaired_ours"})
    for y in uc:
        rows.append({"cloud_episode": y["episode"], "cloud": y["status"], "category": "unpaired_cloud"})
    pd.DataFrame(rows).to_csv(a.out / "rerun_r64_pairs.csv", index=False)
    # nearest distance of the unpaired starts (to show they are different scenes, not near misses)
    def nearest(xs, ys):
        return [round(min(start_diff(start_of(x), start_of(y))[0] for y in ys), 1) for x in xs]
    r64 = {"pairs": len(pairs), **cat, "disagree": cat["only_ours"] + cat["only_cloud"],
           "unpaired_ours": [x["episode"] for x in uo], "unpaired_ours_status": [x["status"] for x in uo],
           "unpaired_cloud": [y["episode"] for y in uc], "unpaired_cloud_status": [y["status"] for y in uc],
           "unpaired_ours_nearest_cloud_mm": nearest(uo, cloud), "unpaired_cloud_nearest_ours_mm": nearest(uc, ours),
           "pairs_same_episode_index": sum(x["episode"] == y["episode"] for x, y, _, _ in pairs),
           "ours_successes": sum(r["status"] == "succeeded" for r in ours), "cloud_successes": sum(r["status"] == "succeeded" for r in cloud)}
    e = pd.read_csv(ROOT / "results/2026-12-19_failure-data-gap/episodes.csv")
    el, cl = e[e.run == "R42-Ella"], e[e.run == "R42-Cloud"].set_index("episode")
    cat42 = {"both_succeeded": 0, "only_ours": 0, "only_cloud": 0, "both_failed": 0}
    n42 = 0
    for _, r in el.iterrows():
        if pd.isna(r.paired_with_cloud_episode):
            continue
        n42 += 1
        sx, sy = r.status == "succeeded", cl.loc[int(r.paired_with_cloud_episode)].status == "succeeded"
        cat42["both_succeeded" if sx and sy else "both_failed" if not (sx or sy) else "only_ours" if sx else "only_cloud"] += 1
    r42 = {"pairs": n42, **cat42, "disagree": cat42["only_ours"] + cat42["only_cloud"], "source": "results/2026-12-19_failure-data-gap/episodes.csv"}
    pooled_n, pooled_d = r64["pairs"] + r42["pairs"], r64["disagree"] + r42["disagree"]
    return {"R64_FT5K": r64, "R42_50K": r42,
            "pooled": {"pairs": pooled_n, "disagree": pooled_d, "rate": pooled_d / pooled_n,
                       "wilson95": wilson(pooled_d, pooled_n)},
            "per_model_rate": {"R64_FT5K": r64["disagree"] / r64["pairs"], "R42_50K": r42["disagree"] / r42["pairs"]}}


# --------------------------------------------------------------------------------------------- tables
def cmd_tables(a) -> dict:
    V = a.ella / "VERIFY_FINAL"
    res = json.loads((V / "verify_final_result.json").read_text())
    v1 = {}
    for label, path, src in [("R53 50K (V1-R53, ours)", V / "V1-R53-50k-seed42-48.jsonl", "ours"),
                             ("R64 FT5K (V1-R64, ours)", V / "V1-R64-ft5k-seed42-48.jsonl", "ours"),
                             ("R64 FT5K (Cloud)", a.cloud_r64 / "evaluations/official-seed42/r64-ft5k/rollout.jsonl", "cloud"),
                             ("R64 FT10K (Cloud)", a.cloud_r64 / "evaluations/official-seed42/r64-ft10k/rollout.jsonl", "cloud")]:
        eps = read_eps(path)
        k = sum(r["status"] == "succeeded" for r in eps)
        lo, hi = wilson(k, len(eps))
        v1[label] = {"successes": k, "episodes": len(eps), "rate": k / len(eps), "wilson95": [lo, hi], "source": src,
                     "failed_episodes": [r["episode"] for r in eps if r["status"] != "succeeded"]}
    for lab, key in (("R53 50K (V1-R53, ours)", "R53"), ("R64 FT5K (V1-R64, ours)", "R64")):
        assert v1[lab]["successes"] == res["V1"][key]["successes"], lab
        v1[lab]["reported"] = res["V1"][key]["reported"]
        v1[lab]["reported_source"] = res["V1"][key]["reported_source"]
        v1[lab]["difference"] = res["V1"][key]["difference"]
        v1[lab]["verdict"] = res["V1"][key]["verdict"]
        r = res["V1"][key]["reported"]
        v1[lab]["reported_wilson95"] = list(wilson(r, 48))

    r42 = {scene_id(r): r for r in read_eps(V / "V2-R42-50k-fixed48.jsonl")}
    e2 = {scene_id(r): r for r in read_eps(V / "V2-E2t2-50k-fixed48.jsonl")}
    r53 = {scene_id(r): r for r in read_eps(a.r53 / "evaluation-48.jsonl")}

    def paired(x: dict, y: dict, nx: str, ny: str) -> dict:
        t = {"both": 0, f"only_{nx}": 0, f"only_{ny}": 0, "neither": 0}
        only_x, only_y, excl = [], [], []
        for s in sorted(x):
            mm, li = start_diff(start_of(x[s]), start_of(y[s]))
            if mm > POS_TOL_MM or li > LIGHT_TOL:
                excl.append(s)
                continue
            sx, sy = x[s]["status"] == "succeeded", y[s]["status"] == "succeeded"
            if sx and sy:
                t["both"] += 1
            elif sx:
                t[f"only_{nx}"] += 1; only_x.append(s)
            elif sy:
                t[f"only_{ny}"] += 1; only_y.append(s)
            else:
                t["neither"] += 1
        n = sum(t.values())
        return {"paired": n, "excluded": excl, **t, f"{nx}_successes": t["both"] + t[f"only_{nx}"],
                f"{ny}_successes": t["both"] + t[f"only_{ny}"], f"only_{nx}_scenes": only_x, f"only_{ny}_scenes": only_y,
                "mcnemar_exact_p": binom_two_sided(len(only_x), len(only_y))}

    v2 = paired(r42, e2, "R42", "E2t2")
    assert v2["only_E2t2_scenes"] == res["V2"]["b_only_E2t2"] and v2["only_R42_scenes"] == res["V2"]["c_only_R42"]
    v2["b_minus_c"] = v2["only_E2t2"] - v2["only_R42"]
    v2["decision_preregistered"] = res["V2"]["decision"]
    v2["recovery"] = res["V2"]["recovery"]
    v2["E2t2_success_among_R42_failed"] = res["V2"]["E2t2_success_among_R42_failed"]
    for k, (lo, hi) in (("R42", wilson(v2["R42_successes"], 48)), ("E2t2", wilson(v2["E2t2_successes"], 48)),
                        ("R53_cloud", wilson(sum(r["status"] == "succeeded" for r in r53.values()), 48))):
        v2[f"{k}_wilson95"] = [lo, hi]
    v2["R53_cloud_successes"] = sum(r["status"] == "succeeded" for r in r53.values())
    post = {"R42_vs_R53": paired(r42, r53, "R42", "R53"), "E2t2_vs_R53": paired(e2, r53, "E2t2", "R53")}
    rows = []
    for s in sorted(r42):
        rows.append({"scene": s, "R42": r42[s]["status"], "E2t2": e2[s]["status"], "R53_cloud": r53[s]["status"]})
    pd.DataFrame(rows).to_csv(a.out / "v2_scenes.csv", index=False)
    return {"V1": v1, "V2": v2, "post_hoc_vs_R53": post,
            "starts_check": res["starts_check"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["retry", "rerun", "tables", "all"])
    ap.add_argument("--ella", type=Path, required=True, help="local copy of toy-blocks-ella-eval (VERIFY_FINAL/, eval-videos/)")
    ap.add_argument("--cloud-r64", type=Path, required=True, help="local copy of the R64 data repo @ 5132382 (evaluations/)")
    ap.add_argument("--r53", type=Path, required=True, help="dir with R53's evaluation-48.jsonl @ 18426f0")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "summary.json"
    summ = json.loads(path.read_text()) if path.exists() else {}
    summ["post_hoc_note"] = "retry, rerun and post_hoc_vs_R53 are post hoc (not in VERIFY_FINAL/PREREGISTRATION.md)"
    if a.cmd in ("tables", "all"):
        summ["tables"] = cmd_tables(a)
    if a.cmd in ("rerun", "all"):
        summ["rerun"] = cmd_rerun(a)
    if a.cmd in ("retry", "all"):
        summ["retry"] = cmd_retry(a)
    path.write_text(json.dumps(summ, indent=1, default=float) + "\n")
    print(json.dumps({k: v for k, v in summ.items() if k != "tables"}, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
