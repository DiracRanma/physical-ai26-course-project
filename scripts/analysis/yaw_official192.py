#!/usr/bin/env python3
"""Cloud's 2026-12-22 package: official seed-42 results of the scratch-182 model, angle coverage of train72,
and overlap of the two angle test sets with train72.

Inputs (--pkg, the extracted package): official192/{010000,050000,070000,100000}.jsonl, train72-scenes.json,
stress12-observed.jsonl, planned-HO01-HO12.json, stress12-vs-train72-xy.csv.
Controls (--v1-r53, --v1-r64): VERIFY_FINAL seed-42 rollout JSONLs.

  python -I scripts/analysis/yaw_official192.py --pkg <dir> --v1-r53 <jsonl> --v1-r64 <jsonl> --out <dir>

Yaw: the world-z twist of q * conj(q0), with q0 the scene's default orientation (as in
scripts/rollout_all_yaw360.py on experiment/all-angle-first-grasp-20261221). q0 is checked against the
logged yaw of stress12. Symmetry: green (bridge) 180 deg, red (triangle) 120 deg; blue (cylinder) has no yaw.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("ay", ROOT / "e2/yaw-firstgrasp-prereg/analyze_yaw_firstgrasp.py")
ay = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ay)

BLOCKS = ("green_block", "blue_block", "red_block")
Q0 = {"green_block": (0.707, 0.0, 0.0, 0.707), "blue_block": (0.707, 0.0, 0.0, 0.707),
      "red_block": (0.26788, -0.2733, 0.65215, 0.65441)}  # toy_blocks_collection_env_cfg.py init_state.rot
SYM = {"green_block": 180.0, "red_block": 120.0}          # blue: not applicable
CENTER_MM = {"green_block": (3450.0, 820.0), "blue_block": (3330.0, 820.0), "red_block": (3390.0, 720.0)}
XY_TOL_MM, YAW_TOL_DEG = 5.0, 10.0                        # near-duplicate: every block xy <= 5 mm, green/red yaw <= 10 deg
BIN_DEG = 15.0
STEPS = ("010000", "050000", "070000", "100000")


# ------------------------------------------------------------------------------------------ helpers
def twist_z(q, q0) -> float:
    q0 = np.asarray(q0, float) / np.linalg.norm(q0)
    w, x, y, z = q
    a, b, c, d = q0
    dw = w * a + x * b + y * c + z * d
    dz = -w * d - x * c + y * b + z * a
    return (math.degrees(2 * math.atan2(dz, dw)) + 180) % 360 - 180


def fold(yaw: float, period: float) -> float:
    """Yaw modulo the symmetry period, in [-period/2, period/2)."""
    return (yaw + period / 2) % period - period / 2


def ang_diff(a: float, b: float, period: float) -> float:
    return abs(fold(a - b, period))


def fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher test on [[a, b], [c, d]] (sum of tables no more likely than the observed one)."""
    r1, r2, c1 = a + b, c + d, a + c
    n = r1 + r2

    def p(x):
        return math.comb(r1, x) * math.comb(r2, c1 - x) / math.comb(n, c1)
    p0 = p(a)
    lo, hi = max(0, c1 - r2), min(r1, c1)
    return min(1.0, sum(p(x) for x in range(lo, hi + 1) if p(x) <= p0 * (1 + 1e-9)))


def largest_gap(vals: list[float], period: float) -> float:
    s = sorted(v % period for v in vals)
    gaps = [b - a for a, b in zip(s, s[1:])] + [s[0] + period - s[-1]]
    return max(gaps)


# ------------------------------------------------------------------------------------------ scene tables
def train_table(pkg: Path) -> pd.DataFrame:
    rows = []
    for r in json.loads((pkg / "train72-scenes.json").read_text())["records"]:
        row = {"scene_id": r["scene_id"], "shard": r["shard"], "episode_index": r["episode_index"],
               "intensity": r["light"]["relative_intensity"], "color_temperature": r["light"]["color_temperature_K"]}
        for b in BLOCKS:
            o = r["initial_simulated_objects"][b]
            row[f"{b[0]}_x_mm"], row[f"{b[0]}_y_mm"] = (o["initial_world_xyz_m"][0] * 1000, o["initial_world_xyz_m"][1] * 1000)
            row[f"{b[0]}_yaw_measured"] = twist_z(o["initial_quat_wxyz"], Q0[b])
            row[f"{b[0]}_yaw_export_field"] = r["realized_target_offsets"][b]["yaw_deg"]
        rows.append(row)
    return pd.DataFrame(rows)


def stress_table(pkg: Path) -> tuple[pd.DataFrame, dict]:
    lines = [json.loads(l) for l in (pkg / "stress12-observed.jsonl").read_text().splitlines() if l.strip()]
    header = [r for r in lines if r.get("type") == "header"][0]
    rows, q0_err = [], 0.0
    for e in (r for r in lines if r.get("type") == "episode"):
        f = e["factors"]
        row = {"scene_id": f"S{e['episode']:02d}", "episode": e["episode"], "status": e["status"],
               "intensity": f["lighting"]["rect_light"][0], "color_temperature": f["lighting"]["rect_light"][1]}
        for b in BLOCKS:
            row[f"{b[0]}_x_mm"], row[f"{b[0]}_y_mm"] = f["object_position"][b][0] * 1000, f["object_position"][b][1] * 1000
            y = twist_z(f["object_quaternion_wxyz"][b], Q0[b])
            q0_err = max(q0_err, ang_diff(y, f["object_world_yaw_offset_deg"][b], 360))
            row[f"{b[0]}_yaw_measured"] = y
        rows.append(row)
    meta = {"eval_sha256": header.get("eval_sha256"), "official_eval_sha256": header.get("official_eval_sha256"),
            "seed": header.get("seed"), "num_envs": header.get("num_envs"), "task": header.get("task"),
            "max_abs_yaw_vs_logged_deg": q0_err}
    return pd.DataFrame(rows), meta


def ho_table(pkg: Path) -> pd.DataFrame:
    rows = []
    for h in json.loads((pkg / "planned-HO01-HO12.json").read_text()):
        row = {"scene_id": h["id"], "intensity": h["stage_light_intensity"], "color_temperature": h["color_temperature_k"]}
        for b in BLOCKS:
            n = h["blocks"][b.split("_")[0]]
            cx, cy = CENTER_MM[b]
            row[f"{b[0]}_x_mm"], row[f"{b[0]}_y_mm"] = cx + n["x_offset_mm"], cy + n["y_offset_mm"]
            row[f"{b[0]}_yaw_measured"] = n["yaw_offset_deg"]  # nominal only
            row[f"{b[0]}_sector_ok"] = n["yaw_sector"] == int((n["yaw_offset_deg"] + 180) // 45)
        rows.append(row)
    return pd.DataFrame(rows)


def nearest(test: pd.DataFrame, ref: pd.DataFrame, label: str) -> pd.DataFrame:
    """For each test scene: the reference scene with the smallest joint distance
    D = max(xy_green/5, xy_blue/5, xy_red/5, dyaw_green/10, dyaw_red/10) (D <= 1: near duplicate),
    and, separately, the reference scene with the smallest max-of-three xy distance (Cloud's XY screen)."""
    out = []
    for _, t in test.iterrows():
        best, best_xy = None, None
        for _, r in ref.iterrows():
            xy = {b: math.hypot(t[f"{b[0]}_x_mm"] - r[f"{b[0]}_x_mm"], t[f"{b[0]}_y_mm"] - r[f"{b[0]}_y_mm"]) for b in BLOCKS}
            dy = {b: ang_diff(t[f"{b[0]}_yaw_measured"], r[f"{b[0]}_yaw_measured"], SYM[b]) for b in SYM}
            d = max(*(v / XY_TOL_MM for v in xy.values()), *(v / YAW_TOL_DEG for v in dy.values()))
            rec = {"test": t["scene_id"], "ref_set": label, "nearest": r["scene_id"], "D": d,
                   **{f"xy_{b[0]}_mm": v for b, v in xy.items()}, **{f"dyaw_{b[0]}_deg": v for b, v in dy.items()},
                   "d_intensity": abs(t["intensity"] - r["intensity"]),
                   "d_color_temperature": abs(t["color_temperature"] - r["color_temperature"])}
            if best is None or d < best["D"]:
                best = rec
            mxy = max(xy.values())
            if best_xy is None or mxy < best_xy[1]:
                best_xy = (r["scene_id"], mxy, sum(v <= XY_TOL_MM for v in xy.values()) == 3)
        best.update(nearest_xy=best_xy[0], nearest_xy_max_mm=best_xy[1])
        best["n_ref_all_xy_within_5mm"] = sum(
            all(math.hypot(t[f"{b[0]}_x_mm"] - r[f"{b[0]}_x_mm"], t[f"{b[0]}_y_mm"] - r[f"{b[0]}_y_mm"]) <= XY_TOL_MM
                for b in BLOCKS) for _, r in ref.iterrows())
        # green alone (the first grasp): xy <= 5 mm and folded yaw <= 10 deg
        g = []
        for _, r in ref.iterrows():
            gxy = math.hypot(t["g_x_mm"] - r["g_x_mm"], t["g_y_mm"] - r["g_y_mm"])
            gy = ang_diff(t["g_yaw_measured"], r["g_yaw_measured"], SYM["green_block"])
            g.append((max(gxy / XY_TOL_MM, gy / YAW_TOL_DEG), r["scene_id"], gxy, gy))
        gb = min(g)
        best.update(green_nearest=gb[1], green_D=gb[0], green_xy_mm=gb[2], green_dyaw_deg=gb[3],
                    n_ref_green_near_duplicate=sum(x[0] <= 1 for x in g))
        out.append(best)
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pkg", required=True, type=Path)
    ap.add_argument("--v1-r53", required=True, type=Path)
    ap.add_argument("--v1-r64", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    S: dict = {}

    # 1. official seed 42, scratch-182
    runs = {f"SCRATCH-{int(s) // 1000}K": ay.Run(f"SCRATCH-{int(s) // 1000}K", {"jsonl": str((a.pkg / "official192" / f"{s}.jsonl").resolve())}, Path("/"))
            for s in STEPS}
    ctl = {"V1-R53": ay.Run("V1-R53", {"jsonl": str(a.v1_r53.resolve())}, Path("/")),
           "V1-R64": ay.Run("V1-R64", {"jsonl": str(a.v1_r64.resolve())}, Path("/"))}
    tab = []
    for k, r in {**runs, **ctl}.items():
        lo, hi = ay.wilson(r.k, r.n)
        h = r.header or {}
        tab.append({"run": k, "successes": r.k, "episodes": r.n, "rate": r.k / r.n, "wilson_lo": lo, "wilson_hi": hi,
                    "eval_sha256_official": h.get("eval_sha256") == ay.OFFICIAL_EVAL_SHA256, "seed": h.get("seed"),
                    "num_envs": h.get("num_envs"), "episode_length_s": h.get("episode_length_s")})
    pd.DataFrame(tab).to_csv(a.out / "official192_runs.csv", index=False)
    r70, r100 = runs["SCRATCH-70K"], runs["SCRATCH-100K"]
    S["fisher_70k_vs_100k"] = {"table": [[r70.k, r70.n - r70.k], [r100.k, r100.n - r100.k]],
                               "p_two_sided": fisher_two_sided(r70.k, r70.n - r70.k, r100.k, r100.n - r100.k)}
    pairs = []
    S["pairing"] = {}
    for k, r in runs.items():
        for ck, c in ctl.items():
            cmp = ay.compare(r, c)
            dec = ay.decide(cmp, ay.MIN_PAIRS)
            s = cmp.get("success") or {}
            S["pairing"][f"{k} vs {ck}"] = {"paired": cmp["paired"], "b": s.get("only_new_b"), "c": s.get("only_control_c"),
                                            "mcnemar_p": s.get("mcnemar_p"), "decision": dec["decision"],
                                            "paired_rows_new": [int(x) for x in cmp["table"]["new_row"]] if len(cmp["table"]) else []}
            if len(cmp["table"]):
                pairs.append(cmp["table"])
    pd.concat(pairs).to_csv(a.out / "official192_pairs.csv", index=False)
    S["runs"] = tab

    # 2. angle coverage of train72 (measured quaternions)
    tr = train_table(a.pkg)
    st, smeta = stress_table(a.pkg)
    ho = ho_table(a.pkg)
    S["stress12_header"] = smeta
    S["train72_export_field_vs_measured_max_deg"] = {
        b: float(max(ang_diff(x, y, 360) for x, y in zip(tr[f"{b[0]}_yaw_measured"], tr[f"{b[0]}_yaw_export_field"])))
        for b in BLOCKS}
    cov = {}
    for b, period in SYM.items():
        folded = [fold(v, period) for v in tr[f"{b[0]}_yaw_measured"]]
        tr[f"{b[0]}_yaw_folded"] = folded
        edges = np.arange(-period / 2, period / 2 + 1e-9, BIN_DEG)
        counts, _ = np.histogram(folded, bins=edges)
        cov[b] = {"period_deg": period, "bin_deg": BIN_DEG, "bins": [f"[{lo:.0f},{hi:.0f})" for lo, hi in zip(edges, edges[1:])],
                  "counts": counts.tolist(), "empty_bins": int((counts == 0).sum()), "min_count": int(counts.min()),
                  "max_count": int(counts.max()), "largest_gap_deg": largest_gap(folded, period)}
        for name, df in (("stress12", st), ("HO", ho)):
            df[f"{b[0]}_yaw_folded"] = [fold(v, period) for v in df[f"{b[0]}_yaw_measured"]]
    S["coverage"] = cov
    S["ho_sector_consistent"] = bool(ho[[f"{b[0]}_sector_ok" for b in BLOCKS]].all().all())
    tr.to_csv(a.out / "train72_angles.csv", index=False)

    # 3. overlap with train72
    ns = nearest(st, tr, "train72")
    nh = nearest(ho, tr, "train72")
    nsh = nearest(ho, st, "stress12")
    for df, name in ((ns, "stress12_vs_train72"), (nh, "HO_vs_train72_nominal"), (nsh, "HO_vs_stress12")):
        df.to_csv(a.out / f"nearest_{name}.csv", index=False)
    cloud = pd.read_csv(a.pkg / "stress12-vs-train72-xy.csv")
    chk = []
    for _, c in cloud.iterrows():
        m = ns[ns.test == f"S{int(c.stress_episode_zero_based):02d}"].iloc[0]
        chk.append({"episode": int(c.stress_episode_zero_based), "cloud_nearest": c.nearest_train_scene, "ours_nearest_xy": m.nearest_xy,
                    "cloud_max_xy_mm": c.max_of_three_xy_distances_mm, "ours_max_xy_mm": round(m.nearest_xy_max_mm, 3),
                    "cloud_candidates": int(c.train_candidates_all_three_within_5mm), "ours_candidates": int(m.n_ref_all_xy_within_5mm)})
    chk = pd.DataFrame(chk)
    chk.to_csv(a.out / "check_cloud_xy_screen.csv", index=False)
    S["cloud_xy_screen_reproduced"] = bool((chk.cloud_nearest == chk.ours_nearest_xy).all()
                                           and (abs(chk.cloud_max_xy_mm - chk.ours_max_xy_mm) < 0.01).all()
                                           and (chk.cloud_candidates == chk.ours_candidates).all())
    S["overlap"] = {name: {"min_D": float(df.D.min()), "n_D_le_1": int((df.D <= 1).sum()), "n_D_le_2": int((df.D <= 2).sum()),
                           "min_max_xy_mm": float(df.nearest_xy_max_mm.min()),
                           "n_all_xy_within_5mm_any_ref": int((df.n_ref_all_xy_within_5mm > 0).sum()),
                           "n_green_near_duplicate": int((df.green_D <= 1).sum()),
                           "green_near_duplicates": [f"{x.test}~{x.green_nearest}" for x in df.itertuples() if x.green_D <= 1]}
                    for name, df in (("stress12_vs_train72", ns), ("HO_vs_train72_nominal", nh), ("HO_vs_stress12", nsh))}
    # same light / same starts between HO and stress12
    S["HO_vs_stress12_light"] = {"min_d_intensity": float(nsh.d_intensity.min()), "min_d_color_temperature": float(nsh.d_color_temperature.min())}
    (a.out / "summary.json").write_text(json.dumps(S, indent=1, default=float) + "\n")
    print(json.dumps({k: S[k] for k in ("fisher_70k_vs_100k", "coverage", "overlap", "cloud_xy_screen_reproduced",
                                         "train72_export_field_vs_measured_max_deg", "stress12_header", "HO_vs_stress12_light",
                                         "ho_sector_consistent")}, indent=1, default=float))
    for k, v in S["pairing"].items():
        print(k, {kk: vv for kk, vv in v.items() if kk != "paired_rows_new"}, "rows", v["paired_rows_new"])


if __name__ == "__main__":
    main()
