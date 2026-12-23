#!/usr/bin/env python3
"""Verify Cloud's bounded-yaw (+/-25 deg) first-grasp demonstrations.

  toy-blocks-yaw25-firstgrasp-8-20261222           (8 demos, used by R65)
  toy-blocks-yaw25-midrange-firstgrasp-12-20261222 (12 demos, planned for R66)

The datasets record joints, actions and images only; object poses are not stored. Their angles come from
provenance/dataset-audit.json (yaw_deg per episode) and provenance/scene-design.json (design targets, positions,
lighting). This script checks:

  checksums   SHA256SUMS.json and dataset-audit.json files_sha256 against the local files and the Hub LFS sha256
  integrity   episodes, frames (data, meta/episodes, info.json, dataset-audit.json, video frame counts), index and
              timestamp continuity, non-finite values in data and stats
  first grasp exactly three gripper closes in the order green, blue, red; none empty; each a stable lift (TCP rises
              >= 20 mm with the fingers steady); close frames equal dataset-audit.json first_close_frame
  angles      recorded yaw (audit) vs design; an independent measurement from the robot: the scripted expert aims the
              gripper with the block's simulator orientation, so the gripper yaw at the close (forward kinematics)
              gives the block yaw up to a constant. The constant is calibrated on the 72 earlier demos, which have
              measured quaternions (green: max deviation 0.34 deg). In these demos the gripper yaw at the blue and red
              closes does not follow the recorded yaw, so blue and red are reported from the audit and checked only
              through the grasp position
  positions   TCP at each close vs the design position (official reset centre + design offset), with the grasp point
              in the block frame calibrated on the same 72 demos (green, red). The blue cylinder lies on its side and is
              grasped at a point that varies along it, so its start is not checked this way
  coverage    yaw per colour in 10-degree bins, sign combinations, lighting
  overlap     nearest scene between the two datasets; `train_scenes.json` is written for the later check of the
              evaluation scenes (e2/yaw25_eval/yaw25_tools.py overlap)

Usage:
  uv run --no-sync python -I scripts/analysis/yaw25_verify.py --ds8 <dir> --ds12 <dir> \
      --calib-dataset outputs/yaw72-b67355f --calib-scenes results/2026-12-22_yaw72-verify/raw/dataset \
      --out results/2026-12-22_yaw25-verify
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import yaw72_verify as Y  # noqa: E402
from vision_check import DH_A, DH_ALPHA, DH_D, _mdh, quat_wxyz_to_matrix, read_base_pose, tcp_in_scene  # noqa: E402

ORG = "physical-ai26-toy-blocks"
DATASETS = {"ds8": ("toy-blocks-yaw25-firstgrasp-8-20261222", "1bb653ea155f1ed9f6b5211afc76aa40bb801ce8"),
            "ds12": ("toy-blocks-yaw25-midrange-firstgrasp-12-20261222", "a39753174027d9e74b85b403e6fa671ad7090904")}
COLORS = ("green", "blue", "red")
NAMES = {"green": "green_block", "blue": "blue_block", "red": "red_block"}
CENTER_MM = {"green": (3450.0, 820.0), "blue": (3330.0, 820.0), "red": (3390.0, 720.0)}  # official reset poses
FPS = 60
YAW_LIMIT = 25.0
BINS = [-25, -15, -5, 5, 15, 25]
LIGHT = ((2500.0, 8000.0), (3000.0, 6500.0))
MEASURED_TOL_DEG = 1.0      # green: grasp-measured yaw within this of the recorded yaw
POS_TOL_MM = 5.0            # TCP at the close within this of the predicted grasp point


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fold(v: float, p: float) -> float:
    return (v + p / 2) % p - p / 2


def circ_mean(v, p):
    a = np.asarray(v) / p * 2 * np.pi
    return math.atan2(np.sin(a).mean(), np.cos(a).mean()) / (2 * np.pi) * p


BASE_POS, BASE_ROT = read_base_pose()
R_BASE = quat_wxyz_to_matrix(BASE_ROT)


def gripper_yaw(q7) -> float:
    T = np.eye(4)
    for a, d, al, th in zip(DH_A, DH_D, DH_ALPHA, list(q7) + [0.0]):
        T = T @ _mdh(a, d, al, th)
    R = R_BASE @ T[:3, :3]
    return math.degrees(math.atan2(R[1, 0], R[0, 0]))


def closes(a: np.ndarray) -> list[tuple[int, int]]:
    c = a[:, 7] < 0
    st = np.where(c & ~np.r_[False, c[:-1]])[0]
    en = np.where(c & ~np.r_[c[1:], False])[0]
    return list(zip(st.tolist(), en.tolist()))


# ------------------------------------------------------------------------------------------- calibration
def calibrate(root: Path, scenes_dir: Path) -> dict:
    """Gripper-yaw offset (green, blue; mod 180) and grasp point in the block frame, from the 72 measured demos."""
    scenes, _ = Y.load_scenes(scenes_dir)
    by = {(r["shard"], r["episode_index"]): r for r in scenes}
    off, pts = {c: [] for c in COLORS}, {c: [] for c in COLORS}
    for sh in Y.SHARDS:
        t = Y.read_shard(root / sh)
        for ep, g in t.groupby("episode_index"):
            r = by[(sh, int(ep))]
            a, s = np.stack(g["action"].to_numpy()), np.stack(g["observation.state"].to_numpy())
            for k, (s0, _) in enumerate(closes(a)[:3]):
                c = COLORS[k]
                yaw = r[f"{c}_yaw_q"]
                off[c].append(fold(gripper_yaw(s[s0, :7]) - yaw, 180.0))
                tcp = tcp_in_scene(s[s0, :7], BASE_POS, BASE_ROT) * 1000.0
                dx, dy = tcp[0] - r[f"{c}_x"] * 1000, tcp[1] - r[f"{c}_y"] * 1000
                y = math.radians(yaw)
                pts[c].append((math.cos(y) * dx + math.sin(y) * dy, -math.sin(y) * dx + math.cos(y) * dy))
    out = {}
    for c in COLORS:
        m = circ_mean(off[c], 180.0)
        dev = [abs(fold(x - m, 180.0)) for x in off[c]]
        out[c] = {"yaw_offset_deg": m, "yaw_max_dev_deg": max(dev), "yaw_sd_deg": float(np.std(dev)),
                  "grasp_point_block_frame_mm": np.median(np.array(pts[c]), axis=0).tolist(), "n": len(off[c])}
    return out


# ------------------------------------------------------------------------------------------- one dataset
def check_checksums(key: str, root: Path) -> dict:
    from huggingface_hub import HfApi
    repo, rev = DATASETS[key]
    listed = json.loads((root / "SHA256SUMS.json").read_text())
    audit = json.loads((root / "provenance/dataset-audit.json").read_text()).get("files_sha256", {})
    api = HfApi()
    files = api.list_repo_files(f"{ORG}/{repo}", repo_type="dataset", revision=rev)
    info = {p.path: p for p in api.get_paths_info(f"{ORG}/{repo}", files, repo_type="dataset", revision=rev)}
    rows = []
    for p in sorted(set(listed) | set(audit)):
        loc = sha256(root / p) if (root / p).is_file() else None
        lfs = info[p].lfs.sha256 if p in info and info[p].lfs else None
        rows.append({"path": p, "local_sha256": loc, "sums_json": listed.get(p), "audit": audit.get(p), "hub_lfs": lfs,
                     "ok": loc is not None and all(v in (None, loc) for v in (listed.get(p), audit.get(p), lfs))
                     and listed.get(p) is not None})
    return {"repo": repo, "revision": rev, "repo_files": len(files), "listed": len(listed),
            "listed_in_audit_differs": sorted(p for p in set(listed) & set(audit) if listed[p] != audit[p]),
            "not_listed": sorted(set(files) - set(listed)), "ok": sum(r["ok"] for r in rows), "of": len(rows), "files": rows}


def video_frames(path: Path) -> int | None:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                        "stream=nb_read_packets", "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    return int(r.stdout.strip()) if r.returncode == 0 and r.stdout.strip().isdigit() else None


def check_integrity(root: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    info = json.loads((root / "meta/info.json").read_text())
    t = pd.concat([pd.read_parquet(p) for p in sorted((root / "data").glob("**/*.parquet"))])
    t = t.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)
    me = pd.read_parquet(sorted((root / "meta/episodes").glob("**/*.parquet"))[0])
    audit = json.loads((root / "provenance/dataset-audit.json").read_text())
    a, s = np.stack(t["action"].to_numpy()), np.stack(t["observation.state"].to_numpy())
    lens = t.groupby("episode_index").size()
    fi = t.groupby("episode_index")["frame_index"]
    stats = json.loads((root / "meta/stats.json").read_text())

    def finite(x):
        if isinstance(x, dict):
            return all(finite(v) for v in x.values())
        if isinstance(x, list):
            return all(finite(v) for v in x)
        return not isinstance(x, float) or math.isfinite(x)
    me_ok = all(int(m["length"]) == int(lens[m["episode_index"]]) and int(m["dataset_to_index"]) - int(m["dataset_from_index"]) == int(m["length"])
                for _, m in me.iterrows())
    vids = {}
    for cam in ("front", "wrist"):
        f0, f1 = me[f"videos/observation.images.{cam}/from_timestamp"], me[f"videos/observation.images.{cam}/to_timestamp"]
        vids[cam] = {"meta_length_error_frames": float(np.abs((f1 - f0) * FPS - me["length"]).max()),
                     "meta_contiguous": bool(np.allclose(f0.to_numpy()[1:], f1.to_numpy()[:-1])),
                     "mp4_frames": video_frames(root / f"videos/observation.images.{cam}/chunk-000/file-000.mp4")}
    arec = {r["episode_index"]: r for r in audit["records"]}
    out = {"info_episodes_frames": [info["total_episodes"], info["total_frames"]],
           "data_episodes_frames": [int(t["episode_index"].nunique()), len(t)],
           "audit_episodes_frames": [audit["episodes"], audit["frames"]],
           "audit_frames_per_episode_match": all(arec[int(e)]["frames"] == int(n) for e, n in lens.items()),
           "episode_index_values_ok": sorted(int(v) for v in t["episode_index"].unique()) == list(range(info["total_episodes"])),
           "index_is_0_to_n": bool((np.sort(t["index"].to_numpy()) == np.arange(len(t))).all()),
           "frame_index_contiguous": bool(((fi.transform("min") == 0) & (fi.transform("max") == fi.transform("size") - 1)).all()
                                          and not t.duplicated(["episode_index", "frame_index"]).any()),
           "max_timestamp_error_s": float(np.abs(t["timestamp"].to_numpy() - t["frame_index"].to_numpy() / FPS).max()),
           "task_index_values": sorted(set(int(v) for v in t["task_index"])),
           "nonfinite_action_state": int((~np.isfinite(a)).sum() + (~np.isfinite(s)).sum()),
           "stats_finite": finite(stats), "meta_episodes_match_data": bool(me_ok), "videos": vids,
           "fps": info["fps"], "gripper_cmd_values": sorted(set(float(v) for v in np.round(a[:, 7], 4)))}
    out["frames_consistent"] = (out["info_episodes_frames"] == out["data_episodes_frames"] == out["audit_episodes_frames"]
                                and out["audit_frames_per_episode_match"]
                                and all(v["mp4_frames"] == len(t) for v in vids.values()))
    return out, t, me


def episode_rows(key: str, root: Path, t: pd.DataFrame, cal: dict) -> list[dict]:
    audit = {r["episode_index"]: r for r in json.loads((root / "provenance/dataset-audit.json").read_text())["records"]}
    design = {d["id"]: d for d in json.loads((root / "provenance/scene-design.json").read_text())["train"]}
    rows = []
    for ep, g in t.groupby("episode_index"):
        ar = audit[int(ep)]
        d = design[ar["scene_id"]]
        a, s = np.stack(g["action"].to_numpy()), np.stack(g["observation.state"].to_numpy())
        w = (s[:, 7] + s[:, 8]) * 1000.0
        cl = closes(a)
        row = {"dataset": key, "scene_id": ar["scene_id"], "episode_index": int(ep), "frames": len(g), "n_close": len(cl),
               "intensity": d["stage_light_intensity"], "color_temperature": d["color_temperature_k"],
               "focus_color": d.get("focus_color"), "target_yaw_deg": d.get("target_yaw_deg")}
        ok = len(cl) == 3
        for k, c in enumerate(COLORS):
            yaw_rec = float(ar["yaw_deg"][k])
            b = d["blocks"][c]
            xy = (CENTER_MM[c][0] + b["x_offset_mm"], CENTER_MM[c][1] + b["y_offset_mm"])
            row.update({f"{c}_yaw_recorded": round(yaw_rec, 3), f"{c}_yaw_design": b["yaw_offset_deg"],
                        f"{c}_recorded_equals_design": abs(yaw_rec - b["yaw_offset_deg"]) < 1e-6,
                        f"{c}_x_mm": round(xy[0], 2), f"{c}_y_mm": round(xy[1], 2)})
            if k >= len(cl):
                continue
            s0, e0 = cl[k]
            ww = w[s0:e0 + 1]
            dw = np.abs(np.diff(ww))
            settle = next((i for i in range(len(dw)) if (dw[i:] < 0.2).all()), len(ww) - 1)
            held = ww[settle:]
            tcp = np.array([tcp_in_scene(q, BASE_POS, BASE_ROT) for q in s[s0:e0 + 1, :7]]) * 1000.0
            rise = float(tcp[settle:, 2].max() - tcp[settle, 2])
            slip = float(np.abs(held - held[0]).max())
            empty = bool(ww.min() < Y.SHUT_MM)
            stable = bool(not empty and rise >= Y.LIFT_MM and slip <= Y.HOLD_SLIP_MM)
            gy = gripper_yaw(s[s0, :7])
            meas = fold(gy - cal[c]["yaw_offset_deg"], 180.0) if c == "green" else None
            y = math.radians(meas if c == "green" else yaw_rec)
            bx, by = cal[c]["grasp_point_block_frame_mm"]
            px, py = xy[0] + math.cos(y) * bx - math.sin(y) * by, xy[1] + math.sin(y) * bx + math.cos(y) * by
            pos_err = math.hypot(tcp[0, 0] - px, tcp[0, 1] - py)
            if c != "blue":   # start position measured from the grasp: TCP minus the calibrated grasp point
                row[f"{c}_x_mm_grasp"] = round(tcp[0, 0] - (math.cos(y) * bx - math.sin(y) * by), 2)
                row[f"{c}_y_mm_grasp"] = round(tcp[0, 1] - (math.sin(y) * bx + math.cos(y) * by), 2)
            row.update({f"{c}_close_frame": s0, f"{c}_audit_close_frame": ar["first_close_frame"][NAMES[c]],
                        f"{c}_empty": empty, f"{c}_stable_lift": stable, f"{c}_hold_w_mm": round(float(np.median(held)), 1),
                        f"{c}_tcp_rise_mm": round(rise, 1), f"{c}_slip_mm": round(slip, 2),
                        f"{c}_gripper_yaw_deg": round(gy, 2),
                        f"{c}_yaw_grasp_measured": None if meas is None else round(meas, 2),
                        f"{c}_measured_minus_recorded": None if meas is None else round(fold(meas - yaw_rec, 180.0), 2),
                        f"{c}_tcp_to_grasp_point_mm": round(pos_err, 2)})
            ok &= stable and s0 == ar["first_close_frame"][NAMES[c]]
        row["first_grasp_all_three"] = bool(ok)
        row["signs"] = "".join("+" if row[f"{c}_yaw_recorded"] > 0 else "-" for c in COLORS)
        rows.append(row)
    return rows


def scene_list(rows: list[dict]) -> list[dict]:
    return [{"scene_id": r["scene_id"], "dataset": r["dataset"], "light": [r["intensity"], r["color_temperature"]],
             **{c: {"xy_mm": [r[f"{c}_x_mm_grasp"], r[f"{c}_y_mm_grasp"]] if c != "blue" else [r[f"{c}_x_mm"], r[f"{c}_y_mm"]],
                    "yaw_deg": r[f"{c}_yaw_grasp_measured"] if r.get(f"{c}_yaw_grasp_measured") is not None else r[f"{c}_yaw_recorded"]}
                for c in COLORS}} for r in rows]


def nearest(src: list[dict], ref: list[dict]) -> list[dict]:
    out = []
    for a in src:
        best = None
        for b in ref:
            xy = max(math.dist(a[c]["xy_mm"], b[c]["xy_mm"]) for c in COLORS)
            yaw = max(abs(a[c]["yaw_deg"] - b[c]["yaw_deg"]) for c in COLORS)   # no folding needed within +/-25 deg
            D = max(xy / 5.0, yaw / 10.0)
            if best is None or D < best["D"]:
                best = {"scene_id": a["scene_id"], "nearest": b["scene_id"], "D": round(D, 3), "max_xy_mm": round(xy, 2),
                        "max_dyaw_deg": round(yaw, 2), "d_intensity": a["light"][0] - b["light"][0],
                        "d_color_temperature": a["light"][1] - b["light"][1]}
        out.append(best)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ds8", required=True, type=Path)
    ap.add_argument("--ds12", required=True, type=Path)
    ap.add_argument("--calib-dataset", required=True, type=Path)
    ap.add_argument("--calib-scenes", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cal = calibrate(a.calib_dataset, a.calib_scenes)
    summary = {"calibration_72_demos": cal, "datasets": {}}
    all_rows, ck_rows = [], []
    for key, root in (("ds8", a.ds8), ("ds12", a.ds12)):
        ck = check_checksums(key, root)
        integ, t, _ = check_integrity(root)
        rows = episode_rows(key, root, t, cal)
        all_rows += rows
        ck_rows += [{"dataset": key, **r} for r in ck.pop("files")]
        df = pd.DataFrame(rows)
        cov = {}
        for c in COLORS:
            v = df[f"{c}_yaw_recorded"]
            cov[c] = {"recorded_range": [float(v.min()), float(v.max())],
                      "bins_10deg": dict(zip([f"[{BINS[i]},{BINS[i + 1]})" for i in range(5)],
                                             np.histogram(v, BINS)[0].tolist())),
                      "outside_25": int((v.abs() > YAW_LIMIT).sum()),
                      "recorded_equals_design": int(df[f"{c}_recorded_equals_design"].sum())}
            if c == "green":
                m = df[f"{c}_measured_minus_recorded"]
                cov[c]["grasp_measured_minus_recorded_max_abs"] = float(m.abs().max())
            g = df[f"{c}_gripper_yaw_deg"]
            cov[c]["gripper_yaw_at_close_range_deg"] = [float(g.min()), float(g.max())]
        summary["datasets"][key] = {
            "checksums": ck, "integrity": integ, "episodes": len(rows),
            "first_grasp_all_three": int(df.first_grasp_all_three.sum()),
            "n_close_values": sorted(df.n_close.unique().tolist()),
            "empty_closes": int(sum(df[f"{c}_empty"].sum() for c in COLORS)),
            "close_frames_equal_audit": int(sum((df[f"{c}_close_frame"] == df[f"{c}_audit_close_frame"]).sum() for c in COLORS)),
            "max_tcp_to_grasp_point_mm": {c: float(df[f"{c}_tcp_to_grasp_point_mm"].max()) for c in COLORS},
            "sign_combinations": sorted(df.signs.unique().tolist()), "coverage": cov,
            "light_in_range": bool(df.intensity.between(*LIGHT[0]).all() and df.color_temperature.between(*LIGHT[1]).all()),
            "light_values": sorted({(int(x), int(y)) for x, y in zip(df.intensity, df.color_temperature)})}
    scenes = scene_list(all_rows)
    s8 = [s for s in scenes if s["dataset"] == "ds8"]
    s12 = [s for s in scenes if s["dataset"] == "ds12"]
    near = nearest(s12, s8)
    summary["ds12_vs_ds8"] = {"min_D": min(r["D"] for r in near), "near_duplicates": [r for r in near if r["D"] <= 1]}
    pd.DataFrame(all_rows).to_csv(a.out / "episodes.csv", index=False)
    pd.DataFrame(ck_rows).to_csv(a.out / "checksums.csv", index=False)
    pd.DataFrame(near).to_csv(a.out / "nearest_ds12_vs_ds8.csv", index=False)
    (a.out / "train_scenes.json").write_text(json.dumps(
        {"note": "green and red positions measured from the grasp (TCP at the close minus the calibrated grasp point); "
                 "blue position = official reset centre + design offset (not verifiable); green yaw measured from the "
                 "gripper at the close; blue and red yaw as recorded in dataset-audit.json", "scenes": scenes}, indent=1) + "\n")
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    for key, v in summary["datasets"].items():
        i = v["integrity"]
        print(f"{key}: checksums {v['checksums']['ok']}/{v['checksums']['of']}, not listed {v['checksums']['not_listed']}; "
              f"frames consistent {i['frames_consistent']} {i['data_episodes_frames']} mp4 "
              f"{[x['mp4_frames'] for x in i['videos'].values()]}; nonfinite {i['nonfinite_action_state']}, stats finite "
              f"{i['stats_finite']}; first grasp all three {v['first_grasp_all_three']}/{v['episodes']}, closes "
              f"{v['n_close_values']}, empty {v['empty_closes']}, close frames = audit {v['close_frames_equal_audit']}/"
              f"{3 * v['episodes']}; TCP to grasp point max {v['max_tcp_to_grasp_point_mm']}; signs {v['sign_combinations']}")
        for c, cv in v["coverage"].items():
            print(f"   {c}: {cv}")
    print("calibration:", {c: {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items()} for c, v in cal.items()})
    print("ds12 vs ds8:", summary["ds12_vs_ds8"]["min_D"], summary["ds12_vs_ds8"]["near_duplicates"])


if __name__ == "__main__":
    main()
