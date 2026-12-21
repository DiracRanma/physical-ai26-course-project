#!/usr/bin/env python3
"""Verify Cloud's 72 first-grasp demonstrations (toy-blocks-firstgrasp-yaw-xy-light-72-20261221).

Reads only the non-video files of the pinned revision (README.md, SCENES.json, SHA256SUMS.txt and each
shard's meta/ and data/), plus HF LFS metadata for the 8 videos. Subcommands:

  view     build a local, verification-only LeRobot view of all 72 episodes with the
           object_position.* / lighting.rect_light columns store.py needs, filled per episode from
           SCENES.json (the shards record no object or light columns). Not uploaded.
  summary  checksums, integrity, angles, coverage, t1 duplicates, held-out leakage (if a list is
           given), first-grasp acceptance from the gripper + forward kinematics, start tilt.

Angles: yaw of q * conj(q0) about world z, q0 = the task config's default orientation of each object
(the definition used by scripts/rollout_all_yaw360.py on experiment/all-angle-first-grasp-20261221).
Residual tilt = rotation angle of conj(Rz(yaw)) * q * conj(q0), i.e. how far the start pose is from
"default pose turned about world z" (the red triangle's authored tilt is part of q0).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vision_check import read_base_pose, tcp_in_scene  # noqa: E402

REPO = "physical-ai26-toy-blocks/toy-blocks-firstgrasp-yaw-xy-light-72-20261221"
REVISION = "b67355f8e6fb5e2e50ea42e384918c7c0b90d40c"
SHARDS = ["shards/pilot", "shards/extension-1", "shards/extension-2", "shards/extension-3"]
NAMES = ["green_block", "blue_block", "red_block"]
SHORT = {"green_block": "green", "blue_block": "blue", "red_block": "red"}
# packages/simulator/src/simulator/tasks/toy_blocks_collection/toy_blocks_collection_env_cfg.py
Q0 = {"green_block": (0.707, 0.0, 0.0, 0.707), "blue_block": (0.707, 0.0, 0.0, 0.707),
      "red_block": (0.26788, -0.2733, 0.65215, 0.65441)}
SYMMETRY_DEG = {"green_block": 180.0, "red_block": 120.0, "blue_block": None}  # cylinder: not applicable
# my_specs/object_pose.ttl and my_specs/image_augmentation.ttl (= the official eval ranges)
AREA = {"green_block": (3.42, 3.48, 0.79, 0.85), "blue_block": (3.30, 3.36, 0.79, 0.85),
        "red_block": (3.36, 3.42, 0.69, 0.75)}
LIGHT = ((2500.0, 8000.0), (3000.0, 6500.0))
FPS = 60
SHUT_MM = 12.0       # scripts/analysis/gripper_common.py SHUT_M: below this the fingers met nothing
LIFT_MM = 20.0       # gripper_common LIFT_M, applied here to the TCP height while the fingers hold
HOLD_SLIP_MM = 2.0   # stable: finger opening stays within this of its value at the lift start
NEAR_GRASP_MM = 15.0  # a close "targets" the block whose typical grasp point is within this of the TCP xy
ORDER = ["green_block", "blue_block", "red_block"]  # the scripted expert's pick order
DESCENT_LOW_MM, DESCENT_REARM_MM = 25.0, 50.0  # a descent: TCP below (height at the close + 25 mm), re-armed above + 50 mm
DUP_MM, DUP_DEG, DUP_LIGHT = 5.0, 5.0, 0.05  # "nearly identical" scene thresholds (light: fraction of range)
T1_ROOTS = ["datasets/physical-ai26-toy-blocks/toy-blocks-t1-green-rows/trial",
            "datasets/physical-ai26-toy-blocks/toy-blocks-t1-green-rows/part1"]


# ---------- small helpers ----------
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def qconj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def qnorm(q):
    q = np.asarray(q, float)
    return q / np.linalg.norm(q)


def world_yaw_and_tilt(q, q0):
    """(yaw about world z in degrees in [-180, 180), residual tilt in degrees) of q relative to q0."""
    r = qmul(qnorm(q), qconj(qnorm(q0)))
    yaw = math.degrees(2 * math.atan2(r[3], r[0]))
    yaw = (yaw + 180.0) % 360.0 - 180.0
    h = math.radians(yaw) / 2
    rz = np.array([math.cos(h), 0, 0, math.sin(h)])
    res = qmul(qconj(rz), r)
    tilt = math.degrees(2 * math.acos(min(1.0, abs(res[0]))))
    return yaw, tilt


def roll_pitch(q):
    """Roll and pitch (degrees, ZYX convention) of a world quaternion."""
    w, x, y, z = qnorm(q)
    roll = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))
    return roll, pitch


def fold(yaw, period):
    """Fold an angle to (-period/2, period/2]."""
    v = (yaw + period / 2) % period - period / 2
    return period / 2 if v == -period / 2 else v


def angle_bin(v, period):
    third = period / 6  # bins: (-p/2, -p/6], (-p/6, p/6], (p/6, p/2]
    return "negative" if v <= -third else ("near 0" if v <= third else "positive")


def cell(x, y, area):
    """(column by x, row by y), each 0..2; None if outside the spec area."""
    x0, x1, y0, y1 = area
    if not (x0 <= x <= x1 and y0 <= y <= y1):
        return None
    return min(2, int((x - x0) / (x1 - x0) * 3)), min(2, int((y - y0) / (y1 - y0) * 3))


def light_cell(i, c):
    (i0, i1), (c0, c1) = LIGHT
    if not (i0 <= i <= i1 and c0 <= c <= c1):
        return None
    return min(2, int((i - i0) / (i1 - i0) * 3)), min(2, int((c - c0) / (c1 - c0) * 3))


def light_dist(a, b):
    """Max over (intensity, colour temperature) of |difference| / range width."""
    return max(abs(a[0] - b[0]) / (LIGHT[0][1] - LIGHT[0][0]), abs(a[1] - b[1]) / (LIGHT[1][1] - LIGHT[1][0]))


def ang_dist(a, b, period):
    d = abs(a - b) % period
    return min(d, period - d)


# ---------- inputs ----------
def load_scenes(root: Path) -> list[dict]:
    d = json.loads((root / "SCENES.json").read_text())
    rows = []
    for r in d["records"]:
        o = r["initial_simulated_objects"]
        row = {"scene_id": r["scene_id"], "shard": r["shard"], "episode_index": r["episode_index"],
               "labeled_frames": r["labeled_frames"], "discarded_context_frames": r["discarded_context_frames"],
               "intensity": r["light"]["relative_intensity"], "color_temperature": r["light"]["color_temperature_K"],
               "all_three_in_box": r["all_three_in_box"], "coverage_amendment": r["coverage_amendment"]}
        for n in NAMES:
            s = SHORT[n]
            xyz, q = o[n]["initial_world_xyz_m"], o[n]["initial_quat_wxyz"]
            yaw, tilt = world_yaw_and_tilt(q, Q0[n])
            roll, pitch = roll_pitch(q)
            row.update({f"{s}_x": xyz[0], f"{s}_y": xyz[1], f"{s}_z": xyz[2], f"{s}_quat": q,
                        f"{s}_yaw_q": yaw, f"{s}_tilt": tilt, f"{s}_roll": roll, f"{s}_pitch": pitch,
                        f"{s}_yaw_recorded": r["realized_target_offsets"][n]["yaw_deg"],
                        f"{s}_dx_recorded_mm": r["realized_target_offsets"][n]["x_mm"],
                        f"{s}_dy_recorded_mm": r["realized_target_offsets"][n]["y_mm"],
                        f"{s}_lift_steps": r["first_stable_lifts"][n]["post_close_lift_steps"],
                        f"{s}_tool_angle_error_deg": r["first_stable_lifts"][n]["tool_angle_error_deg"]})
            p = SYMMETRY_DEG[n]
            row[f"{s}_yaw_folded"] = fold(yaw, p) if p else None
        rows.append(row)
    return rows, {k: v for k, v in d.items() if k != "records"}


def read_shard(root: Path) -> pd.DataFrame:
    files = sorted((root / "data").glob("**/*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files]).sort_values(["episode_index", "frame_index"])


# ---------- view (for store.py) ----------
def cmd_view(args):
    src, out = Path(args.dataset), Path(args.out)
    scenes, _ = load_scenes(src)
    by = {(r["shard"], r["episode_index"]): r for r in scenes}
    tables, offset, gidx = [], 0, 0
    info = json.loads((src / SHARDS[0] / "meta/info.json").read_text())
    for sh in SHARDS:
        t = read_shard(src / sh)
        n = len(t)
        cols = {k: [] for k in [f"object_position.{x}" for x in NAMES] + ["lighting.rect_light"]}
        new_ep = np.empty(n, dtype=np.int64)
        for i, (ep, g) in enumerate(t.groupby("episode_index", sort=True)):
            r = by[(sh, int(ep))]
            new_ep[t["episode_index"].to_numpy() == ep] = gidx + i
        for ep in t["episode_index"].to_numpy():
            r = by[(sh, int(ep))]
            for x in NAMES:
                s = SHORT[x]
                cols[f"object_position.{x}"].append([r[f"{s}_x"], r[f"{s}_y"], r[f"{s}_z"]])
            cols["lighting.rect_light"].append([r["intensity"], r["color_temperature"]])
        gidx += t["episode_index"].nunique()
        t = t.assign(episode_index=new_ep, index=np.arange(offset, offset + n))
        offset += n
        tb = pa.Table.from_pandas(t.reset_index(drop=True), preserve_index=False)
        for k, v in cols.items():
            tb = tb.append_column(k, pa.array(v, type=pa.list_(pa.float32())))
        tables.append(tb)
    out.mkdir(parents=True, exist_ok=True)
    (out / "data/chunk-000").mkdir(parents=True, exist_ok=True)
    (out / "meta").mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.concat_tables(tables), out / "data/chunk-000/file-000.parquet")
    (out / "meta/tasks.parquet").write_bytes((src / SHARDS[0] / "meta/tasks.parquet").read_bytes())
    for x in NAMES:
        info["features"][f"object_position.{x}"] = {"dtype": "float32", "shape": [3], "names": ["x", "y", "z"]}
    info["features"]["lighting.rect_light"] = {"dtype": "float32", "shape": [2], "names": ["intensity", "color_temperature"]}
    info.update(total_episodes=gidx, total_frames=offset, splits={"train": f"0:{gidx}"})
    (out / "meta/info.json").write_text(json.dumps(info, indent=2))
    (out / "VIEW_README.txt").write_text(
        f"Local verification-only view of {REPO}@{REVISION}: the 4 shards concatenated (episodes renumbered\n"
        "0..71 in shard order), with object_position.* and lighting.rect_light filled per episode from SCENES.json\n"
        "initial_simulated_objects / light. Built by scripts/analysis/yaw72_verify.py view. Do not upload.\n")
    print(f"view: {gidx} episodes, {offset} frames -> {out}")


# ---------- summary parts ----------
def check_checksums(root: Path) -> dict:
    from huggingface_hub import HfApi
    listed = {}
    for line in (root / "SHA256SUMS.txt").read_text().splitlines():
        if line.strip():
            h, p = line.split(None, 1)
            listed[p.strip()] = h
    api = HfApi()
    files = api.list_repo_files(REPO, repo_type="dataset", revision=REVISION)
    info = {p.path: p for p in api.get_paths_info(REPO, files, repo_type="dataset", revision=REVISION)}
    rows = []
    for p, h in listed.items():
        local = root / p
        loc = sha256(local) if local.is_file() else None
        lfs = info[p].lfs.sha256 if p in info and info[p].lfs else None
        rows.append({"path": p, "listed": h, "local_sha256": loc, "hf_lfs_sha256": lfs, "size": info[p].size if p in info else None,
                     "match": (loc == h if loc else None) if loc or not lfs else None,
                     "lfs_match": (lfs == h) if lfs else None})
    for r in rows:
        r["ok"] = all(v is not False for v in (r["match"], r["lfs_match"])) and (r["match"] or r["lfs_match"])
    not_listed = sorted(set(files) - set(listed))
    return {"listed_files": len(listed), "repo_files": len(files), "not_listed": not_listed,
            "ok": sum(r["ok"] for r in rows), "hashed_locally": sum(r["local_sha256"] is not None for r in rows),
            "via_lfs_only": sum(r["local_sha256"] is None and r["lfs_match"] is not None for r in rows),
            "video_bytes_not_downloaded": sum(r["size"] for r in rows if r["local_sha256"] is None),
            "files": rows}


def check_integrity(root: Path, scenes: list[dict]) -> tuple[dict, dict]:
    out, data = {}, {}
    for sh in SHARDS:
        info = json.loads((root / sh / "meta/info.json").read_text())
        t = read_shard(root / sh)
        me = pd.read_parquet(sorted((root / sh / "meta/episodes").glob("**/*.parquet"))[0])
        fi = t.groupby("episode_index")["frame_index"]
        a = np.stack(t["action"].to_numpy())
        s = np.stack(t["observation.state"].to_numpy())
        lens = t.groupby("episode_index").size()
        me_ok = all(int(m["length"]) == int(lens[m["episode_index"]]) and
                    int(m["dataset_to_index"]) - int(m["dataset_from_index"]) == int(m["length"]) and
                    t.loc[t["episode_index"] == m["episode_index"], "index"].min() == m["dataset_from_index"] and
                    t.loc[t["episode_index"] == m["episode_index"], "index"].max() == m["dataset_to_index"] - 1
                    for _, m in me.iterrows())
        vid = []
        for cam in ("front", "wrist"):
            f0, f1 = me[f"videos/observation.images.{cam}/from_timestamp"], me[f"videos/observation.images.{cam}/to_timestamp"]
            vid.append(float(np.abs((f1 - f0) * FPS - me["length"]).max()))
            contiguous = bool(np.allclose(f0.to_numpy()[1:], f1.to_numpy()[:-1]))
            vid.append(0.0 if contiguous else 1.0)
        sc = {r["episode_index"]: r for r in scenes if r["shard"] == sh}
        out[sh] = {
            "info_episodes_frames": [info["total_episodes"], info["total_frames"]],
            "actual_episodes_frames": [int(t["episode_index"].nunique()), len(t)],
            "info_matches": [info["total_episodes"], info["total_frames"]] == [int(t["episode_index"].nunique()), len(t)],
            "episode_index_values": sorted(int(v) for v in t["episode_index"].unique()) == list(range(info["total_episodes"])),
            "index_is_0_to_n": bool((np.sort(t["index"].to_numpy()) == np.arange(len(t))).all()),
            "frame_index_contiguous": bool(((fi.transform("min") == 0) & (fi.transform("max") == fi.transform("size") - 1)).all()
                                           and not t.duplicated(["episode_index", "frame_index"]).any()),
            "max_timestamp_error_s": float(np.abs(t["timestamp"].to_numpy() - t["frame_index"].to_numpy() / FPS).max()),
            "task_index_values": sorted(set(int(v) for v in t["task_index"])),
            "nonfinite_action_state": int((~np.isfinite(a)).sum() + (~np.isfinite(s)).sum()),
            "meta_episodes_match_data": bool(me_ok),
            "video_max_length_error_frames": max(vid[0], vid[2]),
            "video_ranges_contiguous": vid[1] == 0.0 and vid[3] == 0.0,
            "scenes_json_episodes": len(sc),
            "scenes_json_frames_match": all(sc[int(e)]["labeled_frames"] == int(n) for e, n in lens.items()),
            "gripper_cmd_values": sorted(set(float(v) for v in np.round(a[:, 7], 4))),
        }
        data[sh] = t
    return out, data


def check_acceptance(data: dict, scenes: list[dict]) -> list[dict]:
    base_pos, base_rot = read_base_pose()
    by = {(r["shard"], r["episode_index"]): r for r in scenes}
    rows = []
    for sh, t in data.items():
        for ep, g in t.groupby("episode_index"):
            r = by[(sh, int(ep))]
            a = np.stack(g["action"].to_numpy())
            s = np.stack(g["observation.state"].to_numpy())
            w = (s[:, 7] + s[:, 8]) * 1000.0
            closed = a[:, 7] < 0
            st = np.where(closed & ~np.r_[False, closed[:-1]])[0]
            en = np.where(closed & ~np.r_[closed[1:], False])[0]
            row = {"scene_id": r["scene_id"], "shard": sh, "episode_index": int(ep), "frames": len(g),
                   "first_w_mm": round(float(w[0]), 2), "first_gripper_cmd": float(a[0, 7]), "n_close": len(st),
                   "min_w_mm": round(float(w.min()), 2)}
            closes = []
            sub = np.arange(0, len(s), 3)
            zt = np.array([tcp_in_scene(q, base_pos, base_rot)[2] for q in s[sub, :7]]) * 1000.0
            prev = 0
            for k, (s0, e0) in enumerate(zip(st, en)):
                # approaches before this close: separate dips of the TCP toward the close height
                m = (sub >= prev) & (sub <= s0)
                zc = zt[sub <= s0][-1]
                n_desc, armed = 0, True
                for v in zt[m]:
                    if v < zc + DESCENT_LOW_MM and armed:
                        n_desc, armed = n_desc + 1, False
                    if v > zc + DESCENT_REARM_MM:
                        armed = True
                prev = e0
                row[f"c{k + 1}_descents"] = n_desc
                tcp = np.array([tcp_in_scene(q, base_pos, base_rot) for q in s[s0:e0 + 1, :7]]) * 1000.0
                tgt = ORDER[k] if k < 3 else ORDER[-1]
                ww = w[s0:e0 + 1]
                # fingers settled: first frame after which the opening changes < 0.2 mm per frame
                dw = np.abs(np.diff(ww))
                settle = next((i for i in range(len(dw)) if (dw[i:] < 0.2).all()), len(ww) - 1)
                held = ww[settle:]
                hold_w = float(np.median(held))
                lift_start = settle
                rise = float(tcp[lift_start:, 2].max() - tcp[lift_start, 2])
                slip = float(np.abs(held - held[0]).max())
                empty = bool(ww.min() < SHUT_MM)
                stable = bool(not empty and rise >= LIFT_MM and slip <= HOLD_SLIP_MM)
                closes.append((k, tcp[0, :2].copy(), stable))
                p = f"c{k + 1}_"
                row.update({p + "order_block": SHORT[tgt],
                            p + "start_s": round(s0 / FPS, 2), p + "hold_w_mm": round(hold_w, 1),
                            p + "min_w_mm": round(float(ww.min()), 1), p + "slip_mm": round(slip, 2),
                            p + "tcp_rise_mm": round(rise, 1), p + "empty": empty, p + "stable_lift": stable,
                            p + "dx_mm": round(tcp[0, 0] - r[f"{SHORT[tgt]}_x"] * 1000, 1),
                            p + "dy_mm": round(tcp[0, 1] - r[f"{SHORT[tgt]}_y"] * 1000, 1)})
            row["_closes"], row["_scene"] = closes, r
            row["n_empty_close"] = sum(row.get(f"c{k + 1}_empty", False) for k in range(len(st)))
            row["extra_approaches"] = sum(row[f"c{k + 1}_descents"] - 1 for k in range(len(st)))
            rows.append(row)
    # Each block's grasp point in its own frame (median over all episodes of the close in pick order);
    # the blue cylinder's root is about 27 mm from where it is grasped.
    body = {}
    for n in NAMES:
        v = []
        for row in rows:
            for k, xy, _ in row["_closes"]:
                if k < 3 and ORDER[k] == n:
                    r = row["_scene"]
                    y = math.radians(r[f"{SHORT[n]}_yaw_q"])
                    dx, dy = xy[0] - r[f"{SHORT[n]}_x"] * 1000, xy[1] - r[f"{SHORT[n]}_y"] * 1000
                    v.append((math.cos(y) * dx + math.sin(y) * dy, -math.sin(y) * dx + math.cos(y) * dy))
        body[n] = np.median(np.array(v), axis=0)
    for row in rows:
        r, targets, ok_all = row.pop("_scene"), [], True
        for k, xy, stable in row.pop("_closes"):
            dist = {}
            for n in NAMES:
                y = math.radians(r[f"{SHORT[n]}_yaw_q"])
                bx, by = body[n]
                gx = r[f"{SHORT[n]}_x"] * 1000 + math.cos(y) * bx - math.sin(y) * by
                gy = r[f"{SHORT[n]}_y"] * 1000 + math.sin(y) * bx + math.cos(y) * by
                dist[n] = math.hypot(xy[0] - gx, xy[1] - gy)
            tgt = min(dist, key=dist.get)
            targets.append(SHORT[tgt])
            p = f"c{k + 1}_"
            row.update({p + "target": SHORT[tgt], p + "tcp_to_grasp_point_mm": round(dist[tgt], 1)})
            ok_all &= bool(stable and dist[tgt] <= NEAR_GRASP_MM)
        row["targets"] = "-".join(targets)
        row["three_targets_distinct"] = len(set(targets)) == 3
        row["green_first"] = bool(targets and targets[0] == "green")
        row["green_first_close_stable"] = bool(row.get("c1_stable_lift")) and row["green_first"]
        row["three_stable_first_closes"] = bool(len(targets) == 3 and row["n_empty_close"] == 0 and
                                               all(row.get(f"c{k}_stable_lift") for k in (1, 2, 3)))
        row["accepted_by_proxy"] = bool(ok_all and len(targets) == 3 and row["three_targets_distinct"] and row["n_empty_close"] == 0)
    return rows, {SHORT[n]: [round(float(x), 1) for x in body[n]] for n in NAMES}


def scene_vec(r):
    return {"xy": {SHORT[n]: (r[f"{SHORT[n]}_x"] * 1000, r[f"{SHORT[n]}_y"] * 1000) for n in NAMES},
            "yaw": {"green": r.get("green_yaw_q"), "red": r.get("red_yaw_q")},
            "light": (r["intensity"], r["color_temperature"])}


def scene_distance(a, b):
    pos = max(math.dist(a["xy"][c], b["xy"][c]) for c in ("green", "blue", "red"))
    yaw = None
    if a["yaw"]["green"] is not None and b["yaw"]["green"] is not None:
        yaw = max(ang_dist(a["yaw"]["green"], b["yaw"]["green"], 180.0), ang_dist(a["yaw"]["red"], b["yaw"]["red"], 120.0))
    return pos, yaw, light_dist(a["light"], b["light"])


def load_t1() -> list[dict]:
    rows = []
    for root in T1_ROOTS:
        root = Path(root)
        t = read_shard(root)
        for ep, g in t.groupby("episode_index"):
            f = g.iloc[0]
            r = {"t1_root": root.name, "episode_index": int(ep), "intensity": float(f["lighting.rect_light"][0]),
                 "color_temperature": float(f["lighting.rect_light"][1]), "frames": len(g),
                 "action_sha256": hashlib.sha256(np.stack(g["action"].to_numpy()).astype(np.float32).tobytes()).hexdigest()}
            for n in NAMES:
                xyz = f[f"object_position.{n}"]
                r.update({f"{SHORT[n]}_x": float(xyz[0]), f"{SHORT[n]}_y": float(xyz[1])})
            # e2/collect_t1.py: yaw 0 (default orientation) for every block
            r.update(green_yaw_q=0.0, red_yaw_q=0.0)
            rows.append(r)
    return rows


def nearest_table(src: list[dict], ref: list[dict], src_id, ref_id) -> list[dict]:
    out = []
    for a in src:
        va = scene_vec(a)
        best, any_dup = None, []
        for b in ref:
            if b is a:
                continue
            pos, yaw, li = scene_distance(va, scene_vec(b))
            if pos <= DUP_MM and (yaw is None or yaw <= DUP_DEG) and li <= DUP_LIGHT:
                any_dup.append(ref_id(b))
            key = (pos, yaw or 0.0, li)
            if best is None or key < best[0]:
                best = (key, b, pos, yaw, li)
        _, b, pos, yaw, li = best
        near_dup = pos <= DUP_MM and (yaw is None or yaw <= DUP_DEG) and li <= DUP_LIGHT
        out.append({"id": src_id(a), "nearest": ref_id(b), "max_block_xy_mm": round(pos, 2),
                    "max_yaw_deg": None if yaw is None else round(yaw, 2), "light_frac": round(li, 4),
                    "nearly_identical": near_dup, "nearly_identical_any": ";".join(any_dup),
                    "refs_within_pos_threshold": sum(scene_distance(va, scene_vec(x))[0] <= DUP_MM for x in ref if x is not a)})
    return out


def cmd_summary(args):
    root, out = Path(args.dataset), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scenes, top = load_scenes(root)
    summary = {"repo": REPO, "revision": REVISION, "scenes_json_header": top,
               "thresholds": {"shut_mm": SHUT_MM, "lift_mm": LIFT_MM, "hold_slip_mm": HOLD_SLIP_MM,
                              "near_grasp_point_mm": NEAR_GRASP_MM, "nearly_identical": {"max_block_xy_mm": DUP_MM,
                              "max_yaw_deg": DUP_DEG, "light_fraction_of_range": DUP_LIGHT}}}
    summary["checksums"] = check_checksums(root)
    integ, data = check_integrity(root, scenes)
    summary["integrity"] = integ
    summary["totals"] = {"episodes": sum(v["actual_episodes_frames"][0] for v in integ.values()),
                         "frames": sum(v["actual_episodes_frames"][1] for v in integ.values())}

    # angles
    sc = pd.DataFrame(scenes)
    ang = {}
    for c in ("green", "blue", "red"):
        diff = (sc[f"{c}_yaw_q"] - sc[f"{c}_yaw_recorded"] + 180) % 360 - 180
        ang[c] = {"recorded_minus_quaternion_yaw_max_abs_deg": float(diff.abs().max()),
                  "yaw_range_deg": [float(sc[f"{c}_yaw_q"].min()), float(sc[f"{c}_yaw_q"].max())],
                  "residual_tilt_max_deg": float(sc[f"{c}_tilt"].max()),
                  "roll_range_deg": [float(sc[f"{c}_roll"].min()), float(sc[f"{c}_roll"].max())],
                  "pitch_range_deg": [float(sc[f"{c}_pitch"].min()), float(sc[f"{c}_pitch"].max())],
                  "dxdy_recorded_vs_area_centre_max_err_mm": float(max(
                      (sc[f"{c}_dx_recorded_mm"] - (sc[f"{c}_x"] - sum(AREA[c + '_block'][:2]) / 2) * 1000).abs().max(),
                      (sc[f"{c}_dy_recorded_mm"] - (sc[f"{c}_y"] - sum(AREA[c + '_block'][2:]) / 2) * 1000).abs().max()))}
    for c, p in (("green", 180.0), ("red", 120.0)):
        f = sc[f"{c}_yaw_folded"]
        ang[c]["folded_period_deg"] = p
        ang[c]["folded_range_deg"] = [float(f.min()), float(f.max())]
        edges = np.linspace(-p / 2, p / 2, 7)
        ang[c]["folded_histogram_sixths"] = {f"({edges[i]:.0f}, {edges[i + 1]:.0f}]": int(((f > edges[i]) & (f <= edges[i + 1])).sum()) for i in range(6)}
        ang[c]["bins"] = {b: int((f.map(lambda v: angle_bin(v, p)) == b).sum()) for b in ("negative", "near 0", "positive")}
    ang["blue"]["folded"] = "not applicable (cylinder)"
    ang["blue"]["raw_histogram_quarters"] = {f"[{a}, {a + 90})": int(((sc["blue_yaw_q"] >= a) & (sc["blue_yaw_q"] < a + 90)).sum()) for a in (-180, -90, 0, 90)}
    summary["angles"] = ang

    # coverage
    cov_rows = []
    for r in scenes:
        g = cell(r["green_x"], r["green_y"], AREA["green_block"])
        lc = light_cell(r["intensity"], r["color_temperature"])
        cov_rows.append({"scene_id": r["scene_id"], "green_cell": None if g is None else f"x{g[0]}y{g[1]}",
                         "green_angle_bin": angle_bin(r["green_yaw_folded"], 180.0),
                         "light_cell": None if lc is None else f"i{lc[0]}c{lc[1]}",
                         "blue_cell": (lambda v: None if v is None else f"x{v[0]}y{v[1]}")(cell(r["blue_x"], r["blue_y"], AREA["blue_block"])),
                         "red_cell": (lambda v: None if v is None else f"x{v[0]}y{v[1]}")(cell(r["red_x"], r["red_y"], AREA["red_block"])),
                         "red_angle_bin": angle_bin(r["red_yaw_folded"], 120.0)})
    cv = pd.DataFrame(cov_rows)
    gcells = [f"x{i}y{j}" for j in range(3) for i in range(3)]
    lcells = [f"i{i}c{j}" for i in range(3) for j in range(3)]
    bins = ["negative", "near 0", "positive"]
    full = [{"green_cell": g, "green_angle_bin": b, "light_cell": l,
             "episodes": int(((cv.green_cell == g) & (cv.green_angle_bin == b) & (cv.light_cell == l)).sum())}
            for g in gcells for b in bins for l in lcells]
    pd.DataFrame(full).to_csv(out / "coverage_full.csv", index=False)
    pos_angle = pd.crosstab(cv.green_cell, cv.green_angle_bin).reindex(index=gcells, columns=bins, fill_value=0)
    pos_light = pd.crosstab(cv.green_cell, cv.light_cell).reindex(index=gcells, columns=lcells, fill_value=0)
    angle_light = pd.crosstab(cv.green_angle_bin, cv.light_cell).reindex(index=bins, columns=lcells, fill_value=0)
    summary["coverage"] = {
        "outside_area": {k: int(cv[k].isna().sum()) for k in ("green_cell", "blue_cell", "red_cell", "light_cell")},
        "green_cell": cv.green_cell.value_counts().reindex(gcells, fill_value=0).to_dict(),
        "blue_cell": cv.blue_cell.value_counts().reindex(gcells, fill_value=0).to_dict(),
        "red_cell": cv.red_cell.value_counts().reindex(gcells, fill_value=0).to_dict(),
        "light_cell": cv.light_cell.value_counts().reindex(lcells, fill_value=0).to_dict(),
        "green_cell_x_angle": pos_angle.to_dict(orient="index"),
        "green_cell_x_light": pos_light.to_dict(orient="index"),
        "angle_x_light": angle_light.to_dict(orient="index"),
        "full_cells": len(full), "full_cells_empty": sum(r["episodes"] == 0 for r in full),
        "full_cells_max": max(r["episodes"] for r in full),
        "pos_angle_empty": [f"{g}/{b}" for g in gcells for b in bins if pos_angle.loc[g, b] == 0],
        "pos_light_empty": int((pos_light == 0).sum().sum()), "angle_light_empty": int((angle_light == 0).sum().sum()),
        "scene_group_vs_green_cell": pd.crosstab(sc["scene_id"].str.split("-").str[0], cv.green_cell).to_dict(orient="index"),
    }

    # duplicates inside the 72, t1 duplicates, held-out leakage
    sid = lambda r: r["scene_id"]  # noqa: E731
    within = nearest_table(scenes, scenes, sid, sid)
    t1 = load_t1()
    t1id = lambda r: f"t1/{r['t1_root']}/ep{r['episode_index']}"  # noqa: E731
    vs_t1 = nearest_table(scenes, t1, sid, t1id)
    sha72 = {}
    for sh, t in data.items():
        for ep, g in t.groupby("episode_index"):
            sha72[hashlib.sha256(np.stack(g["action"].to_numpy()).astype(np.float32).tobytes()).hexdigest()] = (sh, int(ep))
    summary["duplicates"] = {
        "within_72_min_max_block_xy_mm": min(r["max_block_xy_mm"] for r in within),
        "within_72_nearly_identical": [r for r in within if r["nearly_identical"] or r["nearly_identical_any"]],
        "within_72_pairs_with_all_blocks_within_5mm": sum(r["refs_within_pos_threshold"] for r in within) // 2,
        "vs_t1": {"t1_episodes": len(t1), "min_max_block_xy_mm": min(r["max_block_xy_mm"] for r in vs_t1),
                  "nearly_identical": [r for r in vs_t1 if r["nearly_identical"] or r["nearly_identical_any"]],
                  "pairs_with_all_blocks_within_5mm": sum(r["refs_within_pos_threshold"] for r in vs_t1),
                  "identical_action_sequences": [sha72[r["action_sha256"]] for r in t1 if r["action_sha256"] in sha72],
                  "within_72_identical_action_sequences": 72 - len(sha72)},
    }
    pd.DataFrame(within).to_csv(out / "nearest_within_72.csv", index=False)
    pd.DataFrame(vs_t1).to_csv(out / "nearest_vs_t1.csv", index=False)
    if args.holdout:
        ho = json.loads(Path(args.holdout).read_text())
        hrows = []
        for h in ho:
            r = {"scene_id": h["scene_id"], "intensity": h["light"][0], "color_temperature": h["light"][1]}
            for n in NAMES:
                c = SHORT[n]
                r.update({f"{c}_x": h[c]["xyz"][0], f"{c}_y": h[c]["xyz"][1]})
            r.update(green_yaw_q=h["green"]["yaw_deg"], red_yaw_q=h["red"]["yaw_deg"])
            hrows.append(r)
        vs_ho = nearest_table(hrows, scenes, sid, sid)
        pd.DataFrame(vs_ho).to_csv(out / "nearest_holdout_vs_72.csv", index=False)
        summary["holdout"] = {"scenes": len(hrows), "rows": vs_ho}
    else:
        summary["holdout"] = {"scenes": 0, "status": "not run: no held-out scene list was available"}

    # acceptance and tilt
    acc, grasp_body = check_acceptance(data, scenes)
    pd.DataFrame(acc).to_csv(out / "first_grasp_acceptance.csv", index=False)
    A = pd.DataFrame(acc)
    summary["acceptance"] = {
        "episodes": len(A), "three_stable_first_closes": int(A.three_stable_first_closes.sum()),
        "accepted_by_proxy": int(A.accepted_by_proxy.sum()),
        "close_counts": A.n_close.value_counts().to_dict(), "target_orders": A.targets.value_counts().to_dict(),
        "green_first_close_stable": int(A.green_first_close_stable.sum()),
        "episodes_with_empty_close": int((A.n_empty_close > 0).sum()), "min_w_mm": float(A.min_w_mm.min()),
        "episodes_with_extra_approach": A.loc[A.extra_approaches > 0, "scene_id"].tolist(),
        "descents_per_close": {f"c{k}": A[f"c{k}_descents"].value_counts().to_dict() for k in (1, 2, 3)},
        "far_from_grasp_point": A.loc[A[[f"c{k}_tcp_to_grasp_point_mm" for k in (1, 2, 3)]].max(axis=1) > NEAR_GRASP_MM, "scene_id"].tolist(),
        "max_tcp_to_grasp_point_by_scene": A.set_index("scene_id")[[f"c{k}_tcp_to_grasp_point_mm" for k in (1, 2, 3)]].max(axis=1).sort_values(ascending=False).head(8).round(1).to_dict(),
        "first_w_mm_range": [float(A.first_w_mm.min()), float(A.first_w_mm.max())],
        "first_gripper_cmd_values": sorted(set(A.first_gripper_cmd)),
        "hold_w_mm_range": {c: (lambda v: [float(v.min()), float(v.max())])(pd.concat(
            [A[f"c{k}_hold_w_mm"][A[f"c{k}_target"] == c] for k in (1, 2, 3)])) for c in ("green", "blue", "red")},
        "tcp_rise_mm_min": float(min(A[f"c{k}_tcp_rise_mm"].min() for k in (1, 2, 3))),
        "slip_mm_max": float(max(A[f"c{k}_slip_mm"].max() for k in (1, 2, 3))),
        "grasp_point_in_block_frame_mm": grasp_body,
        "tcp_to_grasp_point_mm_max": float(max(A[f"c{k}_tcp_to_grasp_point_mm"].max() for k in (1, 2, 3))),
        "green_close_offset_mm": {"dx_mean": float(A.c1_dx_mm.mean()), "dy_mean": float(A.c1_dy_mm.mean()),
                                  "dxy_max": float(np.hypot(A.c1_dx_mm, A.c1_dy_mm).max())},
        "scenes_json": {"all_three_in_box": int(sc.all_three_in_box.sum()),
                        "lift_steps_range": [int(min(sc[f"{c}_lift_steps"].min() for c in ("green", "blue", "red"))),
                                             int(max(sc[f"{c}_lift_steps"].max() for c in ("green", "blue", "red")))],
                        "tool_angle_error_deg_max": float(max(sc[f"{c}_tool_angle_error_deg"].max() for c in ("green", "blue", "red"))),
                        "discarded_context_frames": sorted(set(sc.discarded_context_frames))},
    }
    tilt_cols = [c for c in sc.columns if c.endswith(("_tilt", "_roll", "_pitch", "_yaw_q", "_yaw_recorded", "_yaw_folded"))]
    sc[["scene_id", "shard", "episode_index", "intensity", "color_temperature"] +
       [f"{c}_{k}" for c in ("green", "blue", "red") for k in ("x", "y", "z")] + tilt_cols].to_csv(out / "scenes_angles.csv", index=False)
    cv.to_csv(out / "scenes_cells.csv", index=False)
    summary["coverage_amendments"] = [{"scene_id": r["scene_id"], **r["coverage_amendment"]} for r in scenes if r["coverage_amendment"]]
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
    print(json.dumps({k: summary[k] for k in ("totals",)}, indent=1))
    print("checksums ok", summary["checksums"]["ok"], "/", summary["checksums"]["listed_files"])
    print("accepted_by_proxy", summary["acceptance"]["accepted_by_proxy"])


def cmd_frames(args):
    """Front-camera frames between the previous close and each close that had an extra approach."""
    import subprocess
    import tempfile
    root, out = Path(args.dataset), Path(args.out)
    A = pd.read_csv(out / "first_grasp_acceptance.csv")
    flagged = A[A.extra_approaches > 0]
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for _, r in flagged.iterrows():
            sh, ep = r["shard"], int(r["episode_index"])
            vid = root / sh / "videos/observation.images.front/chunk-000/file-000.mp4"
            if not vid.is_file():
                print(f"skip {r['scene_id']}: {vid.relative_to(root)} not downloaded")
                continue
            me = pd.read_parquet(sorted((root / sh / "meta/episodes").glob("**/*.parquet"))[0])
            f0 = float(me.loc[me.episode_index == ep, "videos/observation.images.front/from_timestamp"].iloc[0])
            g = read_shard(root / sh)
            a = np.stack(g[g.episode_index == ep]["action"].to_numpy())
            c = a[:, 7] < 0
            st = np.where(c & ~np.r_[False, c[:-1]])[0]
            en = np.where(c & ~np.r_[c[1:], False])[0]
            k = next(k for k in (1, 2, 3) if r[f"c{k}_descents"] > 1)
            lo, hi = (en[k - 2] if k > 1 else 0), st[k - 1]
            tiles = []
            for i, fr in enumerate(np.linspace(lo, hi, 6).astype(int)):
                t = Path(td) / f"{r['scene_id']}_{i}.png"
                label = f"{r['scene_id']} close {k} ({r[f'c{k}_order_block']}) frame {fr}"
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{f0 + fr / FPS:.4f}", "-i", str(vid), "-frames:v", "1",
                                "-vf", f"crop=400:250:40:110,scale=320:-1,drawtext=text='{label}':x=4:y=4:fontsize=13:"
                                "fontcolor=white:box=1:boxcolor=black", str(t)], check=True)
                tiles.append(t)
            row = Path(td) / f"row_{r['scene_id']}.png"
            subprocess.run(["ffmpeg", "-v", "error", "-y", *sum([["-i", str(t)] for t in tiles], []),
                            "-filter_complex", "".join(f"[{i}]" for i in range(6)) + "hstack=6", str(row)], check=True)
            rows.append(row)
        if rows:
            (out / "figures").mkdir(parents=True, exist_ok=True)
            # frames of Cloud's private dataset: the output path is git-ignored, the image is not in the repository
            dst = out / "figures/extra-approach-frames.jpg"
            if len(rows) == 1:
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(rows[0]), "-q:v", "3", str(dst)], check=True)
            else:
                subprocess.run(["ffmpeg", "-v", "error", "-y", *sum([["-i", str(x)] for x in rows], []), "-filter_complex",
                                "".join(f"[{i}]" for i in range(len(rows))) + f"vstack={len(rows)}", "-q:v", "3", str(dst)], check=True)
            print("wrote", dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("view")
    v.add_argument("--dataset", required=True)
    v.add_argument("--out", required=True)
    s = sub.add_parser("summary")
    s.add_argument("--dataset", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--holdout", help="JSON list of held-out scenes: scene_id, light [intensity, K], "
                                     "green/blue/red {xyz, yaw_deg} (yaw relative to the default orientation)")
    f = sub.add_parser("frames")
    f.add_argument("--dataset", required=True)
    f.add_argument("--out", required=True)
    a = ap.parse_args()
    {"view": cmd_view, "summary": cmd_summary, "frames": cmd_frames}[a.cmd](a)


if __name__ == "__main__":
    main()
