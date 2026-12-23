#!/usr/bin/env python3
"""Overlap of the NORMAL_PAIRED and YAW25_HARD scenes with R64's and R68's training data, and the primary comparison
R68 vs R64-FT5K without the near duplicates (YAW-FG amendment 3, §5: a local sensitivity analysis on private data).

Training starts, one per episode or clip:
  --merged62, --light24     LeRobot datasets (R68's 86 normal episodes; R64 used the 12 listed in --r64-sources)
  --t1                      LeRobot datasets of T1 (R64)
  --r63                     LeRobot datasets of R63 (R64)
  --recovery                folder holding recovery/*/results/*/{result.json, recovery.npz} (R64's 8 R59 clips)
  --clips                   folder holding training/expert-clips/*/{reset.json, result.json} (R68's 10 clips)
Block yaw:
  merged-62, lighting-24, T1  0 for all blocks: the official reset does not rotate the blocks (all 48 NORMAL_PAIRED
                              starts have yaw offset 0). The green yaw that forward kinematics gives at the scripted
                              expert's green close (offset calibrated on the 72 measured demos) is printed and used only
                              in the variant --fk-green.
  R63, R59 recovery         unknown: left out of D (D can only get smaller, i.e. more scenes are flagged)
  clips                     measured from the quaternions in reset.json (yaw_offset_measured_deg)
Variants: default; --fk-green (green yaw from forward kinematics for the LeRobot and recovery sources);
--pos-only (yaw only for the clips).

Rule (AMENDMENT-1.md §3.4): D = max over blocks of xy distance / 5 mm and yaw difference / 10 deg; near duplicate if
D <= 1; green alone the same with green only. Evaluation starts: the factors in the merged rollout JSONL.

Per-scene output (private: it names training episodes) goes to --private-out; only counts are printed and written to
--summary.

Usage (repository root; the inputs are private HF datasets, see results/2026-12-23_r68-final-check/README.md):
  uv run --no-sync python scripts/analysis/r68_final_check.py --merged62 <dir> --light24 <dir> --t1 <dir> <dir> \
      --r63 <dir> <dir> --recovery <dir> --r64-sources <dir>/sources.json --clips <R68 model dir> \
      --np-runs R64-FT5K=<jsonl> R68=<jsonl> --hard-runs R64-FT5K=<jsonl> R68=<jsonl> \
      --prereg-script e2/yaw-firstgrasp-prereg/analyze_yaw_firstgrasp.py --private-out <dir> --summary <json> [--fk-green | --pos-only]
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import yaw25_verify as YV  # noqa: E402  (gripper_yaw, closes, fold)

GREEN_OFF = 66.71846016192598   # gripper yaw - green yaw at the green close, 72 measured demos (results/2026-12-22_yaw25-verify)
NAMES = ("green_block", "blue_block", "red_block")
SHORT = {"green_block": "green", "blue_block": "blue", "red_block": "red"}
DXY, DYAW = 5.0, 10.0
CONTROL, NEW, MIN_PAIRS = "R64-FT5K", "R68", 40


def lerobot(root: Path, source: str, mode: str, keep=None, yaw_known=True) -> list[dict]:
    fs = sorted(glob.glob(str(root / "data/**/*.parquet"), recursive=True))
    cols = ["episode_index", "frame_index", "action", "observation.state", "lighting.rect_light"] + [f"object_position.{b}" for b in NAMES]
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in fs]).sort_values(["episode_index", "frame_index"])
    out = []
    for ep, g in df.groupby("episode_index"):
        if keep is not None and int(ep) not in keep:
            continue
        f0 = g.iloc[0]
        a, s = np.stack(g["action"].to_numpy()), np.stack(g["observation.state"].to_numpy())
        c = YV.closes(a)
        gy = float(YV.fold(YV.gripper_yaw(s[c[0][0], :7]) - GREEN_OFF, 180.0)) if c else None
        yaw = {b: (gy if mode == "fk-green" and b == "green_block" else (0.0 if yaw_known else None)) for b in NAMES}
        out.append({"scene_id": f"{source}:{int(ep)}", "source": source, "green_fk_yaw_deg": gy,
                    **{SHORT[b]: {"xy_mm": [float(v) * 1000 for v in f0[f"object_position.{b}"][:2]], "yaw_deg": yaw[b]} for b in NAMES}})
    return out


def recovery(root: Path, mode: str) -> list[dict]:
    out = []
    for d in sorted(root.glob("recovery/*/results/*")):
        r = json.loads((d / "result.json").read_text())
        z = np.load(d / "recovery.npz")
        m = z["expert_mask"].astype(bool)
        cl = [(i, j) for i, j in YV.closes(z["action"]) if m[i]]
        gy = float(YV.fold(YV.gripper_yaw(z["state"][cl[0][0], :7]) - GREEN_OFF, 180.0)) if cl else None
        f = r["factors"]
        out.append({"scene_id": f"R59 recovery:{d.parent.parent.name}/{d.name}", "source": "R59 recovery", "green_fk_yaw_deg": gy,
                    **{SHORT[b]: {"xy_mm": [v * 1000 for v in f["object_position"][b][:2]],
                                  "yaw_deg": gy if mode == "fk-green" and b == "green_block" else None} for b in NAMES}})
    return out


def clips(root: Path) -> list[dict]:
    out = []
    for d in sorted(root.glob("training/expert-clips/*")):
        rs = json.loads((d / "reset.json").read_text())
        out.append({"scene_id": f"clip:{d.name}", "source": "R68 clip",
                    **{SHORT[b]: {"xy_mm": [v * 1000 for v in rs["blocks"][b]["xyz"][:2]],
                                  "yaw_deg": rs["blocks"][b]["yaw_offset_measured_deg"]} for b in NAMES}})
    return out


def eval_scenes(p: Path) -> list[dict]:
    out = []
    for ln in p.read_text().splitlines():
        e = json.loads(ln)
        if e.get("type") == "episode":
            f = e["factors"]
            out.append({"scene_id": e["scene_id"], "xy": {SHORT[b]: [v * 1000 for v in f["object_position"][b][:2]] for b in NAMES},
                        "yaw": {SHORT[b]: f["object_world_yaw_offset_deg"][b] for b in NAMES}})
    return out


def overlap(evals: list[dict], train: list[dict], pos_only: bool) -> dict:
    rows = []
    for e in evals:
        best = gbest = None
        for t in train:
            dxy = {c: math.dist(e["xy"][c], t[c]["xy_mm"]) for c in e["xy"]}
            dy = {c: abs(e["yaw"][c] - t[c]["yaw_deg"]) for c in e["yaw"]
                  if t[c]["yaw_deg"] is not None and (not pos_only or t["source"] == "R68 clip")}
            d = max(*(v / DXY for v in dxy.values()), *(v / DYAW for v in dy.values()))
            g = max(dxy["green"] / DXY, dy.get("green", 0.0) / DYAW)
            if best is None or d < best[0]:
                best = (d, t)
            if gbest is None or g < gbest[0]:
                gbest = (g, t)
        rows.append({"scene_id": e["scene_id"], "nearest": best[1]["scene_id"], "D": round(best[0], 3), "near_duplicate": best[0] <= 1,
                     "green_nearest": gbest[1]["scene_id"], "green_nearest_source": gbest[1]["source"], "green_D": round(gbest[0], 3),
                     "green_near_duplicate": gbest[0] <= 1})
    return {"near_duplicate": [r["scene_id"] for r in rows if r["near_duplicate"]],
            "green_near_duplicate": [r["scene_id"] for r in rows if r["green_near_duplicate"]], "scenes": rows}


def load_ay(path: Path):
    sys.path.insert(0, str(path.resolve().parent.parent))   # gripper_common next to the prereg folder
    spec = importlib.util.spec_from_file_location("ay", path)
    ay = importlib.util.module_from_spec(spec)
    sys.modules["ay"] = ay
    spec.loader.exec_module(ay)
    return ay


def kv(items):
    return dict(x.split("=", 1) for x in items)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for k in ("merged62", "light24", "recovery", "r64_sources", "clips", "prereg_script", "private_out", "summary"):
        ap.add_argument("--" + k.replace("_", "-"), required=True, type=Path)
    ap.add_argument("--t1", nargs="+", required=True, type=Path)
    ap.add_argument("--r63", nargs="+", required=True, type=Path)
    ap.add_argument("--np-runs", nargs=2, required=True)
    ap.add_argument("--hard-runs", nargs=2, required=True)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--fk-green", action="store_true")
    g.add_argument("--pos-only", action="store_true")
    a = ap.parse_args()
    mode = "fk-green" if a.fk_green else "pos-only" if a.pos_only else "default"
    m62 = lerobot(a.merged62, "merged-62", mode)
    l24 = lerobot(a.light24, "lighting-24", mode)
    t1 = [x for p in a.t1 for x in lerobot(p, f"T1 {p.name}", mode)]
    r63 = [x for p in a.r63 for x in lerobot(p, f"R63 {p.name}", mode, yaw_known=False)]
    rec = recovery(a.recovery, mode)
    cl = clips(a.clips)
    src = json.loads(a.r64_sources.read_text())["normal"]
    n12 = [t for t in m62 if int(t["scene_id"].split(":")[1]) in src["base62"]["episode_indices"]] + \
          [t for t in l24 if int(t["scene_id"].split(":")[1]) in src["light24"]["episode_indices"]]
    sets = {"R64": n12 + t1 + r63 + rec, "R68": m62 + l24 + cl, "R64+R68": m62 + l24 + t1 + r63 + rec + cl}
    ay = load_ay(a.prereg_script)
    a.private_out.mkdir(parents=True, exist_ok=True)
    fk = {k: [t["green_fk_yaw_deg"] for t in v] for k, v in
          {"merged-62": m62, "lighting-24": l24, "T1": t1, "R63": r63, "R59 recovery": rec}.items()}
    summary = {"variant": mode, "rule": "D = max over blocks of xy / 5 mm and yaw difference / 10 deg; near duplicate if D <= 1",
               "pair_counts": f"b = scenes where only {NEW} (the new model) succeeded, c = scenes where only {CONTROL} (the control) "
                              "succeeded; paired by scene, exact McNemar p",
               "training_starts": {"merged-62": len(m62), "lighting-24": len(l24), "T1": len(t1), "R63": len(r63), "R59 recovery": len(rec),
                                   "R68 clips": len(cl), "R64 normal subset": len(n12)},
               "sets": {k: len(v) for k, v in sets.items()},
               "green_fk_yaw_deg_range": {k: [round(min(v), 1), round(max(v), 1)] for k, v in fk.items() if v},
               "stages": {}}
    for st, spec in (("NORMAL_PAIRED", a.np_runs), ("YAW25_HARD", a.hard_runs)):
        runs = kv(spec)
        rr = {}
        for m in (NEW, CONTROL):
            r = ay.Run(m, {"jsonl": str(Path(runs[m]).resolve())}, Path("/"))
            for e in r.eps:
                e["_scene"], e["_excluded"] = e["scene_id"], None
            rr[m] = r

        def cmp(ex, sign=None):
            for r in rr.values():
                for e in r.eps:
                    e["_excluded"] = ("near duplicate of a training demo" if e["_scene"] in ex
                                      else "other sign" if sign is not None and e.get("green_sign") != sign else None)
            c = ay.compare(rr[NEW], rr[CONTROL], by_scene=True)
            s = c.get("success") or {}
            return {"pairs": c["paired"], "b": s.get("only_new_b"), "c": s.get("only_control_c"),
                    "p": round(s.get("mcnemar_p", float("nan")), 3), "decision": ay.decide(c, MIN_PAIRS if sign is None else None)["decision"]}

        evals = eval_scenes(Path(runs[NEW]))
        res = {"all": cmp(set())}
        for sn, tr in sets.items():
            o = overlap(evals, tr, a.pos_only)
            (a.private_out / f"overlap-{st}-{sn}-{mode}.json").write_text(json.dumps(o, indent=1) + "\n")
            ent = {"min_D": min(r["D"] for r in o["scenes"]), "min_green_D": min(r["green_D"] for r in o["scenes"]),
                   "green_near_duplicate_nearest_source": dict(Counter(r["green_nearest_source"] for r in o["scenes"] if r["green_near_duplicate"]))}
            for kind in ("near_duplicate", "green_near_duplicate"):
                ex = set(o[kind])
                ent[kind] = {"scenes": len(ex), "without": cmp(ex)}
                if st == "YAW25_HARD":
                    ent[kind]["without_green_minus"] = cmp(ex, sign=-1)
            res[sn] = ent
            print(f"{st} vs {sn} ({len(tr)} starts, {mode}): min D {ent['min_D']:.3f}, near duplicates {ent['near_duplicate']['scenes']}; "
                  f"green near duplicates {ent['green_near_duplicate']['scenes']} -> without them {ent['green_near_duplicate']['without']} "
                  f"(b: only {NEW} succeeded, c: only {CONTROL} succeeded)")
        summary["stages"][st] = res
    a.summary.write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
