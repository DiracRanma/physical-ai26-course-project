"""Extra per-dataset numbers for results/2026-12-19_store-verify (alongside scripts/store.py verify/compare).

Two steps (general env, repo root):

  # 1. Local combined view of a dataset kept in two LeRobot folders (trial/ + part1/):
  #    meta/ copied from part1 (totals updated), data/ = trial episodes first, then part1 with
  #    episode_index and index shifted. Only for counting; never uploaded. Videos are not touched.
  python scripts/analysis/store_verify_extra.py combine \
      --parts datasets/physical-ai26-toy-blocks/toy-blocks-t1-green-rows/{trial,part1} \
      --out datasets/physical-ai26-toy-blocks/_combined/t1-all

  # 2. Numbers per dataset: episodes, frames, green / lighting 3x3 counts (read from store.py's
  #    verify JSON, so the binning is store.py's own), gripper minimum opening, close/re-open
  #    segments, integrity checks. Also the R40 clips (not a LeRobot dataset).
  python scripts/analysis/store_verify_extra.py summary --out results/2026-12-19_store-verify

Gripper definitions follow scripts/analysis/demo_quality.py:
  - opening w = panda_finger_joint1 + panda_finger_joint2 (observation.state[7] + [8]), in mm
  - a close event is a maximal run of action[:, 7] < 0; it is "empty" if no block rises > 2 cm
    (LIFT_M) while it lasts
  - "closed, then opened again" (re-grasp segment) = an empty close followed by an open command,
    or an episode whose first frame has the fingers shut (w < SHUT_MM) and that opens later.
    A close that lifts a block and then opens to release it is the normal grasp, not counted.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

BLOCKS = ["green_block", "blue_block", "red_block"]
LIFT_M = 0.02
SHUT_MM = 12.0  # T2 holds the empty close until the opening is < 12 mm
OPEN_MM = 30.0
LIGHT_RANGE = ((2500.0, 8000.0), (3000.0, 6500.0))  # my_specs/image_augmentation.ttl (= eval file)

DS = Path("datasets/physical-ai26-toy-blocks")
RAW = "raw"
DATASETS = [
    # key, label, LeRobot folder(s) to read, store name for the coverage numbers
    ("merged62", "merged-62", [DS / "toy-blocks-merged-62-20261212"], "merged62"),
    ("light24", "lighting-supplement-24", [DS / "toy-blocks-lighting-supplement-24-20261217"], "light24"),
    ("t1", "t1-green-rows (trial+part1)", [DS / "toy-blocks-t1-green-rows/trial", DS / "toy-blocks-t1-green-rows/part1"], "t1-all"),
    ("t2", "t2-recovery (trial+part1)", [DS / "toy-blocks-t2-recovery/trial", DS / "toy-blocks-t2-recovery/part1"], "t2-all"),
]
R40 = DS / "toy-blocks-r42-reproduction-evidence/02-R40-placement"


def read_table(root: Path) -> pa.Table:
    return pa.concat_tables([pq.read_table(p) for p in sorted((root / "data").glob("**/*.parquet"))])


# ---------------------------------------------------------------- combine
def cmd_combine(args) -> None:
    out: Path = args.out
    if out.exists():
        shutil.rmtree(out)
    (out / "data/chunk-000").mkdir(parents=True)
    tables, offset_ep, offset_idx, mapping = [], 0, 0, []
    for part in args.parts:
        t = read_table(part)
        eps = sorted(set(t.column("episode_index").to_pylist()))
        mapping += [{"part": str(part), "episode_index": e, "combined_episode_index": e + offset_ep} for e in eps]
        t = t.set_column(t.schema.get_field_index("episode_index"), "episode_index", pc.add(t.column("episode_index"), offset_ep))
        t = t.set_column(t.schema.get_field_index("index"), "index", pc.add(t.column("index"), offset_idx))
        tables.append(t)
        offset_ep += len(eps)
        offset_idx += t.num_rows
    table = pa.concat_tables(tables)
    pq.write_table(table, out / "data/chunk-000/file-000.parquet")
    last = args.parts[-1]
    (out / "meta").mkdir()
    info = json.loads((last / "meta/info.json").read_text())
    for p in args.parts[:-1]:
        other = json.loads((p / "meta/info.json").read_text())
        if other["features"] != info["features"] or other["fps"] != info["fps"]:
            raise SystemExit(f"{p}: features/fps differ from {last}; not combining")
    info["total_episodes"], info["total_frames"] = offset_ep, table.num_rows
    (out / "meta/info.json").write_text(json.dumps(info, indent=4))
    tasks = [pq.read_table(p / "meta/tasks.parquet").to_pydict() for p in args.parts]
    if any(t != tasks[0] for t in tasks):
        raise SystemExit("tasks.parquet differs between parts; not combining")
    shutil.copy(last / "meta/tasks.parquet", out / "meta/tasks.parquet")
    (out / "combine_manifest.json").write_text(json.dumps({"parts": [str(p) for p in args.parts], "episodes": mapping}, indent=2))
    print(f"wrote {out}: {offset_ep} episodes, {table.num_rows} frames")


# ---------------------------------------------------------------- summary
def close_events(grip: np.ndarray):
    closed = grip < 0
    starts = np.where(closed & ~np.r_[False, closed[:-1]])[0]
    ends = np.where(closed & ~np.r_[closed[1:], False])[0]
    return list(zip(starts, ends))


def episode_metrics(e: dict) -> dict:
    a = np.stack(e["action"])
    s = np.stack(e["observation.state"])
    w = (s[:, 7] + s[:, 8]) * 1000.0
    grip = a[:, 7]
    pos = {b: np.stack(e[f"object_position.{b}"]) for b in BLOCKS}
    events = close_events(grip)
    empty, regrasp = 0, 0
    for st, en in events:
        rise = max(pos[b][st:en + 1, 2].max() - pos[b][st, 2] for b in BLOCKS)
        if rise < LIFT_M:
            empty += 1
            if en + 1 < len(grip):  # opened again after the empty close
                regrasp += 1
    starts_shut = bool(w[0] < SHUT_MM)
    opens_later = bool(starts_shut and (w > OPEN_MM).any())
    light = np.stack(e["lighting.rect_light"])
    numeric = [a, s, light] + list(pos.values())
    return {
        "frames": len(a),
        "min_w_mm": float(w.min()),
        "first_w_mm": float(w[0]),
        "first_action_gripper": float(grip[0]),
        "n_close": len(events),
        "n_empty_close": empty,
        "n_empty_then_open": regrasp,
        "starts_shut": starts_shut,
        "starts_shut_then_open": opens_later,
        "frames_w_below_shut": int((w < SHUT_MM).sum()),
        "light": [float(v) for v in light[0]],
        "light_span": float(np.abs(light - light[0]).max()),
        "light_in_range": bool(LIGHT_RANGE[0][0] <= light[0, 0] <= LIGHT_RANGE[0][1] and LIGHT_RANGE[1][0] <= light[0, 1] <= LIGHT_RANGE[1][1]),
        "nonfinite": int(sum((~np.isfinite(x)).sum() for x in numeric)),
        "first_frame_index": int(e["frame_index"][0]),
        "green_first": [float(v) for v in pos["green_block"][0]],
    }


def dataset_metrics(roots: list[Path]) -> dict:
    eps = []
    info_totals, actual_totals, index_issues = [], [], []
    features = None
    for root in roots:
        info = json.loads((root / "meta/info.json").read_text())
        info_totals.append((info["total_episodes"], info["total_frames"]))
        f = {k: v for k, v in info["features"].items() if not k.startswith("observation.images")}
        features = f if features is None else features
        t = read_table(root).to_pandas()
        t = t.sort_values(["episode_index", "frame_index"])
        actual_totals.append((int(t["episode_index"].nunique()), len(t)))
        # index / frame_index / timestamp consistency (light24's README says one batch had its indexes reconstructed)
        fi = t.groupby("episode_index")["frame_index"]
        index_issues.append({
            "root": str(root),
            "index_is_0_to_n": bool((np.sort(t["index"].to_numpy()) == np.arange(len(t))).all()),
            "frame_index_contiguous": bool(((fi.transform("min") == 0) & (fi.transform("max") == fi.transform("size") - 1)).all() and not t.duplicated(["episode_index", "frame_index"]).any()),
            "max_timestamp_error_s": float(np.abs(t["timestamp"].to_numpy() - t["frame_index"].to_numpy() / info["fps"]).max()),
            "task_index_values": sorted(set(int(v) for v in t["task_index"])),
        })
        for _, g in t.groupby("episode_index"):
            eps.append(episode_metrics({c: g[c].tolist() for c in g.columns}))
    frames = [e["frames"] for e in eps]
    return {
        "episodes": len(eps),
        "frames": int(sum(frames)),
        "frames_per_episode": sorted(set(frames)),
        "info_totals": info_totals,
        "info_totals_match": info_totals == actual_totals,
        "index_checks": index_issues,
        "min_w_mm": min(e["min_w_mm"] for e in eps),
        "min_w_mm_per_episode_range": [min(e["min_w_mm"] for e in eps), max(e["min_w_mm"] for e in eps)],
        "close_events_per_episode": sorted(set(e["n_close"] for e in eps)),
        "episodes_with_empty_close": sum(e["n_empty_close"] > 0 for e in eps),
        "episodes_with_empty_then_open": sum(e["n_empty_then_open"] > 0 for e in eps),
        "episodes_starting_shut": sum(e["starts_shut"] for e in eps),
        "episodes_starting_shut_then_open": sum(e["starts_shut_then_open"] for e in eps),
        "first_action_gripper_values": sorted(set(e["first_action_gripper"] for e in eps)),
        "max_light_span": max(e["light_span"] for e in eps),
        "episodes_light_out_of_range": sum(not e["light_in_range"] for e in eps),
        "nonfinite_values": sum(e["nonfinite"] for e in eps),
        "first_frame_index_values": sorted(set(e["first_frame_index"] for e in eps)),
        "features": features,
        "per_episode": eps,
    }


def coverage_from_verify(path: Path) -> dict:
    j = json.loads(path.read_text())
    out = {"passed": j["passed"], "violations": [], "warnings": []}
    for check in j["checks"]:
        out["violations"] += [v["message"] for v in check["violations"]]
        out["warnings"] += [v["message"] for v in check["warnings"]]
        out[check["spec"] + "_passed"] = check["passed"]
        for axis in check["axes"]:
            for c in axis.get("coverage", []):
                name = c.get("object_name") or c.get("light")
                counts = c["counts"]  # counts[j][i]: row = y / colour temperature, column = x / intensity
                out[name] = {
                    "counts": counts,
                    "cells_ge1": sum(v >= 1 for row in counts for v in row),
                    "cells_ge3": sum(v >= 3 for row in counts for v in row),
                    "in_area": sum(v for row in counts for v in row),
                }
    return out


def r40_metrics() -> dict:
    manifest = json.loads((R40 / "expert_manifest.json").read_text())
    clips = []
    for c in manifest["clips"]:
        d = next((R40 / c["name"]).glob("clip-*"))
        z = np.load(d / "expert.npz", allow_pickle=False)
        r = json.loads((d / "result.json").read_text())
        w = (z["state"][:, 7] + z["state"][:, 8]) * 1000.0
        grip = z["action"][:, 7]
        ev = close_events(grip)
        clips.append({
            "name": c["name"], "manifest_frames": c["frames"], "npz_steps": int(len(z["ticks"])), "result_ticks": r["ticks"],
            "action_shape": list(z["action"].shape), "state_shape": list(z["state"].shape),
            "ticks_contiguous": bool((np.diff(z["ticks"]) == 1).all()), "trigger_tick": r["trigger_tick"],
            "first_tick": int(z["ticks"][0]), "stages": r["stages"], "stop": r["stop"], "accepted": r["accepted"],
            "min_w_mm": float(w.min()), "first_w_mm": float(w[0]), "last_w_mm": float(w[-1]),
            "first_grip": float(grip[0]), "last_grip": float(grip[-1]), "n_close_runs": len(ev),
            "close_then_open": bool(len(ev) and ev[0][1] + 1 < len(grip)),
            "nonfinite": int((~np.isfinite(z["action"])).sum() + (~np.isfinite(z["state"])).sum()),
            "event_keys": sorted(r["events"][0].keys()),
        })
    return {"clips": clips, "total_steps": sum(c["npz_steps"] for c in clips), "manifest": {k: v for k, v in manifest.items() if k != "clips"}}


def vs_merged62(summary: dict, out: Path) -> dict:
    """Each dataset next to merged-62 on store.py's own cell counts, and the P1 compare results per store.

    store.py compare only takes rollout logs, so the dataset-vs-dataset part is done here:
    - union: merged-62 counts + this dataset's counts (cells with >= 3 / >= 1 episodes)
    - in_merged62_cells: how many of this dataset's in-area episodes fall in cells merged-62 already
      covers (>= 3), i.e. how much of it repeats merged-62 rather than filling its gaps
    """
    base = summary["merged62"]["coverage"]
    res = {}
    for key, _, _, store in DATASETS:
        cov = summary[key]["coverage"]
        r = {}
        for name in ("green_block", "rect_light"):
            a, b = np.array(base[name]["counts"]), np.array(cov[name]["counts"])
            u = a + b
            r[name] = {"union_cells_ge3": int((u >= 3).sum()), "union_cells_ge1": int((u >= 1).sum()),
                       "in_merged62_cells": int(b[a >= 3].sum()), "in_area": int(b.sum()),
                       "new_cells_ge1": int(((a < 3) & (b >= 1)).sum())}
        p1 = {}
        for k in ("A10k", "A20k", "A50k"):
            j = json.loads((out / RAW / f"compare-{store}-{k}.json").read_text())
            p1[k] = {c["spec"]: c["runs_in_distribution"] for c in j["comparisons"]}
            p1[k]["both"] = j["combined"][0]["runs_in_distribution"] if j["combined"] else None
            p1[k]["runs"] = j["comparisons"][0]["runs"]
        r["p1_runs_in_distribution"] = p1
        res[key] = r
    return res


def cmd_summary(args) -> None:
    out: Path = args.out
    summary = {}
    for key, label, roots, store in DATASETS:
        m = dataset_metrics(roots)
        m["label"] = label
        m["roots"] = [str(r) for r in roots]
        m["coverage"] = coverage_from_verify(out / RAW / f"verify-{store}.json")
        summary[key] = m
    base = summary["merged62"]["features"]
    for key in summary:
        summary[key]["features_equal_merged62"] = summary[key].pop("features") == base
    summary["r40"] = r40_metrics()
    summary["vs_merged62"] = vs_merged62(summary, out)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    lines = ["# Counts per dataset (generated by scripts/analysis/store_verify_extra.py summary)", ""]
    for key, m in summary.items():
        if key in ("r40", "vs_merged62"):
            continue
        cov = m["coverage"]
        lines += [f"## {m['label']}", "",
                  f"- Episodes {m['episodes']}, total frames {m['frames']}, frames per episode {m['frames_per_episode']}; info.json totals {m['info_totals']}; schema equal to merged-62: {m['features_equal_merged62']}",
                  f"- Minimum gripper opening {m['min_w_mm']:.1f} mm (per-episode minimum range {m['min_w_mm_per_episode_range'][0]:.1f}–{m['min_w_mm_per_episode_range'][1]:.1f}); closes per episode {m['close_events_per_episode']}",
                  f"- Episodes with an empty close {m['episodes_with_empty_close']}; reopened after an empty close {m['episodes_with_empty_then_open']}; fingers already shut at the start {m['episodes_starting_shut']}, of which opened later {m['episodes_starting_shut_then_open']}; first-frame gripper action values {m['first_action_gripper_values']}",
                  f"- Maximum lighting change within an episode {m['max_light_span']}; episodes outside the evaluation range {m['episodes_light_out_of_range']}; non-finite values {m['nonfinite_values']}; info.json totals match parquet {m['info_totals_match']}",
                  "- Index checks: " + "; ".join(f"{Path(c['root']).name}: index 0..N-1 {c['index_is_0_to_n']}, frame_index contiguous {c['frame_index_contiguous']}, max timestamp error {c['max_timestamp_error_s']:.2g} s, task_index {c['task_index_values']}" for c in m["index_checks"]),
                  "", "Green block 3×3 (rows = y low to high, columns = x small to large) and lighting 3×3 (rows = colour temperature low to high, columns = intensity low to high):", ""]
        for name in ("green_block", "rect_light"):
            c = cov[name]
            lines.append(f"- {name}: cells with ≥3 episodes {c['cells_ge3']}/9, with ≥1 episode {c['cells_ge1']}/9, episodes in range {c['in_area']}; counts = {c['counts']}")
        lines.append("")
    r = summary["r40"]
    lines += ["## R40 three placement-correction clips", "", f"- Total steps {r['total_steps']}"]
    for c in r["clips"]:
        lines.append(f"- {c['name']}: {c['npz_steps']} steps (manifest {c['manifest_frames']}), action {c['action_shape']}, state {c['state_shape']}, "
                     f"minimum gripper opening {c['min_w_mm']:.1f} mm, first-step gripper {c['first_grip']}, last {c['last_grip']}, stages {c['stages']}")
    lines += ["", "## Cells after merging with merged-62 (store.py counts added) and P1 compare runs in distribution", ""]
    for key, r in summary["vs_merged62"].items():
        g, l = r["green_block"], r["rect_light"]
        p1 = "; ".join(f"{k} position {v['object_pose']}/{v['runs']}, lighting {v['image_augmentation']}/{v['runs']}, both axes {v['both']}/{v['runs']}" for k, v in r["p1_runs_in_distribution"].items())
        lines.append(f"- {key}: green merged-62 + this dataset cells ≥3 {g['union_cells_ge3']}/9; of this dataset's {g['in_area']} episodes in range, {g['in_merged62_cells']} fall in cells merged-62 already covers; "
                     f"lighting merged-62 + this dataset cells ≥3 {l['union_cells_ge3']}/9, ≥1 {l['union_cells_ge1']}/9; of this dataset's {l['in_area']} episodes, {l['in_merged62_cells']} fall in cells merged-62 already covers. P1: {p1}")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print((out / "summary.md").read_text())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("combine")
    c.add_argument("--parts", nargs="+", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.set_defaults(func=cmd_combine)
    s = sub.add_parser("summary")
    s.add_argument("--out", type=Path, required=True)
    s.set_defaults(func=cmd_summary)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
