"""Failure episodes of R42 (Ella re-run, Cloud run) and R53 against the training data: pairing, failure
list, green-start coverage distance, and the "empty close then retry" state gap.

Usage (repo root; scipy only for the Mann-Whitney test, not a project dependency):
  uv run --with scipy python scripts/analysis/failure_data_gap.py --out results/2026-12-19_failure-data-gap

Inputs (downloaded without videos to datasets/physical-ai26-toy-blocks/, git-ignored):
  toy-blocks-ella-eval/E2d-cloud-decoder2-50k-TE001-48.jsonl (+ -diag/: episode-NN/block-positions.json, gripper/*.csv)
  toy-blocks-r42-reproduction-evidence/01-public48/50K-seed42.jsonl
  r53-model-eval/evaluation-48.jsonl (model repo toy-blocks-act-decoder1-lighting86-expert3-50k-temporal001-20261219)
  training: toy-blocks-merged-62-20261212, toy-blocks-lighting-supplement-24-20261217, R40 expert.npz clips

Definitions (fixed in PREREGISTRATION.md / the task before looking at results):
  - pairing: three block start xyz and rect_light (intensity, K); tolerance 0.1 mm and 1 unit
  - earliest failing stage: only "was it lifted" (z rose > 2 cm above its start, block-positions.json),
    in demo order green -> blue -> red. The "in box" result of e2/stage_breakdown.py is NOT used.
  - green dx/dy relative to (3.45, 0.82) m
  - lighting cell: my_specs/image_augmentation.ttl, 3x3 over intensity 2500-8000, 3000-6500 K; I<i>T<j>
  - first close opening: settled_w_m of the first close event in gripper/gripper_events.csv (wrist-video
    estimate, scripts/analysis/gripper_video_ella.py); only the Ella run has it
  - coverage distance: green (x, y) start to the nearest training demo green first-frame (x, y), mm;
    training starts = merged-62 + lighting-24 (R40 clips start mid-episode, no start position)
  - state gap: a frame with finger opening < 5 mm (empty close) followed later by opening > 30 mm (retry)
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

D = Path("datasets/physical-ai26-toy-blocks")
ELLA = D / "toy-blocks-ella-eval/E2d-cloud-decoder2-50k-TE001-48.jsonl"
DIAG = D / "toy-blocks-ella-eval/E2d-cloud-decoder2-50k-TE001-48-diag"
VIDEO = "eval-videos/E2d-cloud-decoder2-50k-TE001-48-diag/episode-{:02d}/"
CLOUD = D / "toy-blocks-r42-reproduction-evidence/01-public48/50K-seed42.jsonl"
R53 = D / "r53-model-eval/evaluation-48.jsonl"
TRAIN = {"merged-62": D / "toy-blocks-merged-62-20261212", "lighting-24": D / "toy-blocks-lighting-supplement-24-20261217"}
R40 = D / "toy-blocks-r42-reproduction-evidence/02-R40-placement"
CENTER = (3.45, 0.82)
LIGHT = ((2500.0, 8000.0), (3000.0, 6500.0))
BOX_POS = (3.0, 0.8000001907348633)  # storage box, rotated +90 deg about z (header of the rollout logs)
POS_TOL_MM, LIGHT_TOL = 0.1, 1.0
LIFT_M = 0.02
EMPTY_MM, REOPEN_MM = 5.0, 30.0
BLOCKS = ("green_block", "blue_block", "red_block")


def light_cell(i: float, t: float) -> str:
    def idx(v, lo, hi):
        return int(min(max(np.floor((v - lo) * 3 / (hi - lo)), 0), 2))
    return f"I{idx(i, *LIGHT[0])}T{idx(t, *LIGHT[1])}"


def load_run(path: Path, run: str) -> list[dict]:
    eps = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r.get("type") == "header":
            continue
        op, li = r["factors"]["object_position"], r["factors"]["lighting"]["rect_light"]
        eps.append({
            "run": run, "episode": r["episode"], "seed": r.get("seed"), "status": r["status"],
            "pos": {b: [float(v) for v in op[b]] for b in BLOCKS}, "light": [float(v) for v in li],
            "green_dx_mm": (op["green_block"][0] - CENTER[0]) * 1000, "green_dy_mm": (op["green_block"][1] - CENTER[1]) * 1000,
            "light_cell": light_cell(*li),
        })
    return eps


def key(e) -> np.ndarray:
    return np.array([v * 1000 for b in BLOCKS for v in e["pos"][b]])


def pair(a: list[dict], b: list[dict]):
    pairs = []
    for x in a:
        m = [y for y in b if np.abs(key(x) - key(y)).max() <= POS_TOL_MM and np.abs(np.array(x["light"]) - np.array(y["light"])).max() <= LIGHT_TOL]
        if len(m) == 1:
            pairs.append((x, m[0]))
        elif len(m) > 1:
            raise SystemExit(f"{x['run']} episode {x['episode']}: {len(m)} candidates within tolerance; not pairing")
    if len({id(y) for _, y in pairs}) != len(pairs):
        raise SystemExit("pairing is not one-to-one; not pairing")
    nearest = {x["episode"]: min(np.abs(key(x) - key(y)).max() for y in b) for x in a}
    return pairs, nearest


def ella_stage_and_gripper(ep: int) -> dict:
    """ep is the 0-based rollout episode; diag folder episode-NN is ep + 1 (checked against the start position)."""
    j = json.loads((DIAG / f"episode-{ep + 1:02d}" / "block-positions.json").read_text())
    s = j["samples"]
    z = {b: np.array([x["box_frame_m"][b][2] for x in s]) for b in BLOCKS}
    rise = {b: float(z[b].max() - z[b][0]) for b in BLOCKS}
    lifted = {b: rise[b] > LIFT_M for b in BLOCKS}
    first = next((b for b in BLOCKS if not lifted[b]), None)
    # first sample in world xy (box frame rotated +90 deg about z), all three blocks, to check the mapping
    start_world = {b: (BOX_POS[0] - s[0]["box_frame_m"][b][1], BOX_POS[1] + s[0]["box_frame_m"][b][0]) for b in BLOCKS}
    events = [r for r in csv.DictReader(open(DIAG / "gripper/gripper_events.csv")) if r["episode"] == f"episode-{ep + 1:02d}"]
    fc = events[0] if events else None
    w = float(fc["settled_w_m"]) * 1000 if fc and fc["settled_w_m"] not in ("", "nan") else None
    return {
        "rise_mm": {b: round(rise[b] * 1000, 1) for b in BLOCKS}, "lifted": lifted,
        "earliest_fail": f"{first.split('_')[0]} not lifted" if first else "all three lifted (later placement not judged)",
        "out_of_order": bool(not lifted["green_block"] and (lifted["blue_block"] or lifted["red_block"])),
        "start_from_diag": start_world,
        "first_close_t_s": float(fc["t_close"]) if fc else None, "first_close_w_mm": w, "first_close_outcome": fc["outcome"] if fc else None,
        "n_close": len(events), "n_empty": sum(r["outcome"] == "empty" for r in events),
        "n_empty_reopened": sum(r["outcome"] == "empty" and r["reopened"] == "True" for r in events),
    }


def training_starts() -> dict[str, np.ndarray]:
    out = {}
    for name, root in TRAIN.items():
        t = pq.read_table(root / "data/chunk-000/file-000.parquet", columns=["episode_index", "frame_index", "object_position.green_block"]).to_pandas()
        t = t.sort_values(["episode_index", "frame_index"]).groupby("episode_index").first()
        out[name] = np.array([[p[0], p[1]] for p in t["object_position.green_block"]])
    return out


def training_light_cells() -> dict[str, int]:
    from collections import Counter
    c = Counter()
    for root in TRAIN.values():
        t = pq.read_table(root / "data/chunk-000/file-000.parquet", columns=["episode_index", "frame_index", "lighting.rect_light"]).to_pandas()
        for li in t.sort_values(["episode_index", "frame_index"]).groupby("episode_index").first()["lighting.rect_light"]:
            c[light_cell(*li)] += 1
    return dict(c)


def state_gap() -> dict:
    """Empty close (< 5 mm) followed by a re-open (> 30 mm), from observation.state finger joints."""
    def segs(w):
        n, frames, i = 0, int((w < EMPTY_MM).sum()), 0
        shut = np.where(w < EMPTY_MM)[0]
        while i < len(shut):
            later = np.where(w[shut[i]:] > REOPEN_MM)[0]
            if not len(later):
                break
            n += 1
            nxt = shut[i] + later[0]
            i = np.searchsorted(shut, nxt)
        return n, frames

    res = {}
    for name, root in TRAIN.items():
        t = pq.read_table(root / "data/chunk-000/file-000.parquet", columns=["episode_index", "frame_index", "observation.state"]).to_pandas()
        t = t.sort_values(["episode_index", "frame_index"])
        eps, segments, frames, mins = 0, 0, 0, []
        for _, g in t.groupby("episode_index"):
            s = np.stack(g["observation.state"].values)
            w = (s[:, 7] + s[:, 8]) * 1000
            n, f = segs(w)
            eps += n > 0; segments += n; frames += f; mins.append(w.min())
        res[name] = {"episodes": int(t["episode_index"].nunique()), "episodes_with_segment": int(eps), "segments": int(segments),
                     "frames_below_5mm": int(frames), "min_opening_mm": float(min(mins))}
    clips = sorted(R40.glob("*/clip-*/expert.npz"))
    segments = frames = eps = 0
    mins = []
    for c in clips:
        s = np.load(c, allow_pickle=False)["state"]
        w = (s[:, 7] + s[:, 8]) * 1000
        n, f = segs(w)
        eps += n > 0; segments += n; frames += f; mins.append(w.min())
    res["R40"] = {"episodes": len(clips), "episodes_with_segment": int(eps), "segments": int(segments), "frames_below_5mm": int(frames), "min_opening_mm": float(min(mins))}
    return res


def mw(fail: list[float], ok: list[float]) -> dict:
    from scipy.stats import mannwhitneyu
    if not fail or not ok:
        return {"n_fail": len(fail), "n_ok": len(ok)}
    r = mannwhitneyu(fail, ok, alternative="greater")
    r2 = mannwhitneyu(fail, ok, alternative="two-sided")
    return {"n_fail": len(fail), "n_ok": len(ok), "median_fail": float(np.median(fail)), "median_ok": float(np.median(ok)),
            "max_fail": float(max(fail)), "max_ok": float(max(ok)), "U": float(r.statistic), "p_greater": float(r.pvalue), "p_two_sided": float(r2.pvalue),
            "auc_fail_farther": float(r.statistic / (len(fail) * len(ok)))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    out = ap.parse_args().out
    runs = {"R42-Ella": load_run(ELLA, "R42-Ella"), "R42-Cloud": load_run(CLOUD, "R42-Cloud"), "R53": load_run(R53, "R53")}

    # 1. pairing
    pairs, nearest = pair(runs["R42-Ella"], runs["R42-Cloud"])
    paired_e = {x["episode"] for x, _ in pairs}
    paired_c = {y["episode"] for _, y in pairs}
    cat = {"both_failed": [], "mixed": [], "both_succeeded": []}
    for x, y in pairs:
        f = (x["status"] == "failed") + (y["status"] == "failed")
        cat[["both_succeeded", "mixed", "both_failed"][f]].append((x, y))

    # 2. failures + 3. coverage
    tr = training_starts()
    allxy = np.vstack(list(tr.values()))
    tcells = training_light_cells()
    for e in (e for r in runs.values() for e in r):
        g = np.array(e["pos"]["green_block"][:2])
        d = np.hypot(*(allxy - g).T) * 1000
        e["nn_dist_mm"] = float(d.min())
        e["nn_source"] = "merged-62" if d.argmin() < len(tr["merged-62"]) else "lighting-24"
        e["train_eps_in_light_cell"] = tcells.get(e["light_cell"], 0)
        e["video"] = None
        if e["run"] == "R42-Ella":
            e.update(ella_stage_and_gripper(e["episode"]))
            sd = e.pop("start_from_diag")  # own episode <= 0.16 mm, any other episode >= 10.75 mm (checked)
            assert max(abs(sd[b][i] - e["pos"][b][i]) for b in BLOCKS for i in (0, 1)) < 1e-3, f"diag mapping {e['episode']}"
            e["video"] = VIDEO.format(e["episode"] + 1)
    ella_by_ep = {e["episode"]: e for e in runs["R42-Ella"]}
    for x, y in pairs:
        y["paired_with_ella_episode"] = x["episode"]
        y["video_same_start_other_run"] = x["video"]
        x["paired_with_cloud_episode"] = y["episode"]

    tests = {}
    for name, r in runs.items():
        tests[name] = mw([e["nn_dist_mm"] for e in r if e["status"] == "failed"], [e["nn_dist_mm"] for e in r if e["status"] == "succeeded"])
    allr = [e for r in runs.values() for e in r]
    tests["combined (144 episodes)"] = mw([e["nn_dist_mm"] for e in allr if e["status"] == "failed"], [e["nn_dist_mm"] for e in allr if e["status"] == "succeeded"])
    # one entry per start: R42 paired starts count once (failed if failed in either run), unpaired R42 starts, R53
    dedup = [(x["nn_dist_mm"], "failed" in (x["status"], y["status"])) for x, y in pairs]
    dedup += [(e["nn_dist_mm"], e["status"] == "failed") for e in runs["R42-Ella"] if e["episode"] not in paired_e]
    dedup += [(e["nn_dist_mm"], e["status"] == "failed") for e in runs["R42-Cloud"] if e["episode"] not in paired_c]
    dedup += [(e["nn_dist_mm"], e["status"] == "failed") for e in runs["R53"]]
    tests["one per start (a paired R42 start counts as failed if either run failed)"] = mw([d for d, f in dedup if f], [d for d, f in dedup if not f])

    result = {
        "pairing": {"tolerance": {"pos_mm": POS_TOL_MM, "light": LIGHT_TOL}, "pairs": len(pairs),
                    "ella_only": sorted(set(ella_by_ep) - paired_e), "cloud_only": sorted({e["episode"] for e in runs["R42-Cloud"]} - paired_c),
                    "nearest_max_abs_mm_for_unpaired_ella": {k: round(v, 2) for k, v in nearest.items() if k not in paired_e},
                    "categories": {k: [(x["episode"], y["episode"]) for x, y in v] for k, v in cat.items()}},
        "tests": tests, "training_light_cells": tcells,
        "training_starts": {k: len(v) for k, v in tr.items()},
        "state_gap": state_gap(),
        "episodes": allr,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=float) + "\n")
    with open(out / "episodes.csv", "w", newline="") as f:
        cols = ["run", "seed", "episode", "status", "green_dx_mm", "green_dy_mm", "light_cell", "nn_dist_mm", "nn_source", "earliest_fail",
                "first_close_w_mm", "first_close_outcome", "n_empty", "n_empty_reopened", "paired_with_cloud_episode", "paired_with_ella_episode", "video", "video_same_start_other_run"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for e in allr:
            w.writerow({k: (round(v, 1) if isinstance(v, float) else v) for k, v in e.items()})
    print(json.dumps({k: result[k] for k in ("pairing", "tests", "training_light_cells", "training_starts", "state_gap")}, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
