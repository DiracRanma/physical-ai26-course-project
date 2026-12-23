#!/usr/bin/env python3
"""Preregistered analysis: single-decoder first-grasp model trained from scratch on 182 demos (YAW-FG).

Implements e2/yaw-firstgrasp-prereg/PREREGISTRATION.md:
  primary    NEW-50K vs R53-50K on the 48 fixed scenes (seeds 532901-532912), non-inferiority check
  secondary  NEW-50K vs R53-50K on official seed 42 (paired by starts); NEW-50K vs R64-FT5K (descriptive)
  selection  best NEW checkpoint on seed 42, which must also be reported on the 48 fixed scenes
  yaw        NEW checkpoints vs R64-FT5K and R53-50K on the all-angle held-out scenes (paired by scene ID)

Rollout JSONLs, in either format:
  - scripts/rollout.py / rollout_four_recorded.py: a header line, then {"type": "episode", "episode", "status",
    "factors": {"object_position", "lighting"}, "instruction"} (Cloud's evaluations/official-seed42/*/rollout.jsonl,
    our VERIFY_FINAL/*.jsonl)
  - Cloud's fixed-scene file: {"batch", "seed", "episode", "status", "factors"} per line, no header (evaluation-48.jsonl)
  For the held-out scenes each episode line also needs "scene_id" (or "scene"); without it, rows are mapped to the
  scene list in order, with a warning.
Optional per-run diagnostics in a directory DIAG, in either format:
  - DIAG/gripper/gripper_events.csv + DIAG/episode-NN/block-positions.json (rollout_four_recorded.py +
    e2/gripper_wrist.py, as in VERIFY_FINAL/<run>-diag/)
  - DIAG/episode-NN/trace.npz with joint_pos (T, 9) and block_xyz (T, 3, 3) at 60 Hz (Cloud's trace format,
    scripts/analysis/gripper_trace_cloud.py); close events are computed with e2/gripper_common.py on a 0.5 s grid
`episode-NN` is the NN-th episode line of the JSONL (NN = row + 1), not a scene name.

Usage:
  python e2/yaw-firstgrasp-prereg/analyze_yaw_firstgrasp.py --config runs.json --out <dir>
runs.json (paths relative to the config file):
  {"seed42":           {"NEW-10K": {"jsonl": "...", "diag": "..."}, "NEW-50K": {...}, "NEW-70K": {...}, "NEW-100K": {...}},
   "controls_seed42":  {"R53-50K": {...}, "R64-FT5K": {...}},
   "fixed48":          {"NEW-50K": {...}, "NEW-<selected step>": {...}},     # NEW-50K and the selected checkpoint
   "controls_fixed48": {"R53-50K": {"jsonl": ".../evaluation-48.jsonl"}},
   "yaw_holdout":      {"scenes": "holdout_scenes.json",                      # optional until Cloud provides it
                        "runs": {"NEW-50K": {...}, ..., "R64-FT5K": {...}, "R53-50K": {...}}}}
holdout_scenes.json: [{"scene_id", "light": [intensity, K], "green"|"blue"|"red": {"xyz": [x, y, z], "yaw_deg"}}]
(the scripts/analysis/yaw72_verify.py --holdout format).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # e2/gripper_common.py (byte-identical to scripts/analysis/gripper_common.py)
import gripper_common as gc  # noqa: E402

B3 = ("green_block", "blue_block", "red_block")
POS_TOL_MM, LIGHT_TOL = 0.1, 1.0      # VERIFY_FINAL starts_check / pairing tolerances
LIFT_M = 0.02                         # verify_final_posthoc.py LIFT_M: z above the reference sample
MIN_PAIRS = 24                        # seed 42 / fixed scenes: fewer paired starts -> no decision
ALPHA = 0.05                          # exact McNemar p below this: "improved" / "worse"
DIRECTION_MARGIN = 3                  # |b - c| >= 3 with p >= ALPHA: "directionally better/worse (not significant)"
NEW_STEPS = ("NEW-10K", "NEW-50K", "NEW-70K", "NEW-100K")
PRIMARY_NEW, PRIMARY_CONTROL = "NEW-50K", "R53-50K"
YAW_HEADLINE = ("NEW-50K", "R64-FT5K")
OFFICIAL_EVAL_SHA256 = "e14a0997c2c786ecbf1511824ad2f3ed17d164f7793d1e38441e28088ddb0813"
FIXED_SEEDS = set(range(532901, 532913))  # 12 seeds x 4 envs = 48 fixed scenes
GRID_S = 0.5
HOLD_S, END_TOL_S = 1.0, 1.0           # stable-lift rule (PREREGISTRATION.md, secondary metric 2)


# ------------------------------------------------------------------------------------------ helpers
def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value (binomial on the discordant pairs, p = 0.5)."""
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def min_b_significant(c: int) -> int:
    """Smallest b > c with exact McNemar p < ALPHA."""
    b = c + 1
    while mcnemar_exact(b, c) >= ALPHA:
        b += 1
    return b


def label(b: int, c: int) -> str:
    """Preregistered labels; b = only NEW good, c = only control good."""
    if mcnemar_exact(b, c) < ALPHA:
        return "improved" if b > c else "worse"
    if b - c >= DIRECTION_MARGIN:
        return "directionally better (not significant)"
    if c - b >= DIRECTION_MARGIN:
        return "directionally worse (not significant)"
    return "no measurable effect"


def read_jsonl(path: Path, need_factors: bool = True) -> tuple[dict | None, list[dict]]:
    header, eps = None, []
    for line in (l for l in path.read_text().splitlines() if l.strip()):
        r = json.loads(line)
        if r.get("type") == "header":
            header = r
        elif r.get("type", "episode") == "episode":
            r = dict(r)
            r["_row"] = len(eps)
            eps.append(r)
    for r in eps:
        if r.get("status") not in ("succeeded", "failed"):
            raise ValueError(f"{path.name}: episode row {r['_row']} has status {r.get('status')!r}")
        f = r.get("factors") or {}
        has = not (set(B3) - set(f.get("object_position") or {})) and "rect_light" in (f.get("lighting") or {})
        if need_factors and not has:
            raise ValueError(f"{path.name}: episode row {r['_row']} lacks start positions or lighting")
        r["_has_factors"] = has
    return header, eps


def start_diff(x: dict, y: dict) -> tuple[float, float]:
    px, py = x["factors"]["object_position"], y["factors"]["object_position"]
    mm = max(abs(px[b][i] - py[b][i]) for b in B3 for i in range(3)) * 1000
    lx, ly = x["factors"]["lighting"]["rect_light"], y["factors"]["lighting"]["rect_light"]
    return mm, max(abs(lx[i] - ly[i]) for i in range(2))


def pair_by_start(a: list[dict], b: list[dict]):
    """One-to-one: each episode of a takes the closest unused episode of b within the tolerances.
    Pairs whose instructions differ (when both runs record one) are set aside, not used."""
    used, pairs, instr_mismatch = set(), [], []
    for x in a:
        best = None
        for j, y in enumerate(b):
            if j in used:
                continue
            mm, li = start_diff(x, y)
            if mm <= POS_TOL_MM and li <= LIGHT_TOL and (best is None or mm < best[1]):
                best = (j, mm, li)
        if best is None:
            continue
        used.add(best[0])
        y = b[best[0]]
        if x.get("instruction") is not None and y.get("instruction") is not None and x["instruction"] != y["instruction"]:
            instr_mismatch.append((x, y))
            continue
        pairs.append((x, y, best[1], best[2]))
    paired_a = {x["_row"] for x, *_ in pairs} | {x["_row"] for x, _ in instr_mismatch}
    return pairs, [x for x in a if x["_row"] not in paired_a], [y for j, y in enumerate(b) if j not in used], instr_mismatch


# ------------------------------------------------------------------------------------------ first close
def _stable_after(times, z_green, z_ref, t_from, t_until) -> bool:
    """Green held: one continuous run of samples in [t_from, t_until] with z - z_ref > LIFT_M that lasts at least
    HOLD_S and still holds within END_TOL_S of t_until (the reopen, or the last sample when the gripper never reopens).
    A block carried to the box is lowered into it just before the reopen, so the run may end up to END_TOL_S early;
    a block that slips out while the gripper stays closed ends the run earlier and fails."""
    sel = [(float(t), float(z)) for t, z in zip(times, z_green) if t_from <= t <= t_until]
    runs, start, last = [], None, None
    for t, z in sel:
        if z - z_ref > LIFT_M:
            start = t if start is None else start
            last = t
        elif start is not None:
            runs.append((start, last))
            start = None
    if start is not None:
        runs.append((start, last))
    return any(t1 - t0 >= HOLD_S and t_until - t1 <= END_TOL_S for t0, t1 in runs)


def first_close_from_csv(diag: Path, n_eps: int) -> dict[int, dict]:
    ev = pd.read_csv(diag / "gripper/gripper_events.csv")
    out = {}
    for row in range(n_eps):
        name = f"episode-{row + 1:02d}"
        e = ev[(ev.episode == name) & (ev.outcome != "truncated")].sort_values("t_close")
        bp_path = diag / name / "block-positions.json"
        rec = {"source": "gripper_events.csv", "n_close": int(len(e))}
        if len(e) == 0:
            out[row] = {**rec, "first_outcome": "no close", "first_empty": False, "green_first_lift": False, "green_stable": False}
            continue
        f = e.iloc[0]
        rec.update(first_outcome=f.outcome, first_block=f.block if isinstance(f.block, str) else "",
                   first_t_close=float(f.t_close), first_settled_w_m=float(f.settled_w_m) if pd.notna(f.settled_w_m) else None)
        rec["first_empty"] = f.outcome == "empty"
        rec["green_first_lift"] = f.outcome == "lift" and f.block == "green"
        stable = None
        if bp_path.is_file():
            bp = json.loads(bp_path.read_text())
            s = bp["samples"] + ([bp["final_pre_reset"]] if bp.get("final_pre_reset") else [])
            times = [x["sim_seconds"] for x in s]
            zg = [x["box_frame_m"]["green_block"][2] for x in s]
            t_until = float(f.t_reopen) if pd.notna(f.t_reopen) else times[-1]
            stable = rec["green_first_lift"] and _stable_after(times, zg, zg[0], float(f.t_close), t_until)
        rec["green_stable"] = stable
        out[row] = rec
    return out


def first_close_from_trace(diag: Path, n_eps: int, hz: int = 60) -> dict[int, dict]:
    out = {}
    for row in range(n_eps):
        p = diag / f"episode-{row + 1:02d}" / "trace.npz"
        if not p.is_file():
            continue
        z = np.load(p)
        w = z["joint_pos"][:, 7] + z["joint_pos"][:, 8]
        bz = z["block_xyz"][:, :, 2]
        idx = np.arange(0, len(w), int(GRID_S * hz))
        t = idx / hz
        events = [e for e in gc.close_events(t, w[idx], bz[idx]) if e["outcome"] != "truncated"]
        rec = {"source": "trace.npz", "n_close": len(events)}
        if not events:
            out[row] = {**rec, "first_outcome": "no close", "first_empty": False, "green_first_lift": False, "green_stable": False}
            continue
        f = events[0]
        rec.update(first_outcome=f["outcome"], first_block=f["block"], first_t_close=f["t_close"], first_settled_w_m=f["settled_w_m"])
        rec["first_empty"] = f["outcome"] == "empty"
        rec["green_first_lift"] = f["outcome"] == "lift" and f["block"] == "green"
        tt = np.arange(len(w)) / hz
        t_until = f["t_reopen"] if not math.isnan(f["t_reopen"]) else tt[-1]
        rec["green_stable"] = rec["green_first_lift"] and _stable_after(tt, bz[:, 0], bz[0, 0], f["t_close"], t_until)
        out[row] = rec
    return out


def first_close(diag: Path | None, n_eps: int) -> dict[int, dict]:
    if diag is None:
        return {}
    if (diag / "gripper/gripper_events.csv").is_file():
        return first_close_from_csv(diag, n_eps)
    return first_close_from_trace(diag, n_eps)



# ------------------------------------------------------------------------------------------ runs
class Run:
    def __init__(self, label: str, spec: dict, base: Path, need_factors: bool = True):
        self.label = label
        self.jsonl = (base / spec["jsonl"]).resolve()
        self.header, self.eps = read_jsonl(self.jsonl, need_factors)
        self.diag = (base / spec["diag"]).resolve() if spec.get("diag") else None
        self.fc = first_close(self.diag, len(self.eps))
        self.k = sum(r["status"] == "succeeded" for r in self.eps)
        self.n = len(self.eps)

    def summary(self) -> dict:
        lo, hi = wilson(self.k, self.n)
        h = self.header or {}
        d = {"run": self.label, "successes": self.k, "episodes": self.n, "rate": self.k / self.n if self.n else float("nan"),
             "wilson_lo": lo, "wilson_hi": hi, "diag_episodes": len(self.fc), "eval_sha256": h.get("eval_sha256"),
             "seed": h.get("seed"), "num_envs": h.get("num_envs"), "episode_length_s": h.get("episode_length_s")}
        if self.fc:
            fc = list(self.fc.values())
            st = [r["green_stable"] for r in fc if r["green_stable"] is not None]
            d.update(first_close_empty=sum(r["first_empty"] for r in fc),
                     green_first_close_lift=sum(r["green_first_lift"] for r in fc),
                     green_first_close_stable=sum(st) if st else None, green_stable_known=len(st))
        return d


def check_run(r: Run, warnings: list[str], seed: int | None) -> None:
    h = r.header or {}
    if seed is not None and (r.n != 48 or h.get("seed") not in (seed, None)):
        warnings.append(f"{r.label}: {r.n} episodes, seed {h.get('seed')} (expected 48 episodes, seed {seed})")
    if h.get("eval_sha256") not in (OFFICIAL_EVAL_SHA256, None):
        warnings.append(f"{r.label}: eval_sha256 {h['eval_sha256'][:12]}… is not the official script")
    if r.header is None and seed == 42:
        warnings.append(f"{r.label}: no header line (seed and eval script not recorded)")
    if r.diag is not None and len(r.fc) < r.n:
        warnings.append(f"{r.label}: diagnostics for {len(r.fc)}/{r.n} episodes")


def check_fixed(r: Run, warnings: list[str]) -> None:
    check_run(r, warnings, None)
    seeds = {e.get("seed") for e in r.eps}
    if r.n != 48 or (seeds != {None} and seeds != FIXED_SEEDS):
        warnings.append(f"{r.label}: {r.n} episodes, seeds {sorted(x for x in seeds if x is not None)} "
                        "(expected 48 episodes, seeds 532901-532912)")


# ------------------------------------------------------------------------------------------ held-out scenes
def load_scenes(path: Path) -> dict[str, dict]:
    scenes = {}
    for s in json.loads(path.read_text()):
        scenes[str(s["scene_id"])] = s
    return scenes


def assign_scenes(r: Run, scenes: dict[str, dict], warnings: list[str]) -> None:
    """Sets e["_scene"] (and e["_excluded"] for rows whose logged starts disagree with the scene list)."""
    ids = [e.get("scene_id", e.get("scene")) for e in r.eps]
    if all(i is None for i in ids):
        if r.n != len(scenes):
            warnings.append(f"{r.label}: no scene_id in the JSONL and {r.n} rows for {len(scenes)} scenes; run not used")
            ids = [None] * r.n
        else:
            warnings.append(f"{r.label}: no scene_id in the JSONL; rows mapped to the scene list in order")
            ids = list(scenes)
    seen = set()
    for e, i in zip(r.eps, ids):
        i = None if i is None else str(i)
        e["_scene"], e["_excluded"] = i, None
        if i is None:
            e["_excluded"] = "no scene"
        elif i not in scenes:
            e["_excluded"] = "scene not in the list"
        elif i in seen:
            e["_excluded"] = "duplicate scene"
        seen.add(i)
    # logged starts vs the scene list (positions 0.1 mm, light 1.0); yaw is not logged and cannot be checked
    checked, bad = 0, []
    for e in r.eps:
        if e["_excluded"] or not e["_has_factors"]:
            continue
        s = scenes[e["_scene"]]
        if not all(k in s and "xyz" in s[k] for k in ("green", "blue", "red")) or "light" not in s:
            continue
        op, li = e["factors"]["object_position"], e["factors"]["lighting"]["rect_light"]
        mm = max(abs(op[f"{k}_block"][j] - s[k]["xyz"][j]) for k in ("green", "blue", "red") for j in range(3)) * 1000
        dl = max(abs(li[j] - s["light"][j]) for j in range(2))
        checked += 1
        if mm > POS_TOL_MM or dl > LIGHT_TOL:
            bad.append((e, mm, dl))
    if checked and len(bad) > checked / 2:
        warnings.append(f"{r.label}: {len(bad)}/{checked} rows disagree with the scene list (frames may differ); "
                        "start check skipped, no row excluded")
    else:
        for e, mm, dl in bad:
            e["_excluded"] = f"starts differ from the scene list ({mm:.2f} mm, light {dl:.2f})"
    for e in r.eps:
        if e["_excluded"] and e["_excluded"] != "no scene":
            warnings.append(f"{r.label}: row {e['_row']} (scene {e['_scene']}) excluded: {e['_excluded']}")


def pair_by_scene(a: list[dict], b: list[dict]):
    bi = {y["_scene"]: y for y in b if not y["_excluded"]}
    pairs = [(x, bi[x["_scene"]], None, None) for x in a if not x["_excluded"] and x["_scene"] in bi]
    pa, pb = {x["_row"] for x, *_ in pairs}, {y["_row"] for _, y, *_ in pairs}
    return pairs, [x for x in a if x["_row"] not in pa], [y for y in b if y["_row"] not in pb], []


# ------------------------------------------------------------------------------------------ comparisons
def compare(a: Run, b: Run, by_scene: bool = False) -> dict:
    """Pair a (new) with b (control); McNemar on success and, where both have diagnostics, on the first-close
    metrics. b = only a succeeds, c = only b succeeds."""
    pairs, ua, ub, mism = (pair_by_scene if by_scene else pair_by_start)(a.eps, b.eps)
    rows = []
    for x, y, mm, li in pairs:
        r = {"new": a.label, "control": b.label, "scene_id": x.get("_scene"), "new_row": x["_row"],
             "new_episode": x.get("episode"), "control_row": y["_row"], "control_episode": y.get("episode"),
             "control_seed": y.get("seed"), "max_pos_diff_mm": None if mm is None else round(mm, 4),
             "max_light_diff": None if li is None else round(li, 4), "new_status": x["status"], "control_status": y["status"]}
        for tag, run, e in (("new", a, x), ("control", b, y)):
            f = run.fc.get(e["_row"])
            r[f"{tag}_first_empty"] = None if f is None else f["first_empty"]
            r[f"{tag}_green_stable"] = None if f is None else f["green_stable"]
        rows.append(r)
    t = pd.DataFrame(rows)
    out = {"new": a.label, "control": b.label, "paired": len(pairs), "instruction_mismatch_excluded": len(mism),
           "unpaired_new_rows": [x["_row"] for x in ua], "unpaired_control_rows": [y["_row"] for y in ub],
           "first_empty": None, "green_stable": None, "table": t}
    if len(t):
        sa, sb = t.new_status == "succeeded", t.control_status == "succeeded"
        b_, c_ = int((sa & ~sb).sum()), int((~sa & sb).sum())
        out["success"] = {"both": int((sa & sb).sum()), "only_new_b": b_, "only_control_c": c_,
                          "neither": int((~sa & ~sb).sum()), "b_minus_c": b_ - c_, "mcnemar_p": mcnemar_exact(b_, c_),
                          "new_paired": int(sa.sum()), "control_paired": int(sb.sum()),
                          "control_failures_paired": int((~sb).sum()), "new_failures_paired": int((~sa).sum())}
        for m, good in (("first_empty", False), ("green_stable", True)):
            k = t[t[f"new_{m}"].notna() & t[f"control_{m}"].notna()]
            if len(k) == 0:
                continue
            na, nb = k[f"new_{m}"].astype(bool), k[f"control_{m}"].astype(bool)
            ga, gb = (na, nb) if good else (~na, ~nb)  # b = pairs where only the new run has the good outcome
            bb, cc = int((ga & ~gb).sum()), int((~ga & gb).sum())
            out[m] = {"pairs_with_diagnostics": len(k), "new_count": int(na.sum()), "control_count": int(nb.sum()),
                      "only_new_better_b": bb, "only_control_better_c": cc, "mcnemar_p": mcnemar_exact(bb, cc)}
    return out


def decide(cmp: dict, min_pairs: int | None) -> dict:
    n = cmp["paired"]
    rule = (f"exact McNemar p < {ALPHA}: improved / worse; |b - c| >= {DIRECTION_MARGIN} with p >= {ALPHA}: "
            f"directionally better / worse (not significant); otherwise no measurable effect")
    if min_pairs is not None:
        rule += f"; at least {min_pairs} pairs"
    if n == 0 or (min_pairs is not None and n < min_pairs):
        return {"decision": f"no decision: {n} pairs" + (f" (< {min_pairs})" if min_pairs else ""), "rule": rule}
    s = cmp["success"]
    need = min_b_significant(0)
    notes = []
    f = s["control_failures_paired"]
    if f < need:
        notes.append(f"the control failed on only {f} of the {n} pairs; 'improved' (p < {ALPHA}) needs at least "
                     f"{need} pairs where only the new run succeeds")
    if f < DIRECTION_MARGIN:
        notes.append(f"'directionally better' needs at least {DIRECTION_MARGIN}")
    return {"decision": label(s["only_new_b"], s["only_control_c"]), "b": s["only_new_b"], "c": s["only_control_c"],
            "b_minus_c": s["b_minus_c"], "mcnemar_p": s["mcnemar_p"], "rule": rule,
            "ceiling_note": "; ".join(notes) or None}


NONINFERIORITY = {
    "worse": "the new data made the standard task worse on these scenes (R53 50K was selected on them, which "
             "favours R53; see PREREGISTRATION.md)",
    "directionally worse (not significant)": "possible harm on the standard task; not significant at this sample size",
}
NO_HARM = "no evidence that the new data harm the standard task at this sample size (this does not prove equivalence)"


def select_checkpoint(runs: dict[str, Run]) -> dict:
    """Highest seed-42 successes; ties: fewer first-close empty closes (if every tied run has diagnostics);
    remaining ties: the earlier step."""
    order = {k: i for i, k in enumerate(NEW_STEPS)}
    cand = [r for k, r in runs.items() if k in order]
    best_k = max(r.k for r in cand)
    tied = [r for r in cand if r.k == best_k]
    rule = "highest seed-42 successes"
    if len(tied) > 1 and all(r.fc for r in tied):
        m = min(sum(x["first_empty"] for x in r.fc.values()) for r in tied)
        tied = [r for r in tied if sum(x["first_empty"] for x in r.fc.values()) == m]
        rule += "; tie broken by fewer first-close empty closes"
    if len(tied) > 1:
        rule += "; remaining tie broken by the earlier step"
    sel = min(tied, key=lambda r: order[r.label])
    return {"selected": sel.label, "seed42_successes": sel.k, "rule": rule,
            "candidates": {r.label: r.k for r in sorted(cand, key=lambda r: order[r.label])}}


# ------------------------------------------------------------------------------------------ report
def fmt_cmp(c: dict, unit: str = "starts") -> list[str]:
    lines = [f"- Paired {unit}: **{c['paired']}** (instruction mismatches set aside: {c['instruction_mismatch_excluded']}); "
             f"unpaired new rows: {c['unpaired_new_rows'] or 'none'}; unpaired control rows: {c['unpaired_control_rows'] or 'none'}"]
    s = c.get("success")
    if s:
        lines += ["", f"| | {c['control']} succeeded | {c['control']} failed |", "| --- | ---: | ---: |",
                  f"| {c['new']} succeeded | {s['both']} | b = {s['only_new_b']} |",
                  f"| {c['new']} failed | c = {s['only_control_c']} | {s['neither']} |", "",
                  f"- On the pairs: {c['new']} {s['new_paired']}/{c['paired']}, {c['control']} {s['control_paired']}/{c['paired']}; "
                  f"b − c = {s['b_minus_c']}; exact McNemar p = {s['mcnemar_p']:.3f}"]
    for m, name in (("first_empty", "first close empty"), ("green_stable", "green stably lifted on the first close")):
        v = c.get(m)
        if v:
            lines.append(f"- {name}: {c['new']} {v['new_count']}/{v['pairs_with_diagnostics']}, {c['control']} "
                         f"{v['control_count']}/{v['pairs_with_diagnostics']}; pairs where only {c['new']} is better "
                         f"{v['only_new_better_b']}, only {c['control']} better {v['only_control_better_c']}; "
                         f"exact McNemar p = {v['mcnemar_p']:.3f}")
        else:
            lines.append(f"- {name}: not computed (diagnostics missing in at least one run)")
    return lines


def fmt_decision(d: dict) -> list[str]:
    out = [f"**Decision: {d['decision']}** ({d['rule']})"]
    if d.get("ceiling_note"):
        out.append(f"- Ceiling note: {d['ceiling_note']}.")
    return out


def strip(c: dict) -> dict:
    return {k: v for k, v in c.items() if k != "table"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    base = a.config.resolve().parent
    a.out.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []

    # seed 42 (secondary + checkpoint selection)
    seed42 = {k: Run(k, v, base) for k, v in {**cfg["seed42"], **cfg["controls_seed42"]}.items()}
    missing = [k for k in (*NEW_STEPS, PRIMARY_CONTROL) if k not in seed42]
    if missing:
        sys.exit(f"config lacks seed-42 runs: {missing}")
    for r in seed42.values():
        check_run(r, warnings, 42)
    runs_tab = [r.summary() | {"set": "seed 42"} for r in seed42.values()]
    sec = compare(seed42[PRIMARY_NEW], seed42[PRIMARY_CONTROL])
    sec_decision = decide(sec, MIN_PAIRS)
    sec_desc = {k: compare(seed42[PRIMARY_NEW], seed42[k]) for k in cfg["controls_seed42"] if k != PRIMARY_CONTROL}
    selection = select_checkpoint(seed42)
    sel_vs = {k: compare(seed42[selection["selected"]], seed42[k]) for k in cfg["controls_seed42"]} \
        if selection["selected"] != PRIMARY_NEW else {}

    # fixed 48 (primary)
    fixed = {k: Run(f"{k} (fixed 48)", v, base) for k, v in (cfg.get("fixed48") or {}).items()}
    fixed_ctrl = {k: Run(f"{k} (fixed 48)", v, base) for k, v in (cfg.get("controls_fixed48") or {}).items()}
    for r in (*fixed.values(), *fixed_ctrl.values()):
        check_fixed(r, warnings)
        runs_tab.append(r.summary() | {"set": "fixed 48"})
    primary = primary_decision = None
    if PRIMARY_NEW in fixed and PRIMARY_CONTROL in fixed_ctrl:
        primary = compare(fixed[PRIMARY_NEW], fixed_ctrl[PRIMARY_CONTROL])
        primary_decision = decide(primary, MIN_PAIRS)
        primary_decision["interpretation"] = NONINFERIORITY.get(primary_decision["decision"],
                                                                NO_HARM if primary["paired"] >= MIN_PAIRS else None)
    else:
        warnings.append(f"primary comparison not available: needs fixed48.{PRIMARY_NEW} and controls_fixed48.{PRIMARY_CONTROL}")
    if selection["selected"] not in fixed:
        warnings.append(f"the selected checkpoint {selection['selected']} has no fixed-scene run; its seed-42 score "
                        "must not be reported alone")
    sel_fixed = {k: compare(fixed[selection["selected"]], r) for k, r in fixed_ctrl.items()} \
        if selection["selected"] in fixed and selection["selected"] != PRIMARY_NEW else {}

    # all-angle held-out scenes (yaw benefit)
    yaw = None
    if cfg.get("yaw_holdout"):
        y = cfg["yaw_holdout"]
        scenes = load_scenes(base / y["scenes"])
        yr = {k: Run(f"{k} (yaw holdout)", v, base, need_factors=False) for k, v in y["runs"].items()}
        for r in yr.values():
            check_run(r, warnings, None)
            assign_scenes(r, scenes, warnings)
            if r.n != len(scenes):
                warnings.append(f"{r.label}: {r.n} rows for {len(scenes)} scenes")
            runs_tab.append(r.summary() | {"set": "yaw holdout"})
        yaw = {"scenes": len(scenes), "min_b_c0": min_b_significant(0), "comparisons": []}
        for nk in (k for k in NEW_STEPS if k in yr):
            for ck in (k for k in ("R64-FT5K", "R53-50K") if k in yr):
                c = compare(yr[nk], yr[ck], by_scene=True)
                d = decide(c, None)
                yaw["comparisons"].append({"new": nk, "control": ck, "headline": (nk, ck) == YAW_HEADLINE,
                                           "cmp": c, "decision": d})

    # files
    pd.DataFrame(runs_tab).to_csv(a.out / "runs.csv", index=False)
    if primary:
        primary["table"].to_csv(a.out / "pairs_primary_fixed48.csv", index=False)
    sec["table"].to_csv(a.out / "pairs_seed42.csv", index=False)
    if yaw and yaw["comparisons"]:
        pd.concat([x["cmp"]["table"] for x in yaw["comparisons"]]).to_csv(a.out / "pairs_yaw_holdout.csv", index=False)
    all_runs = [*seed42.values(), *fixed.values(), *fixed_ctrl.values(), *(yr.values() if yaw else [])]
    fc_rows = [{"run": r.label, "row": i, **v} for r in all_runs for i, v in sorted(r.fc.items())]
    pd.DataFrame(fc_rows).to_csv(a.out / "first_close.csv", index=False)
    summary = {"config": a.config.name, "warnings": warnings,
               "rules": {"position_mm": POS_TOL_MM, "light": LIGHT_TOL, "lift_m": LIFT_M, "stable_hold_s": HOLD_S,
                         "stable_end_tol_s": END_TOL_S, "alpha": ALPHA, "direction_margin": DIRECTION_MARGIN,
                         "min_pairs": MIN_PAIRS},
               "runs": runs_tab,
               "primary_fixed48": None if primary is None else {**strip(primary), "decision": primary_decision},
               "secondary_seed42": {**strip(sec), "decision": sec_decision},
               "descriptive_seed42": {k: strip(v) for k, v in sec_desc.items()}, "selection": selection,
               "selected_vs_controls_seed42": {k: strip(v) for k, v in sel_vs.items()},
               "selected_vs_controls_fixed48": {k: strip(v) for k, v in sel_fixed.items()},
               "yaw_holdout": None if yaw is None else {
                   "scenes": yaw["scenes"], "min_b_when_c_is_0": yaw["min_b_c0"],
                   "comparisons": [{**{k: v for k, v in x.items() if k != "cmp"}, "cmp": strip(x["cmp"])}
                                   for x in yaw["comparisons"]]}}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")

    md = ["# YAW-FG analysis (generated by analyze_yaw_firstgrasp.py)", "",
          "Rules: `e2/yaw-firstgrasp-prereg/PREREGISTRATION.md`.", ""]
    if warnings:
        md += ["## Input warnings", ""] + [f"- {w}" for w in warnings] + [""]
    md += ["## Runs", "",
           "| set | run | successes | rate (Wilson 95%) | first close empty | green stable on first close | diagnostics |",
           "| --- | --- | ---: | --- | ---: | ---: | ---: |"]
    for r in runs_tab:
        md.append(f"| {r['set']} | {r['run']} | {r['successes']}/{r['episodes']} | {r['rate']:.1%} "
                  f"({r['wilson_lo']:.1%}–{r['wilson_hi']:.1%}) | {r.get('first_close_empty', '—')} | "
                  f"{r.get('green_first_close_stable', '—')} | {r['diag_episodes']}/{r['episodes']} |")

    md += ["", f"## Primary (non-inferiority): {PRIMARY_NEW} vs {PRIMARY_CONTROL} on the 48 fixed scenes", ""]
    if primary:
        md += ["R53 50K was selected on these scenes, which favours R53: the comparison is conservative for NEW.", ""]
        md += fmt_cmp(primary) + [""] + fmt_decision(primary_decision)
        if primary_decision.get("interpretation"):
            md.append(f"- Interpretation: {primary_decision['interpretation']}.")
    else:
        md.append("- **Not yet available** (needs NEW-50K and R53-50K on the fixed scenes).")

    md += ["", f"## Secondary: {PRIMARY_NEW} vs {PRIMARY_CONTROL} on seed 42 (paired by starts)", ""]
    md += fmt_cmp(sec) + [""] + fmt_decision(sec_decision)
    for k, c in sec_desc.items():
        md += ["", f"## Descriptive: {PRIMARY_NEW} vs {k} (seed 42)", ""] + fmt_cmp(c)

    md += ["", "## Checkpoint selection (seed 42)", "",
           f"- Candidates: {selection['candidates']}; rule: {selection['rule']}",
           f"- **Selected: {selection['selected']}**, seed-42 score {selection['seed42_successes']}/48 "
           "(the selection score; biased upward by the choice)"]
    if selection["selected"] in fixed:
        r = fixed[selection["selected"]].summary()
        md.append(f"- On the 48 fixed scenes: **{r['successes']}/{r['episodes']}** ({r['rate']:.1%}, "
                  f"{r['wilson_lo']:.1%}–{r['wilson_hi']:.1%})")
    else:
        md.append("- On the 48 fixed scenes: **missing**. The preregistration requires this score; the seed-42 "
                  "selection score must not be reported alone.")
    for k, c in sel_vs.items():
        md += ["", f"### Descriptive: {selection['selected']} vs {k} (seed 42)", ""] + fmt_cmp(c)
    for k, c in sel_fixed.items():
        md += ["", f"### Descriptive: {selection['selected']} vs {k} (fixed 48)", ""] + fmt_cmp(c)

    md += ["", "## Yaw benefit: all-angle held-out scenes (paired by scene ID)", ""]
    if yaw is None:
        md.append("- **Not yet available**: the held-out scene list and runs come from Cloud.")
    else:
        md.append(f"- {yaw['scenes']} scenes. With no pair where only the control succeeds, p < {ALPHA} needs at "
                  f"least {yaw['min_b_c0']} scenes where only NEW succeeds (e.g. control 0/{yaw['scenes']} vs NEW "
                  f">= {yaw['min_b_c0']}/{yaw['scenes']}).")
        md.append(f"- Headline test (fixed in advance): {YAW_HEADLINE[0]} vs {YAW_HEADLINE[1]}. The other comparisons "
                  "are descriptive (raw p-values, no correction for multiple comparisons).")
        md += ["", "| new | control | pairs | new | control | b | c | p | label |",
               "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
        for x in yaw["comparisons"]:
            c, s = x["cmp"], x["cmp"].get("success")
            if not s:
                md.append(f"| {x['new']} | {x['control']} | 0 | | | | | | no pairs |")
                continue
            md.append(f"| {x['new']}{' (headline)' if x['headline'] else ''} | {x['control']} | {c['paired']} | "
                      f"{s['new_paired']} | {s['control_paired']} | {s['only_new_b']} | {s['only_control_c']} | "
                      f"{s['mcnemar_p']:.3f} | {x['decision']['decision']} |")
        for x in yaw["comparisons"]:
            if x["headline"]:
                md += ["", f"### Headline: {x['new']} vs {x['control']}", ""] + fmt_cmp(x["cmp"], "scenes") + [""] \
                    + fmt_decision(x["decision"])
    (a.out / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
