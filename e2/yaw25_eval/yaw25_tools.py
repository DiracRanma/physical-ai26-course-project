#!/usr/bin/env python3
"""Helpers for run_yaw25_eval.sh: paired +/-25-degree yaw evaluation (YAW-FG amendment 1).

  selftest-launcher  CPU test of the branch launcher scripts/rollout_yaw25.py with a fake runner: the source
                     checkpoint is untouched, settings are enforced, the header is marked, --task is refused
  show-config        print the checkpoint's config (n_action_steps, TE) and weight sha256 into the console log;
                     stop unless chunk 120, n_action_steps 1, TE 0.01
  prereg-check       the preregistration and the amendment are on HF and byte-identical to the local copies (no upload)
  check-run          one seed run: header (eval file, official eval file, not leaderboard, +/-25, 4 envs, seed),
                     4 episodes, measured yaw within +/-25 for every block
  sanitize           one seed run -> a copy for the per-seed upload: the header's local checkpoint path is replaced by
                     the checkpoint name and its weight sha256
  merge              the seed runs of one model -> one JSONL (scene_id yaw25-<seed>-<slot>) + diag/episode-01..NN;
                     the header's local checkpoint path is replaced by the checkpoint name and its weight sha256
  starts             for every pair of models, per scene: the two starts agree (positions 0.1 mm, light 1.0, measured
                     yaw 0.1 deg); each comparison excludes only the scenes where its own two models disagree
  lift               per episode and colour: sustained lift (z > 2 cm above its first sample for >= 1 s) from
                     block-positions.json (0.25 s samples)
  overlap            (local, private data) nearest training demo of every evaluation scene
  analyze            the amendment's analysis, with the preregistered labels of analyze_yaw_firstgrasp.py

Standard library only, except `analyze` (numpy, pandas; imports analyze_yaw_firstgrasp.py).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

B3 = ("green_block", "blue_block", "red_block")
SHORT = {"green_block": "green", "blue_block": "blue", "red_block": "red"}
POS_TOL_MM, LIGHT_TOL, YAW_TOL_DEG = 0.1, 1.0, 0.1
YAW_LIMIT = 25.0
LIFT_M, HOLD_S = 0.02, 1.0               # analyze_yaw_firstgrasp.py LIFT_M and HOLD_S
GREEN_BINS = (-25, -15, -5, 5, 15, 25)   # green bridge yaw bins (degrees), descriptive
DUP_XY_MM, DUP_YAW_DEG = 5.0, 10.0
CONTROL = "R64-FT5K"
PRIMARY_NEW = "R65"
MIN_PAIRS = 40


def die(msg: str) -> None:
    print(f"ERROR {msg}", flush=True)
    sys.exit(1)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_jsonl(p: Path) -> tuple[dict | None, list[dict]]:
    recs = [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
    head = [r for r in recs if r.get("type") == "header"]
    return (head[0] if head else None), [r for r in recs if r.get("type") == "episode"]


def kv(items: list[str]) -> dict[str, str]:
    out = {}
    for it in items:
        k, _, v = it.partition("=")
        if not v:
            die(f"expected NAME=VALUE, got {it}")
        out[k] = v
    return out


# ------------------------------------------------------------------------------------------- launcher
FAKE_RUNNER = '''import sys, json
from pathlib import Path
from types import SimpleNamespace
def arg(name, default):
    for i, x in enumerate(sys.argv):
        if x == name: return type(default)(sys.argv[i + 1])
        if x.startswith(name + "="): return type(default)(x.split("=", 1)[1])
    return default
args_cli = SimpleNamespace(policy_checkpoint_path=sys.argv[1], policy_action_horizon=arg("--policy_action_horizon", 0),
                           step_hz=arg("--step_hz", 0), episode_length_s=arg("--episode_length_s", 0.0),
                           eval_rounds=arg("--eval_rounds", 0))
start_factors = lambda *a: []
file_sha256 = lambda p: "synthetic-checksum"
class RolloutLogWriter:
    def __init__(self, path, header): print(json.dumps(header))
def main():
    assert sys.argv[-1].endswith("eval/toy_blocks_yaw25_eval.py")
    RolloutLogWriter("ignored", {"checkpoint": args_cli.policy_checkpoint_path, "eval_rounds": args_cli.eval_rounds})
    cp = Path(args_cli.policy_checkpoint_path)
    (cp / "config.json").write_text("changed")
'''


def cmd_selftest_launcher(a) -> None:
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        for d in ("scripts", "eval", "model"):
            (root / d).mkdir()
        shutil.copy2(a.launcher, root / "scripts/launcher.py")
        for g in a.geometry:
            shutil.copy2(g, root / "eval" / Path(g).name)
        (root / "scripts/rollout_yaw25_runner.py").write_text(FAKE_RUNNER)
        model = root / "model"
        cfg = json.dumps({"type": "act", "temporal_ensemble_coeff": 0.01})
        (model / "config.json").write_text(cfg)
        (model / "model.safetensors").write_text("synthetic model")
        run = lambda *x: subprocess.run([sys.executable, str(root / "scripts/launcher.py"), str(model), *x], text=True, capture_output=True)
        r = run("--policy_action_horizon", "1", "--eval_rounds", "4", "--episode_length_s", "60", "--step_hz", "60")
        if r.returncode != 0:
            die(f"launcher self-test failed: {r.stderr[-400:]}")
        h = json.loads(r.stdout.strip().splitlines()[-1])
        ok = ((model / "config.json").read_text() == cfg and (model / "model.safetensors").read_text() == "synthetic model"
              and h.get("official_leaderboard") is False and h.get("angle_range_deg") == [-25, 25]
              and h.get("task_variant") == "bounded_yaw25" and h.get("eval_rounds") == 4)
        bad_task = run("--task=other")
        bad_h = run("--policy_action_horizon", "2", "--eval_rounds", "4")
        (model / "config.json").write_text(json.dumps({"type": "act", "temporal_ensemble_coeff": None}))
        bad_te = run("--policy_action_horizon", "1", "--eval_rounds", "4")
        ok = ok and bad_task.returncode != 0 and bad_h.returncode != 0 and bad_te.returncode != 0
        print(f"  launcher self-test (fake rollout_yaw25_runner.py): source checkpoint untouched, header "
              f"official_leaderboard={h.get('official_leaderboard')} angle_range_deg={h.get('angle_range_deg')} "
              f"eval_rounds={h.get('eval_rounds')}; refused: --task, --policy_action_horizon 2, TE none -> {'OK' if ok else 'BAD'}")
        sys.exit(0 if ok else 1)


# ------------------------------------------------------------------------------------------- config, preregistration
def cmd_show_config(a) -> None:
    p = Path(a.dir) / "config.json"
    c = json.loads(p.read_text())
    keys = ("type", "n_decoder_layers", "chunk_size", "n_action_steps", "temporal_ensemble_coeff")
    w = Path(a.dir) / "model.safetensors"
    h = sha256(w) if w.is_file() else None
    print(f"YAW25_EVAL_CONFIG {a.name}: {({k: c.get(k) for k in keys})} config.json sha256 {sha256(p)[:12]} "
          f"model.safetensors sha256 {h}", flush=True)
    if c.get("n_action_steps") != 1 or c.get("temporal_ensemble_coeff") != 0.01 or c.get("chunk_size") != 120:
        die(f"{a.name}: config is not chunk 120, n_action_steps 1, temporal_ensemble_coeff 0.01")
    if a.model_sha256 and h != a.model_sha256:
        die(f"{a.name}: model.safetensors sha256 {h} is not the pinned {a.model_sha256}")


def cmd_prereg_check(a) -> None:
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    files = set(api.list_repo_files(a.repo, repo_type="dataset"))
    bad = []
    for remote, local in kv(a.files).items():
        if remote not in files:
            print(f"  {remote}: NOT on HF")
            bad.append(remote)
            continue
        got = Path(hf_hub_download(a.repo, remote, repo_type="dataset", force_download=True, local_dir=a.tmp)).read_bytes()
        same = got == Path(local).read_bytes()
        print(f"  {remote}: on HF, {'byte-identical' if same else 'DIFFERS from the local copy'} (sha256 {sha256(Path(local))[:12]})")
        if not same:
            bad.append(remote)
    if bad:
        die(f"preregistration files missing on HF or changed: {bad}; not evaluating")


# ------------------------------------------------------------------------------------------- runs
def cmd_check_run(a) -> None:
    head, eps = read_jsonl(a.jsonl)
    h = head or {}
    probs = []
    if h.get("eval_sha256") != a.eval_sha256:
        probs.append(f"eval_sha256 {str(h.get('eval_sha256'))[:12]}")
    if h.get("official_eval_sha256") != a.official_sha256:
        probs.append(f"official_eval_sha256 {str(h.get('official_eval_sha256'))[:12]}")
    if h.get("official_leaderboard") is not False or h.get("angle_range_deg") != [-25, 25] or h.get("task_variant") != "bounded_yaw25":
        probs.append(f"official_leaderboard {h.get('official_leaderboard')} angle_range_deg {h.get('angle_range_deg')} "
                     f"task_variant {h.get('task_variant')}")
    if h.get("num_envs") != 4 or h.get("seed") != a.seed or h.get("episode_length_s") != 60:
        probs.append(f"num_envs {h.get('num_envs')} seed {h.get('seed')} episode_length_s {h.get('episode_length_s')}")
    if sorted(r.get("episode") for r in eps) != [0, 1, 2, 3]:
        probs.append(f"episodes {[r.get('episode') for r in eps]}")
    for r in eps:
        f = r.get("factors", {})
        yaw = f.get("object_world_yaw_offset_deg", {})
        if r.get("status") not in ("succeeded", "failed") or set(B3) - set(yaw) or set(B3) - set(f.get("object_quaternion_wxyz", {})) \
                or set(B3) - set(f.get("object_position", {})) or "rect_light" not in f.get("lighting", {}):
            probs.append(f"episode {r.get('episode')}: status, yaw, quaternion, position or lighting missing")
        elif any(abs(v) > YAW_LIMIT + 1e-3 for v in yaw.values()):
            probs.append(f"episode {r.get('episode')}: yaw outside +/-25 {yaw}")
    print(f"  {a.jsonl}: {len(eps)} episodes, {sum(r.get('status') == 'succeeded' for r in eps)} succeeded -> "
          f"{'OK' if not probs else 'BAD ' + '; '.join(probs)}")
    sys.exit(1 if probs else 0)


def cmd_merge(a) -> None:
    parts, out_diag = Path(a.parts), Path(a.diag_out)
    if out_diag.exists():
        shutil.rmtree(out_diag)
    out_diag.mkdir(parents=True)
    header, rows = None, []
    for b, seed in enumerate(a.seeds):
        head, eps = read_jsonl(parts / f"seed-{seed}" / "rollout.jsonl")
        if head is None or head.get("seed") != seed or len(eps) != 4:
            die(f"seed {seed}: header seed {head.get('seed') if head else None}, {len(eps)} episodes")
        if header is None:
            header = {k: v for k, v in head.items() if k not in ("type", "seed")}
            header.update(seed=None, seeds=list(a.seeds), episodes_per_seed=4, checkpoint=a.checkpoint_label,
                          checkpoint_model_sha256=a.model_sha256,
                          scenes=f"seeds {a.seeds[0]}-{a.seeds[-1]} x slots 0-3; scene_id yaw25-<seed>-<slot+1>",
                          merged_from=f"{a.name}: {len(a.seeds)} rollout processes, --num_envs 4 --eval_rounds 4 each; "
                                      "the local checkpoint path is replaced by its name and weight sha256")
        elif any(head.get(k) != header.get(k) for k in ("eval_sha256", "task", "num_envs", "episode_length_s")):
            die(f"seed {seed}: header differs from seed {a.seeds[0]}")
        for r in sorted(eps, key=lambda r: r["episode"]):
            slot, idx = r["episode"], len(rows)
            src = parts / f"seed-{seed}" / "diag" / f"episode-{slot + 1:02d}"
            if not (src / "block-positions.json").is_file():
                die(f"seed {seed} slot {slot}: no block-positions.json")
            shutil.copytree(src, out_diag / f"episode-{idx + 1:02d}")
            rows.append({**r, "episode": idx, "seed": seed, "slot": slot, "scene_id": f"yaw25-{seed}-{slot + 1}"})
    with open(a.jsonl_out, "w") as f:
        f.write(json.dumps({"type": "header", **header}) + "\n")
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"  merged {len(rows)} episodes ({sum(r['status'] == 'succeeded' for r in rows)} succeeded) -> {a.jsonl_out}")


def cmd_sanitize(a) -> None:
    head, eps = read_jsonl(Path(a.jsonl))
    if head is None:
        die(f"{a.jsonl}: no header")
    head = {**head, "checkpoint": a.checkpoint_label, "checkpoint_model_sha256": a.model_sha256}
    with open(a.out, "w") as f:
        f.write(json.dumps(head) + "\n")
        for r in eps:
            f.write(json.dumps(r) + "\n")
    print(f"  {a.out}: header checkpoint -> {a.checkpoint_label}, {len(eps)} episodes")


def pair_key(x: str, y: str) -> str:
    return " | ".join(sorted((x, y)))


def start_key(r: dict) -> dict:
    f = r["factors"]
    return {"pos": f["object_position"], "light": f["lighting"]["rect_light"], "yaw": f["object_world_yaw_offset_deg"]}


def start_diff(x: dict, y: dict) -> dict:
    p, q = start_key(x), start_key(y)
    return {"pos_mm": max(abs(p["pos"][b][i] - q["pos"][b][i]) for b in B3 for i in range(3)) * 1000,
            "light": max(abs(p["light"][i] - q["light"][i]) for i in range(2)),
            "yaw_deg": max(abs(p["yaw"][b] - q["yaw"][b]) for b in B3)}


def cmd_starts(a) -> None:
    """Pairwise: a scene is valid for a comparison when both of its models ran it and their starts agree. A third
    model's missing scenes or different starts do not change another pair's valid scenes."""
    runs = {k: {r["scene_id"]: r for r in read_jsonl(Path(v))[1]} for k, v in kv(a.runs).items()}
    names = list(runs)
    res = {"tolerances": {"position_mm": POS_TOL_MM, "light": LIGHT_TOL, "yaw_deg": YAW_TOL_DEG}, "runs": names,
           "scenes_per_run": {n: len(runs[n]) for n in names},
           "rule": "pairwise: each comparison uses the scenes both of its models ran with agreeing starts", "pairs": {}}
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            pr = {"consistent": [], "inconsistent": [], "only_in": {x: [], y: []}, "scenes": {}}
            for sid in sorted(set(runs[x]) | set(runs[y])):
                if sid not in runs[x] or sid not in runs[y]:
                    pr["only_in"][x if sid in runs[x] else y].append(sid)
                    continue
                d = start_diff(runs[x][sid], runs[y][sid])
                ok = d["pos_mm"] <= POS_TOL_MM and d["light"] <= LIGHT_TOL and d["yaw_deg"] <= YAW_TOL_DEG
                pr["scenes"][sid] = {**{k: round(v, 6) for k, v in d.items()}, "consistent": ok}
                pr["consistent" if ok else "inconsistent"].append(sid)
            res["pairs"][pair_key(x, y)] = pr
            print(f"  starts {x} vs {y}: {len(pr['consistent'])}/{len(pr['scenes'])} common scenes identical "
                  f"(positions <= {POS_TOL_MM} mm, light <= {LIGHT_TOL}, yaw <= {YAW_TOL_DEG} deg); "
                  f"inconsistent: {pr['inconsistent'] or 'none'}; only {x}: {len(pr['only_in'][x])}, only {y}: {len(pr['only_in'][y])}")
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")


# ------------------------------------------------------------------------------------------- lift
def sustained(times: list[float], z: list[float]) -> bool:
    """One continuous run of samples with z - z[0] > LIFT_M lasting at least HOLD_S."""
    t0 = None
    for t, v in zip(times, z):
        if v - z[0] > LIFT_M:
            t0 = t if t0 is None else t0
            if t - t0 >= HOLD_S:
                return True
        else:
            t0 = None
    return False


def lift_table(diag: Path, n: int) -> dict[int, dict]:
    out = {}
    for row in range(n):
        p = diag / f"episode-{row + 1:02d}" / "block-positions.json"
        if not p.is_file():
            continue
        bp = json.loads(p.read_text())
        s = bp["samples"] + ([bp["final_pre_reset"]] if bp.get("final_pre_reset") else [])
        times = [x["sim_seconds"] for x in s]
        rec = {f"{SHORT[b]}_sustained_lift": sustained(times, [x["box_frame_m"][b][2] for x in s]) for b in B3}
        rec["first_without_sustained_lift"] = next((SHORT[b] for b in B3 if not rec[f"{SHORT[b]}_sustained_lift"]), "none")
        out[row] = rec
    return out


def cmd_lift(a) -> None:
    _, eps = read_jsonl(Path(a.jsonl))
    t = lift_table(Path(a.diag), len(eps))
    rows = [{"scene_id": e.get("scene_id"), "status": e["status"], **t.get(i, {})} for i, e in enumerate(eps)]
    Path(a.out).write_text(json.dumps(rows, indent=1) + "\n")
    n = len(rows)
    print(f"  {a.name}: sustained lift green {sum(r.get('green_sustained_lift', False) for r in rows)}/{n}, blue "
          f"{sum(r.get('blue_sustained_lift', False) for r in rows)}/{n}, red {sum(r.get('red_sustained_lift', False) for r in rows)}/{n}; "
          f"diagnostics {len(t)}/{n}")


# ------------------------------------------------------------------------------------------- overlap (local)
def cmd_overlap(a) -> None:
    train = json.loads(Path(a.train).read_text())["scenes"]
    if a.datasets:
        train = [s for s in train if s["dataset"] in a.datasets]
    _, eps = read_jsonl(Path(a.jsonl))
    rows = []
    for e in eps:
        f = e["factors"]
        xy = {SHORT[b]: [v * 1000 for v in f["object_position"][b][:2]] for b in B3}
        yaw = {SHORT[b]: f["object_world_yaw_offset_deg"][b] for b in B3}
        light = f["lighting"]["rect_light"]
        best, gbest = None, None
        for t in train:
            dxy = {c: math.dist(xy[c], t[c]["xy_mm"]) for c in xy}
            dy = {c: abs(yaw[c] - t[c]["yaw_deg"]) for c in yaw}
            d = max(*(v / DUP_XY_MM for v in dxy.values()), *(v / DUP_YAW_DEG for v in dy.values()))
            g = max(dxy["green"] / DUP_XY_MM, dy["green"] / DUP_YAW_DEG)
            if best is None or d < best[0]:
                best = (d, t, dxy, dy)
            if gbest is None or g < gbest[0]:
                gbest = (g, t["scene_id"], dxy["green"], dy["green"])
        d, t, dxy, dy = best
        rows.append({"scene_id": e["scene_id"], "nearest": t["scene_id"], "D": round(d, 3), "max_xy_mm": round(max(dxy.values()), 2),
                     "max_dyaw_deg": round(max(dy.values()), 2), "d_light": [round(light[0] - t["light"][0]), round(light[1] - t["light"][1])],
                     "near_duplicate": d <= 1, "green_nearest": gbest[1], "green_D": round(gbest[0], 3),
                     "green_xy_mm": round(gbest[2], 2), "green_dyaw_deg": round(gbest[3], 2), "green_near_duplicate": gbest[0] <= 1})
    out = {"rule": f"D = max over blocks of xy / {DUP_XY_MM} mm and yaw difference / {DUP_YAW_DEG} deg; near duplicate if "
                   "D <= 1 (lighting reported, not used); green alone the same with green only",
           "train_datasets": sorted({t["dataset"] for t in train}), "near_duplicate": [r["scene_id"] for r in rows if r["near_duplicate"]],
           "green_near_duplicate": [r["scene_id"] for r in rows if r["green_near_duplicate"]], "scenes": rows}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"  {len(rows)} scenes vs {len(train)} demos {out['train_datasets']}: near duplicates {out['near_duplicate'] or 'none'}; "
          f"green near duplicates {out['green_near_duplicate'] or 'none'}; min D {min(r['D'] for r in rows):.2f}")


# ------------------------------------------------------------------------------------------- analysis
def cmd_analyze(a) -> None:
    spec = importlib.util.spec_from_file_location("ay", a.prereg_script)
    ay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ay)
    from collections import Counter

    starts = json.loads(Path(a.starts).read_text())
    overlaps = {k: json.loads(Path(v).read_text()) for k, v in kv(a.overlap or []).items()}
    runs, lifts = {}, {}
    for k, v in kv(a.runs).items():
        j, _, d = v.partition(":")
        r = ay.Run(k, {"jsonl": str(Path(j).resolve())}, Path("/"))
        for e in r.eps:
            e["_scene"], e["_excluded"] = e["scene_id"], None
        runs[k] = r
        lifts[k] = lift_table(Path(d), r.n) if d else {}
    if CONTROL not in runs:
        die(f"no {CONTROL} run")

    def bad(n, c):   # scenes whose starts differ between these two models only (pairwise, AMENDMENT-1.md 3.2)
        pr = starts["pairs"].get(pair_key(n, c))
        if pr is None:
            die(f"no starts check for {n} vs {c}")
        return set(pr["inconsistent"])

    def cmp(n, c, exclude=()):
        bs = bad(n, c)
        for r in (runs[n], runs[c]):
            for e in r.eps:
                e["_excluded"] = ("starts differ between these two models" if e["_scene"] in bs
                                  else "near duplicate of a training demo" if e["_scene"] in exclude else None)
        return ay.compare(runs[n], runs[c], by_scene=True)

    def clean(lines):  # no first-close diagnostics in this evaluation (no wrist video): drop those lines
        return [x for x in lines if not x.startswith(("- first close empty", "- green stably lifted"))]

    res = {"rules": {"labels": "exact McNemar p < 0.05: improved / worse; |b - c| >= 3 with p >= 0.05: directionally better / "
                               "worse (not significant); otherwise no measurable effect", "min_pairs": MIN_PAIRS,
                     "sustained_lift": f"z > {LIFT_M} m above the first sample for >= {HOLD_S} s"},
           "starts_inconsistent_by_pair": {k: v["inconsistent"] for k, v in starts["pairs"].items()},
           "runs": {}, "comparisons": {}}
    md = ["# YAW-FG amendment 1: paired +/-25-degree yaw evaluation", "",
          "Rules: `e2/yaw-firstgrasp-prereg/AMENDMENT-1.md` (labels from `PREREGISTRATION.md`).", "",
          "Starts are checked per pair of models; each comparison excludes only the scenes where its own two models' "
          "starts differ, and pairs only scenes both models ran.", ""]
    md += [f"- {k}: {len(v['consistent'])} common scenes identical; excluded (starts differ): {v['inconsistent'] or 'none'}; "
           f"unpaired: " + ", ".join(f"only {m} {len(x)}" for m, x in v["only_in"].items()) for k, v in starts["pairs"].items()]
    md += ["", "## Runs (every episode of each run)", "", "| run | successes | Wilson 95% | green sustained lift | blue | red | diagnostics |",
          "| --- | ---: | --- | ---: | ---: | ---: | ---: |"]
    for k, r in runs.items():
        s, L = r.summary(), lifts[k]
        cnt = {c: sum(v[f"{c}_sustained_lift"] for v in L.values()) for c in ("green", "blue", "red")}
        res["runs"][k] = {**s, "sustained_lift": cnt, "first_without_sustained_lift": dict(Counter(v["first_without_sustained_lift"] for v in L.values()))}
        md.append(f"| {k} | {s['successes']}/{s['episodes']} | {s['wilson_lo']:.1%}–{s['wilson_hi']:.1%} | "
                  + " | ".join(f"{cnt[c]}/{len(L)}" for c in ("green", "blue", "red")) + f" | {len(L)}/{r.n} |")
    others = [k for k in runs if k != CONTROL]
    for n in [PRIMARY_NEW] + [k for k in others if k != PRIMARY_NEW]:
        if n not in runs:
            md += ["", f"## {n} vs {CONTROL}", "", "- not available"]
            continue
        x = cmp(n, CONTROL)
        d = ay.decide(x, MIN_PAIRS)
        role = "Primary" if n == PRIMARY_NEW else "Secondary"
        res["comparisons"][f"{n} vs {CONTROL}"] = {**{k: v for k, v in x.items() if k != "table"}, "decision": d, "role": role.lower()}
        md += ["", f"## {role}: {n} vs {CONTROL}, three blocks in the box (paired by scene)", ""] + clean(ay.fmt_cmp(x, "scenes")) \
            + [""] + ay.fmt_decision(d)
        overlap = overlaps.get(n)
        if overlap:
            md.append(f"- Overlap file for {n}: training demos {overlap.get('train_datasets')}")
            for kind in ("near_duplicate", "green_near_duplicate"):
                ex = set(overlap[kind])
                x2 = cmp(n, CONTROL, ex)
                s2 = x2.get("success") or {}
                d2 = ay.decide(x2, None)
                md.append(f"- Sensitivity, without training-demo {kind.replace('_', ' ')}s {sorted(ex) or '(none)'}: "
                          f"{x2['paired']} pairs, b = {s2.get('only_new_b')}, c = {s2.get('only_control_c')}, "
                          f"p = {s2.get('mcnemar_p', float('nan')):.3f}, {d2['decision']} (descriptive)")
        else:
            md.append(f"- Sensitivity to training-demo near duplicates: run `yaw25_tools.py overlap` locally and pass --overlap {n}=<file>.")
        # descriptive: sustained lift per colour, paired
        md += ["", f"### Descriptive: sustained lift per colour, {n} vs {CONTROL} (same pairs)", "",
               "| colour | both | only new | only control | neither | exact McNemar p (descriptive) |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
        x = cmp(n, CONTROL)
        idx_c = {e["_scene"]: i for i, e in enumerate(runs[CONTROL].eps) if not e["_excluded"]}
        for c in ("green", "blue", "red"):
            t = Counter()
            for i, e in enumerate(runs[n].eps):
                j = idx_c.get(e["_scene"])
                if e["_excluded"] or j is None or i not in lifts[n] or j not in lifts[CONTROL]:
                    continue
                t[(lifts[n][i][f"{c}_sustained_lift"], lifts[CONTROL][j][f"{c}_sustained_lift"])] += 1
            b, cc = t[(True, False)], t[(False, True)]
            md.append(f"| {c} | {t[(True, True)]} | {b} | {cc} | {t[(False, False)]} | {ay.mcnemar_exact(b, cc):.3f} |")
            res["comparisons"][f"{n} vs {CONTROL}"][f"{c}_sustained_lift"] = {"both": t[(True, True)], "only_new": b, "only_control": cc,
                                                                               "neither": t[(False, False)]}
    if PRIMARY_NEW in runs:
        for k in others:
            if k != PRIMARY_NEW:
                x = cmp(k, PRIMARY_NEW)
                md += ["", f"## Descriptive: {k} vs {PRIMARY_NEW}", ""] + clean(ay.fmt_cmp(x, "scenes"))
    # green bridge yaw bins (every episode of each run; descriptive, not paired)
    for r in runs.values():
        for e in r.eps:
            e["_excluded"] = None
    md += ["", "## Descriptive: success by green bridge yaw (measured at the start; every episode of each run)", "",
           "| green yaw (deg) | " + " | ".join(runs) + " |", "| --- |" + " ---: |" * len(runs)]
    bins = list(zip(GREEN_BINS[:-1], GREEN_BINS[1:]))
    res["green_yaw_bins"] = {}
    for lo, hi in bins:
        cells = []
        for k, r in runs.items():
            sel = [e for e in r.eps if not e["_excluded"] and lo <= e["factors"]["object_world_yaw_offset_deg"]["green_block"] < hi + (hi == GREEN_BINS[-1]) * 1e-6]
            ok = sum(e["status"] == "succeeded" for e in sel)
            cells.append(f"{ok}/{len(sel)}")
            res["green_yaw_bins"].setdefault(f"[{lo},{hi})", {})[k] = [ok, len(sel)]
        md.append(f"| [{lo}, {hi}) | " + " | ".join(cells) + " |")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "yaw25_result.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    (out / "REPORT.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("selftest-launcher"); s.add_argument("--launcher", required=True); s.add_argument("--geometry", nargs="+", required=True)
    s = sub.add_parser("show-config"); s.add_argument("--name", required=True); s.add_argument("--dir", required=True)
    s.add_argument("--model-sha256")
    s = sub.add_parser("prereg-check"); s.add_argument("--repo", required=True); s.add_argument("--tmp", required=True)
    s.add_argument("--files", nargs="+", required=True, help="REMOTE=LOCAL")
    s = sub.add_parser("check-run"); s.add_argument("jsonl", type=Path); s.add_argument("--seed", type=int, required=True)
    s.add_argument("--eval-sha256", required=True); s.add_argument("--official-sha256", required=True)
    s = sub.add_parser("merge"); s.add_argument("--name", required=True); s.add_argument("--parts", required=True)
    s.add_argument("--seeds", type=int, nargs="+", required=True); s.add_argument("--checkpoint-label", required=True)
    s.add_argument("--model-sha256", required=True); s.add_argument("--jsonl-out", required=True); s.add_argument("--diag-out", required=True)
    s = sub.add_parser("sanitize"); s.add_argument("--jsonl", required=True); s.add_argument("--out", required=True)
    s.add_argument("--checkpoint-label", required=True); s.add_argument("--model-sha256", required=True)
    s = sub.add_parser("starts"); s.add_argument("--runs", nargs="+", required=True); s.add_argument("--out", required=True)
    s = sub.add_parser("lift"); s.add_argument("--name", required=True); s.add_argument("--jsonl", required=True)
    s.add_argument("--diag", required=True); s.add_argument("--out", required=True)
    s = sub.add_parser("overlap"); s.add_argument("--jsonl", required=True); s.add_argument("--train", required=True)
    s.add_argument("--datasets", nargs="*", help="e.g. ds8 (default: every demo in the file)"); s.add_argument("--out", required=True)
    s = sub.add_parser("analyze"); s.add_argument("--prereg-script", required=True)
    s.add_argument("--runs", nargs="+", required=True, help="NAME=jsonl[:diag]; NAME R64-FT5K is the control, R65 the primary")
    s.add_argument("--starts", required=True); s.add_argument("--overlap", nargs="*", help="NAME=overlap.json, per model")
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    {"selftest-launcher": cmd_selftest_launcher, "show-config": cmd_show_config, "prereg-check": cmd_prereg_check,
     "check-run": cmd_check_run, "sanitize": cmd_sanitize, "merge": cmd_merge, "starts": cmd_starts, "lift": cmd_lift, "overlap": cmd_overlap,
     "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
