#!/usr/bin/env python3
"""Tools for YAW-FG amendment 3: R68 vs R64-FT5K, first on the official task (NORMAL_PAIRED), then on YAW25_HARD.

Loads yaw25_hard_tools.py (pinned, unchanged; next to this file on the VM, e2/yaw25_hard/ in the repository) and sets
its primary model to R68 (no secondary or descriptive model). Every subcommand it has is passed through unchanged.
New subcommands for NORMAL_PAIRED:
  selftest-normal   the normal launcher with a fake runner: trace on / off give the same actions and state; refusals
  selftest-closes   the close analysis on a synthetic trace (a brief empty close, a reopen, a close that lifts green)
  check-normal      one 4-episode process: header (official eval file, variant, seed, trace), episodes, start factors
  merge-normal      12 seed processes -> one 48-episode JSONL (scene_id np-<seed>-<slot+1>) and one diagnostics folder
  closes            per-episode close events from the trace (TCP pose, first close outcome, brief empty close + reclose)
  synth-normal      synthetic seed runs with the real layout (DRY_RUN pipeline test only; marked synthetic)
  analyze-normal    starts, runs, the primary comparison and the submission rule, trace-based close analysis
  analyze-hard      yaw25_hard_tools analyze with R68 as the primary; the report names amendment 3
Standard library only, except selftest-normal (numpy, torch), synth-normal (numpy), and selftest-closes, closes and
analyze-* (numpy, pandas, matplotlib: they load analyze_yaw_firstgrasp.py).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


YH = _load("yaw25_hard_tools", next(p for p in (HERE / "yaw25_hard_tools.py", HERE.parent / "yaw25_hard" / "yaw25_hard_tools.py") if p.is_file()))
Y = YH.Y
B3, SHORT, die, kv, read_jsonl = Y.B3, Y.SHORT, Y.die, Y.kv, Y.read_jsonl
CONTROL, NEW = "R64-FT5K", "R68"
YH.PRIMARY, YH.SECONDARY, YH.DESCRIPTIVE = NEW, (), ()
YH.SYN_FOLLOW[NEW] = 0.6
MIN_PAIRS = 40
NP_VARIANT = "official_normal_paired"
TRACE = YH.TRACE
TCP_OFFSET_M = 0.1034               # Isaac Lab Franka TCP: panda_hand origin + 0.1034 m along the hand z axis
BRIEF_S = 1.0                       # an empty close that reopens within this time counts as brief
NOT_SUBMIT = ("worse", "directionally worse (not significant)")
SUBMIT_RULE = ("NORMAL_PAIRED: R68 is submitted unless its decision against R64-FT5K is 'worse' or 'directionally worse "
               "(not significant)'. Any other outcome, including 'no decision' (fewer than 40 valid pairs), submits R68.")
YAW_SYM = {"green_block": 180.0, "blue_block": 90.0, "red_block": 120.0}


def np_scene_id(seed: int, slot: int) -> str:
    return f"np-{seed}-{slot + 1}"


# ------------------------------------------------------------------------------------------- self-test
def selftest_normal(launcher: Path, hard_launcher: Path, geometry: list[str]) -> bool:
    fake = YH.FAKE_RUNNER.replace('os.environ["YAW25_HARD_GREEN_SIGN"]', 'os.environ.get("YAW25_HARD_GREEN_SIGN", "1")')
    fake = fake.replace('assert sys.argv[-1].endswith("eval/toy_blocks_yaw25_hard_eval.py")',
                        'assert sys.argv[-1].endswith("eval/toy_blocks_collection_eval.py"), sys.argv[-1]\n'
                        '    assert "YAW25_HARD_GREEN_SIGN" not in os.environ')
    if 'os.environ.get("YAW25_HARD_GREEN_SIGN", "1")' not in fake or 'endswith("eval/toy_blocks_collection_eval.py")' not in fake:
        print("  normal launcher self-test: could not adapt the fake runner")
        return False
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        for d in ("scripts", "eval", "model", "diag"):
            (root / d).mkdir()
        shutil.copy2(launcher, root / "scripts/launcher.py")
        shutil.copy2(hard_launcher, root / "scripts/rollout_yaw25_hard.py")
        for g in geometry:
            shutil.copy2(g, root / "eval" / Path(g).name)
        (root / "eval/toy_blocks_collection_eval.py").write_text("# fake\n")
        (root / "scripts/rollout_yaw25_runner.py").write_text(fake)
        model = root / "model"
        cfg = json.dumps({"type": "act", "temporal_ensemble_coeff": 0.01})
        (model / "config.json").write_text(cfg)
        (model / "model.safetensors").write_text("synthetic model")

        def run(*x):
            import os
            e = {k: v for k, v in os.environ.items() if k != "YAW25_HARD_GREEN_SIGN"}
            r = subprocess.run([sys.executable, str(root / "scripts/launcher.py"), str(model), *x], text=True, capture_output=True, env=e)
            out = {ln.split(" ", 1)[0]: json.loads(ln.split(" ", 1)[1]) for ln in r.stdout.splitlines() if ln.startswith(("HEADER ", "RESULT "))}
            return r, out
        base = ("--policy_action_horizon", "1", "--eval_rounds", "4", "--episode_length_s", "60", "--step_hz", "60")
        r_on, o_on = run(*base, "--toy_blocks_diagnostics_dir", str(root / "diag/on"))
        r_off, o_off = run(*base, "--trace_every=0", "--toy_blocks_diagnostics_dir", str(root / "diag/off"))
        if r_on.returncode or r_off.returncode:
            print(r_on.stderr[-1500:], r_off.stderr[-1500:])
            return False
        h = o_on.get("HEADER", {})
        ok = ((model / "config.json").read_text() == cfg and h.get("official_leaderboard") is False and h.get("task_variant") == NP_VARIANT
              and "green_sign" not in h and h.get("trace", {}).get("every_steps") == 3 and o_off["HEADER"]["trace"]["every_steps"] == 0)
        yaws = o_on["RESULT"]["yaws"]
        ok = ok and all(set(y) == set(B3) for y in yaws)
        same = o_on["RESULT"]["actions_and_state_sha256"] == o_off["RESULT"]["actions_and_state_sha256"]
        import numpy as np
        traces = sorted((root / "diag/on").glob(f"episode-*/{TRACE}"))
        tr_ok = len(traces) == 4 and not list((root / "diag/off").glob(f"episode-*/{TRACE}"))
        for p in traces:
            z = np.load(p)
            st = z["step"]
            tr_ok = tr_ok and set(range(0, int(st[-1]) + 1, 3)) <= set(st.tolist()) and z["hand_quat_wxyz"].shape == (len(st), 4) \
                and z["block_quat_wxyz"].shape == (len(st), 3, 4) and z["gripper_cmd"].shape == (len(st),) \
                and np.allclose(z["finger_width_m"], z["joint_pos"][:, 7] + z["joint_pos"][:, 8])
        bad = {"--green_sign": run(*base, "--green_sign", "1", "--trace_every=0"), "--task": run(*base, "--task=x", "--trace_every=0"),
               "horizon 2": run("--policy_action_horizon", "2", "--eval_rounds", "4", "--trace_every=0"),
               "trace without diagnostics dir": run(*base)}
        (model / "config.json").write_text(json.dumps({"type": "act", "temporal_ensemble_coeff": None}))
        bad["TE none"] = run(*base, "--trace_every=0")
        refused = {k: v[0].returncode != 0 for k, v in bad.items()}
        ok = ok and same and tr_ok and all(refused.values())
        print(f"  normal launcher self-test (fake runner and environment): official eval file, variant {h.get('task_variant')}, "
              f"trace every {h.get('trace', {}).get('every_steps')}; measured yaws recorded; source checkpoint untouched; "
              f"actions and state identical with and without the trace: {same}; trace files {len(traces)}: {'OK' if tr_ok else 'BAD'}; "
              f"refused: {', '.join(k for k, v in refused.items() if v)}"
              f"{'; NOT refused: ' + ', '.join(k for k, v in refused.items() if not v) if not all(refused.values()) else ''} -> {'OK' if ok else 'BAD'}")
        return ok


def cmd_selftest_normal(a) -> None:
    sys.exit(0 if selftest_normal(Path(a.launcher), Path(a.hard_launcher), a.geometry) else 1)


def cmd_selftest_closes(a) -> None:
    sys.exit(0 if selftest_closes() else 1)


# ------------------------------------------------------------------------------------------- runs
def cmd_check_normal(a) -> None:
    head, eps = read_jsonl(a.jsonl)
    h = head or {}
    probs = []
    if h.get("eval_sha256") != a.eval_sha256 or h.get("official_eval_sha256") != a.eval_sha256:
        probs.append(f"eval_sha256 {str(h.get('eval_sha256'))[:12]} / {str(h.get('official_eval_sha256'))[:12]}")
    if h.get("official_leaderboard") is not False or h.get("task_variant") != NP_VARIANT or "green_sign" in h:
        probs.append(f"official_leaderboard {h.get('official_leaderboard')} variant {h.get('task_variant')}")
    if h.get("num_envs") != 4 or h.get("seed") != a.seed or h.get("episode_length_s") != 60 or (h.get("trace") or {}).get("every_steps") != a.trace_every:
        probs.append(f"num_envs {h.get('num_envs')} seed {h.get('seed')} episode_length_s {h.get('episode_length_s')} trace {h.get('trace')}")
    if sorted(r.get("episode") for r in eps) != [0, 1, 2, 3]:
        probs.append(f"episodes {[r.get('episode') for r in eps]}")
    for r in eps:
        f = r.get("factors", {})
        if r.get("status") not in ("succeeded", "failed") or set(B3) - set(f.get("object_world_yaw_offset_deg", {})) \
                or set(B3) - set(f.get("object_quaternion_wxyz", {})) or set(B3) - set(f.get("object_position", {})) \
                or "rect_light" not in f.get("lighting", {}):
            probs.append(f"episode {r.get('episode')}: status, yaw, quaternion, position or lighting missing")
    print(f"  {a.jsonl}: {len(eps)} episodes, {sum(r.get('status') == 'succeeded' for r in eps)} succeeded -> "
          f"{'OK' if not probs else 'BAD ' + '; '.join(probs)}")
    sys.exit(1 if probs else 0)


def cmd_merge_normal(a) -> None:
    parts, out_diag = Path(a.parts), Path(a.diag_out)
    if out_diag.exists():
        shutil.rmtree(out_diag)
    out_diag.mkdir(parents=True)
    header, rows = None, []
    for seed in a.seeds:
        d = parts / f"seed-{seed}"
        head, eps = read_jsonl(d / "rollout.jsonl")
        if head is None or head.get("seed") != seed or len(eps) != 4:
            die(f"seed {seed}: header seed {head.get('seed') if head else None}, {len(eps)} episodes")
        if header is None:
            header = {k: v for k, v in head.items() if k not in ("type", "seed")}
            header.update(seed=None, seeds=list(a.seeds), episodes_per_seed=4, checkpoint=a.checkpoint_label,
                          checkpoint_model_sha256=a.model_sha256,
                          scenes=f"official task, seeds {a.seeds[0]}-{a.seeds[-1]} x slots 0-3; scene_id np-<seed>-<slot+1>",
                          merged_from=f"{a.name}: {len(a.seeds)} rollout processes, --num_envs 4 --eval_rounds 4 each; "
                                      "the local checkpoint path is replaced by its name and weight sha256")
        elif any(head.get(k) != header.get(k) for k in ("eval_sha256", "task", "num_envs", "episode_length_s", "trace", "task_variant")):
            die(f"seed {seed}: header differs from the first run")
        for r in sorted(eps, key=lambda r: r["episode"]):
            slot, idx = r["episode"], len(rows)
            src = d / "diag" / f"episode-{slot + 1:02d}"
            if not (src / "block-positions.json").is_file():
                die(f"seed {seed} slot {slot}: no block-positions.json")
            shutil.copytree(src, out_diag / f"episode-{idx + 1:02d}")
            rows.append({**r, "episode": idx, "seed": seed, "slot": slot, "scene_id": np_scene_id(seed, slot)})
    with open(a.jsonl_out, "w") as f:
        f.write(json.dumps({"type": "header", **header}) + "\n")
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"  merged {len(rows)} episodes ({sum(r['status'] == 'succeeded' for r in rows)} succeeded) -> {a.jsonl_out}")


# ------------------------------------------------------------------------------------------- closes from the trace
def tcp_xyz(hx, hq):
    import numpy as np
    w, x, y, z = np.moveaxis(np.asarray(hq, float), -1, 0)
    axis = np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], axis=-1)   # hand z axis in the world
    return np.asarray(hx, float) + TCP_OFFSET_M * axis


def close_metrics(path: Path, gc, stable_after) -> dict:
    """One episode. Close events from the trace at its full rate (every 3 steps plus every command change), with the
    preregistered gripper_common.close_events; the command-based first close; the TCP pose at that step."""
    import numpy as np
    w = YH.W()
    z = np.load(path)
    step = z["step"]
    _, first = np.unique(step, return_index=True)
    sel = np.sort(first)
    t, cmd, wid = z["sim_seconds"].astype(float)[sel], z["gripper_cmd"][sel], z["finger_width_m"][sel]
    hx, hq, bx, bq = z["hand_xyz"][sel], z["hand_quat_wxyz"][sel], z["block_xyz"][sel], z["block_quat_wxyz"][sel]
    bz = bx[:, :, 2]
    k = YH.settled_index(t)
    onsets = [i for i in range(len(cmd)) if cmd[i] < 0 and (i == 0 or cmd[i - 1] >= 0)]
    rec = {"samples": int(len(t)), "n_close_commands": len(onsets)}
    if onsets:
        i = onsets[0]
        tcp = tcp_xyz(hx[i], hq[i])
        dist = [float(np.hypot(*(tcp[:2] - bx[i, j, :2]))) for j in range(3)]
        j = int(np.argmin(dist))
        rec.update(cmd_first_close_s=float(t[i]), cmd_first_close_nearest=SHORT[B3[j]],
                   tcp_x_mm=float(tcp[0]) * 1000, tcp_y_mm=float(tcp[1]) * 1000, tcp_z_mm=float(tcp[2]) * 1000,
                   tcp_yaw_deg=float(w.jaw_yaw_deg(hq[i])), nearest_block_yaw_deg=float(w.yaw_offset_deg(bq[i, j], B3[j])),
                   tcp_to_nearest_xy_mm=dist[j] * 1000, tcp_minus_nearest_z_mm=float(tcp[2] - bx[i, j, 2]) * 1000,
                   finger_width_at_close_mm=float(wid[i]) * 1000)
    ev_all = gc.close_events(t, wid, bz)
    ev = [e for e in ev_all if e["outcome"] != "truncated"]
    rec["n_close_events"] = len(ev)
    rec["close_outcomes"] = ";".join(e["outcome"] + (f":{e['block']}" if e["block"] else "") for e in ev)
    if ev:
        f = ev[0]
        b = list(gc.BLOCKS).index(f["block"]) if f["block"] else None
        t_until = f["t_reopen"] if not math.isnan(f["t_reopen"]) else float(t[-1])
        rec.update(first_close_outcome=f["outcome"], first_close_block=f["block"], first_close_s=f["t_close"],
                   first_close_lift=f["outcome"] == "lift",
                   first_close_stable=bool(f["outcome"] == "lift" and stable_after(t, bz[:, b], float(bz[k, b]), f["t_close"], t_until)))
    else:
        rec.update(first_close_outcome="no close", first_close_block="", first_close_s=None, first_close_lift=False, first_close_stable=False)
    brief = [n for n, e in enumerate(ev) if e["outcome"] == "empty" and e["reopened"] and e["duration_s"] <= BRIEF_S and n + 1 < len(ev)]
    rec.update(brief_empty_reclose=len(brief), any_brief_empty_reclose=bool(brief),
               first_empty_then_reclose=bool(ev and ev[0]["outcome"] == "empty" and ev[0]["reopened"] and len(ev) > 1),
               n_empty=sum(e["outcome"] == "empty" for e in ev), n_lift=sum(e["outcome"] == "lift" for e in ev))
    return rec


def selftest_closes() -> bool:
    """A synthetic trace with a brief empty close, a reopen and a close that lifts green."""
    import numpy as np
    cand = (HERE / "prereg" / "analyze_yaw_firstgrasp.py", HERE.parent / "yaw-firstgrasp-prereg" / "analyze_yaw_firstgrasp.py")
    ay = _load("ay_selftest", next(p for p in cand if p.is_file()))   # imports gripper_common.py from its parent directory
    gc, ay_stable = ay.gc, ay._stable_after
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / TRACE
        steps = np.arange(0, 1200, 3)
        t = steps / 60
        closed = ((t >= 4) & (t < 4.6)) | (t >= 7)
        wid = np.where(closed, np.where(t >= 7, 0.03, 0.0002), 0.08)
        bxyz = np.zeros((len(t), 3, 3)); bxyz[:, :, 2] = 0.02
        bxyz[:, 0, 2] = np.where(t >= 7.5, 0.02 + np.minimum(0.1, (t - 7.5) * 0.1), 0.02)
        q = np.tile([1.0, 0, 0, 0], (len(t), 1))
        bq = np.tile(np.array([0.707, 0, 0, 0.707]) / np.linalg.norm([0.707, 0, 0, 0.707]), (len(t), 3, 1))
        np.savez_compressed(p, step=steps, sim_seconds=t.astype(np.float32), hand_xyz=np.zeros((len(t), 3), np.float32),
                            hand_quat_wxyz=q.astype(np.float32), finger_width_m=wid.astype(np.float32), gripper_cmd=np.where(closed, -1.0, 1.0).astype(np.float32),
                            block_xyz=bxyz.astype(np.float32), block_quat_wxyz=bq.astype(np.float32), joint_pos=np.zeros((len(t), 9), np.float32))
        r = close_metrics(p, gc, ay_stable)
    ok = (r["n_close_commands"] == 2 and r["first_close_outcome"] == "empty" and r["any_brief_empty_reclose"] and r["first_empty_then_reclose"]
          and r["n_lift"] == 1 and abs(r["tcp_z_mm"] - 103.4) < 1e-3 and r["cmd_first_close_s"] == 4.0)
    print(f"  close analysis self-test: commands {r['n_close_commands']}, events {r['close_outcomes']}, brief empty + reclose "
          f"{r['brief_empty_reclose']}, TCP z {r['tcp_z_mm']:.1f} mm -> {'OK' if ok else 'BAD'}")
    return ok


def closes_table(jsonl: Path, diag: Path, gc, stable_after) -> dict[int, dict]:
    _, eps = read_jsonl(jsonl)
    out = {}
    for i, e in enumerate(eps):
        p = diag / f"episode-{i + 1:02d}" / TRACE
        if p.is_file():
            out[i] = {"scene_id": e.get("scene_id"), "status": e["status"], **close_metrics(p, gc, stable_after)}
    return out


def cmd_closes(a) -> None:
    ay = _load("ay", Path(a.prereg_script))
    t = closes_table(Path(a.jsonl), Path(a.diag), ay.gc, ay._stable_after)
    Path(a.out).write_text(json.dumps(list(t.values()), indent=1) + "\n")
    r = list(t.values())
    print(f"  {a.name}: {len(r)} traces; first close lifts a block {sum(x['first_close_lift'] for x in r)}, stable "
          f"{sum(x['first_close_stable'] for x in r)}; brief empty close + reclose in {sum(x['any_brief_empty_reclose'] for x in r)} episodes")


# ------------------------------------------------------------------------------------------- synthetic runs (DRY_RUN)
SYN_NORMAL = {"R64-FT5K": (0.85, 0.30), "R68": (0.95, 0.10)}   # (success, brief empty close before the grasp)


def cmd_synth_normal(a) -> None:
    import random

    import numpy as np
    out = Path(a.parts_root)
    hz = 60
    box = np.array([3.6, 0.6, 0.364])
    for m in a.models:
        p_ok, p_empty = SYN_NORMAL.get(m, (0.8, 0.2))
        for seed in a.seeds:
            d = out / f"NP-{m}-48-parts" / f"seed-{seed}"
            if d.exists():
                shutil.rmtree(d)
            (d / "diag").mkdir(parents=True)
            head = {"type": "header", "version": 1, "synthetic": True, "eval_file": "eval/toy_blocks_collection_eval.py",
                    "eval_sha256": a.eval_sha256, "official_eval_sha256": a.eval_sha256, "task": "Advanced-ToyBlocksCollection-v0",
                    "seed": seed, "checkpoint": f"/synthetic/{m}", "num_envs": 4, "episode_length_s": 60.0, "official_leaderboard": False,
                    "task_variant": NP_VARIANT, "trace": {"every_steps": 3, "file": TRACE}}
            lines = [json.dumps(head)]
            for slot in range(4):
                rs = random.Random(seed * 10 + slot)               # the scene: same for every model
                cen = {"green_block": [3.45 + rs.uniform(-.03, .03), 0.82 + rs.uniform(-.03, .03), 0.45],
                       "blue_block": [3.33 + rs.uniform(-.03, .03), 0.82 + rs.uniform(-.03, .03), 0.45],
                       "red_block": [3.39 + rs.uniform(-.03, .03), 0.72 + rs.uniform(-.03, .03), 0.45]}
                light = [rs.uniform(2500, 8000), rs.uniform(3000, 6500)]
                rm = random.Random(f"np-{m}-{seed}-{slot}")         # the policy: differs by model
                success, empty_first = rm.random() < p_ok, rm.random() < p_empty
                c1 = 300 + rm.randrange(0, 60)
                grasp = c1 + 60 if empty_first else c1
                release = grasp + 600
                end = 2600 + rm.randrange(0, 300) if success else 3600
                steps = sorted(set(range(0, end, 3)) | {c1, c1 + 30, grasp, release} - {s for s in (release,) if s >= end})
                T = {k: [] for k in ("step", "sim_seconds", "hand_xyz", "hand_quat_wxyz", "joint_pos", "finger_width_m", "action",
                                     "gripper_cmd", "block_xyz", "block_quat_wxyz")}
                for s in steps:
                    ts = s / hz
                    closed = (empty_first and c1 <= s < c1 + 30) or (grasp <= s < release)
                    lift = grasp + 40 <= s < release
                    gz = 0.394 + min(0.3, (s - grasp - 40) * 0.003) if lift else 0.394
                    bxyz = [[cen[b][0], cen[b][1], 0.45 if ts < 0.2 else (gz if b == "green_block" else 0.394)] for b in B3]
                    if s >= release:
                        bxyz[0] = [3.6, 0.6, 0.40]
                    wdt = (0.0002 if s < grasp else 0.029) if closed else 0.08
                    cmdv = -1.0 if closed else 1.0
                    T["step"].append(s); T["sim_seconds"].append(ts); T["hand_xyz"].append([cen["green_block"][0], cen["green_block"][1], 0.5])
                    T["hand_quat_wxyz"].append([0.0, 1.0, 0.0, 0.0]); T["joint_pos"].append([0.0] * 7 + [wdt / 2, wdt / 2])
                    T["finger_width_m"].append(wdt); T["action"].append([0.0] * 7 + [cmdv]); T["gripper_cmd"].append(cmdv)
                    T["block_xyz"].append(bxyz); T["block_quat_wxyz"].append([[0.7071, 0, 0, 0.7071]] * 3)
                ed = d / "diag" / f"episode-{slot + 1:02d}"
                ed.mkdir()
                arrays = {k: np.asarray(v, dtype=np.int64 if k == "step" else np.float32) for k, v in T.items()}
                np.savez_compressed(ed / TRACE, **arrays, every_steps=np.int64(3), step_dt_s=np.float64(1 / hz), block_names=np.array(B3),
                                    status=np.array("succeeded" if success else "failed"), synthetic=np.array(True))
                samples = []
                for s in range(0, end, 15):
                    j = min(range(len(steps)), key=lambda i: abs(steps[i] - s))
                    samples.append({"sim_seconds": s / hz, "box_frame_m": {b: (np.array(T["block_xyz"][j][bi]) - box).tolist() for bi, b in enumerate(B3)}})
                (ed / "block-positions.json").write_text(json.dumps({"status": "succeeded" if success else "failed",
                                                                      "final_pre_reset": samples[-1], "samples": samples}))
                lines.append(json.dumps({"type": "episode", "episode": slot, "status": "succeeded" if success else "failed",
                                         "factors": {"object_position": cen, "lighting": {"rect_light": light},
                                                     "object_quaternion_wxyz": {b: [0.7071, 0, 0, 0.7071] for b in B3},
                                                     "object_world_yaw_offset_deg": {b: 0.0 for b in B3}},
                                         "instruction": "synthetic"}))
            (d / "rollout.jsonl").write_text("\n".join(lines) + "\n")
            (d / "console.log").write_text(f"SYNTHETIC {m} seed {seed}\n[SyncPolicy] n_action_steps: checkpoint 1 -> override 1\n"
                                          "[SyncPolicy] chunk_size=120, n_action_steps=1\nper-episode log written to (synthetic)\n")
        print(f"  synthetic normal runs: {m}, seeds {a.seeds[0]}-{a.seeds[-1]} (success {p_ok}, brief empty close {p_empty}) -> {out}")


# ------------------------------------------------------------------------------------------- analysis
def cmd_analyze_normal(a) -> None:
    import csv
    ay = _load("ay", Path(a.prereg_script))
    starts = json.loads(Path(a.starts).read_text())
    runs, lifts, cl = {}, {}, {}
    for k, v in kv(a.runs).items():
        j, _, d = v.partition(":")
        r = ay.Run(k, {"jsonl": str(Path(j).resolve())}, Path("/"))
        for e in r.eps:
            e["_scene"], e["_excluded"] = e["scene_id"], None
        runs[k] = r
        lifts[k] = YH.lift_table(Path(d), r.n) if d else {}
        cl[k] = closes_table(Path(j), Path(d), ay.gc, ay._stable_after) if d else {}
    for m in (CONTROL, NEW):
        if m not in runs:
            die(f"no {m} run")
    synthetic = any((r.header or {}).get("synthetic") for r in runs.values())
    bad = set(starts["pairs"][Y.pair_key(NEW, CONTROL)]["inconsistent"])
    for r in runs.values():
        for e in r.eps:
            e["_excluded"] = "starts differ between the two models" if e["_scene"] in bad else None
    c = ay.compare(runs[NEW], runs[CONTROL], by_scene=True)
    dec = ay.decide(c, MIN_PAIRS)
    submit = dec["decision"] not in NOT_SUBMIT
    sub = {"rule": SUBMIT_RULE, "decision": dec["decision"], "submit": "R68" if submit else "R64-FT5K (R68 not submitted)"}

    def paired(key):
        ic = {e["_scene"]: i for i, e in enumerate(runs[CONTROL].eps)}
        t = Counter()
        for i, e in enumerate(runs[NEW].eps):
            jj = ic.get(e["_scene"])
            if jj is None or e["_scene"] in bad:
                continue
            x, y = cl[NEW].get(i, {}).get(key), cl[CONTROL].get(jj, {}).get(key)
            if x is None or y is None:
                continue
            t[(bool(x), bool(y))] += 1
        b, cc = t[(True, False)], t[(False, True)]
        return {"pairs": sum(t.values()), "both": t[(True, True)], "only_new": b, "only_control": cc, "neither": t[(False, False)],
                "mcnemar_p": ay.mcnemar_exact(b, cc)}

    md = ["# YAW-FG amendment 3: NORMAL_PAIRED, R68 vs R64-FT5K on the official task", ""]
    if synthetic:
        md += ["> **SYNTHETIC DATA (DRY_RUN pipeline test). These numbers mean nothing.**", ""]
    md += ["Rules: `e2/yaw-firstgrasp-prereg/AMENDMENT-3.md` (labels from `PREREGISTRATION.md`). The official evaluation file and "
           "reset, new seeds; not the official leaderboard; not pooled with other runs.", "",
           "## Starts", ""]
    for k, v in starts["pairs"].items():
        md.append(f"- {k}: {len(v['consistent'])} common scenes identical; excluded: {v['inconsistent'] or 'none'}; unpaired: "
                  + ", ".join(f"only {x} {len(y)}" for x, y in v["only_in"].items()))
    md += ["", "## Runs (every episode)", "",
           "| run | three in the box | Wilson 95% | sustained lift green / blue / red | first close lifts a block | first close, stable lift | "
           "brief empty close then a new close (episodes) | first close empty | traces |",
           "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    runs_res = {}
    for m in (CONTROL, NEW):
        r, L, C = runs[m], lifts[m], list(cl[m].values())
        lo, hi = ay.wilson(r.k, r.n)
        sl = {s: sum(x.get(f"{s}_sustained_lift", False) for x in L.values()) for s in ("green", "blue", "red")}
        row = {"successes": r.k, "episodes": r.n, "wilson": [lo, hi], "sustained_lift": sl, "traces": len(C),
               "first_close_lift": sum(x["first_close_lift"] for x in C), "first_close_stable": sum(x["first_close_stable"] for x in C),
               "any_brief_empty_reclose": sum(x["any_brief_empty_reclose"] for x in C),
               "first_close_empty": sum(x["first_close_outcome"] == "empty" for x in C),
               "first_close_outcomes": dict(Counter(x["first_close_outcome"] + (f":{x['first_close_block']}" if x["first_close_block"] else "") for x in C))}
        runs_res[m] = row
        md.append(f"| {m} | {r.k}/{r.n} | {lo:.1%}–{hi:.1%} | {sl['green']} / {sl['blue']} / {sl['red']} | {row['first_close_lift']}/{len(C)} | "
                  f"{row['first_close_stable']}/{len(C)} | {row['any_brief_empty_reclose']}/{len(C)} | {row['first_close_empty']}/{len(C)} | {len(C)}/{r.n} |")
    cmp_lines = [x for x in ay.fmt_cmp(c, "scenes") if not x.endswith("not computed (diagnostics missing in at least one run)")]
    md += ["", f"## Primary: {NEW} vs {CONTROL}, three blocks in the box (paired by scene)", ""] + cmp_lines + [""] + ay.fmt_decision(dec)
    md += ["", "## Submission rule (written before the run)", "", f"- {SUBMIT_RULE}", f"- Decision: **{dec['decision']}** → submit: **{sub['submit']}**"]
    md += ["", "## From the trace (descriptive; same pairs)", "",
           "| per episode | pairs | both | only R68 | only R64-FT5K | neither | exact McNemar p |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    pm = {}
    for key, name in (("first_close_stable", "first close lifts a block and holds it (stable lift)"),
                      ("any_brief_empty_reclose", "a brief empty close followed by a new close"),
                      ("first_empty_then_reclose", "the first close is empty, then a new close")):
        p = paired(key)
        pm[key] = p
        md.append(f"| {name} | {p['pairs']} | {p['both']} | {p['only_new']} | {p['only_control']} | {p['neither']} | {p['mcnemar_p']:.3f} |")
    md += ["", "First close outcomes (close events from the finger width and block heights, `gripper_common.close_events`):", ""]
    for m in (CONTROL, NEW):
        md.append(f"- {m}: " + ", ".join(f"{k} {v}" for k, v in sorted(runs_res[m]["first_close_outcomes"].items())))
    md += ["", "Definitions:",
           f"- Close events: `gripper_common.close_events` on the whole trace (every 3 control steps plus every gripper command change): "
           f"lift (a block rises ≥ 20 mm), pinch, empty (fingers shut below 12 mm, nothing lifted); a close in the last second is truncated and left out.",
           f"- First close, stable lift: the first close event lifts a block and `analyze_yaw_firstgrasp._stable_after` holds (baseline: the block's height at {YH.SETTLE_S} s).",
           f"- Brief empty close then a new close: an empty close that reopens within {BRIEF_S} s and is followed by another close.",
           f"- TCP (in `closes.csv`): panda_hand origin + {TCP_OFFSET_M} m along the hand z axis, env frame; TCP yaw = hand x axis + 90° about world z; "
           "block yaw relative to its default orientation. Values at the first close command."]
    res = {"synthetic": synthetic, "rules": {"labels": "exact McNemar p < 0.05: improved / worse; |b - c| >= 3 with p >= 0.05: directionally better / "
                                                       "worse (not significant); otherwise no measurable effect", "min_pairs": MIN_PAIRS,
                                             "submission": SUBMIT_RULE},
           "starts_inconsistent": sorted(bad), "runs": runs_res, "primary": {**ay.strip(c), "decision": dec}, "submission": sub, "trace_paired": pm}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [{"run": m, **x} for m in (CONTROL, NEW) for x in cl[m].values()]
    with open(out / "closes.csv", "w", newline="") as f:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("run", "scene_id", "status"), k))
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    (out / "normal_paired_result.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    (out / "REPORT.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"SUBMISSION_DECISION: {dec['decision']} -> submit {sub['submit']}")


def cmd_analyze_hard(a) -> None:
    YH.cmd_analyze(a)
    p = Path(a.out) / "REPORT.md"
    s = p.read_text()
    s = s.replace("# YAW-FG amendment 2: paired mirrored-green evaluation (YAW25_HARD)",
                  "# YAW-FG amendment 2, as changed by amendment 3: paired mirrored-green evaluation (YAW25_HARD), R68 vs R64-FT5K", 1)
    s = s.replace("Rules: `e2/yaw-firstgrasp-prereg/AMENDMENT-2.md`",
                  "Rules: `e2/yaw-firstgrasp-prereg/AMENDMENT-2.md`, with `AMENDMENT-3.md` (R68 replaces R67 as the primary; no other model)", 1)
    p.write_text(s)


# ------------------------------------------------------------------------------------------- main
def main() -> None:
    mine = {"selftest-normal", "selftest-closes", "check-normal", "merge-normal", "closes", "synth-normal", "analyze-normal", "analyze-hard"}
    if len(sys.argv) < 2 or sys.argv[1] not in mine:
        YH.main()
        return
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("selftest-normal"); s.add_argument("--launcher", required=True); s.add_argument("--hard-launcher", required=True)
    s.add_argument("--geometry", nargs="+", required=True)
    sub.add_parser("selftest-closes")
    s = sub.add_parser("check-normal"); s.add_argument("jsonl", type=Path); s.add_argument("--seed", type=int, required=True)
    s.add_argument("--trace-every", type=int, required=True); s.add_argument("--eval-sha256", required=True)
    s = sub.add_parser("merge-normal"); s.add_argument("--name", required=True); s.add_argument("--parts", required=True)
    s.add_argument("--seeds", type=int, nargs="+", required=True); s.add_argument("--checkpoint-label", required=True)
    s.add_argument("--model-sha256", required=True); s.add_argument("--jsonl-out", required=True); s.add_argument("--diag-out", required=True)
    s = sub.add_parser("closes"); s.add_argument("--name", required=True); s.add_argument("--jsonl", required=True)
    s.add_argument("--diag", required=True); s.add_argument("--prereg-script", required=True); s.add_argument("--out", required=True)
    s = sub.add_parser("synth-normal"); s.add_argument("--parts-root", required=True); s.add_argument("--models", nargs="+", required=True)
    s.add_argument("--seeds", type=int, nargs="+", required=True); s.add_argument("--eval-sha256", required=True)
    s = sub.add_parser("analyze-normal"); s.add_argument("--prereg-script", required=True); s.add_argument("--runs", nargs="+", required=True)
    s.add_argument("--starts", required=True); s.add_argument("--out", required=True)
    s = sub.add_parser("analyze-hard"); s.add_argument("--prereg-script", required=True); s.add_argument("--runs", nargs="+", required=True)
    s.add_argument("--starts", required=True); s.add_argument("--mirror", required=True); s.add_argument("--overlap", nargs="*")
    s.add_argument("--out", required=True)
    a = p.parse_args()
    {"selftest-normal": cmd_selftest_normal, "selftest-closes": cmd_selftest_closes, "check-normal": cmd_check_normal, "merge-normal": cmd_merge_normal, "closes": cmd_closes,
     "synth-normal": cmd_synth_normal, "analyze-normal": cmd_analyze_normal, "analyze-hard": cmd_analyze_hard}[a.cmd](a)


if __name__ == "__main__":
    main()
