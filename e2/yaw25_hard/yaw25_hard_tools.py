#!/usr/bin/env python3
"""Helpers for run_yaw25_hard.sh: paired mirrored-green evaluation (YAW-FG amendment 2, YAW25_HARD).

  selftest           CPU tests: mirrored yaw sampling (both signs, same draw, ranges), wrist reference, and the launcher
                     e2/yaw25_hard/rollout_yaw25_hard.py with a fake runner and a fake environment: options, header,
                     green range / sign check, refusals, and that the trace changes no action and no state (needs torch)
  check-run          one seed and sign: header (eval files, not leaderboard, +/-25, green 15-25 with this sign, 4 envs,
                     seed, trace), 4 episodes, measured yaws
  merge              the 2 x N seed runs of one model -> one JSONL (scene_id y25h-<seed>-<slot><p|n>, group_id
                     y25h-<seed>-<slot>) + diag/episode-01..NN (block positions, trace); checkpoint path replaced
  mirror             per model and group: the +1 and -1 scenes share positions (0.1 mm), lighting (1.0), blue and red
                     yaw (0.1 deg) and |green yaw| (0.1 deg) with opposite signs; other groups leave the sign comparison
  trace-check        one seed run without the trace vs the same run with it: outcomes, starts and block trajectories
  lift               sustained lift per colour (z > 2 cm above its height at 1.0 s for >= 1 s), block-positions.json
  firstclose         per episode, from the trace: the first close command, the hand minus the expert's wrist reference
                     for the green bridge, the bridge moved before it, the preregistered first-close event and stable lift
  synth              synthetic seed runs for DRY_RUN (marked synthetic; never uploaded)
  analyze            the amendment 2 analysis -> REPORT.md, yaw25_hard_result.json, firstclose.csv, figures/
  sanitize, starts, show-config, prereg-check: unchanged from e2/yaw25_eval/yaw25_tools.py (pinned, loaded from here)

Standard library only, except selftest (numpy, torch), firstclose / synth (numpy) and analyze (numpy, pandas,
matplotlib; imports analyze_yaw_firstgrasp.py, which imports gripper_common.py from its parent directory).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# YAW25_EVAL tools, pinned, unchanged: next to this file on the VM, e2/yaw25_eval/ in the repository
Y = _load("yaw25_tools", next(p for p in (HERE / "yaw25_tools.py", HERE.parent / "yaw25_eval" / "yaw25_tools.py") if p.is_file()))
B3, SHORT, die, kv, read_jsonl, sha256 = Y.B3, Y.SHORT, Y.die, Y.kv, Y.read_jsonl, Y.sha256
CONTROL, PRIMARY, SECONDARY, DESCRIPTIVE = "R64-FT5K", "R67", ("DG10",), ("R65",)
MIN_PAIRS = 40
YAW_LIMIT, GREEN_ABS = 25.0, (15.0, 25.0)
VARIANT = "bounded_yaw25_green_mirror"
TRACE = "trace-3step.npz"
SIGN_TAG = {1: "p", -1: "n"}
SETTLE_S = 1.0                      # baseline sample: blocks have settled (0.25 s) and the robot has not reached them
LIFT_M, HOLD_S = 0.02, 1.0          # sustained lift (as amendment 1, baseline at SETTLE_S)
PUSH_MM, PUSH_DEG = 2.0, 1.0        # green moved before the first close
BOOT_N, BOOT_SEED = 10000, 20261223
GRID_STEPS = 30                     # analyze_yaw_firstgrasp.py GRID_S = 0.5 s at 60 Hz


def W():
    return _load("wrist_reference", HERE / "wrist_reference.py")


def scene_id(seed: int, slot: int, sign: int) -> str:
    return f"y25h-{seed}-{slot + 1}{SIGN_TAG[sign]}"


def group_of(sid: str) -> str:
    return sid[:-1]


# ------------------------------------------------------------------------------------------- self-tests
FAKE_RUNNER = r'''import hashlib, json, math, os, sys
from pathlib import Path
from types import SimpleNamespace
import torch
def arg(name, default):
    for i, x in enumerate(sys.argv):
        if x == name: return type(default)(sys.argv[i + 1])
        if x.startswith(name + "="): return type(default)(x.split("=", 1)[1])
    return default
for x in sys.argv[2:]:
    if x.startswith("--green_sign") or x.startswith("--trace_every"):
        raise SystemExit("launcher option reached the runner: " + x)
diag = arg("--toy_blocks_diagnostics_dir", "")
args_cli = SimpleNamespace(policy_checkpoint_path=sys.argv[1], policy_action_horizon=arg("--policy_action_horizon", 0),
                           step_hz=arg("--step_hz", 0), episode_length_s=arg("--episode_length_s", 0.0),
                           eval_rounds=arg("--eval_rounds", 0), toy_blocks_diagnostics_dir=Path(diag) if diag else None)
file_sha256 = lambda p: "synthetic-" + Path(p).name
NAMES = ("green_block", "blue_block", "red_block")
Q0 = {"green_block": (0.707, 0., 0., 0.707), "blue_block": (0.707, 0., 0., 0.707), "red_block": (0.26788, -0.2733, 0.65215, 0.65441)}
def qz(deg):
    h = math.radians(deg) / 2
    return torch.tensor([math.cos(h), 0., 0., math.sin(h)])
def qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return torch.stack([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])
class Data: pass
class Obj:
    def __init__(self, pos, q, q0):
        self.data = Data(); self.data.root_pos_w = pos; self.data.root_quat_w = q
        self.data.default_root_state = torch.cat([pos, q0.expand(len(pos), 4)], 1)
class Robot:
    def __init__(self, n):
        self.data = Data(); d = self.data
        d.joint_names = [f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1", "panda_finger_joint2"]
        d.joint_pos = torch.zeros(n, 9); d.joint_pos[:, 7:] = 0.04
        d.body_pos_w = torch.zeros(n, 12, 3); d.body_quat_w = torch.zeros(n, 12, 4); d.body_quat_w[..., 0] = 1
    def find_bodies(self, name): return ([8], [name]) if name == "panda_hand" else ([], [])
class Scene(dict): pass
class Env:
    def __init__(self, n=4):
        self.num_envs, self.step_dt, self.device = n, 1 / 60, "cpu"
        s = Scene(); self.scene = s
        s.env_origins = torch.tensor([[0., 4. * i, 0.] for i in range(n)])
        s["robot"] = Robot(n); s["storage_box"] = Obj(torch.tensor([[3.6, 0.6, 0.35]] * n) + s.env_origins, torch.tensor([[1., 0., 0., 0.]] * n), torch.tensor([1., 0., 0., 0.]))
        g = float(os.environ.get("FAKE_GREEN_DEG", "20")) * int(os.environ["YAW25_HARD_GREEN_SIGN"])
        yaws = {"green_block": g, "blue_block": -10., "red_block": 5.}
        cen = {"green_block": (3.45, 0.82), "blue_block": (3.33, 0.82), "red_block": (3.39, 0.72)}
        for n_ in NAMES:
            q0 = torch.tensor(Q0[n_]); q0 = q0 / q0.norm()
            q = qmul(qz(yaws[n_]), q0).expand(n, 4).clone()
            pos = torch.tensor([[cen[n_][0], cen[n_][1], 0.40]] * n) + s.env_origins
            s[n_] = Obj(pos, q, q0)
        s._yaw25_outlines = {n_: [(-0.02, -0.01), (0.02, -0.01), (0.02, 0.01), (-0.02, 0.01)] for n_ in NAMES}
        s._yaw25_info = {i: {"green_sign": int(os.environ["YAW25_HARD_GREEN_SIGN"]), "projected_gap_m": 0.002, "center_clearance_m": 0.08} for i in range(n)}
    def step(self, a):
        r = self.scene["robot"].data
        r.joint_pos[:, :7] += 0.01 * a[:, :7]
        r.joint_pos[:, 7:] = torch.where(a[:, 7:8] < 0, torch.tensor(0.0), torch.tensor(0.04))
        r.body_pos_w[:, 8] += 0.001 * a[:, :3]; r.body_quat_w[:, 8] = torch.nn.functional.normalize(r.body_quat_w[:, 8] + 0.01 * a[:, 3:7], dim=1)
        self.scene["green_block"].data.root_pos_w[:, 2] += 0.0001 * a[:, 7]
        self.t = getattr(self, "t", 0) + 1
        term = torch.tensor([self.t == 20, False, False, False]); out = torch.full((4,), self.t >= 40)
        return {"policy": {}}, None, term, out & ~term, None
def start_factors(scene, cfg, ids):
    return [{"object_position": {n_: (scene[n_].data.root_pos_w[i] - scene.env_origins[i]).tolist() for n_ in NAMES},
             "lighting": {"rect_light": [4000.0, 5000.0]}} for i in ids]
class RolloutLogWriter:
    def __init__(self, path, header): print("HEADER " + json.dumps(header))
class LeRobotSyncPolicy:
    def __init__(self, seed): self.g = torch.Generator().manual_seed(seed)
    def get_action(self, obs):
        a = torch.randn(4, 8, generator=self.g); a[:, 7] = torch.where(torch.rand(4, generator=self.g) < 0.3, -1.0, 1.0); return a
class ToyBlocksDiagnostics:
    def __init__(self, directory, env, first_episode, batch):
        self.env, self.batch = env, batch
        self.episode_dirs = [directory / f"episode-{first_episode + i + 1:02d}" for i in range(batch)]
        for p in self.episode_dirs: p.mkdir(parents=True, exist_ok=False)
    def capture(self, step, policy_observation, done): self.step = step
    def finish_step(self, terminated, timed_out, already_done):
        for i in torch.nonzero((terminated | timed_out)[:self.batch] & ~already_done[:self.batch]).flatten().tolist():
            (self.episode_dirs[i] / "block-positions.json").write_text("{}")
def main():
    assert sys.argv[-1].endswith("eval/toy_blocks_yaw25_hard_eval.py")
    env = Env()
    rows = start_factors(env.scene, None, range(4))
    RolloutLogWriter("ignored", {"checkpoint": args_cli.policy_checkpoint_path, "eval_rounds": args_cli.eval_rounds})
    policy = LeRobotSyncPolicy(7)
    diagnostics = ToyBlocksDiagnostics(args_cli.toy_blocks_diagnostics_dir, env, 0, 4) if args_cli.toy_blocks_diagnostics_dir else None
    done = torch.zeros(4, dtype=torch.bool); h = hashlib.sha256()
    for step in range(60):
        a = policy.get_action({}).to("cpu"); h.update(a.numpy().tobytes())
        if diagnostics: diagnostics.capture(step, {}, done)
        _, _, term, out, _ = env.step(a)
        if diagnostics: diagnostics.finish_step(term, out, done)
        done |= term | out
        if bool(done.all()): break
    for k in ("robot", "green_block"):
        d = env.scene[k].data
        for t in ((d.joint_pos, d.body_pos_w, d.body_quat_w) if k == "robot" else (d.root_pos_w,)): h.update(t.numpy().tobytes())
    print("RESULT " + json.dumps({"actions_and_state_sha256": h.hexdigest(), "steps": step + 1, "yaws": rows and [r.get("object_world_yaw_offset_deg") for r in rows]}))
    (Path(args_cli.policy_checkpoint_path) / "config.json").write_text("changed")
'''


def selftest_geometry(geom_dir: Path) -> bool:
    import random
    sys.path[:0] = [str(geom_dir)]
    import toy_blocks_yaw_geometry as G
    import toy_blocks_yaw25_hard_geometry as H
    sys.path.remove(str(geom_dir))
    rect = lambda a, b: [(-a, -b), (a, -b), (a, b), (-a, b)]
    outl = {"green_block": rect(0.030, 0.012), "blue_block": rect(0.035, 0.015), "red_block": [(-0.03, -0.02), (0.03, -0.02), (0.0, 0.03)]}
    ok, n_acc, n_same, tried = True, 0, 0, 0
    for seed in range(400):
        rng0 = random.Random(seed)
        cen = {"green_block": (3.45 + rng0.uniform(-.03, .03), 0.82 + rng0.uniform(-.03, .03)),
               "blue_block": (3.33 + rng0.uniform(-.03, .03), 0.82 + rng0.uniform(-.03, .03)),
               "red_block": (3.39 + rng0.uniform(-.03, .03), 0.72 + rng0.uniform(-.03, .03))}
        if any(math.dist(cen[a], cen[b]) < 0.08 for a, b in (("green_block", "blue_block"), ("green_block", "red_block"), ("blue_block", "red_block"))):
            continue
        tried += 1
        rp, rn = random.Random(seed * 7 + 1), random.Random(seed * 7 + 1)
        p, n = H.draw_mirrored(rp, outl, cen, 0.08, 1), H.draw_mirrored(rn, outl, cen, 0.08, -1)
        if (p is None) != (n is None):
            ok = False
            continue
        if p is None:
            continue
        n_acc += 1
        (ap, tp), (an, tn) = p, n
        g = math.degrees(ap["green_block"])
        same = tp == tn and abs(ap["green_block"] + an["green_block"]) < 1e-12 and all(ap[k] == an[k] for k in ("blue_block", "red_block"))
        n_same += same
        in_range = 15 <= g <= 25 and all(abs(math.degrees(ap[k])) <= 25 for k in ("blue_block", "red_block"))
        valid = all(G.separated(G.world_xy(outl[a], cen[a], ang[a]), G.world_xy(outl[b], cen[b], ang[b]))
                    for ang in (ap, an) for a, b in (("green_block", "blue_block"), ("green_block", "red_block"), ("blue_block", "red_block")))
        ok = ok and same and in_range and valid
    try:
        H.draw_mirrored(random.Random(0), outl, cen, 0.08, 0)
        ok = False
    except ValueError:
        pass
    close = {"green_block": (3.40, 0.80), "blue_block": (3.35, 0.80), "red_block": (3.39, 0.70)}
    ok = ok and H.draw_mirrored(random.Random(0), outl, close, 0.08, 1) is None
    print(f"  geometry self-test: {tried} spaced layouts, {n_acc} accepted for both signs, {n_same} with the same draw "
          f"and opposite green; green 15-25, blue/red within 25, spacing valid for both signs; sign 0 refused; centres "
          f"closer than 80 mm refused -> {'OK' if ok else 'BAD'}")
    return ok


def selftest_launcher(launcher: Path, geometry: list[str], hard_eval: Path) -> bool:
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        for d in ("scripts", "eval", "model", "diag"):
            (root / d).mkdir()
        shutil.copy2(launcher, root / "scripts/launcher.py")
        for g in geometry:
            shutil.copy2(g, root / "eval" / Path(g).name)
        shutil.copy2(hard_eval, root / "eval/toy_blocks_yaw25_hard_eval.py")
        (root / "eval/toy_blocks_collection_eval.py").write_text("# fake\n")
        (root / "scripts/rollout_yaw25_runner.py").write_text(FAKE_RUNNER)
        model = root / "model"
        cfg = json.dumps({"type": "act", "temporal_ensemble_coeff": 0.01})
        (model / "config.json").write_text(cfg)
        (model / "model.safetensors").write_text("synthetic model")

        def run(*x, env=None):
            import os
            e = {**os.environ, **(env or {})}
            r = subprocess.run([sys.executable, str(root / "scripts/launcher.py"), str(model), *x], text=True, capture_output=True, env=e)
            out = {ln.split(" ", 1)[0]: json.loads(ln.split(" ", 1)[1]) for ln in r.stdout.splitlines() if ln.startswith(("HEADER ", "RESULT "))}
            return r, out
        base = ("--policy_action_horizon", "1", "--eval_rounds", "4", "--episode_length_s", "60", "--step_hz", "60")
        r_on, o_on = run(*base, "--green_sign", "-1", "--toy_blocks_diagnostics_dir", str(root / "diag/on"))
        r_off, o_off = run(*base, "--green_sign=-1", "--trace_every=0", "--toy_blocks_diagnostics_dir", str(root / "diag/off"))
        if r_on.returncode or r_off.returncode:
            print(r_on.stderr[-1500:], r_off.stderr[-1500:])
            return False
        h = o_on.get("HEADER", {})
        ok = ((model / "config.json").read_text() == cfg and h.get("official_leaderboard") is False and h.get("task_variant") == VARIANT
              and h.get("green_sign") == -1 and h.get("green_abs_range_deg") == [15.0, 25.0] and h.get("angle_range_deg") == [-25, 25]
              and h.get("trace", {}).get("every_steps") == 3 and o_off["HEADER"]["trace"]["every_steps"] == 0)
        yaws = o_on["RESULT"]["yaws"]
        ok = ok and all(abs(y["green_block"] + 20) < 1e-3 for y in yaws)
        same = o_on["RESULT"]["actions_and_state_sha256"] == o_off["RESULT"]["actions_and_state_sha256"]
        import numpy as np
        traces = sorted((root / "diag/on").glob(f"episode-*/{TRACE}"))
        tr_ok = len(traces) == 4 and not list((root / "diag/off").glob(f"episode-*/{TRACE}"))
        msg = []
        for p in traces:
            z = np.load(p)
            st = z["step"]
            cmd = z["gripper_cmd"]
            want = set(range(0, int(st[-1]) + 1, 3))
            extra = set(st.tolist()) - want
            # every extra (non-multiple-of-3) sample is a step where the command changed sign
            chg = all(np.sign(cmd[list(st).index(s)]) != np.sign(cmd[list(st).index(s) - 1]) for s in extra)
            tr_ok = tr_ok and want <= set(st.tolist()) and chg and z["hand_xyz"].shape == (len(st), 3) and z["block_xyz"].shape == (len(st), 3, 3) \
                and z["joint_pos"].shape == (len(st), 9) and z["action"].shape == (len(st), 8) and np.allclose(z["finger_width_m"], z["joint_pos"][:, 7] + z["joint_pos"][:, 8])
            msg.append(f"{p.parent.name} {len(st)} samples to step {st[-1]}")
        bad = {"no sign": run(*base), "sign 2": run(*base, "--green_sign", "2"), "--task": run(*base, "--green_sign", "1", "--task=x"),
               "horizon 2": run("--policy_action_horizon", "2", "--eval_rounds", "4", "--green_sign", "1", "--trace_every=0"),
               "green 14 deg": run(*base, "--green_sign", "1", "--trace_every=0", env={"FAKE_GREEN_DEG": "14"}),
               "green 26 deg": run(*base, "--green_sign", "1", "--trace_every=0", env={"FAKE_GREEN_DEG": "26"}),
               "trace without diagnostics dir": run(*base, "--green_sign", "1")}
        (model / "config.json").write_text(json.dumps({"type": "act", "temporal_ensemble_coeff": None}))
        bad["TE none"] = run(*base, "--green_sign", "1", "--trace_every=0")
        refused = {k: v[0].returncode != 0 for k, v in bad.items()}
        ok = ok and same and tr_ok and all(refused.values())
        print(f"  launcher self-test (fake runner and environment): header variant {h.get('task_variant')} green_sign {h.get('green_sign')} "
              f"trace every {h.get('trace', {}).get('every_steps')}; measured green -20.0; source checkpoint untouched; "
              f"actions and state identical with and without the trace: {same}; trace files {len(traces)} ({'; '.join(msg)}): "
              f"{'OK' if tr_ok else 'BAD'}; refused: {', '.join(k for k, v in refused.items() if v)}"
              f"{'; NOT refused: ' + ', '.join(k for k, v in refused.items() if not v) if not all(refused.values()) else ''} -> {'OK' if ok else 'BAD'}")
        return ok


def cmd_selftest(a) -> None:
    ok = selftest_geometry(Path(a.geometry_dir))
    W().selftest()
    ok = selftest_launcher(Path(a.launcher), a.geometry, Path(a.hard_eval)) and ok
    sys.exit(0 if ok else 1)


# ------------------------------------------------------------------------------------------- runs
def cmd_check_run(a) -> None:
    head, eps = read_jsonl(a.jsonl)
    h = head or {}
    probs = []
    for k, want in (("eval_sha256", a.eval_sha256), ("official_eval_sha256", a.official_sha256), ("hard_geometry_sha256", a.geometry_sha256)):
        if h.get(k) != want:
            probs.append(f"{k} {str(h.get(k))[:12]}")
    if h.get("official_leaderboard") is not False or h.get("angle_range_deg") != [-25, 25] or h.get("task_variant") != VARIANT \
            or h.get("green_abs_range_deg") != list(GREEN_ABS) or h.get("green_sign") != a.sign:
        probs.append(f"official_leaderboard {h.get('official_leaderboard')} variant {h.get('task_variant')} green "
                     f"{h.get('green_abs_range_deg')} sign {h.get('green_sign')}")
    if h.get("num_envs") != 4 or h.get("seed") != a.seed or h.get("episode_length_s") != 60 or (h.get("trace") or {}).get("every_steps") != a.trace_every:
        probs.append(f"num_envs {h.get('num_envs')} seed {h.get('seed')} episode_length_s {h.get('episode_length_s')} trace {h.get('trace')}")
    if sorted(r.get("episode") for r in eps) != [0, 1, 2, 3]:
        probs.append(f"episodes {[r.get('episode') for r in eps]}")
    for r in eps:
        f = r.get("factors", {})
        yaw = f.get("object_world_yaw_offset_deg", {})
        if r.get("status") not in ("succeeded", "failed") or set(B3) - set(yaw) or set(B3) - set(f.get("object_quaternion_wxyz", {})) \
                or set(B3) - set(f.get("object_position", {})) or "rect_light" not in f.get("lighting", {}):
            probs.append(f"episode {r.get('episode')}: status, yaw, quaternion, position or lighting missing")
            continue
        g = yaw["green_block"]
        if any(abs(v) > YAW_LIMIT + 1e-3 for v in yaw.values()) or not (GREEN_ABS[0] - 1e-3 <= abs(g) <= GREEN_ABS[1] + 1e-3) \
                or (g > 0) != (a.sign > 0) or f.get("yaw25_reset", {}).get("green_sign") != a.sign:
            probs.append(f"episode {r.get('episode')}: yaw {yaw}")
    print(f"  {a.jsonl}: {len(eps)} episodes, {sum(r.get('status') == 'succeeded' for r in eps)} succeeded -> "
          f"{'OK' if not probs else 'BAD ' + '; '.join(probs)}")
    sys.exit(1 if probs else 0)


def cmd_merge(a) -> None:
    parts, out_diag = Path(a.parts), Path(a.diag_out)
    if out_diag.exists():
        shutil.rmtree(out_diag)
    out_diag.mkdir(parents=True)
    header, rows = None, []
    for seed in a.seeds:
        for sign in (1, -1):
            d = parts / f"seed-{seed}-{SIGN_TAG[sign]}"
            head, eps = read_jsonl(d / "rollout.jsonl")
            if head is None or head.get("seed") != seed or head.get("green_sign") != sign or len(eps) != 4:
                die(f"seed {seed} sign {sign}: header seed {head.get('seed') if head else None} sign "
                    f"{head.get('green_sign') if head else None}, {len(eps)} episodes")
            if header is None:
                header = {k: v for k, v in head.items() if k not in ("type", "seed", "green_sign")}
                header.update(seed=None, green_sign=None, seeds=list(a.seeds), green_signs=[1, -1], episodes_per_seed_and_sign=4,
                              checkpoint=a.checkpoint_label, checkpoint_model_sha256=a.model_sha256,
                              scenes=f"seeds {a.seeds[0]}-{a.seeds[-1]} x slots 0-3 x green sign +1/-1; scene_id "
                                     "y25h-<seed>-<slot+1><p|n>, group_id y25h-<seed>-<slot+1>",
                              merged_from=f"{a.name}: {2 * len(a.seeds)} rollout processes, --num_envs 4 --eval_rounds 4 each; "
                                          "the local checkpoint path is replaced by its name and weight sha256")
            elif any(head.get(k) != header.get(k) for k in ("eval_sha256", "hard_geometry_sha256", "task", "num_envs", "episode_length_s", "trace")):
                die(f"seed {seed} sign {sign}: header differs from the first run")
            for r in sorted(eps, key=lambda r: r["episode"]):
                slot, idx = r["episode"], len(rows)
                src = d / "diag" / f"episode-{slot + 1:02d}"
                if not (src / "block-positions.json").is_file():
                    die(f"seed {seed} sign {sign} slot {slot}: no block-positions.json")
                shutil.copytree(src, out_diag / f"episode-{idx + 1:02d}")
                sid = scene_id(seed, slot, sign)
                rows.append({**r, "episode": idx, "seed": seed, "slot": slot, "green_sign": sign, "scene_id": sid, "group_id": group_of(sid)})
    with open(a.jsonl_out, "w") as f:
        f.write(json.dumps({"type": "header", **header}) + "\n")
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"  merged {len(rows)} episodes ({sum(r['status'] == 'succeeded' for r in rows)} succeeded) -> {a.jsonl_out}")


def mirror_diff(p: dict, n: dict) -> dict:
    fp, fn = p["factors"], n["factors"]
    yp, yn = fp["object_world_yaw_offset_deg"], fn["object_world_yaw_offset_deg"]
    return {"pos_mm": max(abs(fp["object_position"][b][i] - fn["object_position"][b][i]) for b in B3 for i in range(3)) * 1000,
            "light": max(abs(fp["lighting"]["rect_light"][i] - fn["lighting"]["rect_light"][i]) for i in range(2)),
            "blue_red_yaw_deg": max(abs(yp[b] - yn[b]) for b in B3[1:]),
            "green_abs_deg": abs(abs(yp["green_block"]) - abs(yn["green_block"])),
            "green_signs_opposite": yp["green_block"] > 0 > yn["green_block"]}


def cmd_mirror(a) -> None:
    res = {"tolerances": {"position_mm": Y.POS_TOL_MM, "light": Y.LIGHT_TOL, "yaw_deg": Y.YAW_TOL_DEG},
           "rule": "a group enters the sign comparison of a model when its +1 and -1 scenes agree within the tolerances "
                   "(|green| and blue/red yaw) and green's signs are opposite", "runs": {}}
    for name, path in kv(a.runs).items():
        eps = read_jsonl(Path(path))[1]
        by = {}
        for r in eps:
            by.setdefault(r["group_id"], {})[r["green_sign"]] = r
        out = {"consistent": [], "inconsistent": [], "incomplete": [], "groups": {}}
        for g in sorted(by):
            if set(by[g]) != {1, -1}:
                out["incomplete"].append(g)
                continue
            d = mirror_diff(by[g][1], by[g][-1])
            ok = (d["pos_mm"] <= Y.POS_TOL_MM and d["light"] <= Y.LIGHT_TOL and d["blue_red_yaw_deg"] <= Y.YAW_TOL_DEG
                  and d["green_abs_deg"] <= Y.YAW_TOL_DEG and d["green_signs_opposite"])
            out["groups"][g] = {**{k: (round(v, 6) if isinstance(v, float) else v) for k, v in d.items()}, "consistent": ok}
            out["consistent" if ok else "inconsistent"].append(g)
        res["runs"][name] = out
        print(f"  mirror {name}: {len(out['consistent'])}/{len(by)} groups with matching +/- scenes; inconsistent "
              f"{out['inconsistent'] or 'none'}; incomplete {out['incomplete'] or 'none'}")
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")


def cmd_trace_check(a) -> None:
    """Same model, seed and sign, run once without and once with the trace. Pass: same outcomes, same starts and the
    same block trajectories (0.25 s samples) within --tol-m."""
    res = {"off": a.off_label, "on": a.on_label, "tolerance_m": a.tol_m}
    ho, eo = read_jsonl(Path(a.off) / "rollout.jsonl")
    hn, en = read_jsonl(Path(a.on) / "rollout.jsonl")
    eo, en = sorted(eo, key=lambda r: r["episode"]), sorted(en, key=lambda r: r["episode"])
    res["statuses"] = {"off": [r["status"] for r in eo], "on": [r["status"] for r in en]}
    res["start_max_diff"] = max((Y.start_diff(x, y)[k] for x, y in zip(eo, en) for k in ("pos_mm", "light", "yaw_deg")), default=None)
    traj = []
    for i in range(len(eo)):
        po = Path(a.off) / "diag" / f"episode-{i + 1:02d}" / "block-positions.json"
        pn = Path(a.on) / "diag" / f"episode-{i + 1:02d}" / "block-positions.json"
        so, sn = json.loads(po.read_text()), json.loads(pn.read_text())
        xo = so["samples"] + [so["final_pre_reset"]]
        xn = sn["samples"] + [sn["final_pre_reset"]]
        d = max((abs(u["box_frame_m"][b][k] - v["box_frame_m"][b][k]) for u, v in zip(xo, xn) for b in B3 for k in range(3)), default=0.0)
        traj.append({"episode": i + 1, "samples": [len(xo), len(xn)], "max_diff_m": d,
                     "trace_file": [(po.parent / TRACE).is_file(), (pn.parent / TRACE).is_file()]})
    res["trajectories"] = traj
    ok = (len(eo) == len(en) == 4 and res["statuses"]["off"] == res["statuses"]["on"]
          and res["start_max_diff"] is not None and res["start_max_diff"] <= 1e-6
          and all(t["samples"][0] == t["samples"][1] and t["max_diff_m"] <= a.tol_m for t in traj))
    res["identical"] = ok
    out = Path(a.out)
    old = json.loads(out.read_text()) if out.is_file() and a.append else {}
    old[f"{a.off_label} vs {a.on_label}"] = res
    out.write_text(json.dumps(old, indent=1) + "\n")
    print(f"  trace check {a.off_label} vs {a.on_label}: statuses {res['statuses']['off']} / {res['statuses']['on']}; start max diff "
          f"{res['start_max_diff']}; block trajectories max diff {max(t['max_diff_m'] for t in traj) * 1000:.4f} mm; "
          f"samples {[t['samples'] for t in traj]} -> {'IDENTICAL' if ok else 'DIFFERENT'}")
    sys.exit(0 if ok else 1)


# ------------------------------------------------------------------------------------------- lift, first close
def settled_index(times) -> int:
    return next((i for i, t in enumerate(times) if t >= SETTLE_S - 1e-9), 0)


def sustained_after(times, z, z_ref) -> bool:
    t0 = None
    for t, v in zip(times, z):
        if v - z_ref > LIFT_M:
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
        k = settled_index(times)
        rec = {}
        for b in B3:
            z = [x["box_frame_m"][b][2] for x in s]
            rec[f"{SHORT[b]}_sustained_lift"] = sustained_after(times, z, z[k])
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


def trace_metrics(path: Path, gc=None, stable_after=None) -> dict:
    """First close of one episode from its trace. gc / stable_after: gripper_common and analyze_yaw_firstgrasp's
    _stable_after (preregistered), for the event-based first close and its stable lift; skipped when None."""
    import numpy as np
    w = W()
    z = np.load(path)
    step, t = z["step"], z["sim_seconds"].astype(float)
    cmd, hx, hq, bx, bq = z["gripper_cmd"], z["hand_xyz"], z["hand_quat_wxyz"], z["block_xyz"], z["block_quat_wxyz"]
    k = settled_index(t)
    rec = {"samples": int(len(step)), "last_step": int(step[-1]), "settle_s": float(t[k])}
    g0, y0 = bx[k, 0], float(w.yaw_offset_deg(bq[k, 0], "green_block"))
    rec["green_yaw_start_deg"] = y0
    closes = [i for i in range(len(cmd)) if cmd[i] < 0 and (i == 0 or cmd[i - 1] >= 0)]
    rec["n_close_commands"] = len(closes)
    if closes:
        i = closes[0]
        dist = {SHORT[b]: float(np.hypot(*(hx[i, :2] - bx[i, j, :2]))) for j, b in enumerate(B3)}
        d = w.delta(hx[i], hq[i], bx[i, 0], bq[i, 0], "green_block")
        yc = float(w.yaw_offset_deg(bq[i, 0], "green_block"))
        moved_mm = float(np.hypot(*(bx[i, 0, :2] - g0[:2]))) * 1000
        turned = float(w.wrap(yc - y0))
        rec.update(first_close_step=int(step[i]), first_close_s=float(t[i]), first_close_target=min(dist, key=dist.get),
                   hand_to_green_xy_mm=dist["green"] * 1000, dx_mm=float(d["dx"]) * 1000, dy_mm=float(d["dy"]) * 1000,
                   dz_mm=float(d["dz"]) * 1000, dxy_mm=float(d["xy"]) * 1000, dyaw_deg=float(d["dyaw"]),
                   jaw_rel_deg=float(w.relative_jaw_deg(hq[i])), green_yaw_close_deg=yc, green_moved_mm=moved_mm,
                   green_turned_deg=turned, green_pushed=bool(moved_mm >= PUSH_MM or abs(turned) >= PUSH_DEG),
                   finger_width_at_close_mm=float(z["finger_width_m"][i]) * 1000)
    else:
        rec.update(first_close_step=None, first_close_target=None)
    if gc is not None:
        grid = (step % GRID_STEPS) == 0
        _, first = np.unique(step, return_index=True)
        sel = np.zeros(len(step), bool)
        sel[first] = True
        grid &= sel
        bz = bx[:, :, 2]
        ev = [e for e in gc.close_events(t[grid], z["finger_width_m"][grid], bz[grid]) if e["outcome"] != "truncated"]
        rec["event_n_close"] = len(ev)
        if ev:
            f = ev[0]
            t_until = f["t_reopen"] if not math.isnan(f["t_reopen"]) else float(t[-1])
            rec.update(event_first_outcome=f["outcome"], event_first_block=f["block"], event_first_t=f["t_close"],
                       green_first_lift=f["outcome"] == "lift" and f["block"] == "green")
            rec["green_first_grasp_stable"] = bool(rec["green_first_lift"] and stable_after(t, bz[:, 0], float(bz[k, 0]), f["t_close"], t_until))
        else:
            rec.update(event_first_outcome="no close", event_first_block="", event_first_t=None, green_first_lift=False, green_first_grasp_stable=False)
    return rec


def cmd_firstclose(a) -> None:
    import csv
    _, eps = read_jsonl(Path(a.jsonl))
    rows = []
    for i, e in enumerate(eps):
        p = Path(a.diag) / f"episode-{i + 1:02d}" / TRACE
        if p.is_file():
            rows.append({"scene_id": e.get("scene_id"), "status": e["status"], **trace_metrics(p)})
    with open(a.out, "w", newline="") as f:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("scene_id", "status"), k))
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    print(f"  {a.name}: {len(rows)}/{len(eps)} traces; first close on green {sum(r.get('first_close_target') == 'green' for r in rows)}")


# ------------------------------------------------------------------------------------------- synthetic runs (DRY_RUN)
SYN_FOLLOW = {"R64-FT5K": 0.05, "R67": 0.6, "DG10": 0.8, "R65": 0.2}


def cmd_synth(a) -> None:
    """Synthetic seed runs with the real file layout, for testing the pipeline only. Every header says synthetic."""
    import random

    import numpy as np
    w = W()
    out = Path(a.parts_root)
    hz = 60
    for m in a.models:
        follow = SYN_FOLLOW.get(m, 0.3)
        for seed in a.seeds:
            for sign in (1, -1):
                d = out / f"Y25H-{m}-hard-48-parts" / f"seed-{seed}-{SIGN_TAG[sign]}"
                if d.exists():
                    shutil.rmtree(d)
                (d / "diag").mkdir(parents=True)
                head = {"type": "header", "version": 1, "synthetic": True, "eval_file": "eval/toy_blocks_yaw25_hard_eval.py",
                        "eval_sha256": a.eval_sha256, "task": "Advanced-ToyBlocksCollection-Yaw25Hard-v0", "seed": seed,
                        "checkpoint": f"/synthetic/{m}", "num_envs": 4, "episode_length_s": 60.0, "official_leaderboard": False,
                        "official_eval_sha256": a.official_sha256, "hard_geometry_sha256": a.geometry_sha256,
                        "angle_range_deg": [-25, 25], "green_abs_range_deg": list(GREEN_ABS), "green_sign": sign,
                        "task_variant": VARIANT, "trace": {"every_steps": 3, "file": TRACE}}
                lines = [json.dumps(head)]
                for slot in range(4):
                    rs = random.Random(seed * 10 + slot)              # the scene: same for every model and both signs
                    cen = {"green_block": [3.45 + rs.uniform(-.03, .03), 0.82 + rs.uniform(-.03, .03), 0.45],
                           "blue_block": [3.33 + rs.uniform(-.03, .03), 0.82 + rs.uniform(-.03, .03), 0.45],
                           "red_block": [3.39 + rs.uniform(-.03, .03), 0.72 + rs.uniform(-.03, .03), 0.45]}
                    if seed == a.seeds[-1] and slot == 3 and sign == -1:
                        cen["blue_block"][0] += 0.005                 # one group whose +/- scenes differ (mirror check)
                    g_abs = rs.uniform(15, 25)
                    yaw = {"green_block": sign * g_abs, "blue_block": rs.uniform(-25, 25), "red_block": rs.uniform(-25, 25)}
                    light = [rs.uniform(2500, 8000), rs.uniform(3000, 6500)]
                    q = {}
                    for b in B3:
                        q0 = np.array(w.Q0[b]) / np.linalg.norm(w.Q0[b])
                        h = math.radians(yaw[b]) / 2
                        q[b] = w.qmul([math.cos(h), 0, 0, math.sin(h)], q0)
                    rm = random.Random(f"{m}-{seed}-{slot}-{sign}")   # the policy: differs by model
                    jaw_rel = follow * yaw["green_block"] + rm.gauss(0, 2.5)
                    err_xy = (rm.gauss(0, 4), rm.gauss(0, 4))
                    grasp = abs(jaw_rel - yaw["green_block"]) < 9 and math.hypot(*err_xy) < 9
                    success = grasp and rm.random() < 0.9
                    close_step = 300 + rm.randrange(0, 90)
                    release = close_step + 600                          # opens above the box
                    push = rm.random() < 0.3                            # the hand nudges green before the close
                    end = 2400 + rm.randrange(0, 300) if success else 3600
                    ref, des = w.reference(cen["green_block"][:2] + [0.394], q["green_block"], "green_block")
                    hx_yaw = math.radians(float(w.wrap(jaw_rel + w.REFERENCE["green_block"]["jaw_const_deg"])) - 90.0)
                    qdown = w.qmul([math.cos(hx_yaw / 2), 0, 0, math.sin(hx_yaw / 2)], [0.0, 1.0, 0.0, 0.0])
                    steps = sorted(set(range(0, end, 3)) | {close_step} | ({release} if release < end else set()))
                    T = {k: [] for k in ("step", "sim_seconds", "hand_xyz", "hand_quat_wxyz", "joint_pos", "finger_width_m", "action",
                                         "gripper_cmd", "block_xyz", "block_quat_wxyz")}
                    qg_push = w.qmul([math.cos(math.radians(2.5) / 2), 0, 0, math.sin(math.radians(2.5) / 2)], q["green_block"])
                    for s in steps:
                        ts = s / hz
                        closed = close_step <= s < release
                        lift = grasp and close_step + 40 <= s < release
                        bz = 0.394 + min(0.3, (s - close_step - 40) * 0.003) if lift else 0.394
                        pushed_now = push and s >= close_step - 30
                        gx = cen["green_block"][0] + (0.003 if pushed_now else 0.0)
                        bxyz = [[gx if b == "green_block" else cen[b][0], cen[b][1], (0.45 if ts < 0.2 else (bz if b == "green_block" else 0.394))] for b in B3]
                        if grasp and s >= release:
                            bxyz[0] = [3.6, 0.6, 0.40]                  # in the box
                        frac = min(1.0, s / close_step)
                        hand = [ref[0] + err_xy[0] / 1000 * frac, ref[1] + err_xy[1] / 1000 * frac,
                                (0.8 - (0.8 - ref[2]) * frac) + (bz - 0.394 if lift else 0.0)]
                        wdt = (0.029 if grasp else 0.0002) if closed else 0.08
                        T["step"].append(s); T["sim_seconds"].append(ts); T["hand_xyz"].append(hand); T["hand_quat_wxyz"].append(qdown)
                        T["joint_pos"].append([0.0] * 7 + [wdt / 2, wdt / 2]); T["finger_width_m"].append(wdt)
                        cmdv = -1.0 if closed else 1.0
                        T["action"].append([0.0] * 7 + [cmdv]); T["gripper_cmd"].append(cmdv)
                        T["block_xyz"].append(bxyz); T["block_quat_wxyz"].append([qg_push if pushed_now else q["green_block"], q["blue_block"], q["red_block"]])
                    ed = d / "diag" / f"episode-{slot + 1:02d}"
                    ed.mkdir()
                    arrays = {k: np.asarray(v, dtype=np.int64 if k == "step" else np.float32) for k, v in T.items()}
                    np.savez_compressed(ed / TRACE, **arrays, every_steps=np.int64(3), step_dt_s=np.float64(1 / hz),
                                        block_names=np.array(B3), status=np.array("succeeded" if success else "failed"), synthetic=np.array(True))
                    box = np.array([3.6, 0.6, 0.364])
                    samples = []
                    for s in range(0, end, 15):
                        j = min(range(len(steps)), key=lambda i: abs(steps[i] - s))
                        samples.append({"sim_seconds": s / hz, "box_frame_m": {b: (np.array(T["block_xyz"][j][bi]) - box).tolist() for bi, b in enumerate(B3)}})
                    if success:
                        for smp in samples[-20:]:
                            for b in B3:
                                smp["box_frame_m"][b] = [0.01, 0.01, 0.03]
                    (ed / "block-positions.json").write_text(json.dumps({"status": "succeeded" if success else "failed", "final_pre_reset": samples[-1],
                                                                          "samples": samples}))
                    pos = {b: cen[b] for b in B3}
                    lines.append(json.dumps({"type": "episode", "episode": slot, "status": "succeeded" if success else "failed",
                                             "factors": {"object_position": pos, "lighting": {"rect_light": light},
                                                         "object_quaternion_wxyz": {b: list(map(float, q[b])) for b in B3},
                                                         "object_world_yaw_offset_deg": yaw,
                                                         "yaw25_reset": {"green_sign": sign, "yaw_draw_degrees": yaw, "synthetic": True}},
                                             "instruction": "synthetic"}))
                (d / "rollout.jsonl").write_text("\n".join(lines) + "\n")
                (d / "console.log").write_text(f"SYNTHETIC {m} seed {seed} sign {sign}\n[SyncPolicy] n_action_steps: checkpoint 1 -> override 1\n"
                                              "[SyncPolicy] chunk_size=120, n_action_steps=1\nper-episode log written to (synthetic)\n")
        print(f"  synthetic runs: {m}, seeds {a.seeds[0]}-{a.seeds[-1]}, both signs (follow factor {follow}) -> {out}")


# ------------------------------------------------------------------------------------------- analysis
def ols_slope(x, y):
    import numpy as np
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0:
        return float("nan")
    return float(np.polyfit(x, y, 1)[0])


def bootstrap_slopes(groups: dict[str, dict[str, list]], models: list[str]) -> dict:
    """groups[g][model] = [(x, y), ...]. Resamples the groups (both signs of a group together) with replacement; the
    same resampled groups for every model, so slope differences are paired."""
    import numpy as np
    rng = np.random.default_rng(BOOT_SEED)
    keys = sorted(groups)
    est = {m: ols_slope(*zip(*[p for g in keys for p in groups[g].get(m, [])])) if any(groups[g].get(m) for g in keys) else float("nan")
           for m in models}
    draws = {m: [] for m in models}
    for _ in range(BOOT_N):
        pick = rng.integers(0, len(keys), len(keys))
        for m in models:
            pts = [p for i in pick for p in groups[keys[i]].get(m, [])]
            draws[m].append(ols_slope(*zip(*pts)) if len(pts) >= 3 else float("nan"))
    out = {"estimate": est, "ci95": {}, "draws_used": {}}
    for m in models:
        v = np.array(draws[m])
        v = v[np.isfinite(v)]
        out["ci95"][m] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [float("nan")] * 2
        out["draws_used"][m] = int(len(v))
    out["_draws"] = draws
    return out


def fmt(v, d=1):
    return "–" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{d}f}"


def cmd_analyze(a) -> None:
    import numpy as np
    ay = _load("ay", Path(a.prereg_script))
    from collections import Counter

    starts = json.loads(Path(a.starts).read_text())
    mirror = json.loads(Path(a.mirror).read_text())
    overlaps = {k: json.loads(Path(v).read_text()) for k, v in kv(a.overlap or []).items()}
    runs, lifts, tm = {}, {}, {}
    for k, v in kv(a.runs).items():
        j, _, d = v.partition(":")
        r = ay.Run(k, {"jsonl": str(Path(j).resolve())}, Path("/"))
        for e in r.eps:
            e["_scene"], e["_excluded"] = e["scene_id"], None
        runs[k] = r
        lifts[k] = lift_table(Path(d), r.n) if d else {}
        tm[k] = {}
        for i, e in enumerate(r.eps):
            p = Path(d) / f"episode-{i + 1:02d}" / TRACE
            if d and p.is_file():
                tm[k][i] = {"scene_id": e["scene_id"], "group_id": e["group_id"], "green_sign": e["green_sign"], "status": e["status"],
                            **trace_metrics(p, ay.gc, ay._stable_after)}
    if CONTROL not in runs:
        die(f"no {CONTROL} run")
    synthetic = any((r.header or {}).get("synthetic") for r in runs.values())

    def bad(n, c):
        pr = starts["pairs"].get(Y.pair_key(n, c))
        if pr is None:
            die(f"no starts check for {n} vs {c}")
        return set(pr["inconsistent"])

    def cmp(n, c, sign=None, exclude=()):
        bs = bad(n, c)
        for r in (runs[n], runs[c]):
            for e in r.eps:
                e["_excluded"] = ("starts differ between these two models" if e["_scene"] in bs
                                  else "near duplicate of a training demo" if e["_scene"] in exclude
                                  else "other sign" if sign is not None and e["green_sign"] != sign else None)
        return ay.compare(runs[n], runs[c], by_scene=True)

    def paired_metric(n, c, key, sign=None):
        """McNemar on a per-episode boolean from the trace, same pairs as the success comparison."""
        bs = bad(n, c)
        ic = {e["_scene"]: i for i, e in enumerate(runs[c].eps)}
        t = Counter()
        for i, e in enumerate(runs[n].eps):
            j = ic.get(e["_scene"])
            if j is None or e["_scene"] in bs or (sign is not None and e["green_sign"] != sign):
                continue
            x, y = tm[n].get(i, {}).get(key), tm[c].get(j, {}).get(key)
            if x is None or y is None:
                continue
            t[(bool(x), bool(y))] += 1
        b, cc = t[(True, False)], t[(False, True)]
        return {"pairs": sum(t.values()), "both": t[(True, True)], "only_new_b": b, "only_control_c": cc, "neither": t[(False, False)],
                "mcnemar_p": ay.mcnemar_exact(b, cc), "label": ay.label(b, cc)}

    present = [m for m in [CONTROL, PRIMARY, *SECONDARY, *DESCRIPTIVE] if m in runs] + [m for m in runs if m not in [CONTROL, PRIMARY, *SECONDARY, *DESCRIPTIVE]]
    res = {"synthetic": synthetic, "rules": {"labels": "exact McNemar p < 0.05: improved / worse; |b - c| >= 3 with p >= 0.05: directionally "
                                                       "better / worse (not significant); otherwise no measurable effect",
                                             "min_pairs": MIN_PAIRS, "sustained_lift": f"z > {LIFT_M} m above its height at {SETTLE_S} s for >= {HOLD_S} s",
                                             "pushed": f"green moved >= {PUSH_MM} mm or turned >= {PUSH_DEG} deg between {SETTLE_S} s and the first close command",
                                             "slope": f"OLS of the jaw yaw (relative to the expert constant) at the first close on green vs green's yaw at {SETTLE_S} s; "
                                                      f"95% percentile bootstrap over groups, {BOOT_N} resamples, seed {BOOT_SEED}"},
           "starts_inconsistent_by_pair": {k: v["inconsistent"] for k, v in starts["pairs"].items()},
           "mirror": {k: {"consistent": len(v["consistent"]), "inconsistent": v["inconsistent"], "incomplete": v["incomplete"]} for k, v in mirror["runs"].items()},
           "runs": {}, "comparisons": {}}
    md = ["# YAW-FG amendment 2: paired mirrored-green evaluation (YAW25_HARD)", ""]
    if synthetic:
        md += ["> **SYNTHETIC DATA (DRY_RUN pipeline test). These numbers mean nothing.**", ""]
    md += ["Rules: `e2/yaw-firstgrasp-prereg/AMENDMENT-2.md` (labels from `PREREGISTRATION.md`). Not the official leaderboard; "
           "not pooled with other runs.", "", "## Starts and mirror checks", ""]
    md += [f"- starts {k}: {len(v['consistent'])} common scenes identical; excluded: {v['inconsistent'] or 'none'}; unpaired: "
           + ", ".join(f"only {m} {len(x)}" for m, x in v["only_in"].items()) for k, v in starts["pairs"].items()]
    md += [f"- mirror {k}: {len(v['consistent'])} of {len(v['groups']) + len(v['incomplete'])} groups have matching +/- scenes; "
           f"left out of the sign comparison: {v['inconsistent'] + v['incomplete'] or 'none'}" for k, v in mirror["runs"].items()]
    md += ["", "## Runs (every episode)", "",
           "| run | successes | Wilson 95% | green + | green − | green sustained lift | blue | red | first close on green | green first-grasp stable lift | traces |",
           "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for k in present:
        r = runs[k]
        s, L, T = r.summary(), lifts[k], tm[k]
        cnt = {c: sum(v[f"{c}_sustained_lift"] for v in L.values()) for c in ("green", "blue", "red")}
        bysign = {sg: (sum(e["status"] == "succeeded" for e in r.eps if e["green_sign"] == sg), sum(e["green_sign"] == sg for e in r.eps)) for sg in (1, -1)}
        fg = sum(v.get("first_close_target") == "green" for v in T.values())
        st = sum(bool(v.get("green_first_grasp_stable")) for v in T.values())
        res["runs"][k] = {**s, "by_sign": {"+": bysign[1], "-": bysign[-1]}, "sustained_lift": cnt, "first_close_on_green": fg,
                          "green_first_grasp_stable": st, "traces": len(T)}
        md.append(f"| {k} | {s['successes']}/{s['episodes']} | {s['wilson_lo']:.1%}–{s['wilson_hi']:.1%} | {bysign[1][0]}/{bysign[1][1]} | "
                  f"{bysign[-1][0]}/{bysign[-1][1]} | " + " | ".join(f"{cnt[c]}/{len(L)}" for c in ("green", "blue", "red"))
                  + f" | {fg}/{len(T)} | {st}/{len(T)} | {len(T)}/{r.n} |")

    def comparison(n, role):
        x = cmp(n, CONTROL)
        d = ay.decide(x, MIN_PAIRS)
        entry = {**{k: v for k, v in x.items() if k != "table"}, "decision": d, "role": role}
        md.extend(["", f"## {role.capitalize()}: {n} vs {CONTROL}, three blocks in the box (paired by scene)", ""]
                  + [ln for ln in ay.fmt_cmp(x, "scenes") if not ln.startswith(("- first close empty", "- green stably lifted"))]
                  + [""] + ay.fmt_decision(d))
        md.extend(["", "| subset | pairs | both | b (only new) | c (only control) | neither | exact McNemar p | label (descriptive) |",
                   "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"])
        entry["by_sign"] = {}
        for sg, nm in ((1, "green +15…+25"), (-1, "green −25…−15")):
            y = cmp(n, CONTROL, sign=sg)
            s = y.get("success") or {}
            lab = ay.label(s.get("only_new_b", 0), s.get("only_control_c", 0)) if s else "–"
            entry["by_sign"][nm] = {"pairs": y["paired"], **{k: s.get(k) for k in ("both", "only_new_b", "only_control_c", "neither", "mcnemar_p")}, "label": lab}
            md.append(f"| {nm} | {y['paired']} | {s.get('both', 0)} | {s.get('only_new_b', 0)} | {s.get('only_control_c', 0)} | {s.get('neither', 0)} | "
                      f"{s.get('mcnemar_p', float('nan')):.3f} | {lab} |")
        neg = entry["by_sign"]["green −25…−15"]
        entry["negative_regression"] = bool(neg["pairs"] and (neg["only_control_c"] or 0) - (neg["only_new_b"] or 0) >= 3)
        md.append(f"- Negative angles: c − b = {(neg['only_control_c'] or 0) - (neg['only_new_b'] or 0)} on {neg['pairs']} pairs "
                  f"({'a drop of 3 or more: flagged' if entry['negative_regression'] else 'no drop of 3 or more'}; fewer than {MIN_PAIRS} pairs, descriptive).")
        md.extend(["", f"### Green first-grasp stable lift, {n} vs {CONTROL} (paired)", "",
                   "| subset | pairs | both | b (only new) | c (only control) | neither | exact McNemar p | label |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"])
        entry["green_first_grasp_stable"] = {}
        for sg, nm in ((None, "all"), (1, "green +"), (-1, "green −")):
            pm = paired_metric(n, CONTROL, "green_first_grasp_stable", sg)
            entry["green_first_grasp_stable"][nm] = pm
            md.append(f"| {nm} | {pm['pairs']} | {pm['both']} | {pm['only_new_b']} | {pm['only_control_c']} | {pm['neither']} | {pm['mcnemar_p']:.3f} | {pm['label']} |")
        ov = overlaps.get(n)
        if ov:
            for kind in ("near_duplicate", "green_near_duplicate"):
                ex = set(ov[kind])
                x2 = cmp(n, CONTROL, exclude=ex)
                s2 = x2.get("success") or {}
                md.append(f"- Sensitivity, without training-demo {kind.replace('_', ' ')}s {sorted(ex) or '(none)'}: {x2['paired']} pairs, "
                          f"b = {s2.get('only_new_b')}, c = {s2.get('only_control_c')}, p = {s2.get('mcnemar_p', float('nan')):.3f}, "
                          f"{ay.decide(x2, None)['decision']} (descriptive)")
        else:
            md.append(f"- Overlap with {n}'s training data: run locally (private data) and pass --overlap {n}=<file>.")
        res["comparisons"][f"{n} vs {CONTROL}"] = entry

    if PRIMARY in runs:
        comparison(PRIMARY, "primary")
    else:
        md += ["", f"## Primary: {PRIMARY} vs {CONTROL}", "", "- not available"]
    for n in SECONDARY:
        if n in runs:
            comparison(n, "secondary")
    for n in DESCRIPTIVE:
        if n in runs:
            comparison(n, "descriptive")

    # slopes
    groups: dict[str, dict[str, list]] = {}
    for k in present:
        for i, v in tm[k].items():
            if v.get("first_close_target") == "green":
                groups.setdefault(v["group_id"], {}).setdefault(k, []).append((v["green_yaw_start_deg"], v["jaw_rel_deg"]))
    bs = bootstrap_slopes(groups, present) if groups else None
    md += ["", "## Gripper yaw vs green yaw at the first close (slope: 1 = turns with the bridge, 0 = does not turn)", "",
           "| run | episodes (first close on green) | slope | 95% CI (bootstrap over groups) | slope, green + only | slope, green − only |",
           "| --- | ---: | ---: | --- | ---: | ---: |"]
    res["slopes"] = {}
    for k in present:
        pts = [p for g in groups.values() for p in g.get(k, [])]
        sp = {sg: ols_slope(*zip(*[(x, y) for x, y in pts if (x > 0) == (sg > 0)])) if sum((x > 0) == (sg > 0) for x, _ in pts) >= 3 else float("nan") for sg in (1, -1)}
        est, ci = (bs["estimate"][k], bs["ci95"][k]) if bs else (float("nan"), [float("nan")] * 2)
        res["slopes"][k] = {"n": len(pts), "slope": est, "ci95": ci, "slope_plus": sp[1], "slope_minus": sp[-1]}
        md.append(f"| {k} | {len(pts)} | {fmt(est, 3)} | {fmt(ci[0], 3)} – {fmt(ci[1], 3)} | {fmt(sp[1], 3)} | {fmt(sp[-1], 3)} |")
    if bs:
        for n in [m for m in present if m != CONTROL]:
            dd = np.array(bs["_draws"][n]) - np.array(bs["_draws"][CONTROL])
            dd = dd[np.isfinite(dd)]
            diff = bs["estimate"][n] - bs["estimate"][CONTROL]
            ci = [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))] if len(dd) else [float("nan")] * 2
            res["slopes"][f"{n} - {CONTROL}"] = {"difference": diff, "ci95": ci}
            md.append(f"- Slope difference {n} − {CONTROL}: {fmt(diff, 3)} (95% CI {fmt(ci[0], 3)} – {fmt(ci[1], 3)}, paired bootstrap over groups)"
                      + (" — secondary" if n in (PRIMARY, *SECONDARY) else " — descriptive"))
    md.append("- The per-sign slopes use green yaws from only one 10-degree range each; they are descriptive and imprecise.")

    # first close table
    md += ["", "## The first close command: hand minus the expert's wrist reference for the green bridge", "",
           "Env frame (world axes, origin at the env origin): x, y horizontal, z up; the robot base faces +y (+y is away from the robot, "
           "+x to its right). Reference: `e2/yaw25_hard/wrist_reference.py`. Δyaw is folded into (−90°, 90°] (the bridge is 180°-symmetric). "
           "Medians, with the interquartile range in brackets. Rows: only episodes whose first close command is nearest the green bridge.", "",
           "| run | green | episode | n | ΔX mm | ΔY mm | ΔZ mm | Δyaw deg | \\|Δxy\\| mm | green pushed before the close | green first-grasp stable lift |",
           "| --- | --- | --- | ---: | --- | --- | --- | --- | --- | ---: | ---: |"]
    res["first_close"] = {}
    others = []
    q = lambda v: f"{np.median(v):.1f} [{np.percentile(v, 25):.1f}, {np.percentile(v, 75):.1f}]" if len(v) else "–"
    for k in present:
        for sg, nm in ((1, "+"), (-1, "−")):
            for stt, sn in (("succeeded", "success"), ("failed", "failure")):
                v = [x for x in tm[k].values() if x["green_sign"] == sg and x["status"] == stt and x.get("first_close_target") == "green"]
                cols = {c: [x[c] for x in v] for c in ("dx_mm", "dy_mm", "dz_mm", "dyaw_deg", "dxy_mm")}
                pushed = sum(x["green_pushed"] for x in v)
                stable = sum(bool(x.get("green_first_grasp_stable")) for x in v)
                res["first_close"][f"{k} {nm} {sn}"] = {"n": len(v), **{c: (float(np.median(cols[c])) if v else None) for c in cols},
                                                       "pushed": pushed, "green_first_grasp_stable": stable}
                md.append(f"| {k} | {nm} | {sn} | {len(v)} | " + " | ".join(q(cols[c]) for c in ("dx_mm", "dy_mm", "dz_mm", "dyaw_deg", "dxy_mm"))
                          + f" | {pushed}/{len(v)} | {stable}/{len(v)} |")
        other = Counter(x.get("first_close_target") or "no close" for x in tm[k].values() if x.get("first_close_target") != "green")
        res["first_close"][f"{k} not on green"] = dict(other)
        others.append(f"- {k}: first close command not nearest green in {sum(other.values())} episodes" + (f" {dict(other)}" if other else ""))
    md += [""] + others

    # signs within each model
    md += ["", "## Green + vs green − within each model (paired by group; groups with matching +/- scenes only; descriptive)", "",
           "| run | groups | both succeed | only + | only − | neither | exact McNemar p |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    res["sign_within_model"] = {}
    for k in present:
        ok = set(mirror["runs"].get(k, {}).get("consistent", []))
        by = {}
        for e in runs[k].eps:
            if e["group_id"] in ok:
                by.setdefault(e["group_id"], {})[e["green_sign"]] = e["status"] == "succeeded"
        t = Counter((v[1], v[-1]) for v in by.values() if len(v) == 2)
        b, c = t[(True, False)], t[(False, True)]
        res["sign_within_model"][k] = {"groups": sum(t.values()), "both": t[(True, True)], "only_plus": b, "only_minus": c,
                                       "neither": t[(False, False)], "mcnemar_p": ay.mcnemar_exact(b, c)}
        md.append(f"| {k} | {sum(t.values())} | {t[(True, True)]} | {b} | {c} | {t[(False, False)]} | {ay.mcnemar_exact(b, c):.3f} |")

    out = Path(a.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    figs = make_figures(present, tm, res, out / "figures")
    md += ["", "## Figures", ""] + [f"- `figures/{f}`" for f in figs]
    rows = [{"run": k, **v} for k in present for v in tm[k].values()]
    import csv
    keys = sorted({c for r in rows for c in r}, key=lambda c: (c not in ("run", "scene_id", "group_id", "green_sign", "status"), c))
    with open(out / "firstclose.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    (out / "yaw25_hard_result.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    (out / "REPORT.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def make_figures(present, tm, res, d: Path) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not available: no figures")
        return []
    import numpy as np
    colors = dict(zip(present, ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#8c564b"]))
    fig, axes = plt.subplots(1, len(present), figsize=(4 * len(present), 4), sharey=True, squeeze=False)
    for ax, k in zip(axes[0], present):
        v = [x for x in tm[k].values() if x.get("first_close_target") == "green"]
        for stt, mk in (("succeeded", "o"), ("failed", "x")):
            p = [x for x in v if x["status"] == stt]
            ax.scatter([x["green_yaw_start_deg"] for x in p], [x["jaw_rel_deg"] for x in p], marker=mk, color=colors[k], label=stt, s=28)
        xs = np.linspace(-25, 25, 2)
        ax.plot(xs, xs, "k--", lw=0.8, label="follows (slope 1)")
        ax.plot(xs, 0 * xs, "k:", lw=0.8, label="does not turn (slope 0)")
        s = res["slopes"].get(k, {})
        ax.set_title(f"{k}: slope {fmt(s.get('slope'), 2)} [{fmt((s.get('ci95') or [None])[0], 2)}, {fmt((s.get('ci95') or [None, None])[1], 2)}]", fontsize=9)
        ax.set_xlabel("green yaw at 1.0 s (deg)")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("jaw yaw at the first close − expert constant (deg)", fontsize=8)
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(d / "slope.png", dpi=120)
    plt.close(fig)
    fig, axes = plt.subplots(1, len(present), figsize=(4 * len(present), 4), sharex=True, sharey=True, squeeze=False)
    for ax, k in zip(axes[0], present):
        v = [x for x in tm[k].values() if x.get("first_close_target") == "green"]
        for sg, col in ((1, "#d62728"), (-1, "#1f77b4")):
            for stt, mk in (("succeeded", "o"), ("failed", "x")):
                p = [x for x in v if x["green_sign"] == sg and x["status"] == stt]
                ax.scatter([x["dx_mm"] for x in p], [x["dy_mm"] for x in p], marker=mk, color=col, s=28, label=f"green {'+' if sg > 0 else '−'}, {stt}")
        ax.axhline(0, color="k", lw=0.5)
        ax.axvline(0, color="k", lw=0.5)
        ax.set_title(k, fontsize=9)
        ax.set_xlabel("ΔX (mm, env frame)")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("ΔY (mm, env frame; +y away from the robot)")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(d / "first_close_dxdy.png", dpi=120)
    plt.close(fig)
    return ["slope.png", "first_close_dxdy.png"]


# ------------------------------------------------------------------------------------------- passthrough
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("selftest"); s.add_argument("--launcher", required=True); s.add_argument("--geometry", nargs="+", required=True)
    s.add_argument("--geometry-dir", required=True); s.add_argument("--hard-eval", required=True)
    s = sub.add_parser("check-run"); s.add_argument("jsonl", type=Path); s.add_argument("--seed", type=int, required=True)
    s.add_argument("--sign", type=int, choices=(1, -1), required=True); s.add_argument("--trace-every", type=int, default=3)
    s.add_argument("--eval-sha256", required=True); s.add_argument("--official-sha256", required=True); s.add_argument("--geometry-sha256", required=True)
    s = sub.add_parser("merge"); s.add_argument("--name", required=True); s.add_argument("--parts", required=True)
    s.add_argument("--seeds", type=int, nargs="+", required=True); s.add_argument("--checkpoint-label", required=True)
    s.add_argument("--model-sha256", required=True); s.add_argument("--jsonl-out", required=True); s.add_argument("--diag-out", required=True)
    s = sub.add_parser("mirror"); s.add_argument("--runs", nargs="+", required=True); s.add_argument("--out", required=True)
    s = sub.add_parser("trace-check"); s.add_argument("--off", required=True); s.add_argument("--on", required=True)
    s.add_argument("--off-label", default="trace off"); s.add_argument("--on-label", default="trace on")
    s.add_argument("--tol-m", type=float, default=1e-4); s.add_argument("--out", required=True); s.add_argument("--append", action="store_true")
    s = sub.add_parser("lift"); s.add_argument("--name", required=True); s.add_argument("--jsonl", required=True)
    s.add_argument("--diag", required=True); s.add_argument("--out", required=True)
    s = sub.add_parser("firstclose"); s.add_argument("--name", required=True); s.add_argument("--jsonl", required=True)
    s.add_argument("--diag", required=True); s.add_argument("--out", required=True)
    s = sub.add_parser("synth"); s.add_argument("--parts-root", required=True); s.add_argument("--models", nargs="+", required=True)
    s.add_argument("--seeds", type=int, nargs="+", required=True); s.add_argument("--eval-sha256", required=True)
    s.add_argument("--official-sha256", required=True); s.add_argument("--geometry-sha256", required=True)
    s = sub.add_parser("analyze"); s.add_argument("--prereg-script", required=True)
    s.add_argument("--runs", nargs="+", required=True, help=f"NAME=jsonl:diag; {CONTROL} is the control, {PRIMARY} the primary")
    s.add_argument("--starts", required=True); s.add_argument("--mirror", required=True)
    s.add_argument("--overlap", nargs="*", help="NAME=overlap.json, per model"); s.add_argument("--out", required=True)
    known = {"selftest": cmd_selftest, "check-run": cmd_check_run, "merge": cmd_merge, "mirror": cmd_mirror, "trace-check": cmd_trace_check,
             "lift": cmd_lift, "firstclose": cmd_firstclose, "synth": cmd_synth, "analyze": cmd_analyze}
    if len(sys.argv) > 1 and sys.argv[1] in ("sanitize", "starts", "show-config", "prereg-check"):
        sys.argv[0] = str(HERE / "yaw25_tools.py")
        Y.main()
        return
    a = ap.parse_args()
    known[a.cmd](a)


if __name__ == "__main__":
    main()
