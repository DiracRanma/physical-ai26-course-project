"""Run the course's official scripts/rollout.py unchanged, with a read-only probe (LATEST_CODE_EVAL).

The official file (HCIS-Lab/physical-ai26-course-project @ 60e3e6e) is loaded as a module and its main() is called;
nothing in it, in the eval file or in the checkpoint is edited. Two module-level names are wrapped:
  reset_rollout_round   the probe reads the PhysX joint damping before and after every round reset
  LeRobotSyncPolicy     the probe prints the loaded policy's horizon settings after it is built
and the environment's step method is wrapped on the instance (called first, its return value passed on untouched).

Usage (cwd = the official checkout, .venv-sim active):
  python latest_probe.py --rollout scripts/rollout.py --probe_dir DIR [--probe_frames 3] [--probe_every 15]
         [--require_damping 10] <rollout.py options>

What the probe records (all read-only):
  - "[latest-probe] DAMPING {json}" after every round reset, before every later round reset (after IsaacLab's
    auto-resets) and after the first auto-reset: PhysX damping and stiffness of the 9 joints in every env. With
    --require_damping the run stops at the first reading that differs (exit code 3: the run would not be valid).
  - "[latest-probe] CONFIG {json}": FRANKA_JOINT_DAMPING, the actuator configs' damping, num_rerenders_on_reset.
  - "[latest-probe] POLICY {json}": chunk_size, n_action_steps, temporal_ensemble_coeff of the loaded policy.
  - the front and wrist frames the policy received, every --probe_every steps, with block, box, finger and gripper
    state, for the first --probe_frames successful episodes (plus the last frame before success); probe.json.
A failure while keeping frames turns frame keeping off (logged once); it never stops the evaluation.
"""
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import traceback

BLOCKS = ("green_block", "blue_block", "red_block")
CAMS = ("front", "wrist")
FINGERS = ("panda_finger_joint1", "panda_finger_joint2")


def take(name, default=None, parse=str):
    """Remove --name=value / --name value from sys.argv (rollout.py's parser does not know it)."""
    for i, x in enumerate(sys.argv[1:], 1):
        if x == name and i + 1 < len(sys.argv):
            v = sys.argv[i + 1]
            del sys.argv[i:i + 2]
            return parse(v)
        if x.startswith(name + "="):
            del sys.argv[i]
            return parse(x.split("=", 1)[1])
    return default


def say(tag, payload):
    print(f"[latest-probe] {tag} {json.dumps(payload)}", flush=True)


class Probe:
    def __init__(self, out, frames, every, require):
        self.out, self.frames, self.every, self.require = Path(out), frames, every, require
        self.out.mkdir(parents=True, exist_ok=True)
        self.env = None
        self.eval_rounds = self.num_envs = 0
        self.readings, self.episodes = [], {}
        self.saved = 0
        self.frames_on = frames > 0
        self.auto_checked = False
        self.round_start, self.batch, self.step_in_round = 0, 0, 0
        self.done, self.buffers, self.last = [], {}, {}

    # ----------------------------------------------------------------------------------------- damping
    def config_line(self):
        env = self.env
        info = {"num_envs": env.num_envs, "step_dt": float(env.step_dt),
                "num_rerenders_on_reset": getattr(env.cfg, "num_rerenders_on_reset", None),
                "actuators": {n: {"damping": a.damping, "stiffness": a.stiffness, "joints": a.joint_names_expr}
                              for n, a in env.cfg.scene.robot.actuators.items()}}
        try:
            from simulator.utils.control import FRANKA_JOINT_DAMPING
            info["FRANKA_JOINT_DAMPING"] = float(FRANKA_JOINT_DAMPING)
        except Exception as e:  # noqa: BLE001 (reported, checked afterwards)
            info["FRANKA_JOINT_DAMPING"] = None
            info["FRANKA_JOINT_DAMPING_error"] = repr(e)
        say("CONFIG", info)

    def damping(self, where):
        import torch
        robot = self.env.scene["robot"]
        view = robot.root_physx_view
        d = view.get_dof_dampings().float().cpu()
        k = view.get_dof_stiffnesses().float().cpu()
        rec = {"where": where, "round_start": self.round_start, "envs": int(d.shape[0]), "joints": list(robot.data.joint_names),
               "damping_min": float(d.min()), "damping_max": float(d.max()), "damping_env0": [round(float(v), 6) for v in d[0]],
               "all_envs_equal": bool((d == d[0]).all()), "stiffness_env0": [round(float(v), 6) for v in k[0]]}
        rec["ok"] = self.require is None or bool(torch.all((d - float(self.require)).abs() < 1e-4))
        self.readings.append(rec)
        say("DAMPING", rec)
        self.write()
        if not rec["ok"]:
            print(f"[latest-probe] DAMPING_MISMATCH at {where}: expected {self.require} on every joint, got "
                  f"{rec['damping_min']}..{rec['damping_max']}; stopping (the run would not be valid)", flush=True)
            os._exit(3)

    # ----------------------------------------------------------------------------------------- rounds, steps
    def install(self, env, eval_rounds):
        self.env, self.eval_rounds, self.num_envs = env, eval_rounds, env.num_envs
        robot = env.scene["robot"]
        names = list(robot.data.joint_names)
        self.finger_ids = [names.index(f) for f in FINGERS]
        original = env.step
        probe = self

        def step(action):
            out = original(action)
            probe.after_step(action, out)
            return out
        env.step = step          # instance attribute: rollout.py calls env.step(actions) on this object

    def new_round(self, start):
        self.round_start = start
        self.batch = min(self.num_envs, self.eval_rounds - start) if self.eval_rounds > 0 else self.num_envs
        self.step_in_round = 0
        self.done = [False] * self.num_envs
        for s in range(self.batch, self.num_envs):
            self.done[s] = True          # rollout.py does not count these envs (final partial round)
        self.buffers = {s: [] for s in range(self.batch)}
        self.last = {}

    def state(self, action):
        scene = self.env.scene
        import torch
        origins = scene.env_origins
        blocks = torch.stack([scene[b].data.root_pos_w - origins for b in BLOCKS], dim=1)    # (n, 3, 3)
        box = scene["storage_box"].data.root_pos_w - origins
        jp = scene["robot"].data.joint_pos
        finger = jp[:, self.finger_ids[0]] + jp[:, self.finger_ids[1]]
        cmd = action[:, 7].to(finger.device).float() if action.shape[1] > 7 else torch.zeros_like(finger)
        return torch.cat([blocks.flatten(1), box, finger[:, None], cmd[:, None]], dim=1).float().cpu()

    def after_step(self, action, out):
        obs, _, term, trunc, _ = out
        term, trunc = term.bool().cpu(), trunc.bool().cpu()
        self.step_in_round += 1
        ended = False
        for s in range(self.batch):
            if self.done[s] or not (bool(term[s]) or bool(trunc[s])):
                continue
            self.done[s] = True
            ended = True
            ep = self.round_start + s
            ok = bool(term[s])
            self.episodes[ep] = {"slot": s, "status": "succeeded" if ok else "failed", "steps": self.step_in_round,
                                 "frames_saved": False}
            if ok and self.frames_on and self.saved < self.frames and s in self.last:
                try:
                    self.save(ep, s)
                except Exception as e:  # noqa: BLE001
                    self.frames_off(e)
            self.buffers.pop(s, None)
            self.last.pop(s, None)
        if ended:
            self.write()
        if bool((term | trunc).any()) and not self.auto_checked:
            self.auto_checked = True
            self.damping("after-first-auto-reset")
        if not self.frames_on or self.saved >= self.frames:
            return
        try:
            active = [s for s in range(self.batch) if not self.done[s]]
            if not active:
                return
            st = self.state(action)
            imgs = {c: obs["policy"][c] for c in CAMS}
            sample = self.step_in_round == 1 or self.step_in_round % self.every == 0
            for s in active:
                frame = {c: imgs[c][s].clone() for c in CAMS}
                self.last[s] = (self.step_in_round, st[s].tolist(), frame)
                if sample:
                    self.buffers[s].append((self.step_in_round, st[s].tolist(), {c: self.jpeg(frame[c]) for c in CAMS}))
        except Exception as e:  # noqa: BLE001
            self.frames_off(e)

    # ----------------------------------------------------------------------------------------- frames
    @staticmethod
    def jpeg(t):
        import numpy as np
        from PIL import Image
        a = t.detach().cpu()
        if a.is_floating_point():
            a = a * 255.0 if float(a.max()) <= 1.0 else a
            a = a.clamp(0, 255)
        a = a.to(dtype=__import__("torch").uint8).numpy()
        if a.ndim == 3 and a.shape[-1] == 4:
            a = a[..., :3]
        buf = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(a)).save(buf, format="JPEG", quality=92)
        return buf.getvalue()

    def row(self, i, step, values, files):
        dt = float(self.env.step_dt)
        b = {name: [round(v, 5) for v in values[3 * j:3 * j + 3]] for j, name in enumerate(BLOCKS)}
        return {"index": i, "step": step, "sim_s": round(step * dt, 3), "blocks": b, "box": [round(v, 5) for v in values[9:12]],
                "finger_width_m": round(values[12], 5), "gripper_cmd": round(values[13], 4), "files": files}

    def save(self, ep, slot):
        d = self.out / f"episode-{ep:02d}"
        d.mkdir(parents=True, exist_ok=True)
        rows = []
        for i, (step, values, jp) in enumerate(self.buffers.get(slot, [])):
            files = {}
            for c in CAMS:
                files[c] = f"{i:03d}-{c}.jpg"
                (d / files[c]).write_bytes(jp[c])
            rows.append(self.row(i, step, values, files))
        step, values, frame = self.last[slot]
        files = {c: f"final-{c}.jpg" for c in CAMS}
        for c in CAMS:
            (d / files[c]).write_bytes(self.jpeg(frame[c]))
        final = self.row(len(rows), step, values, files)
        final["final"] = True
        meta = {"episode": ep, "slot": slot, "round_start": self.round_start, "status": "succeeded",
                "success_step": self.step_in_round, "every_steps": self.every, "samples": rows, "final": final}
        (d / "states.json").write_text(json.dumps(meta, indent=1) + "\n")
        self.saved += 1
        self.episodes[ep]["frames_saved"] = True
        say("FRAMES", {"episode": ep, "samples": len(rows), "saved": self.saved, "of": self.frames})

    def frames_off(self, e):
        if self.frames_on:
            self.frames_on = False
            print(f"[latest-probe] PROBE_FRAMES_ERROR {e!r}; frame keeping turned off, the evaluation continues", flush=True)
            traceback.print_exc()

    def write(self):
        data = {"require_damping": self.require, "readings": self.readings, "episodes": {str(k): v for k, v in sorted(self.episodes.items())},
                "frames": {"wanted": self.frames, "saved": self.saved, "every_steps": self.every, "on": self.frames_on}}
        tmp = self.out / "probe.json.tmp"
        tmp.write_text(json.dumps(data, indent=1) + "\n")
        tmp.replace(self.out / "probe.json")


def main():
    rollout = take("--rollout")
    out = take("--probe_dir")
    frames = take("--probe_frames", 3, int)
    every = take("--probe_every", 15, int)
    require = take("--require_damping", None, float)
    if not rollout or not out:
        raise SystemExit("usage: latest_probe.py --rollout scripts/rollout.py --probe_dir DIR [options] <rollout.py options>")
    if every < 1 or frames < 0:
        raise SystemExit("--probe_every must be >= 1 and --probe_frames >= 0")
    path = Path(rollout).resolve()
    probe = Probe(out, frames, every, require)
    sys.argv[0] = str(path)
    sys.path.insert(0, str(path.parent))          # as when the file is run directly
    spec = importlib.util.spec_from_file_location("_official_rollout", path)
    runner = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = runner
    spec.loader.exec_module(runner)               # parses the options and starts Isaac Sim, as the file does at import

    original_reset = runner.reset_rollout_round

    def reset_rollout_round(env, episode_start):
        first = probe.env is None
        if first:
            probe.install(env, runner.args_cli.eval_rounds)
        else:
            probe.damping(f"before-reset-episode-{episode_start}")
        result = original_reset(env, episode_start)
        probe.new_round(episode_start)
        if first:
            probe.config_line()
        probe.damping(f"after-reset-episode-{episode_start}")
        return result
    runner.reset_rollout_round = reset_rollout_round

    base = runner.LeRobotSyncPolicy

    class ProbedPolicy(base):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            c = self.policy.config
            say("POLICY", {"type": getattr(c, "type", None), "chunk_size": getattr(c, "chunk_size", None),
                           "n_action_steps": getattr(c, "n_action_steps", None),
                           "temporal_ensemble_coeff": getattr(c, "temporal_ensemble_coeff", None),
                           "n_decoder_layers": getattr(c, "n_decoder_layers", None)})
    runner.LeRobotSyncPolicy = ProbedPolicy
    runner.main()
    probe.write()
    print("[latest-probe] END", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
