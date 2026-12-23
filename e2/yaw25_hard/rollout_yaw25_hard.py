"""Use the existing rollout entry point without editing it or the checkpoint (YAW25_HARD: mirrored green bridge).

Derived from scripts/rollout_yaw25.py at experiment/bounded-yaw25-20261222 (49ffa904). Copy it to scripts/ of that
checkout, with toy_blocks_yaw25_hard_eval.py and toy_blocks_yaw25_hard_geometry.py in eval/.
Added:
  --green_sign=+1|-1   required; the sign of the green bridge's yaw in this run (|yaw| ~ U(15, 25) degrees)
  --trace_every=N      read-only trace every N control steps (default 3; 0 = off), one compressed file per episode,
                       <diagnostics dir>/episode-NN/trace-3step.npz (needs --toy_blocks_diagnostics_dir)
Checks after every reset (measured, as before): all yaws within +/-25 degrees, spacing; new: green's measured |yaw|
within 15-25 degrees with the requested sign, else the run stops (an invalid start is not scored).
"""
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import traceback

SIGN_ENV = "YAW25_HARD_GREEN_SIGN"
TRACE_FILE = "trace-3step.npz"
TRACE_FIELDS = ("step", "sim_seconds", "hand_xyz", "hand_quat_wxyz", "joint_pos", "finger_width_m", "action",
                "gripper_cmd", "block_xyz", "block_quat_wxyz")
ARM_JOINTS = tuple(f"panda_joint{i}" for i in range(1, 8)) + ("panda_finger_joint1", "panda_finger_joint2")


def take_option(name, parse):
    """Remove --name=value / --name value from sys.argv (the runner's parser does not know it)."""
    for i, x in enumerate(sys.argv[1:], 1):
        if x == name and i + 1 < len(sys.argv):
            v = sys.argv[i + 1]; del sys.argv[i:i + 2]; return parse(v)
        if x.startswith(name + "="):
            del sys.argv[i]; return parse(x.split("=", 1)[1])
    return None


def add_trace(runner, every, names):
    """Read-only trace: wraps the policy to keep a copy of each action and the diagnostics to sample the state.
    Neither changes what the policy receives or returns, nor what the environment is sent."""
    import numpy as np
    import torch
    last = {}

    class TracedPolicy(runner.LeRobotSyncPolicy):
        def get_action(self, observation_dict):
            actions = super().get_action(observation_dict)
            last["action"] = actions.detach().clone().cpu()
            return actions

    class TracedDiagnostics(runner.ToyBlocksDiagnostics):
        def __init__(self, directory, env, first_episode, batch):
            super().__init__(directory, env, first_episode, batch)
            robot = env.scene["robot"]
            ids, _ = robot.find_bodies("panda_hand")
            if len(ids) != 1:
                raise RuntimeError(f"trace: panda_hand body ids {ids}")
            self.hand = int(ids[0])
            jn = list(robot.data.joint_names)
            if any(j not in jn for j in ARM_JOINTS):
                raise RuntimeError(f"trace: joints {jn}")
            self.joints = [jn.index(j) for j in ARM_JOINTS]
            self.trace = [{k: [] for k in TRACE_FIELDS} for _ in range(batch)]
            self.prev_closed = [None] * batch

        def capture(self, step, policy_observation, done):
            super().capture(step, policy_observation, done)
            a = last.get("action")
            if a is None or a.shape[0] < self.batch or a.shape[1] != 8:
                raise RuntimeError(f"trace: no action of shape (num_envs, 8) for step {step}")
            take = []
            for i in range(self.batch):
                if bool(done[i]):
                    continue
                closed = bool(a[i, 7] < 0)
                # every N steps, plus every step where the gripper command changes sign (exact close / reopen step)
                if step % every == 0 or (self.prev_closed[i] is not None and closed != self.prev_closed[i]):
                    take.append(i)
                self.prev_closed[i] = closed
            if not take:
                return
            env, scene = self.env, self.env.scene
            robot = scene["robot"].data
            org = scene.env_origins[:self.batch]
            hand_xyz = (robot.body_pos_w[:self.batch, self.hand] - org).cpu().numpy()
            hand_q = robot.body_quat_w[:self.batch, self.hand].cpu().numpy()
            joint = robot.joint_pos[:self.batch][:, self.joints].cpu().numpy()
            bx = np.stack([(scene[n].data.root_pos_w[:self.batch] - org).cpu().numpy() for n in names], axis=1)
            bq = np.stack([scene[n].data.root_quat_w[:self.batch].cpu().numpy() for n in names], axis=1)
            an = a[:self.batch].numpy()
            for i in take:
                t = self.trace[i]
                t["step"].append(step); t["sim_seconds"].append(step * env.step_dt)
                t["hand_xyz"].append(hand_xyz[i]); t["hand_quat_wxyz"].append(hand_q[i]); t["joint_pos"].append(joint[i])
                t["finger_width_m"].append(joint[i, 7] + joint[i, 8]); t["action"].append(an[i]); t["gripper_cmd"].append(an[i, 7])
                t["block_xyz"].append(bx[i]); t["block_quat_wxyz"].append(bq[i])

        def finish_step(self, terminated, timed_out, already_done):
            finished = torch.nonzero((terminated | timed_out)[:self.batch] & ~already_done[:self.batch]).flatten().cpu().tolist()
            super().finish_step(terminated, timed_out, already_done)
            for i in finished:
                t = self.trace[i]
                arrays = {k: np.asarray(v, dtype=np.int64 if k == "step" else np.float32) for k, v in t.items()}
                np.savez_compressed(self.episode_dirs[i] / TRACE_FILE, **arrays, every_steps=np.int64(every),
                                    step_dt_s=np.float64(self.env.step_dt), block_names=np.array(names),
                                    status=np.array("succeeded" if terminated[i] else "failed"))

    runner.LeRobotSyncPolicy = TracedPolicy
    runner.ToyBlocksDiagnostics = TracedDiagnostics


def main():
    if any(x in ("-h", "--help") for x in sys.argv[1:]):
        print("Toy Blocks bounded yaw evaluation with a mirrored green bridge (YAW25_HARD).")
        print("Usage: python scripts/rollout_yaw25_hard.py --green_sign=+1|-1 --device=cuda --enable_cameras --headless")
        print("  --policy_type=lerobot-act --policy_checkpoint_path=/path/to/pretrained_model")
        print("  [--seed=42] [--num_envs=4] [--eval_rounds=4] [--toy_blocks_diagnostics_dir=PATH] [--trace_every=3]")
        print("Fixed: 60 Hz, 60 s, one-step ACT inference, temporal ensemble 0.01.")
        return
    root=Path(__file__).resolve().parents[1]
    if any(x=="--task" or x.startswith("--task=") for x in sys.argv[1:]):
        raise SystemExit("This launcher always runs the YAW25_HARD task.")
    sign=take_option("--green_sign",lambda v:int(v))
    if sign not in (1,-1):
        raise SystemExit("--green_sign must be +1 or -1")
    every=take_option("--trace_every",lambda v:int(v))
    every=3 if every is None else every
    if every<0:
        raise SystemExit("--trace_every must be >= 0")
    os.environ[SIGN_ENV]=str(sign)
    for opt,value in (("--eval_rounds","12"),("--episode_length_s","60"),("--step_hz","60"),("--policy_action_horizon","1")):
        if not any(x==opt or x.startswith(opt+"=") for x in sys.argv[1:]):
            sys.argv.append(opt+"="+value)
    task=root/"eval/toy_blocks_yaw25_hard_eval.py"
    sys.argv.append("--task="+str(task))
    runner_path=root/"scripts/rollout_yaw25_runner.py"
    sys.path[:0]=[str(runner_path.parent),str(root/"eval")]
    spec=importlib.util.spec_from_file_location("_yaw25_rollout",runner_path)
    runner=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=runner
    spec.loader.exec_module(runner)

    from toy_blocks_yaw_geometry import NAMES, world_xy, separated
    from toy_blocks_yaw25_geometry import relative_world_yaw_deg, YAW_LIMIT_DEG
    from toy_blocks_yaw25_hard_geometry import GREEN_ABS_DEG
    import itertools
    if every and not runner.args_cli.toy_blocks_diagnostics_dir:
        raise SystemExit("--trace_every needs --toy_blocks_diagnostics_dir (or pass --trace_every=0)")
    if every:
        add_trace(runner,every,NAMES)
    before=runner.start_factors
    def factors(scene,cfg,ids):
        ids=list(ids)
        rows=before(scene,cfg,ids)
        for slot,row in zip(ids,rows):
            row["object_quaternion_wxyz"]={n:scene[n].data.root_quat_w[slot].tolist() for n in NAMES}
            measured={}
            for n in NAMES:
                q=scene[n].data.root_quat_w[slot].tolist()
                q0=scene[n].data.default_root_state[slot,3:7].tolist()
                measured[n]=relative_world_yaw_deg(q,q0)
            row["object_world_yaw_offset_deg"]=measured
            info=scene._yaw25_info[slot]
            row["yaw25_reset"]=dict(info)
            centers={n:scene[n].data.root_pos_w[slot].tolist() for n in NAMES}
            polys={n:world_xy(scene._yaw25_outlines[n],centers[n],math.radians(measured[n])) for n in NAMES}
            if any(abs(a)>YAW_LIMIT_DEG+1e-3 for a in measured.values()):
                raise RuntimeError(f"Reset yaw outside ±25 degrees: slot {slot} {measured}")
            g=measured[NAMES[0]]
            if not (GREEN_ABS_DEG[0]-1e-3<=abs(g)<=GREEN_ABS_DEG[1]+1e-3) or (g>0)!=(sign>0) or info.get("green_sign")!=sign:
                raise RuntimeError(f"Reset green yaw {g:.4f} not within {GREEN_ABS_DEG} degrees with sign {sign}: slot {slot}")
            if any(not separated(polys[a],polys[b],info["projected_gap_m"]) for a,b in itertools.combinations(NAMES,2)):
                raise RuntimeError(f"Invalid post-reset projected spacing: slot {slot}")
            if any(math.dist(centers[a][:2],centers[b][:2])+1e-5<info["center_clearance_m"] for a,b in itertools.combinations(NAMES,2)):
                raise RuntimeError(f"Invalid post-reset centre spacing: slot {slot}")
        return rows
    runner.start_factors=factors
    source=Path(runner.args_cli.policy_checkpoint_path).expanduser().resolve()
    if not (source/"config.json").is_file():
        raise ValueError("Pass --policy_checkpoint_path pointing to a local pretrained_model directory")
    cfg=json.loads((source/"config.json").read_text())
    if cfg.get("type")!="act" or abs(float(cfg.get("temporal_ensemble_coeff") or 0)-0.01)>1e-8:
        raise ValueError("Expected ACT checkpoint with temporal ensemble coefficient 0.01")
    if runner.args_cli.policy_action_horizon!=1 or runner.args_cli.step_hz!=60 or runner.args_cli.episode_length_s!=60 or runner.args_cli.eval_rounds<=0:
        raise ValueError("Use one-step inference, 60 Hz, 60 seconds, and positive eval_rounds")
    prev=runner.RolloutLogWriter
    class Writer(prev):
        def __init__(self,path,header):
            super().__init__(path,{**header,"checkpoint":str(source),"official_leaderboard":False,
                "official_eval_sha256":runner.file_sha256(root/"eval/toy_blocks_collection_eval.py"),
                "hard_geometry_sha256":runner.file_sha256(root/"eval/toy_blocks_yaw25_hard_geometry.py"),
                "angle_range_deg":[-25,25],"green_abs_range_deg":list(GREEN_ABS_DEG),"green_sign":sign,
                "yaw_sampling":"green |yaw| uniform 15-25 with the run's sign, blue and red uniform -25..25; accepted only if valid with both green signs",
                "task_variant":"bounded_yaw25_green_mirror","minimum_projected_outline_gap_m":0.002,
                "trace":{"every_steps":every,"file":TRACE_FILE if every else None,"fields":list(TRACE_FIELDS) if every else []}})
    runner.RolloutLogWriter=Writer
    with tempfile.TemporaryDirectory(prefix="yaw25-ckpt-") as td:
        shadow=Path(td)
        for f in source.iterdir():
            if f.name=="config.json": (shadow/f.name).write_bytes(f.read_bytes())
            elif f.name.startswith("."): continue
            else: (shadow/f.name).symlink_to(f)
        runner.args_cli.policy_checkpoint_path=str(shadow)
        runner.main()

if __name__=="__main__":
    try:main()
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
