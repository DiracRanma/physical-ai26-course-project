import json
import math
import os
from copy import deepcopy
from pathlib import Path

from collect_vision_blocks import OverheadStateMachine
from vision_block_probe import controller, course, np, torch, quat_apply_inverse, quat_from_euler_xyz, quat_mul
from PIL import Image

root = Path(os.environ["GREEN_RESULT"])
output = root
output.mkdir(parents=True, exist_ok=False)
args = course.args_cli
cfg = course.parse_env_cfg(args.task, device=args.device, num_envs=1)
cfg.use_teleop_device("keyboard")
cfg.seed = args.seed
overhead = deepcopy(cfg.scene.front)
overhead.prim_path = "{ENV_REGEX_NS}/overhead_camera"
overhead.offset.pos = (3.39, 0.82, 1.30)
overhead.offset.rot = (0.0, 1.0, 0.0, 0.0)
overhead.offset.convention = "ros"
overhead.spawn.focal_length = 36.0
cfg.scene.overhead = overhead
course._configure_env_cfg(cfg, args, False, str(output), "green-placement")
env = course.gym.make(args.task, cfg=cfg).unwrapped

def save_views(step):
    for key in ("front", "wrist", "overhead"):
        img = env.scene[key].data.output["rgb"][0, ..., :3].cpu().numpy()
        Image.fromarray(img).save(output / f"{step:04d}-{key}.jpg", quality=86)

def inside(pos):
    return all(low < p < high for p, (low, high) in zip(pos, [(-0.1425, 0.1332), (-0.0959, 0.0932), (0., 0.11)]))

class PoseDiagnostic(OverheadStateMachine):
    use_truth = False
    true_pose = None

    def object_pose(self, env, name):
        if name == "green_block" and self.use_truth:
            return tuple(v.clone() for v in self.true_pose)
        return super().object_pose(env, name)

def get_light():
    from pxr import UsdLux
    stage=env.sim.stage
    found={}
    root=stage.GetPrimAtPath("/World/envs/env_0")
    from pxr import Usd
    for prim in Usd.PrimRange(root):
        if prim.GetTypeName() == "RectLight":
            light=UsdLux.RectLight(prim)
            found[str(prim.GetPath())] = [
                light.GetIntensityAttr().Get(),
                light.GetColorTemperatureAttr().Get(),
                list(light.GetColorAttr().Get()),
            ]
    return found

def run_case(machine, label, dx, yaw, mode):
        global output
        output = root / label
        output.mkdir(exist_ok=False)
        env.reset(seed=args.seed)
        machine.reset()
        machine.use_truth = False
        robot = env.scene["robot"]
        green = env.scene["green_block"]
        box = env.scene["storage_box"]
        open_gripper = torch.ones((1, 1), device=env.device)
        neutral = torch.cat((robot.data.joint_pos[:, machine._arm_joint_ids], open_gripper), dim=1)
        for name in ("green_block", "blue_block", "red_block"):
            asset = env.scene[name]
            pose = asset.data.default_root_state.clone()
            if name == "green_block":
                pose[:, 0] += dx
                yaw_tensor = torch.tensor([math.radians(yaw)], device=env.device)
                zero = torch.zeros_like(yaw_tensor)
                pose[:, 3:7] = quat_mul(quat_from_euler_xyz(zero, zero, yaw_tensor), pose[:, 3:7])
            pose[:, :3] += env.scene.env_origins
            asset.write_root_pose_to_sim(pose[:, :7])
            asset.write_root_velocity_to_sim(torch.zeros_like(pose[:, 7:]))
        for _ in range(60):
            env.step(neutral)
        start_green = green.data.root_pos_w[0].cpu().tolist()
        start_box = box.data.root_pos_w[0].cpu().tolist()
        estimated_pos, estimated_rot = machine.object_pose(env, "green_block")
        true_pos = green.data.root_pos_w.clone()
        true_rot = green.data.root_quat_w.clone()
        machine.true_pose = (true_pos, true_rot)
        machine.use_truth = mode == "truth"
        truth_yaw = float(controller._yaw_from_quat_wxyz(true_rot)[0])*180/np.pi
        observed_yaw = float(controller._yaw_from_quat_wxyz(estimated_rot)[0])*180/np.pi
        xyz_error_mm = ((estimated_pos[0] - true_pos[0])*1000).cpu().tolist()
        fixture = {name: env.scene[name].data.root_state_w[0,:7].cpu().tolist()
                   for name in ("green_block","red_block","blue_block","storage_box")}
        fixture["robot_joint_pos_rad"] = robot.data.joint_pos[0].cpu().tolist()
        lighting = get_light()
        print("PAIR_INPUT", label, mode, truth_yaw, observed_yaw, xyz_error_mm, lighting, flush=True)
        save_views(0)
        dur = machine._events_dt
        ends = np.cumsum(dur).tolist()
        starts = [1] + [e+1 for e in ends]
        phases = ("hover", "approach", "close", "lift", "transfer", "lower", "release", "settle")
        rises, samples = [], []
        stopped = None
        with (output / "steps.jsonl").open("w", buffering=1) as trace:
            for t in range(1, sum(dur) + 91):
                idx = machine._event
                if t <= sum(dur):
                    action = machine.get_action(env)
                else:
                    action = torch.cat((robot.data.joint_pos[:, machine._arm_joint_ids], open_gripper), dim=1)
                env.step(action)
                if t <= sum(dur):
                    machine.advance()
                gp = green.data.root_pos_w[0].cpu().tolist()
                bp = box.data.root_pos_w[0].cpu().tolist()
                local = quat_apply_inverse(box.data.root_quat_w, green.data.root_pos_w - box.data.root_pos_w)[0].cpu().tolist()
                rise = gp[2] - start_green[2]
                rises.append(rise)
                row = dict(step=t, phase=phases[min(idx, 7)], green_world_m=gp, box_world_m=bp,
                           green_box_m=local, inside=inside(local), rise_m=rise, gripper_command=float(action[0, -1]),
                           hand_quat_wxyz=robot.data.body_quat_w[0, machine._ee_body_idx].cpu().tolist(),
                           gripper_joints=robot.data.joint_pos[0, -2:].cpu().tolist(),
                           hand_world_m=robot.data.body_pos_w[0, machine._ee_body_idx].cpu().tolist())
                trace.write(json.dumps(row)+"\n")
                if t % 30 == 0 or t in ends or t in starts:
                    save_views(t)
                if t in ends or t == sum(dur)+90:
                    samples.append(row)
                    print(json.dumps(row), flush=True)
                if t == ends[3] and min(rises[-30:]) < .05:
                    stopped = "lift_not_held_over_5cm_for_30_steps"
                    break
        settled = stopped is None and len(samples) == 8 and row["inside"]
        summary = dict(condition=label, pose_source=mode, light=lighting, starting_fixture=fixture,
                       true_yaw_deg=truth_yaw, axial_error_deg=abs((observed_yaw-truth_yaw+90)%180-90),
                       estimated_minus_true_xyz_mm=xyz_error_mm, start_x_offset_cm=dx*100, start_yaw_offset_deg=yaw, start_green_world_m=start_green, start_box_world_m=start_box,
                       estimated_grasp_pos_m=estimated_pos[0].cpu().tolist(),
                       estimated_yaw_deg=float(controller._yaw_from_quat_wxyz(estimated_rot)[0])*180/np.pi,
                       peak_rise_cm=max(rises)*100, stopped=stopped, green_in_box_after_settle=settled,
                       phase_end=samples)
        (output / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
        print("GREEN_SUMMARY", json.dumps(summary), flush=True)
        return summary

try:
    with torch.inference_mode():
        controller._GRIPPER_DOWN_YAW_OFFSET_RANGE = (0.0, 0.0)
        machine = PoseDiagnostic()
        machine._events_dt = list(controller._PHASE_DURATIONS_PER_OBJECT)
        machine.setup(env)
        cases = (("minus-15", -15, "vision"), ("minus-15", -15, "truth"),
                 ("plus-15", 15, "vision"), ("plus-15", 15, "truth"))
        for label, yaw, mode in cases:
            summary = run_case(machine, f"yaw-{label}-{mode}", 0, yaw, mode)
            with (root / "cases.jsonl").open("a") as f:
                f.write(json.dumps(summary) + "\n")
finally:
    env.close()
    course.simulation_app.close()
