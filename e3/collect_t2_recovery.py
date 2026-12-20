"""T2: recovery demonstrations. The episode starts with the gripper shut on nothing beside the green bridge
(a "miss", as seen in evaluation), then opens, re-aligns, grasps and finishes all three blocks.

Copied from e2/collect_t1.py on 2026-12-18 (T1 = E2 + evaluation-range lighting + true block poses; its
header is kept below). Lines 48-297 of collect_t1.py (calibration, set_light, true_pose, recorder setup) are
unchanged apart from the two environment-variable names. Everything from run_attempt() on is new (marked T2).

  T2-a. Unrecorded miss. After the blocks are placed, the demonstration recorder is detached (replaced by an
        empty isaaclab RecorderManager, the same swap OverheadStateMachine.setup uses during calibration).
        While detached, the 60 settling steps run, then the state machine runs hover / approach / close for
        green with the target moved by a sampled miss offset (TCP - green root: dx, dy, dz) and the hand yaw
        set to a sampled value; the gripper is then held shut until the fingers have closed (< 12 mm).
        Nothing of this is recorded. If the fingers did not close on nothing or green moved >= 3 mm, the
        attempt fails and is not saved.
  T2-b. Recording starts in the miss state. The recorder is re-attached. leisaac's LeRobotRecorderManager
        drops the first _skip_frames (5) steps after a reset, so the gripper is held shut for exactly that
        many steps; the first saved frame is "fingers shut" with the action "open". Checked at collection
        time (first_frame_w_mm < 12 mm, else the attempt fails) and again in the dataset (check_t2_dataset.py).
  T2-c. Recovery = the unchanged state machine restarted at green's hover phase: it interpolates from the miss
        pose to 30 cm above green with the gripper open from the first step, then approach, close, lift and
        the normal blue / red cycles. Green's position for the re-grasp is re-read from the simulator's true
        pose at that moment (T1-b; this only steers the scripted demonstrator, the recorded observations are
        the cameras and robot state as in every demo).
  T2-d. Scenes (block between BEGIN/END T2 SCENES, pure Python): green uniform over the whole +-30 mm eval
        area, stratified over the 3x3 cells; blue / red uniform within +-25 mm; yaw 0; lighting stratified over
        the 3x3 eval lighting grid (T1's make_lights); miss offsets resampled from the 21 first-close empty
        closes of e3/miss_offsets.csv (each used once per 21 scenes) with +-3 mm uniform jitter on dx, dy, dz;
        hand yaw uniform 104 +- 5 deg. Every block of 9 consecutive scenes covers all 9 green cells and all
        9 lighting cells.
  T2-e. Miss height: the hand target is set so that the TCP (panda_hand + 0.1034 m) goes to the sampled dz.
        If it cannot get there (table, block, IK), it stops at the lowest height it reaches; summary.json
        records the target and the actual dz (miss.actual_dz_mm, miss.dz_reached).
  T2-f. summary.json "miss" (sample, target, actual offset and yaw at the shut moment, checks), "recovery_success"
        (green held >= 5 cm at the end of its lift after the miss) and "success" (all three in the box, all
        checks passed). Environment variables T2_TIME_LIMIT_MIN (150), T2_MAX_ATTEMPTS (0 = no cap),
        T2_SCENE_START (0); progress lines T2_START / T2_ATTEMPT_DONE / T2_STOP. T2_ prefixes keep variables
        exported for a T1 run in the same shell from changing this run.

The scene list can be printed without Isaac Sim: python e3/preview_scenes.py
Run from the repository root on Cloud's branch, with this file in scripts/datagen/ (see e3/run_t2_on_vm.sh).

----- collect_t1.py header -----
T1: E2's scripted demonstrations (same scenes, same gates) with evaluation-range lighting.
  T1-a. Lighting: each scene gets its own RectLight intensity and colour temperature from the evaluation ranges
        (eval/toy_blocks_collection_eval.py: intensity 2500-8000, 3000-6500 K), stratified over the 3x3 grid;
        set_light() writes and reads back the USD attributes. Calibration at start-up uses fixed_light().
  T1-b. Block positions for the scripted controller: the simulator's true pose for all three blocks, in the
        format of the camera estimates (xy of the block, the calibrated grasp height, yaw only). The two-view
        camera estimate of green is still computed once per attempt, only as a logged check (camera_check).
E2 (from scripts/datagen/collect_three_block_batch2.py): generated scenes, default-position check, time gate,
trial cap and progress output.
"""
import json
import math
import os
import random
import time
from copy import deepcopy
from itertools import combinations
from pathlib import Path

# Time gate (E2): the clock starts here, before the imports below launch Isaac Sim.
T0 = time.monotonic()
TIME_LIMIT_MIN = float(os.environ.get("T2_TIME_LIMIT_MIN", "150"))
MAX_ATTEMPTS = int(os.environ.get("T2_MAX_ATTEMPTS", "0"))   # 0 = no cap

from collect_vision_blocks import OverheadStateMachine
from vision_block_probe import controller, course, np, torch, quat_apply_inverse, quat_from_euler_xyz, quat_mul
from PIL import Image, ImageDraw
from vision_block_probe import block_center, centered_silhouette, block_mask, cv2, quat_apply, project
from vision_block_probe import BLOCKS, HEIGHTS   # T1-b: grasp heights of the camera estimates
from simulator.utils.scene_factors import env_prims, light_values   # T1-a: light_values = what the recorder stores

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
course._configure_env_cfg(cfg, args, False, str(output), "three-block-pilot")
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

def fixed_light():
    data={}
    for p in env_prims(env.scene, "rect_light", [0]):
        for attr, value in (("inputs:intensity", 5000.0), ("inputs:colorTemperature", 5600.0),
                            ("inputs:enableColorTemperature", True), ("inputs:color", (0.75, 0.75, 0.75))):
            p.GetAttribute(attr).Set(value)
        data[str(p.GetPath())] = [p.GetAttribute(a).Get() for a in
                                 ("inputs:intensity", "inputs:colorTemperature", "inputs:enableColorTemperature")]
    if not data:
        raise RuntimeError("Cannot verify matched illumination")
    return data

def set_light(intensity, temperature):
    """T1-a: one scene's RectLight, set like randomize_light in the eval file (color_variation 0, no texture)."""
    data={}
    for p in env_prims(env.scene, "rect_light", [0]):
        for attr, value in (("inputs:intensity", float(intensity)), ("inputs:colorTemperature", float(temperature)),
                            ("inputs:enableColorTemperature", True), ("inputs:color", (0.75, 0.75, 0.75))):
            p.GetAttribute(attr).Set(value)
        got = [p.GetAttribute(a).Get() for a in
               ("inputs:intensity", "inputs:colorTemperature", "inputs:enableColorTemperature")]
        if abs(got[0] - intensity) > 0.5 or abs(got[1] - temperature) > 0.5 or not got[2]:
            raise RuntimeError(f"RectLight {p.GetPath()} reads back {got}, set {intensity} / {temperature} K")
        data[str(p.GetPath())] = got
    if not data:
        raise RuntimeError("No rect_light prim in env 0: lighting cannot be set")
    return data

def iou(a,b):
    return float((a & b).sum() / max(1, (a | b).sum()))

def outline_center_world(rgb, cam, height):
    # Fit the outer green contour; the empty opening has no weight in this midpoint.
    mask=block_mask(rgb,0).astype(np.uint8)
    points=cv2.findNonZero(mask)
    if points is None or len(points)<20:
        raise RuntimeError("Insufficient green pixels for an outline")
    (u,v),_,_=cv2.minAreaRect(points)
    pixel=torch.tensor([u,v,1.],device=cam.intrinsic_matrices.device,dtype=cam.intrinsic_matrices.dtype)
    ray=torch.linalg.solve(cam.intrinsic_matrices[0],pixel)
    direction=quat_apply(cam.quat_w_ros[0],ray)
    camera=cam.pos_w[0]
    world=camera+direction*((height-camera[2])/direction[2])
    return world[:2].cpu().numpy()

class TwoViewDiagnostic(PoseDiagnostic):
    use_two = False

    def calibrate(self, env):
        super().calibrate(env)
        fixed_light()
        green = env.scene["green_block"]
        robot = env.scene["robot"]
        origin = env.scene.env_origins[0]
        open_ = torch.ones((1,1), device=env.device)
        neutral = torch.cat((robot.data.joint_pos[:,self._arm_joint_ids],open_),dim=1)
        pose = green.data.default_root_state[:1].clone()
        pose[:,:3] += origin
        pose[:,2] = origin[2]+0.394
        nominal_rot = pose[:,3:7].clone()
        self.nominal_yaw = float(controller._yaw_from_quat_wxyz(nominal_rot)[0])
        self.two_templates = []
        for deg in range(-32,33,2):
            sample=pose.clone()
            delta=torch.tensor([math.radians(deg)],device=env.device)
            zero=torch.zeros_like(delta)
            sample[:,3:7]=quat_mul(quat_from_euler_xyz(zero,zero,delta),nominal_rot)
            green.write_root_pose_to_sim(sample[:,:7])
            green.write_root_velocity_to_sim(torch.zeros_like(sample[:,7:]))
            for _ in range(8):
                env.step(neutral)
            over=env.scene["overhead"].data
            front=env.scene["front"].data
            img_over=over.output["rgb"][0,...,:3].cpu().numpy()
            img_front=front.output["rgb"][0,...,:3].cpu().numpy()
            xy=block_center(img_over,over.intrinsic_matrices[0],over.pos_w[0],over.quat_w_ros[0],pose[0,2],0)
            fixture_xy=green.data.root_pos_w[0,:2].cpu().numpy()
            correction=fixture_xy-xy
            outline_correction=fixture_xy-outline_center_world(img_over,over,pose[0,2])
            self.two_templates.append((deg,centered_silhouette(img_over,0),centered_silhouette(img_front,0),correction,outline_correction))
        print("TWO_VIEW_TEMPLATES",len(self.two_templates),flush=True)

    def two_estimate(self, env):
        frames={}
        for key in ("overhead","front"):
            frames[key]=env.scene[key].data.output["rgb"][0,...,:3].cpu().numpy()
        top,front=(centered_silhouette(frames[key],0) for key in ("overhead","front"))
        matches=[(d,iou(top,t),iou(front,f),offset,bias) for d,t,f,offset,bias in self.two_templates]
        winner=max(matches,key=lambda m: .45*m[1]+.55*m[2])
        tonly=max(matches,key=lambda m:m[1])
        fonly=max(matches,key=lambda m:m[2])
        deg,score_top,score_front,correction,outline_bias=winner
        over=env.scene["overhead"].data
        h=env.scene.env_origins[0,2]+.394
        xy=block_center(frames["overhead"],over.intrinsic_matrices[0],over.pos_w[0],over.quat_w_ros[0],h,0)
        angle=math.radians(deg)
        c,sn=math.cos(angle),math.sin(angle)
        base_offset=np.array(controller._GRASP_XY_OFFSET_PER_OBJECT["green_block"])
        old_xy=xy+correction
        new_xy=outline_center_world(frames["overhead"],over,h)+outline_bias
        mode=self.center_mode
        visual_xy=old_xy if mode=="pixel-fixed" else new_xy
        grasp_offset=np.array([[c,-sn],[sn,c]])@base_offset if mode=="outline-rotated" else base_offset
        target_xy=visual_xy+grasp_offset
        # The base controller adds base_offset; pass the value before that addition.
        xy=target_xy-base_offset
        truth_xy=env.scene["green_block"].data.root_pos_w[0,:2].cpu().numpy()
        named_points=(("Old visual center",old_xy,"cyan"),("Outline center",new_xy,"yellow"),
                      ("Grasp target",target_xy,"magenta"),("True center (check only)",truth_xy,"white"))
        rgb=Image.fromarray(frames["overhead"])
        draw=ImageDraw.Draw(rgb)
        coords=project([[*p,float(h)] for _,p,_ in named_points],over.intrinsic_matrices[0],over.pos_w[0],over.quat_w_ros[0])
        for i,((name,_,color),(u,v)) in enumerate(zip(named_points,coords)):
            rad=[10,7,5,3][i]
            draw.ellipse((u-rad,v-rad,u+rad,v+rad),outline=color,width=2)
            draw.text((10,10+16*i),name,fill=color,stroke_width=2,stroke_fill="black")
        rgb.save(output/"center-overlay.png")
        self.center_details=dict(mode=mode, old_visual_error_xy_mm=((old_xy-truth_xy)*1000).tolist(),
                                 outline_error_xy_mm=((new_xy-truth_xy)*1000).tolist(),
                                 visual_center_xy_m=visual_xy.tolist(), grasp_target_xy_m=target_xy.tolist(),
                                 grasp_offset_xy_mm=(grasp_offset*1000).tolist())
        y=torch.tensor([self.nominal_yaw+angle],device=env.device,dtype=torch.float32)
        zero=torch.zeros_like(y)
        pos=torch.tensor([[*xy,float(h)]],device=env.device,dtype=torch.float32)
        self.two_details=dict(combined_relative_deg=deg,top_only_relative_deg=tonly[0],
                              front_only_relative_deg=fonly[0],top_iou=score_top,front_iou=score_front)
        print("TWO_VIEW_ESTIMATE",self.two_details,flush=True)
        return pos,quat_from_euler_xyz(zero,zero,y)

    def object_pose(self,env,name):
        if name=="green_block" and self.use_two:
            return tuple(v.clone() for v in self.two_pose)
        return super().object_pose(env,name)


class ThreeBlockPilot(TwoViewDiagnostic):
    def reset(self):
        super().reset()
        self.green_estimate = None
        self.center_mode = "outline-fixed"
        self.truth = {}          # T1-b: true pose per block, taken at the block's first query
        self.camera_check = None

    def true_pose(self, env, name):
        """T1-b: the simulator's pose in the format of the camera estimates it replaces.
        xy = the block's root position; z = env origin + the estimate's grasp height (HEIGHTS);
        orientation = yaw only. Blue / red: the estimate also turned the grasp offset with the fitted yaw
        (OverheadStateMachine: xy + R(yaw - nominal) offset - offset); the same is done here with the true
        yaw. Green: outline-fixed mode kept the offset unturned, so xy is the root position."""
        asset = env.scene[name]
        index = BLOCKS.index(name)
        origins = env.scene.env_origins
        xy = asset.data.root_pos_w[:, :2].clone()
        yaw = controller._yaw_from_quat_wxyz(asset.data.root_quat_w)
        if name != "green_block":
            nominal = controller._yaw_from_quat_wxyz(asset.data.default_root_state[:, 3:7])
            base = torch.tensor(controller._GRASP_XY_OFFSET_PER_OBJECT[name], device=env.device, dtype=xy.dtype)
            c, s = torch.cos(yaw - nominal), torch.sin(yaw - nominal)
            turned = torch.stack((c * base[0] - s * base[1], s * base[0] + c * base[1]), dim=1)
            xy = xy + turned - base
        pos = torch.cat((xy, (origins[:, 2] + HEIGHTS[index])[:, None]), dim=1).to(torch.float32)
        zero = torch.zeros_like(yaw)
        return pos, quat_from_euler_xyz(zero, zero, yaw.to(torch.float32))

    def object_pose(self,env,name):
        # T1-b: every block from the simulator's true pose (scripted demonstrator only).
        if name not in self.truth:
            self.truth[name] = self.true_pose(env, name)
            if name == "green_block" and self.camera_check is None:
                # The E2 camera estimate, kept as a logged check of how far it would have been off.
                try:
                    self.two_estimate(env)
                    self.camera_check = dict(self.center_details, **self.two_details)
                except Exception as exc:   # e.g. too few green pixels under this light
                    self.camera_check = {"error": f"{type(exc).__name__}: {exc}"}
                print("GREEN_CAMERA_CHECK", json.dumps(self.camera_check), flush=True)
            print("T1_TRUE_POSE", name, json.dumps(self.truth[name][0][0].cpu().tolist()), flush=True)
        return tuple(t.clone() for t in self.truth[name])

def get_placements():
    box=env.scene["storage_box"].data
    pos={}
    for name in controller._OBJECT_NAMES:
        w=env.scene[name].data.root_pos_w
        local=quat_apply_inverse(box.root_quat_w,w-box.root_pos_w)[0].cpu().tolist()
        pos[name]={"in_box":inside(local),"box_local_m":local,"world_m":w[0].cpu().tolist()}
    return pos

# Keep the overhead camera out of the ACT data schema, as in the existing collector.
extra=env.scene.sensors.pop("overhead")
try:
    course._replace_recorder_manager(env,cfg,args)
finally:
    env.scene.sensors["overhead"]=extra


# ================================================================================================ T2
from isaaclab.managers import RecorderManager   # T2-a: empty recorder while the miss runs (as in calibration)

TCP_OFFSET_M = 0.1034      # panda_hand -> fingertip centre (end_effector frame in single_arm_franka_cfg.py)
SHUT_M = 0.012             # fingers closed on nothing; demos holding a block never go below 0.0289 m
MOVE_LIMIT_M = 0.003       # green must move less than this during the unrecorded miss
SHUT_HOLD_MIN, SHUT_HOLD_MAX = 10, 60   # steps held shut after the close phase (fingers finish closing)
DZ_TOLERANCE_M = 0.003     # |actual - target| dz within this counts as reached
_robot = env.scene["robot"]
FINGER_IDS = [list(_robot.data.joint_names).index(n) for n in ("panda_finger_joint1", "panda_finger_joint2")]


def finger_w():
    """Finger opening = sum of the two finger joints (m); what observation.state[7] + [8] records."""
    return float(_robot.data.joint_pos[0, FINGER_IDS].sum())


def tcp_and_yaw(sm):
    pos = _robot.data.body_pos_w[:, sm._ee_body_idx]
    quat = _robot.data.body_quat_w[:, sm._ee_body_idx]
    tcp = pos + quat_apply(quat, torch.tensor([[0.0, 0.0, TCP_OFFSET_M]], device=env.device, dtype=pos.dtype))
    return tcp[0], math.degrees(float(controller._yaw_from_quat_wxyz(quat)[0]))


def hold_action(sm, gripper):
    """Keep the arm where it is; gripper -1 = close, +1 = open."""
    return torch.cat((_robot.data.joint_pos[:, sm._arm_joint_ids],
                      torch.full((1, 1), float(gripper), device=env.device)), dim=1)


def save_named(tag):
    for key in ("front", "wrist", "overhead"):
        img = env.scene[key].data.output["rgb"][0, ..., :3].cpu().numpy()
        Image.fromarray(img).save(output / f"{tag}-{key}.jpg", quality=86)


class RecoveryPilot(ThreeBlockPilot):
    """ThreeBlockPilot (T1: true block poses) plus a green target moved by the miss offset (T2-a, T2-e)."""

    def reset(self):
        super().reset()
        self.miss = None   # (dx, dy, dz, green root at the miss start), metres, while the miss runs

    def object_pose(self, env, name):
        pos, rot = super().object_pose(env, name)
        if name == "green_block" and self.miss is not None:
            dx, dy, dz, root0 = self.miss
            gx, gy = controller._GRASP_XY_OFFSET_PER_OBJECT["green_block"]
            pos = pos.clone()
            # The controller adds the green grasp xy offset and drives panda_hand to z + _GRASP_Z_AT_CLOSE
            # in the close phase; undo both so the TCP goes to green root + (dx, dy, dz).
            pos[:, 0] = root0[0] + dx - gx
            pos[:, 1] = root0[1] + dy - gy
            pos[:, 2] = root0[2] + dz + TCP_OFFSET_M - controller._GRASP_Z_AT_CLOSE_PER_OBJECT["green_block"]
        return pos, rot

    def restart_for_recovery(self):
        """T2-c: back to green's hover phase from wherever the arm is. The hover interpolates from the current
        hand position; the yaw is recomputed as in every demo; green's true pose is read again."""
        self.miss = None
        self._step_count = 0
        self._event = 0
        self._current_object_idx = 0
        self._episode_done = False
        self._initial_ee_pos_w = None
        self._gripper_down_yaw_w = None
        self._gripper_down_yaw_offset_w = None
        self.truth.pop("green_block", None)


def run_miss(sm, plan):
    """T2-a: unrecorded hover / approach / close at the miss offset, then hold until the fingers are shut."""
    green = env.scene["green_block"].data
    root0 = green.root_pos_w[0].clone()
    green_yaw = float(controller._yaw_from_quat_wxyz(green.root_quat_w)[0])
    demo_yaw = math.degrees(green_yaw + controller._GRASP_YAW_OFFSET_PER_OBJECT["green_block"])
    target = [plan["dx_mm"] / 1000, plan["dy_mm"] / 1000, plan["dz_mm"] / 1000]
    sm.miss = (*target, root0)
    sm._gripper_down_yaw_w = torch.tensor([math.radians(plan["yaw_deg"])], device=env.device)
    sm._gripper_down_yaw_offset_w = torch.zeros(1, device=env.device)
    steps, lowest_dz = 0, None
    with (output / "miss_steps.jsonl").open("w", buffering=1) as f:
        while sm._event < 3:            # hover, approach, close of green; stop before the lift
            phase = ("hover", "approach", "close")[sm._event]
            action = sm.get_action(env)
            env.step(action)
            sm.advance()
            steps += 1
            tcp, yaw = tcp_and_yaw(sm)
            dz_now = float(tcp[2] - green.root_pos_w[0, 2])
            if phase != "hover":
                lowest_dz = dz_now if lowest_dz is None else min(lowest_dz, dz_now)
            f.write(json.dumps(dict(step=steps, phase=phase, tcp_m=tcp.cpu().tolist(), hand_yaw_deg=yaw,
                                    w_mm=finger_w() * 1000, green_m=green.root_pos_w[0].cpu().tolist())) + "\n")
        held = 0
        while held < SHUT_HOLD_MAX and (held < SHUT_HOLD_MIN or finger_w() >= SHUT_M):
            env.step(hold_action(sm, -1.0))
            held += 1
            steps += 1
            f.write(json.dumps(dict(step=steps, phase="hold", w_mm=finger_w() * 1000,
                                    green_m=green.root_pos_w[0].cpu().tolist())) + "\n")
    sm.miss = None
    tcp, yaw = tcp_and_yaw(sm)
    root1 = green.root_pos_w[0]
    actual = ((tcp - root1) * 1000).cpu().tolist()
    moved = float(torch.linalg.norm(root1 - root0)) * 1000
    w = finger_w()
    problems = []
    if w >= SHUT_M:
        problems.append(f"fingers not shut on nothing after the miss (w {w * 1000:.1f} mm >= {SHUT_M * 1000:g} mm)")
    if moved >= MOVE_LIMIT_M * 1000:
        problems.append(f"green moved {moved:.1f} mm during the miss (limit {MOVE_LIMIT_M * 1000:g} mm)")
    save_named("miss")
    return dict(plan=plan, target_mm=[v * 1000 for v in target], actual_mm=actual,
                actual_dx_mm=actual[0], actual_dy_mm=actual[1], actual_dz_mm=actual[2],
                actual_dxy_mm=math.hypot(actual[0], actual[1]), lowest_dz_mm=None if lowest_dz is None else lowest_dz * 1000,
                dz_reached=abs(actual[2] - plan["dz_mm"]) <= DZ_TOLERANCE_M * 1000,
                hand_yaw_deg=yaw, demo_hand_yaw_deg=demo_yaw, w_mm_at_shut=w * 1000,
                green_moved_mm=moved, steps=steps, hold_steps=held, ok=not problems, problems=problems)


def run_attempt(sm, label, green_yaw, offsets, accepted_index, light, miss_plan):
    global output
    output = root / label
    output.mkdir(exist_ok=False)
    sm.reset()
    intensity, temperature, cell = light   # T1-a: this scene's planned light
    lighting = dict(planned=[intensity, temperature], cell=cell, prims=set_light(intensity, temperature))
    robot = _robot
    fixture = {}
    for name in controller._OBJECT_NAMES:
        asset = env.scene[name]
        pose = asset.data.default_root_state.clone()
        if name == "green_block":
            a = torch.tensor([math.radians(green_yaw)], device=env.device)
            z = torch.zeros_like(a)
            pose[:, 3:7] = quat_mul(quat_from_euler_xyz(z, z, a), pose[:, 3:7])
        dx, dy = offsets.get(name, (0., 0.))
        pose[:, 0] += dx
        pose[:, 1] += dy
        pose[:, :3] += env.scene.env_origins
        asset.write_root_pose_to_sim(pose[:, :7])
        asset.write_root_velocity_to_sim(torch.zeros_like(pose[:, 7:]))
        fixture[name] = pose[0, :7].cpu().tolist()

    recorder = env.recorder_manager
    skip = int(getattr(recorder, "_skip_frames", 5))
    env.recorder_manager = RecorderManager(None, env)   # T2-a: nothing is recorded until it is re-attached
    try:
        neutral = hold_action(sm, 1.0)
        for _ in range(60):
            env.step(neutral)   # settling (not recorded in T2)
        save_views(0)
        lighting["recorded"] = light_values(env.scene, "rect_light", [0])[0]
        lighting["front_mean_rgb"] = [round(float(v), 1) for v in
                                      env.scene["front"].data.output["rgb"][0, ..., :3].float().mean(dim=(0, 1)).cpu().tolist()]
        print("T2_LIGHT", json.dumps(dict(scene=label, **lighting)), flush=True)
        init = get_placements()
        miss = run_miss(sm, miss_plan)
    finally:
        env.recorder_manager = recorder   # T2-b: recording starts with the next step
    print("T2_MISS", json.dumps(dict(scene=label, **{k: v for k, v in miss.items() if k != "plan"})), flush=True)

    stop = None if miss["ok"] else "; ".join(miss["problems"])
    first_frame_w = None
    if stop is None:
        # leisaac drops the first `skip` steps after a reset: spend them holding the shut gripper still.
        for _ in range(skip):
            env.step(hold_action(sm, -1.0))
        first_frame_w = finger_w()   # observation.state of the first saved frame
        if first_frame_w >= SHUT_M:
            stop = f"first recorded frame has finger opening {first_frame_w * 1000:.1f} mm >= {SHUT_M * 1000:g} mm"
    sm.restart_for_recovery()

    dur = controller._PHASE_DURATIONS_PER_OBJECT
    cycle = sum(dur)
    ends = np.cumsum(dur).tolist()
    phase_names = ("hover", "approach", "close", "lift", "transfer", "lower", "release")
    rises = {name: [] for name in controller._OBJECT_NAMES}
    green_lift_ok = None
    green0 = env.scene["green_block"].data.root_pos_w[0].clone()
    green_push_mm = 0.0   # largest green displacement before the re-grasp closes (fingers opening, descent)
    count = 0
    first_action_gripper = None
    if stop is None:
        with (output / "steps.jsonl").open("w", buffering=1) as f:
            while not sm.is_episode_done:
                idx = sm._current_object_idx
                phase_idx = sm._event % len(dur)
                name = controller._OBJECT_NAMES[idx]
                action = sm.get_action(env)
                if first_action_gripper is None:
                    first_action_gripper = float(action[0, -1])
                env.step(action)
                sm.advance()
                count += 1
                snapshot = get_placements()
                rises[name].append(snapshot[name]["world_m"][2] - init[name]["world_m"][2])
                if count <= ends[1]:
                    green_push_mm = max(green_push_mm, 1000 * float(torch.linalg.norm(
                        env.scene["green_block"].data.root_pos_w[0] - green0)))
                row = dict(step=count, object=name, phase=phase_names[phase_idx], blocks=snapshot,
                           gripper=float(action[0, -1]), hand_pos_w=robot.data.body_pos_w[0, sm._ee_body_idx].cpu().tolist(),
                           hand_quat_wxyz=robot.data.body_quat_w[0, sm._ee_body_idx].cpu().tolist())
                f.write(json.dumps(row) + "\n")
                step_in_cycle = (count - 1) % cycle + 1
                if step_in_cycle in ends:
                    save_views(count)
                    print("STAGE", json.dumps({**row, "peak_rise_cm": max(rises[name]) * 100}), flush=True)
                if step_in_cycle == ends[3]:
                    held_ok = min(rises[name][-30:]) >= .05
                    if name == "green_block":
                        green_lift_ok = held_ok
                    if not held_ok:
                        stop = f"{name} did not hold 5 cm above start for 30 steps at end of lift"
                        break
            if stop is None:
                opened = torch.ones((1, 1), device=env.device)
                for _ in range(90):
                    env.step(torch.cat((robot.data.joint_pos[:, sm._arm_joint_ids], opened), dim=1))
                    count += 1
                    f.write(json.dumps(dict(step=count, phase="settle", blocks=get_placements())) + "\n")
                save_views(count)
    final = get_placements()
    success = stop is None and all(b["in_box"] for b in final.values())
    unrecorded = 60 + miss["steps"] + (skip if miss["ok"] else 0)
    summary = dict(scene_id=label, green_yaw_offset_deg=green_yaw, xy_offsets_m=offsets,
                   settled_start=init, saved_episode_index=accepted_index if success else None,
                   success=success, failed_before_transport=stop, fixture=fixture, lighting=lighting,
                   miss=miss, first_frame_w_mm=None if first_frame_w is None else first_frame_w * 1000,
                   first_action_gripper=first_action_gripper, recorder_skip_frames=skip,
                   recovery_success=bool(green_lift_ok), green_push_before_regrasp_mm=green_push_mm,
                   green_in_box=final["green_block"]["in_box"],
                   recorded_steps=count, unrecorded_steps=unrecorded,
                   expected_saved_frames=count if success else 0,
                   controller_steps=count + unrecorded, simulation_seconds=(count + unrecorded) / 60, final=final,
                   peak_rise_cm={k: max(v) * 100 if v else None for k, v in rises.items()},
                   camera_check=sm.camera_check,   # T1-b: E2's green camera estimate vs truth (log only)
                   source="T2 scripted recovery demonstration (unrecorded miss, true block poses, eval-range lighting), "
                          "not ACT rollout")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("PILOT_RESULT", json.dumps(summary), flush=True)
    # The course recorder exports a successful episode on the next reset; a failed one is dropped.
    course.auto_terminate(env, success)
    env.reset()
    course.auto_terminate(env, False)
    return summary


# --- BEGIN T2 SCENES (pure Python: e3/preview_scenes.py executes this block without Isaac Sim) ---
T2_SEED = 20261220
N_SCENES = 36                  # 4 blocks of 9; the 16-demo target and the time limit stop earlier
# Evaluation centres (eval/toy_blocks_collection_eval.py). On Cloud's branch the task's
# default_root_state equals these, so an offset from the default is an offset from the eval centre.
EVAL_CENTER = {"green_block": (3.45, 0.82), "blue_block": (3.33, 0.82), "red_block": (3.39, 0.72)}
MIN_DISTANCE_M = 0.08          # randomize_objects_apart(min_distance=0.08) in the eval file
GRID_EDGES_MM = (-30, -10, 10, 30)   # eval 3x3 position grid (scripts/analysis/factor_success.py)
CELL_MARGIN_MM = 1.0           # green stays 1 mm inside its cell, so it cannot sit on a cell boundary
ROW_NAMES = ("low", "mid", "high")
OTHER_RANGE_MM = 25.0          # blue and red uniform within +-25 mm of their centres
LIGHT_INTENSITY = (2500.0, 8000.0)        # eval/toy_blocks_collection_eval.py randomize_light_conditions
LIGHT_TEMPERATURE_K = (3000.0, 6500.0)
MISS_JITTER_MM = 3.0           # uniform +-3 mm on dx, dy and dz of the drawn miss point
MISS_YAW_DEG = (104.0, 5.0)    # hand yaw uniform 104 +- 5 deg (median at Cloud's empty closes)
# TCP - green root (mm) at the first close of each episode that closed on nothing next to green:
# e3/miss_offsets.csv rows with first_close and green_targeted (Cloud: forward kinematics; Ella: wrist-image estimate)
MISS_POINTS = (
    ("cloud", "A10K", "D01", 35.6, -18.4, -21.1),
    ("cloud", "A10K", "D02", 39.1, -3.1, -23.5),
    ("cloud", "A10K", "D03", 49.3, -11.1, -20.7),
    ("cloud", "A10K", "D04", 62.0, -9.4, -21.0),
    ("cloud", "A10K", "D05", 37.4, -5.7, -27.1),
    ("cloud", "A20K", "D01", 33.1, -31.4, -20.3),
    ("cloud", "A20K", "D02", 31.1, -14.7, -21.1),
    ("cloud", "A20K", "D03", 29.4, -17.9, -21.2),
    ("cloud", "A20K", "D04", 31.4, -14.1, -21.4),
    ("cloud", "A20K", "D05", 37.5, -21.2, -21.3),
    ("cloud", "A20K", "D06", 13.9, -8.0, -3.9),
    ("cloud", "A50K", "D01", 19.8, -17.3, -21.5),
    ("cloud", "A50K", "D02", 17.9, -4.5, -5.1),
    ("cloud", "A50K", "D03", 8.7, -11.0, -4.0),
    ("cloud", "A50K", "D04", -5.4, -20.1, 1.0),
    ("cloud", "A50K", "D05", 21.6, -2.8, -4.8),
    ("ella", "A10K-te", "episode-01", -13.6, -19.3, -10.7),
    ("ella", "A10K-te", "episode-02", 13.4, -14.8, -8.9),
    ("ella", "A10K-te", "episode-05", -14.0, -21.4, -10.5),
    ("ella", "A10K-te", "episode-06", 5.8, -20.3, -16.1),
    ("ella", "A10K-te", "episode-08", 18.5, -12.7, -4.0),
)


def light_edges(low, high):
    step = (high - low) / 3
    return [low + k * step for k in range(4)]   # thirds, as the 3x3 lighting bins of my_specs / factor_success.py


def _stratified(rng, items, n):
    """Shuffled passes over items: every len(items) consecutive draws use each item once."""
    out = []
    while len(out) < n:
        block = list(items)
        rng.shuffle(block)
        out += block
    return out[:n]


def make_scenes(seed=T2_SEED, n=N_SCENES):
    """Returns SCENES [(label, yaw 0, offsets m)], LIGHTS [(intensity, K, cell)], MISSES [dict], index-aligned."""
    rng = random.Random(seed)
    cells = [(i, j) for i in range(3) for j in range(3)]
    green_cells = _stratified(rng, cells, n)
    light_cells = _stratified(rng, cells, n)
    miss_ids = _stratified(rng, range(len(MISS_POINTS)), n)
    ie, te = light_edges(*LIGHT_INTENSITY), light_edges(*LIGHT_TEMPERATURE_K)
    e = GRID_EDGES_MM
    scenes, lights, misses = [], [], []
    for k in range(n):
        ci, cj = green_cells[k]   # ci: green dx column, cj: green dy row
        green = (rng.uniform(e[ci] + CELL_MARGIN_MM, e[ci + 1] - CELL_MARGIN_MM),
                 rng.uniform(e[cj] + CELL_MARGIN_MM, e[cj + 1] - CELL_MARGIN_MM))
        for _ in range(10000):
            off = {"green_block": (green[0] / 1000, green[1] / 1000)}
            for name in ("blue_block", "red_block"):
                off[name] = (rng.uniform(-OTHER_RANGE_MM, OTHER_RANGE_MM) / 1000,
                             rng.uniform(-OTHER_RANGE_MM, OTHER_RANGE_MM) / 1000)
            off = {b: (round(x, 5), round(y, 5)) for b, (x, y) in off.items()}
            centre = {b: (EVAL_CENTER[b][0] + x, EVAL_CENTER[b][1] + y) for b, (x, y) in off.items()}
            if all(math.dist(centre[a], centre[b]) >= MIN_DISTANCE_M for a, b in combinations(centre, 2)):
                break
        else:
            raise RuntimeError(f"No layout with min distance {MIN_DISTANCE_M} m for scene {k}")
        li, lj = light_cells[k]
        mi, mt = (ie[li + 1] - ie[li]) * 0.01, (te[lj + 1] - te[lj]) * 0.01
        light = (round(rng.uniform(ie[li] + mi, ie[li + 1] - mi), 1),
                 round(rng.uniform(te[lj] + mt, te[lj + 1] - mt), 1), f"I{li}T{lj}")
        p = MISS_POINTS[miss_ids[k]]
        miss = dict(point=miss_ids[k], source=f"{p[0]} {p[1]} {p[2]}",
                    dx_mm=round(p[3] + rng.uniform(-MISS_JITTER_MM, MISS_JITTER_MM), 1),
                    dy_mm=round(p[4] + rng.uniform(-MISS_JITTER_MM, MISS_JITTER_MM), 1),
                    dz_mm=round(p[5] + rng.uniform(-MISS_JITTER_MM, MISS_JITTER_MM), 1),
                    yaw_deg=round(rng.uniform(MISS_YAW_DEG[0] - MISS_YAW_DEG[1], MISS_YAW_DEG[0] + MISS_YAW_DEG[1]), 1))
        scenes.append((f"T2-{k:02d}-{ROW_NAMES[cj]}-x{ci}-{light[2]}-m{miss_ids[k]:02d}", 0, off))
        lights.append(light)
        misses.append(miss)
    return scenes, lights, misses


SCENES, LIGHTS, MISSES = make_scenes()
# --- END T2 SCENES ---


def check_default_positions():
    """Offsets are added to default_root_state; it must equal the eval centre (Cloud's branch)."""
    for name, (cx, cy) in EVAL_CENTER.items():
        x, y = env.scene[name].data.default_root_state[0, :2].cpu().tolist()
        if abs(x - cx) > 1e-3 or abs(y - cy) > 1e-3:
            raise RuntimeError(f"{name} default ({x:.4f}, {y:.4f}) != eval centre ({cx}, {cy}); "
                               "run on origin/experiment/toy-blocks-two-view-20261210")
    print("E2_DEFAULTS_OK", json.dumps({n: env.scene[n].data.default_root_state[0, :3].cpu().tolist()
                                        for n in EVAL_CENTER}), "env_origin",
          env.scene.env_origins[0].cpu().tolist(), flush=True)


SCENE_START = int(os.environ.get("T2_SCENE_START", "0"))

try:
    with torch.inference_mode():
        check_default_positions()
        (root / "scenes.json").write_text(json.dumps(dict(seed=T2_SEED, start=SCENE_START, scenes=SCENES,
                                                          lights=LIGHTS, misses=MISSES), indent=1) + "\n")
        controller._GRIPPER_DOWN_YAW_OFFSET_RANGE = (0.0, 0.0)
        sm = RecoveryPilot()
        sm.setup(env)
        env.reset(seed=args.seed)
        print("T2_RECORDER", json.dumps(dict(cls=type(env.recorder_manager).__name__,
                                             skip_frames=getattr(env.recorder_manager, "_skip_frames", None))), flush=True)
        accepted = 0
        limit_s = TIME_LIMIT_MIN * 60
        todo = list(zip(SCENES, LIGHTS, MISSES))[SCENE_START:]
        attempt_seconds = []
        stop_reason = "all scenes done"
        elapsed = time.monotonic() - T0
        print("T2_START", json.dumps(dict(scenes=len(SCENES), start=SCENE_START, num_demos=args.num_demos,
                                          max_attempts=MAX_ATTEMPTS, time_limit_min=TIME_LIMIT_MIN,
                                          startup_min=round(elapsed / 60, 1),
                                          minutes_left=round((limit_s - elapsed) / 60, 1))), flush=True)
        for (label, yaw, offsets), light, miss_plan in todo:
            elapsed = time.monotonic() - T0
            if elapsed >= limit_s:
                stop_reason = f"time limit {TIME_LIMIT_MIN:g} min"
                break
            if accepted >= args.num_demos:
                stop_reason = f"num_demos {args.num_demos} reached"
                break
            if MAX_ATTEMPTS and len(attempt_seconds) >= MAX_ATTEMPTS:
                stop_reason = f"T2_MAX_ATTEMPTS {MAX_ATTEMPTS} reached"
                break
            t_attempt = time.monotonic()
            summary = run_attempt(sm, label, yaw, offsets, accepted, light, miss_plan)
            attempt_seconds.append(time.monotonic() - t_attempt)
            if summary["success"]:
                accepted += 1
            with (root / "attempts.jsonl").open("a") as f:
                f.write(json.dumps(summary) + "\n")
            print("BATCH_PROGRESS", json.dumps(dict(attempt=label, success=summary["success"], accepted=accepted)), flush=True)
            elapsed = time.monotonic() - T0
            mean_s = sum(attempt_seconds) / len(attempt_seconds)
            scenes_left = len(todo) - len(attempt_seconds)
            # Attempts that can still start before the limit (the gate only blocks starting a new one).
            fit = max(0, math.ceil((limit_s - elapsed) / mean_s))
            if MAX_ATTEMPTS:
                fit = min(fit, MAX_ATTEMPTS - len(attempt_seconds))
            if accepted >= args.num_demos:
                fit = 0
            m = summary["miss"]
            print("T2_ATTEMPT_DONE", json.dumps(dict(
                attempt=label, success=summary["success"], miss_ok=m["ok"],
                miss_dxyz_mm=[round(m["actual_dx_mm"], 1), round(m["actual_dy_mm"], 1), round(m["actual_dz_mm"], 1)],
                dz_reached=m["dz_reached"], first_frame_w_mm=summary["first_frame_w_mm"],
                recovery_success=summary["recovery_success"], fail=summary["failed_before_transport"],
                elapsed_min=round(elapsed / 60, 1), attempt_s=round(attempt_seconds[-1]),
                mean_attempt_s=round(mean_s), accepted=accepted, num_demos=args.num_demos,
                scenes_left=scenes_left, est_attempts_left=min(fit, scenes_left))), flush=True)
        print("T2_STOP", json.dumps(dict(reason=stop_reason, attempts=len(attempt_seconds), accepted=accepted,
                                         elapsed_min=round((time.monotonic() - T0) / 60, 1),
                                         next_scene_start=SCENE_START + len(attempt_seconds))), flush=True)
finally:
    env.recorder_manager.finalize()
    env.close()
    course.simulation_app.close()
