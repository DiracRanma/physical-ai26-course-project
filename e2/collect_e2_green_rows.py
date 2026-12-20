"""E2: scripted demonstrations with the green bridge in the middle and high rows of the eval area.

Copied from scripts/datagen/collect_three_block_batch2.py on
origin/experiment/toy-blocks-two-view-20261210. Everything outside the marked parts is unchanged.
Changes:
  1. SCENES is generated (fixed seed) instead of written by hand: green at dx {-20,0,+20} mm x
     dy {-4,+6} (mid row) and {+15,+25} (high row) from the eval centre, +-3 mm jitter, yaw 0;
     blue/red uniform within +-25 mm of their centres; all three centres >= 0.08 m apart.
  2. Before collecting, the script checks that default_root_state of each block equals the eval
     centre (true on Cloud's branch, NOT on main), so the offsets land in the eval grid.
  3. E2_SCENE_START (default 0) skips the first N scenes, for a second VM session.
  4. summary.json also stores the settled start position ("settled_start").
  5. Time gate: batch2 stops at /proc/uptime >= 5400 s (VM uptime). Here the clock starts when this
     script starts (time.monotonic(), before Isaac Sim launches), and the limit is
     E2_TIME_LIMIT_MIN minutes (default 150). As in batch2, the gate is checked before each attempt,
     so the last attempt may end up to one attempt duration past the limit.
  6. E2_MAX_ATTEMPTS (default 0 = no cap) stops after that many attempts, for the 2-scene trial run.
  7. After every attempt an E2_ATTEMPT_DONE line reports elapsed minutes, the attempt's seconds,
     successes so far and the estimated attempts left; E2_STOP gives the reason the run stopped.
The scene list can be printed without Isaac Sim: python e2/preview_scenes.py

Run from the repository root on Cloud's branch, with this file in scripts/datagen/ (see e2/E2_RUNBOOK.md).
"""
import json
import math
import os
import random
import time
from copy import deepcopy
from itertools import combinations
from pathlib import Path

# E2 time gate: the clock starts here, before the imports below launch Isaac Sim.
T0 = time.monotonic()
TIME_LIMIT_MIN = float(os.environ.get("E2_TIME_LIMIT_MIN", "150"))
MAX_ATTEMPTS = int(os.environ.get("E2_MAX_ATTEMPTS", "0"))   # 0 = no cap

from collect_vision_blocks import OverheadStateMachine
from vision_block_probe import controller, course, np, torch, quat_apply_inverse, quat_from_euler_xyz, quat_mul
from PIL import Image, ImageDraw
from vision_block_probe import block_center, centered_silhouette, block_mask, cv2, quat_apply, project
from simulator.utils.scene_factors import env_prims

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

    def object_pose(self,env,name):
        if name != "green_block":
            return OverheadStateMachine.object_pose(self,env,name)
        if self.green_estimate is None:
            # Both cameras are current. True pose is only displayed in the diagnostic overlay.
            self.green_estimate = self.two_estimate(env)
            print("GREEN_CENTER",json.dumps(self.center_details),flush=True)
        return tuple(t.clone() for t in self.green_estimate)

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

def run_attempt(sm,label,green_yaw,offsets,accepted_index):
    global output
    output=root/label
    output.mkdir(exist_ok=False)
    sm.reset()
    lighting=fixed_light()
    robot=env.scene["robot"]
    fixture={}
    for name in controller._OBJECT_NAMES:
        asset=env.scene[name]
        pose=asset.data.default_root_state.clone()
        if name=="green_block":
            a=torch.tensor([math.radians(green_yaw)],device=env.device)
            z=torch.zeros_like(a)
            pose[:,3:7]=quat_mul(quat_from_euler_xyz(z,z,a),pose[:,3:7])
        dx,dy=offsets.get(name,(0.,0.))
        pose[:,0]+=dx
        pose[:,1]+=dy
        pose[:,:3]+=env.scene.env_origins
        asset.write_root_pose_to_sim(pose[:,:7])
        asset.write_root_velocity_to_sim(torch.zeros_like(pose[:,7:]))
        fixture[name]=pose[0,:7].cpu().tolist()
    neutral=torch.cat((robot.data.joint_pos[:,sm._arm_joint_ids],torch.ones((1,1),device=env.device)),dim=1)
    for _ in range(60):
        # Settling is recorded as a short, consistent pre-motion segment.
        env.step(neutral)
    save_views(0)
    init=get_placements()
    dur=controller._PHASE_DURATIONS_PER_OBJECT
    cycle=sum(dur)
    ends=np.cumsum(dur).tolist()
    phase_names=("hover","approach","close","lift","transfer","lower","release")
    rises={name:[] for name in controller._OBJECT_NAMES}
    stop=None
    trace=output/"steps.jsonl"
    count=0
    with trace.open("w",buffering=1) as f:
        while not sm.is_episode_done:
            idx=sm._current_object_idx
            phase_idx=sm._event % len(dur)
            name=controller._OBJECT_NAMES[idx]
            action=sm.get_action(env)
            env.step(action)
            sm.advance()
            count+=1
            snapshot=get_placements()
            rises[name].append(snapshot[name]["world_m"][2]-init[name]["world_m"][2])
            row=dict(step=count,object=name,phase=phase_names[phase_idx],blocks=snapshot,
                     gripper=float(action[0,-1]), hand_pos_w=robot.data.body_pos_w[0,sm._ee_body_idx].cpu().tolist(),
                     hand_quat_wxyz=robot.data.body_quat_w[0,sm._ee_body_idx].cpu().tolist())
            f.write(json.dumps(row)+"\n")
            step_in_cycle=(count-1)%cycle+1
            if step_in_cycle in ends:
                save_views(count)
            if step_in_cycle in ends:
                print("STAGE",json.dumps({**row,"peak_rise_cm":max(rises[name])*100}),flush=True)
            if step_in_cycle==ends[3] and min(rises[name][-30:])<.05:
                stop=f"{name} did not hold 5 cm above start for 30 steps at end of lift"
                break
        if stop is None:
            opened=torch.ones((1,1),device=env.device)
            for _ in range(90):
                env.step(torch.cat((robot.data.joint_pos[:,sm._arm_joint_ids],opened),dim=1))
                count+=1
                f.write(json.dumps(dict(step=count,phase="settle",blocks=get_placements()))+"\n")
            save_views(count)
    final=get_placements()
    success=stop is None and all(b["in_box"] for b in final.values())
    summary=dict(scene_id=label,green_yaw_offset_deg=green_yaw,xy_offsets_m=offsets,
                 settled_start=init,  # E2: block positions after the 60 settling steps
                 saved_episode_index=accepted_index if success else None,
                 success=success,failed_before_transport=stop,fixture=fixture,lighting=lighting,
                 controller_steps=count,simulation_seconds=(count+60)/60,final=final,
                 peak_rise_cm={k:max(v)*100 if v else None for k,v in rises.items()},
                 source="camera-guided scripted demonstration, not ACT rollout")
    (output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("PILOT_RESULT",json.dumps(summary),flush=True)
    # The course recorder exports a successful episode on the next reset.
    course.auto_terminate(env,success)
    env.reset()
    course.auto_terminate(env,False)
    return summary


# --- BEGIN E2 SCENES (pure Python: e2/preview_scenes.py executes this block without Isaac Sim) ---
E2_SEED = 20261218
# Evaluation centres (eval/toy_blocks_collection_eval.py). On Cloud's branch the task's
# default_root_state equals these, so an offset from the default is an offset from the eval centre.
EVAL_CENTER = {"green_block": (3.45, 0.82), "blue_block": (3.33, 0.82), "red_block": (3.39, 0.72)}
MIN_DISTANCE_M = 0.08          # randomize_objects_apart(min_distance=0.08) in the eval file
GREEN_DX_MM = (-20, 0, 20)     # three columns
GREEN_ROWS = (("mid", (-4, 6)), ("high", (15, 25)))  # dy rows -10..+10 and +10..+30 mm
JITTER_MM = 3.0                # uniform +-3 mm on green x and y
OTHER_RANGE_MM = 25.0          # blue and red uniform within +-25 mm of their centres
EXTRA_REPEAT_ROW = "high"      # 2 attempts per point, a 3rd for each high-row point: 12*2 + 6 = 30


def _tag(axis, value_mm):
    return f"{axis}{'m' if value_mm < 0 else 'p' if value_mm > 0 else ''}{abs(value_mm):02d}"


def make_scenes(seed=E2_SEED):
    rng = random.Random(seed)
    points = [(row, dx, dy) for row, dys in GREEN_ROWS for dy in dys for dx in GREEN_DX_MM]
    # Repetition-major order: if the time gate stops the run early, every point still has a try.
    order = ([(p, 1) for p in points] + [(p, 2) for p in points]
             + [(p, 3) for p in points if p[0] == EXTRA_REPEAT_ROW])
    scenes = []
    for (row, dx, dy), rep in order:
        for _ in range(10000):
            off = {"green_block": ((dx + rng.uniform(-JITTER_MM, JITTER_MM)) / 1000,
                                   (dy + rng.uniform(-JITTER_MM, JITTER_MM)) / 1000)}
            for name in ("blue_block", "red_block"):
                off[name] = (rng.uniform(-OTHER_RANGE_MM, OTHER_RANGE_MM) / 1000,
                             rng.uniform(-OTHER_RANGE_MM, OTHER_RANGE_MM) / 1000)
            off = {n: (round(x, 5), round(y, 5)) for n, (x, y) in off.items()}
            centre = {n: (EVAL_CENTER[n][0] + x, EVAL_CENTER[n][1] + y) for n, (x, y) in off.items()}
            if all(math.dist(centre[a], centre[b]) >= MIN_DISTANCE_M for a, b in combinations(centre, 2)):
                break
        else:
            raise RuntimeError(f"No layout with min distance {MIN_DISTANCE_M} m for {row} {dx} {dy}")
        scenes.append((f"E2-{row}-{_tag('dx', dx)}-{_tag('dy', dy)}-r{rep}", 0, off))
    return scenes


SCENES = make_scenes()
# --- END E2 SCENES ---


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


SCENE_START = int(os.environ.get("E2_SCENE_START", "0"))

try:
    with torch.inference_mode():
        check_default_positions()
        (root/"scenes.json").write_text(json.dumps(dict(seed=E2_SEED, start=SCENE_START, scenes=SCENES), indent=1)+"\n")
        controller._GRIPPER_DOWN_YAW_OFFSET_RANGE=(0.0,0.0)
        sm=ThreeBlockPilot()
        sm.setup(env)
        env.reset(seed=args.seed)
        accepted=0
        limit_s=TIME_LIMIT_MIN*60
        todo=SCENES[SCENE_START:]
        attempt_seconds=[]
        stop_reason="all scenes done"
        elapsed=time.monotonic()-T0
        print("E2_START",json.dumps(dict(scenes=len(SCENES),start=SCENE_START,num_demos=args.num_demos,
                                         max_attempts=MAX_ATTEMPTS,time_limit_min=TIME_LIMIT_MIN,
                                         startup_min=round(elapsed/60,1),minutes_left=round((limit_s-elapsed)/60,1))),flush=True)
        for label,yaw,offsets in todo:
            elapsed=time.monotonic()-T0
            if elapsed>=limit_s:
                stop_reason=f"time limit {TIME_LIMIT_MIN:g} min"
                break
            if accepted>=args.num_demos:
                stop_reason=f"num_demos {args.num_demos} reached"
                break
            if MAX_ATTEMPTS and len(attempt_seconds)>=MAX_ATTEMPTS:
                stop_reason=f"E2_MAX_ATTEMPTS {MAX_ATTEMPTS} reached"
                break
            t_attempt=time.monotonic()
            summary=run_attempt(sm,label,yaw,offsets,accepted)
            attempt_seconds.append(time.monotonic()-t_attempt)
            if summary["success"]:
                accepted+=1
            with (root/"attempts.jsonl").open("a") as f:
                f.write(json.dumps(summary)+"\n")
            print("BATCH_PROGRESS",json.dumps(dict(attempt=label,success=summary["success"],accepted=accepted)),flush=True)
            elapsed=time.monotonic()-T0
            mean_s=sum(attempt_seconds)/len(attempt_seconds)
            scenes_left=len(todo)-len(attempt_seconds)
            # Attempts that can still start before the limit (the gate only blocks starting a new one).
            fit=max(0,math.ceil((limit_s-elapsed)/mean_s))
            if MAX_ATTEMPTS:
                fit=min(fit,MAX_ATTEMPTS-len(attempt_seconds))
            if accepted>=args.num_demos:
                fit=0
            print("E2_ATTEMPT_DONE",json.dumps(dict(attempt=label,success=summary["success"],
                                                    elapsed_min=round(elapsed/60,1),attempt_s=round(attempt_seconds[-1]),
                                                    mean_attempt_s=round(mean_s),accepted=accepted,num_demos=args.num_demos,
                                                    scenes_left=scenes_left,est_attempts_left=min(fit,scenes_left))),flush=True)
        print("E2_STOP",json.dumps(dict(reason=stop_reason,attempts=len(attempt_seconds),accepted=accepted,
                                        elapsed_min=round((time.monotonic()-T0)/60,1),
                                        next_scene_start=SCENE_START+len(attempt_seconds))),flush=True)
finally:
    env.recorder_manager.finalize()
    env.close()
    course.simulation_app.close()
