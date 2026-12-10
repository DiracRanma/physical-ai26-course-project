import json
import math
import os
from copy import deepcopy
from pathlib import Path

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


SCENES = [
  ("B01-yaw-minus10-green-xy", -10, {"green_block":(-.012,-.010),"blue_block":(-.008,0.),"red_block":(0.,-.008)}),
  ("B02-yaw-plus10-green-xy", 10, {"green_block":(.012,.010),"blue_block":(.008,0.),"red_block":(0.,.008)}),
  ("B03-yaw-zero-green-yplus2", 0, {"green_block":(0.,.020),"blue_block":(0.,-.010),"red_block":(-.006,0.)}),
  ("B04-yaw-plus15-green-diagonal", 15, {"green_block":(-.012,.010),"blue_block":(-.006,.006),"red_block":(.006,-.006)}),
  ("B05-yaw-minus15-green-diagonal", -15, {"green_block":(.012,-.010),"blue_block":(.006,-.006),"red_block":(-.006,.006)}),
  ("B06-yaw-minus8-blue-red-shift", -8, {"green_block":(.005,.005),"blue_block":(-.01,.01),"red_block":(.01,-.01)}),
  ("B07-yaw-plus8-blue-red-shift", 8, {"green_block":(-.005,-.005),"blue_block":(.01,-.01),"red_block":(-.01,.01)}),
  ("B08-yaw-zero-green-xminus1", 0, {"green_block":(-.01,0.),"blue_block":(0.,.01)}),
  ("B09-yaw-plus12-green-xplus1", 12, {"green_block":(.01,0.),"red_block":(0.,-.015)}),
  ("B10-yaw-minus12-green-yminus1", -12, {"green_block":(0.,-.01),"blue_block":(-.008,0.)}),
]

try:
    with torch.inference_mode():
        controller._GRIPPER_DOWN_YAW_OFFSET_RANGE=(0.0,0.0)
        sm=ThreeBlockPilot()
        sm.setup(env)
        env.reset(seed=args.seed)
        accepted=0
        for label,yaw,offsets in SCENES:
            uptime=float(Path("/proc/uptime").read_text().split()[0])
            if uptime>=5400 or accepted>=args.num_demos:
                break
            summary=run_attempt(sm,label,yaw,offsets,accepted)
            if summary["success"]:
                accepted+=1
            with (root/"attempts.jsonl").open("a") as f:
                f.write(json.dumps(summary)+"\n")
            print("BATCH_PROGRESS",json.dumps(dict(attempt=label,success=summary["success"],accepted=accepted)),flush=True)
finally:
    env.recorder_manager.finalize()
    env.close()
    course.simulation_app.close()
