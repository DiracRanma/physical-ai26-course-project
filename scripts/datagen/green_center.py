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

def run_case(machine, label, dx, yaw, mode):
        global output
        output = root / label
        output.mkdir(exist_ok=False)
        env.reset(seed=args.seed)
        machine.reset()
        machine.use_truth = machine.use_two = False
        lighting = fixed_light()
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
        machine.two_details=None
        machine.center_mode=mode
        estimated_pos, estimated_rot = machine.two_estimate(env)
        machine.two_pose = (estimated_pos, estimated_rot)
        machine.use_two = True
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
        summary = dict(condition=label, pose_source=mode, light=lighting, starting_fixture=fixture, two_view=machine.two_details, center=machine.center_details,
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
        machine = TwoViewDiagnostic()
        machine._events_dt = list(controller._PHASE_DURATIONS_PER_OBJECT)
        machine.setup(env)
        cases = (("plus-15",15,"pixel-fixed"),("plus-15",15,"outline-fixed"),
                 ("plus-15",15,"outline-rotated"),("minus-15",-15,"outline-fixed"))
        for label, yaw, mode in cases:
            summary = run_case(machine, f"yaw-{label}-{mode}", 0, yaw, mode)
            with (root / "cases.jsonl").open("a") as f:
                f.write(json.dumps(summary) + "\n")
finally:
    env.close()
    course.simulation_app.close()
