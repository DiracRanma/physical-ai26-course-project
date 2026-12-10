"""Lift a selected toy block using center and yaw estimated from overhead RGB."""
import json
import math
import os
import traceback
from pathlib import Path

# The course entry point initializes Isaac Sim before importing simulation modules.
import generate as course

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_from_euler_xyz, quat_mul
from simulator.datagen.state_machine import toy_blocks_collection as controller

LABELS = ("case-1-vision", "case-2-vision")
BLOCKS = ("green_block", "blue_block", "red_block")
HEIGHTS = (0.394, 0.385, 0.365)
OFFSETS = ((-0.015, -0.015, -27.0), (0.015, 0.015, 27.0),
           (0.015, -0.015, -13.0), (-0.015, 0.015, 42.0),
           (0.0, 0.0, -43.0), (0.0, 0.0, 53.0))
LIFT_M = 0.05


def axial_delta(value):
    return (value + math.pi / 2) % math.pi - math.pi / 2


def block_mask(image, index):
    hue, saturation, value = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2HSV).transpose(2, 0, 1)
    hue_matches = ((38 <= hue) & (hue < 95), (95 <= hue) & (hue <= 145), (hue <= 12) | (hue >= 170))
    candidates = (hue_matches[index] & (saturation >= 80) & (value >= 65)).astype(np.uint8)
    count, labels, sizes, _ = cv2.connectedComponentsWithStats(candidates)
    if count < 2:
        return candidates.astype(bool)
    component = 1 + int(np.argmax(sizes[1:, cv2.CC_STAT_AREA]))
    return labels == component


def centered_silhouette(image, index):
    row, col = np.where(block_mask(image, index))
    if len(row) < 20:
        raise RuntimeError("No usable block silhouette")
    row = row - int(np.median(row)) + 256
    col = col - int(np.median(col)) + 256
    mask = np.zeros((512, 512), dtype=bool)
    mask[row, col] = True
    return mask


def block_center(image, intrinsic, camera_pos, camera_quat, height, index):
    row, col = np.where(block_mask(image, index))
    if len(row) < 20:
        raise RuntimeError(f"Only {len(row)} matching color pixels found")
    pixels = torch.as_tensor(np.column_stack((col, row, np.ones(len(row)))), device=intrinsic.device, dtype=intrinsic.dtype)
    rays = pixels @ torch.linalg.inv(intrinsic).T
    directions = quat_apply(camera_quat.expand(len(rays), -1), rays)
    points = camera_pos + directions * ((height - camera_pos[2]) / directions[:, 2:3])
    return points[:, :2].mean(dim=0).cpu().numpy()


def project(points, intrinsic, camera_pos, camera_quat):
    points = torch.as_tensor(points, dtype=intrinsic.dtype, device=intrinsic.device)
    optical = quat_apply_inverse(camera_quat.expand(len(points), -1), points - camera_pos)
    pixels = optical @ intrinsic.T
    return (pixels[:, :2] / pixels[:, 2:3]).cpu().numpy()


class ProbeController(controller.ToyBlocksCollectionStateMachine):
    def object_pose(self, env, name):
        if name == self.block_name:
            return self.block_position.clone(), self.block_rotation.clone()
        return super().object_pose(env, name)


def main():
    args = course.args_cli
    if args.num_envs != 3 or args.task != "HCIS-ToyBlocksCollection-SingleArm-v0":
        raise ValueError("The probe requires the Toy Blocks task and three environments.")
    block_name = os.environ["PHYAI_VISION_OBJECT"]
    block_index = BLOCKS.index(block_name)
    output = Path(os.environ["PHYAI_VISION_PROBE_OUTPUT"])
    output.mkdir(parents=True, exist_ok=False)
    cfg = course.parse_env_cfg(args.task, device=args.device, num_envs=3)
    cfg.use_teleop_device("keyboard")
    cfg.seed = args.seed
    cfg.scene.front.offset.pos = (3.39, 0.82, 1.30)
    cfg.scene.front.offset.rot = (0.0, 1.0, 0.0, 0.0)
    cfg.scene.front.offset.convention = "ros"
    cfg.scene.front.spawn.focal_length = 36.0
    course._configure_env_cfg(cfg, args, False, str(output), "probe")
    env = course.gym.make(args.task, cfg=cfg).unwrapped
    try:
        with torch.inference_mode():
            controller._GRIPPER_DOWN_YAW_OFFSET_RANGE = (0.0, 0.0)
            summaries = []
            for round_index, start in enumerate(range(0, len(OFFSETS), 2), start=1):
                cases = OFFSETS[start:start+2]
                round_dir = output / f"round-{round_index}"
                round_dir.mkdir()
                summaries.extend(probe(env, round_dir, cases, round_index, block_index))
            (output / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    except Exception:
        details = traceback.format_exc()
        (output / "error.txt").write_text(details)
        print(details, flush=True)
        raise
    finally:
        env.close()
        course.simulation_app.close()


def probe(env, output, cases, round_index, block_index):
    env.reset()
    block_name = BLOCKS[block_index]
    block = env.scene[block_name]
    height = HEIGHTS[block_index]
    box = env.scene["storage_box"]
    device = env.device
    zero = torch.zeros(3, device=device)
    initial = block.data.default_root_state.clone()
    nominal_quat = initial[:, 3:7].clone()
    nominal_yaw = float(controller._yaw_from_quat_wxyz(nominal_quat)[0])
    offsets = [*cases, (0.0, 0.0, 0.0)]
    initial[:, :2] += torch.tensor([case[:2] for case in offsets], device=device)
    initial[:, :3] += env.scene.env_origins
    delta = torch.tensor([math.radians(case[2]) for case in offsets], device=device)
    initial[:, 3:7] = quat_mul(quat_from_euler_xyz(zero, zero, delta), nominal_quat)
    block.write_root_pose_to_sim(initial[:, :7])
    block.write_root_velocity_to_sim(torch.zeros_like(initial[:, 7:]))
    for name in BLOCKS:
        if name == block_name:
            continue
        other = env.scene[name]
        default = other.data.default_root_state.clone()
        default[:, :3] += env.scene.env_origins
        other.write_root_pose_to_sim(default[:, :7])
        other.write_root_velocity_to_sim(torch.zeros_like(default[:, 7:]))
    neutral = torch.cat((env.scene["robot"].data.joint_pos[:, :7], torch.ones((3, 1), device=device)), dim=1)
    for _ in range(60):
        env.step(neutral)
    raw = env.scene["front"].data.output["rgb"][0, ..., :3].cpu().numpy()
    Image.fromarray(raw).save(output / "overhead-initial.png")

    templates = {}
    offsets_by_angle = {}
    calibration_env = torch.tensor([2], device=device)
    for angle in range(-60, 61, 5):
        sample = initial[2:3].clone()
        sample[:, 2] = env.scene.env_origins[2, 2] + height
        yaw = torch.tensor([math.radians(angle)], device=device)
        sample[:, 3:7] = quat_mul(quat_from_euler_xyz(zero[:1], zero[:1], yaw), nominal_quat[2:3])
        block.write_root_pose_to_sim(sample[:, :7], env_ids=calibration_env)
        block.write_root_velocity_to_sim(torch.zeros_like(sample[:, 7:]), env_ids=calibration_env)
        for _ in range(8):
            env.step(neutral)
        calibration = env.scene["front"].data
        rgb = calibration.output["rgb"][2, ..., :3].cpu().numpy()
        templates[angle] = centered_silhouette(rgb, block_index)
        visual_center = block_center(
            rgb, calibration.intrinsic_matrices[2], calibration.pos_w[2],
            calibration.quat_w_ros[2], env.scene.env_origins[2, 2] + height, block_index,
        )
        offsets_by_angle[angle] = block.data.root_pos_w[2, :2].cpu().numpy() - visual_center

    camera = env.scene["front"].data
    frames = camera.output["rgb"][..., :3].cpu().numpy()
    pose = block.data.root_pos_w.clone()
    true_yaws = controller._yaw_from_quat_wxyz(block.data.root_quat_w)
    planes = env.scene.env_origins[:, 2] + height
    centers = [
        block_center(frames[i], camera.intrinsic_matrices[i], camera.pos_w[i], camera.quat_w_ros[i], planes[i], block_index)
        for i in range(3)
    ]
    estimated_yaws = []
    corrected_centers = []
    nominal_offset = np.array(controller._GRASP_XY_OFFSET_PER_OBJECT[block_name])
    for i, image in enumerate(frames):
        mask = centered_silhouette(image, block_index)
        angle = max(templates, key=lambda yaw: (mask & templates[yaw]).sum() / (mask | templates[yaw]).sum())
        radians = math.radians(angle)
        estimated_yaws.append(nominal_yaw + radians)
        cos, sin = math.cos(radians), math.sin(radians)
        rotated_offset = np.array([[cos, -sin], [sin, cos]]) @ nominal_offset
        corrected_centers.append(centers[i] + offsets_by_angle[angle] + rotated_offset - nominal_offset)

    machine = ProbeController()
    machine.setup(env)
    machine.reset()
    machine.block_name = block_name
    machine._current_object_idx = block_index
    machine._event = block_index * controller._PHASES_PER_OBJECT
    estimated_xy = torch.as_tensor(np.stack(corrected_centers), device=device, dtype=pose.dtype)
    machine.block_position = torch.cat((estimated_xy, planes[:, None]), dim=1)
    used_yaws = torch.as_tensor(estimated_yaws, dtype=pose.dtype, device=device)
    machine.block_rotation = quat_from_euler_xyz(zero, zero, used_yaws)

    results = []
    for i, label in enumerate(LABELS):
        measured = pose[i, :2].cpu().numpy()
        center = centers[i]
        target = machine.block_position[i].cpu().numpy()
        offset = controller._GRASP_XY_OFFSET_PER_OBJECT[block_name]
        target[:2] += np.array(offset)
        closing_yaw = float(used_yaws[i]) + controller._GRASP_YAW_OFFSET_PER_OBJECT[block_name] + math.pi / 2
        direction = np.array([math.cos(closing_yaw), math.sin(closing_yaw), 0.0]) * .04
        center_point = [*center, float(planes[i])]
        uv = project([center_point, target.tolist(), (target-direction).tolist(), (target+direction).tolist()],
                     camera.intrinsic_matrices[i], camera.pos_w[i], camera.quat_w_ros[i])
        picture = Image.fromarray(frames[i])
        draw = ImageDraw.Draw(picture)
        x, y = uv[0]
        draw.ellipse((x-4, y-4, x+4, y+4), outline="cyan", width=2)
        x, y = uv[1]
        draw.ellipse((x-4, y-4, x+4, y+4), outline="yellow", width=2)
        draw.line([tuple(uv[2]), tuple(uv[3])], fill="yellow", width=3)
        draw.text((10, 10), f"{label}: cyan = RGB center; yellow = grip point and closing axis", fill="white", stroke_width=2, stroke_fill="black")
        picture.save(output / f"{label}-target.png")
        results.append({
            "condition": label,
            "object": block_name,
            "round": round_index,
            "start_x_m": float(initial[i, 0] - env.scene.env_origins[i, 0]),
            "start_y_m": float(initial[i, 1] - env.scene.env_origins[i, 1]),
            "start_yaw_deg": math.degrees(nominal_yaw) + offsets[i][2],
            "center_error_mm": float(np.linalg.norm(center-measured)*1000),
            "axis_error_deg": math.degrees(abs(axial_delta(estimated_yaws[i]-float(true_yaws[i])))),
            "actual_yaw_deg": math.degrees(float(true_yaws[i])),
            "estimated_yaw_deg": math.degrees(estimated_yaws[i]),
            "commanded_wrist_yaw_deg": math.degrees(float(used_yaws[i]) + controller._GRASP_YAW_OFFSET_PER_OBJECT[block_name]),
        })

    start_z = pose[:, 2] - box.data.root_pos_w[:, 2]
    rises = []
    robot = env.scene["robot"]
    initial_wrist = controller._yaw_from_quat_wxyz(robot.data.body_quat_w[:, machine._ee_body_idx]).cpu().numpy()
    for step in range(sum(controller._PHASE_DURATIONS_PER_OBJECT[:4])):
        actions = machine.get_action(env)
        actions[-1] = neutral[-1]
        env.step(actions)
        machine.advance()
        if step == sum(controller._PHASE_DURATIONS_PER_OBJECT[:3]) - 1:
            actual_wrist = controller._yaw_from_quat_wxyz(robot.data.body_quat_w[:, machine._ee_body_idx]).cpu().numpy()
            for i, result in enumerate(results):
                result["measured_wrist_yaw_at_close_deg"] = math.degrees(float(actual_wrist[i]))
                result["wrist_axis_rotation_at_close_deg"] = math.degrees(axial_delta(float(actual_wrist[i] - initial_wrist[i])))
        rises.append((block.data.root_pos_w[:, 2] - box.data.root_pos_w[:, 2] - start_z).cpu().numpy())
        if step % 60 == 0 or step == 479:
            images = env.scene["front"].data.output["rgb"][..., :3].cpu().numpy()
            for i, label in enumerate(LABELS):
                Image.fromarray(images[i]).save(output / f"{label}-step{step+1:03d}.jpg")
    rises = np.stack(rises)
    for i, result in enumerate(results):
        result["peak_rise_cm"] = float(rises[:, i].max() * 100)
        result["held_above_5cm_for_final_half_second"] = bool(np.all(rises[-30:, i] >= LIFT_M))
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2), flush=True)
    return results


if __name__ == "__main__":
    main()
