"""Record Toy Blocks demonstrations guided by an overhead RGB camera."""
import math
from copy import deepcopy

from vision_block_probe import (
    BLOCKS, HEIGHTS, block_center, centered_silhouette, controller, course, np, torch,
    quat_apply_inverse, quat_from_euler_xyz, quat_mul,
)
from isaaclab.managers import RecorderManager


class OverheadStateMachine(controller.ToyBlocksCollectionStateMachine):
    def setup(self, env):
        super().setup(env)
        recorder = env.recorder_manager
        env.recorder_manager = RecorderManager(None, env)
        try:
            env.reset()
            self.calibrate(env)
        finally:
            env.recorder_manager = recorder

    def calibrate(self, env):
        self.calibration = {}
        camera = env.scene["overhead"]
        calibration_env = torch.tensor([0], device=env.device)
        zero = torch.zeros(1, device=env.device)
        origin = env.scene.env_origins[0]
        robot = env.scene["robot"]
        open_gripper = torch.ones((env.num_envs, 1), device=env.device)
        neutral = torch.cat((robot.data.joint_pos[:, self._arm_joint_ids], open_gripper), dim=1)
        for _ in range(60):
            env.step(neutral)
        # Calibrate one fixture at a time while the demonstration recorder is detached.
        for name in BLOCKS:
            asset = env.scene[name]
            pose = asset.data.default_root_state[:1].clone()
            pose[:, 2] -= 2
            pose[:, :3] += origin
            asset.write_root_pose_to_sim(pose[:, :7], env_ids=calibration_env)
        for index, name in enumerate(BLOCKS):
            asset = env.scene[name]
            pose = asset.data.default_root_state[:1].clone()
            pose[:, :3] += origin
            pose[:, 2] = origin[2] + HEIGHTS[index]
            nominal = controller._yaw_from_quat_wxyz(pose[:, 3:7]).item()
            templates = []
            for offset in range(-60, 61, 5):
                sample = pose.clone()
                angle = math.radians(offset)
                angle_tensor = torch.tensor([angle], device=env.device)
                sample[:, 3:7] = quat_mul(quat_from_euler_xyz(zero, zero, angle_tensor), pose[:, 3:7])
                asset.write_root_pose_to_sim(sample[:, :7], env_ids=calibration_env)
                asset.write_root_velocity_to_sim(torch.zeros_like(sample[:, 7:]), env_ids=calibration_env)
                for _ in range(8):
                    env.step(neutral)
                data = camera.data
                image = data.output["rgb"][0, ..., :3].cpu().numpy()
                visual = block_center(image, data.intrinsic_matrices[0], data.pos_w[0],
                                      data.quat_w_ros[0], origin[2] + HEIGHTS[index], index)
                correction = asset.data.root_pos_w[0, :2].cpu().numpy() - visual
                templates.append((angle, centered_silhouette(image, index), correction))
            self.calibration[name] = (nominal, templates)
            pose[:, 2] -= 2
            asset.write_root_pose_to_sim(pose[:, :7], env_ids=calibration_env)

    def reset(self):
        super().reset()
        self.estimated = {}

    def object_pose(self, env, name):
        if name not in self.estimated:
            index = BLOCKS.index(name)
            nominal, templates = self.calibration[name]
            # Refresh after reset before reading the first observation.
            env.sim.render()
            env.scene.update(dt=env.physics_dt)
            data = env.scene["overhead"].data
            frames = data.output["rgb"][..., :3].cpu().numpy()
            origins = env.scene.env_origins
            positions, yaws = [], []
            nominal_offset = np.array(controller._GRASP_XY_OFFSET_PER_OBJECT[name])
            for i, frame in enumerate(frames):
                height = origins[i, 2] + HEIGHTS[index]
                center = block_center(frame, data.intrinsic_matrices[i], data.pos_w[i],
                                      data.quat_w_ros[i], height, index)
                mask = centered_silhouette(frame, index)
                angle, _, correction = max(
                    templates, key=lambda item: (mask & item[1]).sum() / (mask | item[1]).sum()
                )
                cos, sin = math.cos(angle), math.sin(angle)
                rotated_offset = np.array([[cos, -sin], [sin, cos]]) @ nominal_offset
                xy = center + correction + rotated_offset - nominal_offset
                positions.append([*xy, float(height)])
                yaws.append(nominal + angle)
            yaw = torch.tensor(yaws, device=env.device, dtype=torch.float32)
            zero = torch.zeros_like(yaw)
            position = torch.tensor(positions, device=env.device, dtype=torch.float32)
            self.estimated[name] = position, quat_from_euler_xyz(zero, zero, yaw)
            print(f"[overhead] {name}: fitted closing yaw inputs {yaws}", flush=True)
        position, rotation = self.estimated[name]
        return position.clone(), rotation.clone()

    def success_mask(self, env):
        box = env.scene["storage_box"].data
        success = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        placement = {}
        for name in BLOCKS:
            local = quat_apply_inverse(box.root_quat_w, env.scene[name].data.root_pos_w - box.root_pos_w)
            inside = torch.ones_like(success)
            for axis, (low, high) in enumerate(((-0.1425, 0.1332), (-0.0959, 0.0932), (0.0, 0.11))):
                inside &= (low < local[:, axis]) & (local[:, axis] < high)
            success &= inside
            placement[name] = {"inside": inside.cpu().tolist(), "box_frame_m": local.cpu().tolist()}
        print(f"[overhead] Final placement: {placement}", flush=True)
        return success


def main():
    task = "HCIS-ToyBlocksCollection-SingleArm-v0"
    if course.args_cli.task != task or not course.args_cli.enable_cameras:
        raise ValueError("Overhead collection requires the Toy Blocks task and --enable_cameras.")
    parse_env_cfg = course.parse_env_cfg
    replace_recorder_manager = course._replace_recorder_manager

    def configure(*args, **kwargs):
        cfg = parse_env_cfg(*args, **kwargs)
        overhead = deepcopy(cfg.scene.front)
        overhead.prim_path = "{ENV_REGEX_NS}/overhead_camera"
        overhead.offset.pos = (3.39, 0.82, 1.30)
        overhead.offset.rot = (0.0, 1.0, 0.0, 0.0)
        overhead.offset.convention = "ros"
        overhead.spawn.focal_length = 36.0
        cfg.scene.overhead = overhead
        return cfg

    def configure_recorder(env, env_cfg, args):
        sensors = env.scene.sensors
        overhead = sensors.pop("overhead")
        try:
            replace_recorder_manager(env, env_cfg, args)
        finally:
            sensors["overhead"] = overhead

    course.parse_env_cfg = configure
    course._replace_recorder_manager = configure_recorder
    course.TASK_REGISTRY[task] = (OverheadStateMachine, "keyboard")
    controller._GRIPPER_DOWN_YAW_OFFSET_RANGE = (0.0, 0.0)
    course.main()


if __name__ == "__main__":
    main()
