import math
import numpy as np
import unittest
from scripts.toy_blocks_rgb_evidence import CameraJointObserver, JointSlewLimiter, calibrated_close_agrees


class TestRGBEvidence(unittest.TestCase):
    def test_wrist_box_signal_requires_open_and_not_table(self):
        obs=CameraJointObserver()
        front=np.full((480,640,3),[220,175,115],dtype=np.uint8)
        wrist=np.full((480,640,3),[65,65,65],dtype=np.uint8)
        wrist[220:260,280:320]=[10,180,20]
        opened=np.array([0.]*7+[.04,.04])
        self.assertTrue(obs(front,wrist,opened,"green_block").in_box)
        front[270:300,220:250]=[10,180,20]
        self.assertFalse(obs(front,wrist,opened,"green_block").in_box)
        self.assertIsNone(obs(front,wrist,[0.]*7+[.015,.015],"green_block").in_box)

    def test_grasp_gate_requires_xy_height_and_calibrated_axial_angle(self):
        args=dict(finger_center_world=(0.001,0.001,0.4),target_center_world=(0.,0.,.4),
                  target_jaw_axis_world_yaw=0.,xy_tol_m=.003,z_tol_m=.005,yaw_tol_rad=math.radians(3))
        self.assertTrue(calibrated_close_agrees(jaw_axis_world_yaw=math.pi,**args))
        self.assertFalse(calibrated_close_agrees(jaw_axis_world_yaw=math.radians(9),**args))
        self.assertFalse(calibrated_close_agrees(jaw_axis_world_yaw=0.,**{**args,"finger_center_world":(.02,0.,.4)}))

    def test_slew_starts_from_measured_and_leaves_gripper_binary(self):
        smooth=JointSlewLimiter([.02]*7)
        out=smooth.apply([1.]*7+[-1.],[0.]*7)
        np.testing.assert_allclose(out[:7],[.02]*7)
        self.assertEqual(out[7],-1.)
        nxt=smooth.apply([-1.]*7+[1.],[0.]*7)
        np.testing.assert_allclose(nxt[:7],[0.]*7,atol=1e-7)
        self.assertEqual(nxt[7],1.)


if __name__=="__main__":
    unittest.main()
