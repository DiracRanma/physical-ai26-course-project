import unittest

from scripts.toy_blocks_stage_router import Evidence, ORDER, Phase, RoutedExperts, StageRouter


class TestRoute(unittest.TestCase):
    def setUp(self):
        self.r=StageRouter(pose_frames=2,hold_frames=2,box_frames=2,loss_frames=2,
                           grasp_limit=10,verify_limit=4,settle_frames=1)

    def see(self, target=None, **kwargs):
        return self.r.update(Evidence(target or self.r.target, **kwargs))

    def lock(self):
        for _ in range(2):
            result=self.see(xy_m=(3.4,.8),yaw_rad=.2,confidence=.9)
        self.assertEqual(result.phase,Phase.GRASP)

    def lift(self):
        for _ in range(2):
            result=self.see(held=True,gripper_closed=True)
        self.assertEqual(result.phase,Phase.CARRY)

    def place(self):
        self.see(gripper_closed=False)
        for _ in range(2):
            result=self.see(gripper_closed=False,in_box=True)
        return result

    def test_verified_release_waits_for_retreat_before_next_expert(self):
        self.r=StageRouter(pose_frames=2,hold_frames=2,box_frames=2,loss_frames=2,
                           grasp_limit=10,verify_limit=8,settle_frames=4)
        self.lock()
        self.lift()
        self.see(gripper_closed=False)
        for _ in range(2):
            result=self.see(gripper_closed=False,in_box=True)
        self.assertEqual((result.object_name,result.phase),(ORDER[0],Phase.VERIFY))
        self.assertTrue(result.action_allowed)
        self.see(gripper_closed=False,in_box=None)
        result=self.see(gripper_closed=False,in_box=None)
        self.assertEqual((result.object_name,result.phase),(ORDER[1],Phase.LOCATE))
        self.assertFalse(result.action_allowed)

    def test_sequence(self):
        for i,target in enumerate(ORDER):
            self.assertEqual(self.r.target,target)
            self.lock()
            self.lift()
            self.place()
            expected=ORDER[i+1] if i<2 else None
            self.assertEqual(self.r.target,expected)
        self.assertEqual(self.r.phase,Phase.COMPLETE)

    def test_never_start_blue_before_confirmed_green(self):
        self.lock()
        self.assertFalse(self.see("blue_block",in_box=True).action_allowed)
        self.assertEqual(self.r.target,ORDER[0])
        self.lift()
        self.see(gripper_closed=False)
        self.see(gripper_closed=False,in_box=True)
        self.see(gripper_closed=False,in_box=False)
        self.see(gripper_closed=False,in_box=True)
        self.assertEqual(self.r.target,ORDER[0])

    def test_retry_missed_grasp_or_lost_object(self):
        self.lock()
        self.see(gripper_closed=True,held=False)
        result=self.see(gripper_closed=False,held=False)
        self.assertTrue(result.reset_expert)
        self.assertEqual((result.object_name,result.phase),(ORDER[0],Phase.LOCATE))
        self.lock()
        self.lift()
        self.see(gripper_closed=True,held=False)
        result=self.see(gripper_closed=True,held=False)
        self.assertEqual((result.object_name,result.phase),(ORDER[0],Phase.LOCATE))

    def test_missing_evidence_holds_and_does_not_call_expert(self):
        seen=[]
        policy=RoutedExperts(self.r,lambda obs,n: Evidence(n),
                             lambda n,obs: seen.append(n),lambda n: None,lambda obs: [0]*8)
        action,route=policy.step({})
        self.assertEqual(action,[0]*8)
        self.assertEqual(route.object_name,ORDER[0])
        self.assertEqual(seen,[])


if __name__=="__main__":
    unittest.main()
