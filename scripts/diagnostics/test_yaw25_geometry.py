"""CPU regression tests for the bounded-yaw evaluator."""
import math
import random
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"eval"))
from toy_blocks_yaw25_geometry import draw_bounded, relative_world_yaw_deg
from toy_blocks_yaw_geometry import NAMES, world_xy, separated

class TestBoundedYaw(unittest.TestCase):
    def setUp(self):
        self.outlines={n:[(-.025,-.015),(.025,-.015),(.025,.015),(-.025,.015)] for n in NAMES}
        self.centers={n:[i*.12,0,0] for i,n in enumerate(NAMES)}
    def test_range_independence_and_reproducibility(self):
        def sample():
            rng=random.Random(42)
            return [draw_bounded(rng,self.outlines,self.centers,.08)[0] for _ in range(500)]
        one=sample()
        self.assertEqual(one,sample())
        for name in NAMES:
            vals=[math.degrees(x[name]) for x in one]
            self.assertTrue(all(-25<=v<=25 for v in vals))
            self.assertLess(min(vals),-24)
            self.assertGreater(max(vals),24)
        self.assertTrue(all(len(set(x.values()))==3 for x in one))
    def test_center_overlap_rejected(self):
        self.centers[NAMES[1]]=[.01,0,0]
        self.assertIsNone(draw_bounded(random.Random(42),self.outlines,self.centers,.08))
    def test_footprint_overlap_rejected(self):
        self.outlines={n:[(-.09,-.09),(.09,-.09),(.09,.09),(-.09,.09)] for n in NAMES}
        self.assertIsNone(draw_bounded(random.Random(42),self.outlines,self.centers,.08))
    def test_rotated_geometry_separated(self):
        angles,_=draw_bounded(random.Random(1),self.outlines,self.centers,.08)
        polys=[world_xy(self.outlines[n],self.centers[n],angles[n]) for n in NAMES]
        self.assertTrue(all(separated(polys[i],polys[j]) for i in range(3) for j in range(i+1,3)))
    def test_world_yaw_with_tilt(self):
        a=math.radians(20)/2; b=math.radians(25)/2
        q0=[math.cos(a),math.sin(a),0,0]
        q=[math.cos(b)*q0[0],math.cos(b)*q0[1],math.sin(b)*q0[1],math.sin(b)*q0[0]]
        self.assertAlmostEqual(relative_world_yaw_deg(q,q0),25)
        self.assertAlmostEqual(relative_world_yaw_deg([-v for v in q],q0),25)

if __name__=="__main__":
    unittest.main()
