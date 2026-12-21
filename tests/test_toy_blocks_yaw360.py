"""CPU-only tests with synthetic geometry, outcomes, and runner stand-in."""
import itertools
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "scripts")]
from toy_blocks_yaw_geometry import NAMES, draw, hull, separated, world_xy
from compare_toy_blocks_conditions import summarize

SQUARE = [(0, 0), (1, 0), (1, 1), (0, 1)]


class GeometryTests(unittest.TestCase):
    def test_hull_removes_duplicates_and_interior(self):
        self.assertEqual(hull(SQUARE + [(0, 0), (0.5, 0.5)]), SQUARE)
        with self.assertRaises(ValueError):
            hull([(0, 0), (1, 1), (2, 2)])

    def test_projection_requires_edge_gap(self):
        self.assertTrue(separated(SQUARE, world_xy(SQUARE, (1.003, 0), 0)))
        self.assertFalse(separated(SQUARE, world_xy(SQUARE, (1.001, 0), 0)))
        self.assertFalse(separated(SQUARE, world_xy(SQUARE, (0.2, 0.2), math.pi / 4)))
        x, y = world_xy([(1, 0)], (3, 2), math.pi / 2)[0]
        self.assertAlmostEqual(x, 3)
        self.assertAlmostEqual(y, 3)

    def test_full_yaw_repeatability_and_center_guard(self):
        centered = [(x - 0.5, y - 0.5) for x, y in SQUARE]
        outlines = dict.fromkeys(NAMES, centered)
        slots = dict(zip(NAMES, [(0, 0), (4, 0), (0, 4)]))
        angles, attempts = draw(random.Random(7), outlines, slots, min_distance=2)
        self.assertEqual((angles, attempts), draw(random.Random(7), outlines, slots, min_distance=2))
        self.assertEqual(len(set(angles.values())), 3)
        self.assertTrue(all(-math.pi <= a < math.pi for a in angles.values()))
        projected = {n: world_xy(outlines[n], slots[n], angles[n]) for n in NAMES}
        self.assertTrue(all(separated(projected[a], projected[b]) for a, b in itertools.combinations(NAMES, 2)))
        self.assertIsNone(draw(random.Random(7), outlines, slots, min_distance=5))
        self.assertIsNone(draw(random.Random(7), outlines, slots, min_distance=2, tries=0))


class CompareTests(unittest.TestCase):
    def test_matching_is_realized_and_instruction_aware(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            header = dict(type="header", seed=7, eval_sha256="synthetic",
                          episode_length_s=60, num_envs=4, official_leaderboard=False)

            def case(i, status, x, text):
                return {
                    "type": "episode", "episode": i, "status": status, "instruction": text,
                    "factors": dict(
                        object_position={n: [x, 0, 0] for n in NAMES},
                        lighting=dict(rect_light=[1, 2]),
                        object_world_yaw_offset_deg=dict.fromkeys(NAMES, 0),
                        object_quaternion_wxyz=dict.fromkeys(NAMES, [1, 0, 0, 0]),
                    ),
                }

            def write(name, rows):
                p = root / name
                p.write_text("".join(json.dumps(x) + "\n" for x in [header, *rows]))
                return p

            a = write("a.jsonl", [case(0, "succeeded", 0, "a"), case(1, "failed", 1, "a")])
            b = write("b.jsonl", [case(0, "failed", 0, "a"), case(1, "succeeded", 1, "b")])
            c = summarize(a, b)
            self.assertEqual(c["exact_realized_condition_matches_at_same_episode_index"], 2)
            self.assertEqual(c["exact_condition_and_instruction_matches_at_same_episode_index"], 1)
            self.assertEqual(c["left_only_successes_on_exact_condition_and_instruction_pairs"], 1)
            self.assertEqual(c["right_only_successes_on_exact_condition_and_instruction_pairs"], 0)
            b = write("b.jsonl", [case(0, "failed", 2, "a"), case(1, "succeeded", 1, "a")])
            self.assertEqual(summarize(a, b)["exact_realized_condition_matches_at_same_episode_index"], 1)


class WrapperTests(unittest.TestCase):
    def test_help_is_cpu_only_and_task_cannot_be_overridden(self):
        script = ROOT / "scripts/rollout_all_yaw360.py"
        help_result = subprocess.run([sys.executable, str(script), "--help"], text=True, capture_output=True)
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        self.assertIn("not the official leaderboard", help_result.stdout)
        forbidden = subprocess.run([sys.executable, str(script), "--task=other"], text=True, capture_output=True)
        self.assertNotEqual(forbidden.returncode, 0)
        self.assertIn("independent AllYaw360 task", forbidden.stderr)

    def test_runner_only_receives_disposable_checkpoint(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            for child in ("scripts", "eval", "original"):
                (root / child).mkdir()
            for rel in ("scripts/rollout_all_yaw360.py", "eval/toy_blocks_yaw_geometry.py"):
                shutil.copy2(ROOT / rel, root / rel)
            model = root / "original"
            (model / "config.json").write_text("{}")
            (model / "model.safetensors").write_text("synthetic model")
            (root / "scripts/rollout.py").write_text(
                'import sys, json\nfrom pathlib import Path\nfrom types import SimpleNamespace\n'
                'args_cli=SimpleNamespace(policy_checkpoint_path=sys.argv[1])\n'
                'start_factors=lambda *a:[]\nfile_sha256=lambda p:"synthetic-checksum"\n'
                'class RolloutLogWriter:\n'
                '    def __init__(self,path,header): print(json.dumps(header))\n'
                'def main():\n'
                '    assert sys.argv[-1].endswith("eval/toy_blocks_all_yaw360_eval.py")\n'
                '    RolloutLogWriter("ignored",{"checkpoint":args_cli.policy_checkpoint_path})\n'
                '    cp=Path(args_cli.policy_checkpoint_path)\n'
                '    (cp/"config.json").write_text("changed")\n'
                '    (cp/"model.safetensors").write_text("changed")\n'
            )
            result = subprocess.run(
                [sys.executable, str(root / "scripts/rollout_all_yaw360.py"), str(model)],
                text=True, capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((model / "config.json").read_text(), "{}")
            self.assertEqual((model / "model.safetensors").read_text(), "synthetic model")
            public_header = json.loads(result.stdout)
            self.assertEqual(public_header["checkpoint"], "local-checkpoint-copy")
            self.assertFalse(public_header["official_leaderboard"])
