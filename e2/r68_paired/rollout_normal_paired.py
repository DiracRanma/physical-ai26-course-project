"""Run the official Toy Blocks task with the read-only trace (NORMAL_PAIRED, YAW-FG amendment 3).

Copy it to scripts/ of the experiment/bounded-yaw25-20261222 checkout (49ffa904), next to rollout_yaw25_hard.py,
whose read-only trace it reuses unchanged. The evaluation file is the official eval/toy_blocks_collection_eval.py
(its reset, distributions and success are not touched); there is no yaw change and no green sign.
Added to the runner's options:
  --trace_every=N   read-only trace every N control steps (default 3; 0 = off), one compressed file per episode,
                    <diagnostics dir>/episode-NN/trace-3step.npz (needs --toy_blocks_diagnostics_dir)
Recorded in each episode's start factors (read only): the blocks' quaternions and measured yaw relative to their
default orientation, so the starts of two models can be compared as in YAW25_EVAL.
"""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import traceback

from rollout_yaw25_hard import TRACE_FIELDS, TRACE_FILE, add_trace, take_option

VARIANT = "official_normal_paired"


def main():
    if any(x in ("-h", "--help") for x in sys.argv[1:]):
        print("Official Toy Blocks task with the read-only trace (NORMAL_PAIRED).")
        print("Usage: python scripts/rollout_normal_paired.py --device=cuda --enable_cameras --headless")
        print("  --policy_type=lerobot-act --policy_checkpoint_path=/path/to/pretrained_model")
        print("  [--seed=42] [--num_envs=4] [--eval_rounds=4] [--toy_blocks_diagnostics_dir=PATH] [--trace_every=3]")
        print("Fixed: 60 Hz, 60 s, one-step ACT inference, temporal ensemble 0.01.")
        return
    root = Path(__file__).resolve().parents[1]
    if any(x == "--task" or x.startswith("--task=") for x in sys.argv[1:]):
        raise SystemExit("This launcher always runs the official task (eval/toy_blocks_collection_eval.py).")
    if any(x == "--green_sign" or x.startswith("--green_sign=") for x in sys.argv[1:]):
        raise SystemExit("--green_sign belongs to rollout_yaw25_hard.py; the official task has no green sign.")
    if "YAW25_HARD_GREEN_SIGN" in os.environ:
        del os.environ["YAW25_HARD_GREEN_SIGN"]
    every = take_option("--trace_every", lambda v: int(v))
    every = 3 if every is None else every
    if every < 0:
        raise SystemExit("--trace_every must be >= 0")
    for opt, value in (("--eval_rounds", "12"), ("--episode_length_s", "60"), ("--step_hz", "60"), ("--policy_action_horizon", "1")):
        if not any(x == opt or x.startswith(opt + "=") for x in sys.argv[1:]):
            sys.argv.append(opt + "=" + value)
    task = root / "eval/toy_blocks_collection_eval.py"
    sys.argv.append("--task=" + str(task))
    runner_path = root / "scripts/rollout_yaw25_runner.py"
    sys.path[:0] = [str(runner_path.parent), str(root / "eval")]
    spec = importlib.util.spec_from_file_location("_yaw25_rollout", runner_path)
    runner = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = runner
    spec.loader.exec_module(runner)

    from toy_blocks_yaw_geometry import NAMES
    from toy_blocks_yaw25_geometry import relative_world_yaw_deg
    if every and not runner.args_cli.toy_blocks_diagnostics_dir:
        raise SystemExit("--trace_every needs --toy_blocks_diagnostics_dir (or pass --trace_every=0)")
    if every:
        add_trace(runner, every, NAMES)
    before = runner.start_factors

    def factors(scene, cfg, ids):
        ids = list(ids)
        rows = before(scene, cfg, ids)
        for slot, row in zip(ids, rows):
            row["object_quaternion_wxyz"] = {n: scene[n].data.root_quat_w[slot].tolist() for n in NAMES}
            row["object_world_yaw_offset_deg"] = {n: relative_world_yaw_deg(scene[n].data.root_quat_w[slot].tolist(),
                                                                            scene[n].data.default_root_state[slot, 3:7].tolist()) for n in NAMES}
        return rows
    runner.start_factors = factors
    source = Path(runner.args_cli.policy_checkpoint_path).expanduser().resolve()
    if not (source / "config.json").is_file():
        raise ValueError("Pass --policy_checkpoint_path pointing to a local pretrained_model directory")
    cfg = json.loads((source / "config.json").read_text())
    if cfg.get("type") != "act" or abs(float(cfg.get("temporal_ensemble_coeff") or 0) - 0.01) > 1e-8:
        raise ValueError("Expected ACT checkpoint with temporal ensemble coefficient 0.01")
    if runner.args_cli.policy_action_horizon != 1 or runner.args_cli.step_hz != 60 or runner.args_cli.episode_length_s != 60 or runner.args_cli.eval_rounds <= 0:
        raise ValueError("Use one-step inference, 60 Hz, 60 seconds, and positive eval_rounds")
    prev = runner.RolloutLogWriter

    class Writer(prev):
        def __init__(self, path, header):
            super().__init__(path, {**header, "checkpoint": str(source), "official_leaderboard": False,
                                    "official_eval_sha256": runner.file_sha256(root / "eval/toy_blocks_collection_eval.py"),
                                    "task_variant": VARIANT,
                                    "trace": {"every_steps": every, "file": TRACE_FILE if every else None,
                                              "fields": list(TRACE_FIELDS) if every else []}})
    runner.RolloutLogWriter = Writer
    with tempfile.TemporaryDirectory(prefix="normal-ckpt-") as td:
        shadow = Path(td)
        for f in source.iterdir():
            if f.name == "config.json":
                (shadow / f.name).write_bytes(f.read_bytes())
            elif f.name.startswith("."):
                continue
            else:
                (shadow / f.name).symlink_to(f)
        runner.args_cli.policy_checkpoint_path = str(shadow)
        runner.main()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
