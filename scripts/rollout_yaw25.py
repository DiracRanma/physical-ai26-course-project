"""Use the existing rollout entry point without editing it or the checkpoint."""
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import traceback

def main():
    if any(x in ("-h", "--help") for x in sys.argv[1:]):
        print("Toy Blocks independent bounded yaw evaluation (-25 to +25 degrees).")
        print("Usage: python scripts/rollout_yaw25.py --device=cuda --enable_cameras --headless")
        print("  --policy_type=lerobot-act --policy_checkpoint_path=/path/to/pretrained_model")
        print("  [--seed=42] [--num_envs=4] [--eval_rounds=12] [--toy_blocks_diagnostics_dir=PATH]")
        print("Fixed: 60 Hz, 60 s, one-step ACT inference, temporal ensemble 0.01.")
        return
    root=Path(__file__).resolve().parents[1]
    if any(x=="--task" or x.startswith("--task=") for x in sys.argv[1:]):
        raise SystemExit("This launcher always runs the independent Yaw25 task.")
    for opt,value in (("--eval_rounds","12"),("--episode_length_s","60"),("--step_hz","60"),("--policy_action_horizon","1")):
        if not any(x==opt or x.startswith(opt+"=") for x in sys.argv[1:]):
            sys.argv.append(opt+"="+value)
    sys.argv.append("--task="+str(root/"eval/toy_blocks_yaw25_eval.py"))
    runner_path=root/"scripts/rollout_yaw25_runner.py"
    sys.path[:0]=[str(runner_path.parent),str(root/"eval")]
    spec=importlib.util.spec_from_file_location("_yaw25_rollout",runner_path)
    runner=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=runner
    spec.loader.exec_module(runner)

    from toy_blocks_yaw_geometry import NAMES, world_xy, separated
    from toy_blocks_yaw25_geometry import relative_world_yaw_deg, YAW_LIMIT_DEG
    import itertools
    before=runner.start_factors
    def factors(scene,cfg,ids):
        ids=list(ids)
        rows=before(scene,cfg,ids)
        for slot,row in zip(ids,rows):
            row["object_quaternion_wxyz"]={n:scene[n].data.root_quat_w[slot].tolist() for n in NAMES}
            measured={}
            for n in NAMES:
                q=scene[n].data.root_quat_w[slot].tolist()
                q0=scene[n].data.default_root_state[slot,3:7].tolist()
                measured[n]=relative_world_yaw_deg(q,q0)
            row["object_world_yaw_offset_deg"]=measured
            info=scene._yaw25_info[slot]
            row["yaw25_reset"]=dict(info)
            centers={n:scene[n].data.root_pos_w[slot].tolist() for n in NAMES}
            polys={n:world_xy(scene._yaw25_outlines[n],centers[n],math.radians(measured[n])) for n in NAMES}
            if any(abs(a)>YAW_LIMIT_DEG+1e-3 for a in measured.values()):
                raise RuntimeError(f"Reset yaw outside ±25 degrees: slot {slot} {measured}")
            if any(not separated(polys[a],polys[b],info["projected_gap_m"]) for a,b in itertools.combinations(NAMES,2)):
                raise RuntimeError(f"Invalid post-reset projected spacing: slot {slot}")
            if any(math.dist(centers[a][:2],centers[b][:2])+1e-5<info["center_clearance_m"] for a,b in itertools.combinations(NAMES,2)):
                raise RuntimeError(f"Invalid post-reset centre spacing: slot {slot}")
        return rows
    runner.start_factors=factors
    source=Path(runner.args_cli.policy_checkpoint_path).expanduser().resolve()
    if not (source/"config.json").is_file():
        raise ValueError("Pass --policy_checkpoint_path pointing to a local pretrained_model directory")
    cfg=json.loads((source/"config.json").read_text())
    if cfg.get("type")!="act" or abs(float(cfg.get("temporal_ensemble_coeff") or 0)-0.01)>1e-8:
        raise ValueError("Expected ACT checkpoint with temporal ensemble coefficient 0.01")
    if runner.args_cli.policy_action_horizon!=1 or runner.args_cli.step_hz!=60 or runner.args_cli.episode_length_s!=60 or runner.args_cli.eval_rounds<=0:
        raise ValueError("Use one-step inference, 60 Hz, 60 seconds, and positive eval_rounds")
    prev=runner.RolloutLogWriter
    class Writer(prev):
        def __init__(self,path,header):
            super().__init__(path,{**header,"checkpoint":str(source),"official_leaderboard":False,
                "official_eval_sha256":runner.file_sha256(root/"eval/toy_blocks_collection_eval.py"),
                "angle_range_deg":[-25,25],"yaw_sampling":"independent_uniform_conditioned_on_geometry","task_variant":"bounded_yaw25","minimum_projected_outline_gap_m":0.002})
    runner.RolloutLogWriter=Writer
    with tempfile.TemporaryDirectory(prefix="yaw25-ckpt-") as td:
        shadow=Path(td)
        for f in source.iterdir():
            if f.name=="config.json": (shadow/f.name).write_bytes(f.read_bytes())
            elif f.name.startswith("."): continue
            else: (shadow/f.name).symlink_to(f)
        runner.args_cli.policy_checkpoint_path=str(shadow)
        runner.main()

if __name__=="__main__":
    try:main()
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)

