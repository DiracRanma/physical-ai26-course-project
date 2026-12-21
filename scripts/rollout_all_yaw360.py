"""Use the existing rollout entry point without editing it or the checkpoint."""
import importlib.util
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import traceback

def main():
    if "-h" in sys.argv[1:] or "--help" in sys.argv[1:]:
        print(
            "Usage: python scripts/rollout_all_yaw360.py "
            "--policy_type=lerobot-act --policy_checkpoint_path=PATH [rollout options]\n"
            "Fixed task: independent three-object 360-degree yaw stress test "
            "(not the official leaderboard).\n"
            "See docs/toy-blocks-yaw360.md for the complete command and prerequisites."
        )
        return
    root=Path(__file__).resolve().parents[1]
    if any(x=="--task" or x.startswith("--task=") for x in sys.argv[1:]):
        raise SystemExit("This launcher always runs the independent AllYaw360 task.")
    sys.argv.append("--task="+str(root/"eval/toy_blocks_all_yaw360_eval.py"))
    runner_path=root/"scripts/rollout.py"
    sys.path[:0]=[str(runner_path.parent),str(root/"eval")]
    spec=importlib.util.spec_from_file_location("_yaw360_rollout",runner_path)
    runner=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=runner
    spec.loader.exec_module(runner)

    from toy_blocks_yaw_geometry import NAMES
    before=runner.start_factors
    def factors(scene,cfg,ids):
        ids=list(ids)
        rows=before(scene,cfg,ids)
        for slot,row in zip(ids,rows):
            row["object_quaternion_wxyz"]={n:scene[n].data.root_quat_w[slot].tolist() for n in NAMES}
            measured={}
            for n in NAMES:
                q=scene[n].data.root_quat_w[slot]
                q0=scene[n].data.default_root_state[slot,3:7]
                w,x,y,z=q.tolist();a,b,c,d=q0.tolist()
                # q*conjugate(q0) is the relative world-frame rotation.
                dw=w*a+x*b+y*c+z*d
                dz=-w*d-x*c+y*b+z*a
                measured[n]=(math.degrees(2*math.atan2(dz,dw))+180)%360-180
            row["object_world_yaw_offset_deg"]=measured
        return rows
    runner.start_factors=factors
    source=Path(runner.args_cli.policy_checkpoint_path).expanduser().resolve()
    if not (source/"config.json").is_file():
        raise ValueError("Pass --policy_checkpoint_path pointing to a local pretrained_model directory")
    prev=runner.RolloutLogWriter
    class Writer(prev):
        def __init__(self,path,header):
            weights = source / "model.safetensors"
            super().__init__(path,{**header,"checkpoint":"local-checkpoint-copy",
                "checkpoint_model_sha256":runner.file_sha256(weights) if weights.is_file() else None,
                "official_leaderboard":False,
                "official_eval_sha256":runner.file_sha256(root/"eval/toy_blocks_collection_eval.py"),
                "angle_range_deg":[-180,180],"minimum_projected_outline_gap_m":0.002})
    runner.RolloutLogWriter=Writer
    with tempfile.TemporaryDirectory(prefix="yaw360-ckpt-") as td:
        shadow=Path(td)
        # The runner may rewrite compatibility fields. A private deep copy
        # prevents writes to the input checkpoint or linked artifacts.
        shutil.copytree(source, shadow, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".*"))
        runner.args_cli.policy_checkpoint_path=str(shadow)
        runner.main()

if __name__=="__main__":
    try:main()
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
