"""Controlled experimental one-env rollout: public scorer, separate staged ACT experts.

Explicitly not the course's stock policy artifact. Requires a checkpoint/report
pair for each trained stage and does not silently reuse a whole-task checkpoint.
"""
import json
import os
from pathlib import Path

from toy_blocks_stage_router import ORDER, StageRouter, Phase


def expert_specs(path):
    obj=json.loads(Path(path).read_text())
    if set(obj)!=set(ORDER):
        raise ValueError("Provide one expert checkpoint and training report for each block.")
    checkpoints={}
    for name,item in obj.items():
        checkpoint=Path(item["checkpoint"]).resolve(strict=True)
        report=json.loads(Path(item["stage_report"]).read_text())
        if report.get("stage")!=name or report.get("episodes")!=13:
            raise ValueError(f"Mismatched expert metadata for {name}")
        if not (checkpoint/"model.safetensors").is_file() or not (checkpoint/"config.json").is_file():
            raise ValueError(f"Incomplete ACT checkpoint for {name}")
        config=json.loads((checkpoint/"config.json").read_text())
        if config.get("type")!="act":
            raise ValueError(f"{name} is not an ACT checkpoint")
        checkpoints[name]=str(checkpoint)
    if len(set(checkpoints.values()))!=3:
        raise ValueError("Three distinct trained experts required.")
    return checkpoints


def main():
    # Fail before importing AppLauncher if the three checkpoints aren't ready.
    checkpoints=expert_specs(os.environ["PHYAI_STAGE_EXPERTS"])
    import torch
    from toy_blocks_rgb_evidence import CameraJointObserver, JointSlewLimiter
    import rollout_recorded_joint_trace as recorded

    base_policy=recorded.LeRobotSyncPolicy
    if recorded.args_cli.num_envs!=1:
        raise ValueError("The experimental staged evaluator requires --num_envs=1")

    class StagedPolicy:
        def __init__(self,*,policy_type,pretrained_name_or_path,camera_infos,actions_per_chunk,device,
                     debug_policy_shapes):
            del pretrained_name_or_path
            if policy_type!="act" or set(camera_infos)!={"front","wrist"}:
                raise ValueError("Expected ACT and the two standard cameras")
            self.policies={n:base_policy(policy_type=policy_type,pretrained_name_or_path=ckpt,
                camera_infos=camera_infos,actions_per_chunk=actions_per_chunk,device=device,
                debug_policy_shapes=debug_policy_shapes) for n,ckpt in checkpoints.items()}
            self.router=StageRouter()
            self.observer=CameraJointObserver()
            # Optional, intentionally off unless documented limits are supplied.
            limits=os.environ.get("PHYAI_STAGE_MAX_STEP_RAD")
            self.shaper=JointSlewLimiter(json.loads(limits)) if limits else None
            self.reset()

        def reset(self):
            self.router.reset()
            self.observer.reset()
            self.t=0
            if self.shaper:
                self.shaper.reset()
            for actor in self.policies.values():
                actor.reset()

        def get_action(self,obs):
            state=obs["joint_pos"][0,:9].detach().cpu()
            hold_gripper=1. if float(state[-2:].sum())>=.061 or self.router.phase==Phase.VERIFY else -1.
            hold=torch.cat((state[:7],state.new_tensor([hold_gripper]))).float()
            self.t+=1
            # Let both standard camera sensors refresh after reset. This is
            # part of this prototype, not an edit to the official evaluator.
            if self.t<=8 or self.router.target is None:
                return hold.unsqueeze(0)
            target=self.router.target
            evidence=self.observer(obs["front"][0].cpu().numpy(),obs["wrist"][0].cpu().numpy(),state.numpy(),target)
            before=(target,self.router.phase)
            route=self.router.update(evidence)
            if route.reason and (route.object_name,route.phase)!=before:
                print(f"[staged] step={self.t} {before} -> {(route.object_name,route.phase)}: {route.reason}",flush=True)
            if route.reset_expert and route.object_name is not None:
                self.policies[route.object_name].reset()
            raw=self.policies[route.object_name].get_action(obs)[0].cpu().clone() if route.action_allowed else hold
            if route.phase==Phase.VERIFY:
                # Let the *same* expert retreat, but never reclose during handoff.
                raw[-1]=1.
            if self.shaper:
                raw=torch.from_numpy(self.shaper.apply(raw.numpy(),state[:7].numpy()))
            return raw.unsqueeze(0)

    recorded.LeRobotSyncPolicy=StagedPolicy
    recorded.main()


if __name__=="__main__":
    main()
