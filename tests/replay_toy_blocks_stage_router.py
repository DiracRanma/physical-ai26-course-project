"""Replay captured three-block logs through the router using offline oracle signals.

This validates sequence transitions and timing against recorded behavior. It is
not a new policy rollout, and must not be counted as a public score; real
inference requires visual/joint evidence without simulator positions.
"""
import argparse
import json
import math
from pathlib import Path

from scripts.toy_blocks_stage_router import Evidence, ORDER, StageRouter


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def replay(folder):
    rows=read_jsonl(folder/"steps.jsonl")
    truth=json.loads((folder/"summary.json").read_text())
    start=rows[0]["blocks"]
    # The recorded teacher approaches before closing; allow at least one full
    # nominal approach/close/lift interval before declaring a missed grasp.
    router=StageRouter(grasp_limit=630)
    events=[]
    ever_held={name:False for name in ORDER}
    for row in rows:
        n=router.target
        if n is None:
            break
        current=row["blocks"][n]
        xyz=current["world_m"]
        closed=row.get("gripper",1.)<0
        near=math.dist(row["hand_pos_w"],xyz)<.16 if "hand_pos_w" in row else False
        raised=xyz[2]-start[n]["world_m"][2]>.05
        if closed and near and raised:
            ever_held[n]=True
        held=closed and near and ever_held[n]
        old=(router.target,router.phase.value)
        route=router.update(Evidence(n,xy_m=tuple(xyz[:2]),yaw_rad=0.0,confidence=1.0,
                                     held=held,gripper_closed=closed,in_box=current["in_box"]))
        if old!=(route.object_name,route.phase.value) or route.reset_expert:
            events.append(dict(sim_step=row["step"],before=old,after=(route.object_name,route.phase.value),reason=route.reason))
    assert (router.target is None)==truth["success"],(folder,router.target,events)
    if not truth["success"]:
        assert router.target==next(n for n in ORDER if truth["failed_before_transport"].startswith(n)),(folder,router.target)
    return dict(recorded_scene=folder.name,original_demo_passed=truth["success"],router_completed=router.target is None,
                stopped_target=router.target,events=events)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("archive",type=Path)
    ap.add_argument("result",type=Path)
    args=ap.parse_args()
    root=args.archive
    cases=[root/"three-block-pilot"/"full-pilot"]
    for n in (1,2):
        p=root/f"batch{n}-artifacts"/"phyai-green-20261210"/f"batch{n}"
        cases.extend(sorted(i.parent for i in p.glob("*/summary.json")))
    results=[replay(p) for p in cases]
    assert len(results)==9
    assert sum(x["router_completed"] for x in results)==8
    with args.result.open("x") as f:
        json.dump(dict(method="offline replay with oracle observations, not a policy rollout or course score",cases=results),f,indent=2)
        f.write("\n")
    print("ORACLE_REPLAY_VERIFIED",len(results),sum(r["router_completed"] for r in results))


if __name__=="__main__":
    main()
