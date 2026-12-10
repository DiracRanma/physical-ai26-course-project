"""Offline stage index; does not change the LeRobot data or the grader.

Requires duckdb at analysis time. Prepares stage boundaries solely from
recorded actions, then separately audits them against recorded object Z.
Never feed object_position.* or inferred stage labels into default ACT inference.
"""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path

import duckdb

BLOCKS=("green_block","blue_block","red_block")
parser=argparse.ArgumentParser()
parser.add_argument("root", type=Path)
parser.add_argument("output", type=Path)
args=parser.parse_args()
info_path=args.root/"meta/info.json"
info=json.loads(info_path.read_text())
assert info["fps"]==60
fields=[f'"object_position.{n}"' for n in BLOCKS]
query=f"""SELECT episode_index, frame_index, action, "observation.state", {", ".join(fields)}
   FROM read_parquet(?) ORDER BY episode_index, frame_index"""
records=collections.defaultdict(list)
for ep,fr,a,q,*p in duckdb.connect().execute(query,[str(args.root/"data/chunk-*/*.parquet")]).fetchall():
    records[ep].append((fr,a,q,p))
assert len(records)==info["total_episodes"]
episodes=[]
for ep,rows in sorted(records.items()):
    assert [r[0] for r in rows]==list(range(len(rows)))
    sign=[-1 if r[1][7]<0 else 1 for r in rows]
    edges=[(i,g) for i,g in enumerate(sign) if i==0 or g!=sign[i-1]]
    assert [g for _,g in edges]==[1,-1,1,-1,1,-1,1],(ep,edges)
    initial_arm=rows[0][1][:7]
    first_motion=next((i for i,r in enumerate(rows) if math.dist(initial_arm,r[1][:7])>0.02),None)
    assert first_motion is not None
    segments=[]
    start=0
    for j,name in enumerate(BLOCKS):
        close,release=edges[2*j+1][0],edges[2*j+2][0]
        end=release+30 if j<2 else len(rows)
        assert start<close<release<end<=len(rows)
        z0=[obj[2] for obj in rows[start][3]]
        peaks=[max(r[3][k][2]-z0[k] for r in rows[close:release]) for k in range(3)]
        observed=BLOCKS[max(range(3),key=peaks.__getitem__)]
        consistent=observed==name and peaks[j]>=.05
        segments.append(dict(object=name,start_frame=start,close_frame=close,release_frame=release,
                             end_frame_exclusive=end,first_frame_xy_m=rows[start][3][j][:2],
                             observed_main_lift_object=observed,peak_lift_m=peaks[j],lift_audit=consistent))
        start=end
    assert all(seg["lift_audit"] for seg in segments),(ep,segments)
    episodes.append(dict(episode_index=ep,frame_count=len(rows),arm_motion_threshold_frame=first_motion,
                         provenance="aligned-original" if ep<6 else "two-view-new",stages=segments))
result=dict(dataset=args.root.name,fps=info["fps"],info_sha256=hashlib.sha256(info_path.read_bytes()).hexdigest(),
            label_method="three close/open transitions, checked against the lifted object's recorded Z",
            intended_use="supervision and analysis only; original ACT inference inputs unchanged",
            episodes=episodes)
with args.output.open("x") as f:
    json.dump(result,f,indent=2)
    f.write("\n")
for cohort in ("aligned-original","two-view-new"):
    subset=[r for r in episodes if r["provenance"]==cohort]
    print(cohort,len(subset),"motion", [e["arm_motion_threshold_frame"] for e in subset],
          "green close", sorted({e["stages"][0]["close_frame"] for e in subset}),
          "stages",sum(len(e["stages"]) for e in subset))
print("VERIFIED",len(episodes),sum(len(e["stages"]) for e in episodes),args.output)
