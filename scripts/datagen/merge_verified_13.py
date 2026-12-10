import collections
import json
from pathlib import Path
import math
import sys

import av
import pyarrow.parquet as pq
from lerobot.datasets.aggregate import aggregate_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset

root=Path("datasets/glows")
names=["toy-blocks-aligned-seed4203","toy-blocks-two-view-batch1-20261210","toy-blocks-two-view-batch2-20261210"]
expected_episodes=[6,5,2]
merged="toy-blocks-merged-13-20261210"
dest=root/merged
if dest.exists():
    raise FileExistsError(dest)
paths=[root/n for n in names]
infos=[json.loads((p/"meta/info.json").read_text()) for p in paths]
for p,info,n in zip(paths,infos,expected_episodes,strict=True):
    assert info["total_episodes"]==n,p
    assert all(info[k]==infos[0][k] for k in ("features","fps","robot_type","codebase_version")),p
    print("SOURCE",p,n,info["total_frames"],flush=True)
aggregate_datasets(["glows/"+n for n in names],"glows/"+merged,roots=paths,aggr_root=dest)
info=json.loads((dest/"meta/info.json").read_text())
assert info["total_episodes"]==sum(expected_episodes)==13,info
assert info["total_frames"]==sum(i["total_frames"] for i in infos)==32575,info
assert all(info[k]==infos[0][k] for k in ("features","fps","robot_type","codebase_version"))
rows=collections.Counter()
for f in sorted((dest/"data").rglob("*.parquet")):
    t=pq.read_table(f,columns=["episode_index"])
    rows.update(t.column("episode_index").to_pylist())
assert sorted(rows)==list(range(13)),rows
lens={}
for f in sorted((dest/"meta/episodes").rglob("*.parquet")):
    lens.update((j["episode_index"],j["length"]) for j in pq.read_table(f,columns=["episode_index","length"]).to_pylist())
assert lens==dict(rows) and sum(rows.values())==32575
d=LeRobotDataset("glows/"+merged,root=dest,video_backend="pyav",tolerance_s=1e-4)
assert len(d)==32575
picks=[0,14549,14550,27424,27425,32574]
for idx in picks:
    f=d[idx]
    assert list(f["action"].shape)==[8] and list(f["observation.state"].shape)==[9]
    for cam in ("front","wrist"):
        pixels=f["observation.images."+cam]
        assert tuple(pixels.shape)==(3,480,640)
        assert pixels.isfinite().all()
print("MERGE_VERIFIED",len(d),info["total_episodes"],flush=True)
Path(sys.argv[1]).write_text(json.dumps(dict(repo_id="glows/"+merged,episodes=13,frames=32575,
    episode_lengths=dict(sorted(rows.items())),source_episodes=dict(zip(names,expected_episodes)),
    decoded_boundary_frame_indices=picks,format_matches=True),indent=2)+"\n")
