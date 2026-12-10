import av, collections, json, sys
import pyarrow.parquet as pq
from pathlib import Path
p=Path(sys.argv[1]); attempts=list(map(json.loads,open(sys.argv[2])))
meta=json.loads((p/"meta/info.json").read_text())
datafiles=sorted((p/"data").rglob("*.parquet"))
counts=collections.Counter()
for f in datafiles:
 counts.update(pq.read_table(f,columns=["episode_index"]).column("episode_index").to_pylist())
lengths={}
for f in sorted((p/"meta/episodes").rglob("*.parquet")):
 lengths.update((j["episode_index"],j["length"]) for j in pq.read_table(f,columns=["episode_index","length"]).to_pylist())
cams={}
for f in sorted((p/"videos").rglob("*.mp4")):
 with av.open(str(f)) as c:
    s=c.streams.video[0]; key=f.relative_to(p/"videos").parts[0]
    fmt=(s.width,s.height,float(s.average_rate))
    if key not in cams:
      cams[key]={"width":fmt[0],"height":fmt[1],"fps":fmt[2],"frames":0}
    assert fmt==(cams[key]["width"],cams[key]["height"],cams[key]["fps"])
    cams[key]["frames"]+=sum(1 for _ in c.decode(s))
passed=[r for r in attempts if r["success"] and all(j["in_box"] for j in r["final"].values())]
inputs=set(pq.ParquetFile(datafiles[0]).schema_arrow.names)
ids=sorted(r["saved_episode_index"] for r in passed)
expected={"observation.images.front","observation.images.wrist"}
verified=(len(passed)==len(counts)==meta["total_episodes"]>0 and ids==sorted(counts) and dict(counts)==lengths
          and meta["total_frames"]==sum(counts.values()) and {"action","observation.state"}<=inputs
          and set(cams)==expected and all((v["width"],v["height"],v["fps"],v["frames"])==
                                             (640,480,60.,meta["total_frames"]) for v in cams.values()))
print(json.dumps(dict(verified=verified,attempts=len(attempts),total_episodes=meta["total_episodes"],
                      total_frames=meta["total_frames"],episode_frames=dict(counts),videos=cams),indent=2))
