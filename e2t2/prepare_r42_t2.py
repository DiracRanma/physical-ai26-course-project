"""E2t2: R42's prepare_r42.py with t2 recovery added as two more full-demonstration sources.

Same audit per source as R42 (sha256 of every file in the source's manifest, episode count, fps 60, frame
count, contiguous frame_index, finite action / state), same feature check, same aggregate_datasets merge and
same load check. Sources, in this order: base62 (62), light24 (24) as in R42, then t2trial (1), t2part1 (15).
Normalization is recomputed by aggregate_datasets over all full demonstrations, as in R42 (86 -> 102).

  python prepare_r42_t2.py              VM run: sources/{base62,light24,t2trial,t2part1} -> lighting86-t2recovery16-verified
  E2T2_SMOKE=1 python prepare_r42_t2.py local dry run: sources/t2trial only -> smoke-verified
"""
from pathlib import Path
import hashlib,json,os,sys
import numpy as np
import pyarrow.parquet as pq
from lerobot.datasets.aggregate import aggregate_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset
home=Path(__file__).resolve().parent
SMOKE=os.environ.get('E2T2_SMOKE')=='1'
SOURCES=[('t2trial',1,'t2trial-expected.sha256')] if SMOKE else [
 ('base62',62,'base62-expected.sha256'),('light24',24,'light24-expected.sha256'),
 ('t2trial',1,'t2trial-expected.sha256'),('t2part1',15,'t2part1-expected.sha256')]
REPO='local/smoke' if SMOKE else 'local/r42-lighting86-t2recovery16'
OUT=home/('smoke-verified' if SMOKE else 'lighting86-t2recovery16-verified')
entries=[]
def audit(src,expected,manifest):
 lines=(home/manifest).read_text().splitlines()
 for l in lines:
  sha,p=l.split(maxsplit=1)
  with (src/p).open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==sha,(src,p,'checksum')
 info=json.load(open(src/'meta/info.json'));assert (info['total_episodes'],info['fps'])==(expected,60)
 rows=pq.read_table(src/'data',columns=['episode_index','frame_index','action','observation.state']).to_pandas()
 assert len(rows)==info['total_frames']
 assert len(rows.groupby('episode_index'))==expected
 for i,r in rows.groupby('episode_index',sort=True):
  assert np.array_equal(r['frame_index'].to_numpy(),np.arange(len(r))), (i,src)
  assert np.isfinite(np.stack(r.action)).all() and np.isfinite(np.stack(r['observation.state'])).all()
 entries.append(dict(episodes=expected,frames=len(rows),sha256_manifest=manifest,source=src.name))
 return info
infos=[audit(home/'sources'/n,e,m) for n,e,m in SOURCES]
assert all(i['features']==infos[0]['features'] for i in infos)
assert not OUT.exists()
aggregate_datasets(['local/'+n for n,_,_ in SOURCES],REPO,roots=[home/'sources'/n for n,_,_ in SOURCES],aggr_root=OUT)
ds=LeRobotDataset(REPO,root=OUT,video_backend='pyav')
n_eps=sum(e for _,e,_ in SOURCES); n_frames=sum(i['total_frames'] for i in infos)
assert (ds.num_episodes,ds.meta.fps)==(n_eps,60) and ds.num_frames==n_frames
starts=np.cumsum([0]+[i['total_frames'] for i in infos])
for i in sorted({0,int(starts[1]) if len(starts)>2 else 0,*[int(s) for s in starts[:-1]],ds.num_frames-1}):
 x=ds[i]
 assert x['observation.state'].shape==(9,) and x['action'].shape==(8,)
 assert all(x['observation.images.'+c].shape==(3,480,640) for c in ('front','wrist'))
# t2 starts with the fingers shut (empty close before recording): it must be in the merged data, not dropped
t2=[k for k,(n,_,_) in enumerate(SOURCES) if n.startswith('t2')]
first_w=[float(ds[int(starts[k])]['observation.state'][7:9].sum())*1000 for k in t2]
assert all(w<5 for w in first_w),first_w
manifest=dict(full_demos=entries,total_normal_episodes=n_eps,total_normal_frames=ds.num_frames,
 t2_first_frame_opening_mm=first_w,
 normalization='actual statistics of all full demonstrations (R42: Lighting86; E2t2: Lighting86 + t2 recovery 16); optional extra expert clips do not change normalization')
(home/'data_manifest.json').write_text(json.dumps(manifest,indent=2))
print('R42_T2_DATA_READY',ds.num_episodes,ds.num_frames,'t2 first-frame opening mm',[round(w,2) for w in first_w],flush=True)
