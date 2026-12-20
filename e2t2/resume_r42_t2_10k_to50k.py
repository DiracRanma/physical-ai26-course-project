"""LeRobot ACT training, audited new Transformers and verified expert fragments."""
import os
# E2t2: identical to R42's script except the number of full demonstrations (86 -> 102: + t2 recovery 16).
# E2T2_SMOKE=1 is only for the local dry run (tiny dataset, a few steps); the VM run never sets it.
SMOKE=os.environ.get('E2T2_SMOKE')=='1'
N_FULL=int(os.environ['E2T2_SMOKE_EPISODES']) if SMOKE else 102
ANCHOR=os.environ['E2T2_SMOKE_ANCHOR'] if SMOKE else '010000'
from pathlib import Path
import importlib,hashlib,json,sys
import av,numpy as np,torch
from torch.utils.data import Dataset
T=importlib.import_module('lerobot.scripts.lerobot_train')
md,mp=T.make_dataset,T.make_policy
home=Path(__file__).resolve().parent; vm=home.parent
root=vm/'green-placement-train/data'
keys=('observation.state','observation.images.front','observation.images.wrist','action','action_is_pad','task')
class Combined(Dataset):
 def __init__(self,normal,horizon):
  super().__init__()
  self.base=normal;self.meta=normal.meta;self.episodes=normal.episodes
  self.h=horizon;self.clips=[];self.ends=[]
  p=home/'expert_manifest.json';src=[]
  self.task=self.meta.tasks.index[0]
  for d in sorted(root.glob('*/clip-00-green_block')):
   meta=json.load(open(d/'result.json'))
   if not meta['accepted']:continue
   a=np.load(d/'expert.npz');s=a['state'];u=a['action'];t=a['ticks'].copy()
   n=len(u);assert s.shape==(n,9) and u.shape==(n,8) and np.isfinite(s).all() and np.isfinite(u).all()
   assert (np.diff(t)==1).all() and meta['stop']=='green_settled_in_box' and meta['stages']==['raise','carry','lower','release']
   assert meta['final_xyz'][2]>0 and meta['final_xyz'][2]<.11
   sizes={}
   for view in ('front','wrist'):
    with av.open(str(d/(view+'.mp4'))) as f:
     v=f.streams.video[0]
     assert (v.height,v.width)==(480,640) and v.average_rate==60
     nf=sum(1 for _ in f.decode(video=0))
    assert nf==n
   for name in ['result.json','expert.npz','front.mp4','wrist.mp4']:
    with (d/name).open('rb') as f: sizes[name]=hashlib.file_digest(f,'sha256').hexdigest()
   self.clips.append((d,s,u));self.ends.append(n+(self.ends[-1] if self.ends else 0))
   src.append(dict(name=d.parent.name,frames=n,source='successful teacher takeover on separate train scene',sha256=sizes))
  assert len(self.clips)==3 and self.ends[-1]==674,src
  self.num_frames=len(self.base)+self.ends[-1]
  self.num_episodes=self.base.num_episodes+len(self.clips)
  p.write_text(json.dumps(dict(clips=src,total_frames=self.num_frames,total_episodes=self.num_episodes,horizon=horizon,raw_data_kept_private=True),indent=2))
 def __len__(self):return self.num_frames
 def __getitem__(self,i):
  if i<len(self.base):
   x=self.base[i]; return {k:x[k] for k in keys}
  j=i-len(self.base)
  e=int(np.searchsorted(self.ends,j,side='right'));l=j-(self.ends[e-1] if e else 0)
  d,s,u=self.clips[e];act_ids=np.arange(l,l+self.h)
  result={'observation.state':torch.from_numpy(s[l]),'action':torch.from_numpy(u[np.minimum(act_ids,len(u)-1)]),'action_is_pad':torch.from_numpy(act_ids>=len(u)),'task':self.task}
  for c in ('front','wrist'):
   with av.open(str(d/(c+'.mp4'))) as f:
    im=next(x.to_ndarray(format='rgb24') for k,x in enumerate(f.decode(video=0)) if k==l)
   result['observation.images.'+c]=torch.from_numpy(im.copy()).permute(2,0,1).float()/255
  return result
def dataset(cfg,*a,**kw):
 assert (cfg.seed,cfg.batch_size,cfg.steps,cfg.resume)==(42,16,int(os.environ['E2T2_SMOKE_STEPS']) if SMOKE else 50000,True)
 n=md(cfg,*a,**kw)
 assert (n.num_episodes,n.meta.fps)==(N_FULL,60) and cfg.policy.chunk_size==120
 assert not hasattr(cfg.policy,'drop_n_last_frames')
 p=Combined(n,cfg.policy.chunk_size)
 for i in (0,len(n)-1,len(n),len(p)-1):
  w=p[i]
  assert tuple(w['action'].shape)==(120,8) and w['action_is_pad'].shape==(120,) and tuple(w['observation.state'].shape)==(9,)
  assert all(tuple(w['observation.images.'+c].shape)==(3,480,640) for c in ('wrist','front'))
 assert not bool(p[len(n)]['action_is_pad'][0]) and int(p[len(p)-1]['action_is_pad'].sum())==119
 print('R42_DATA_AUDIT_OK',N_FULL,'full + 3 verified fragments',p.num_frames,flush=True)
 return p
def policy(cfg,*a,**kw):
 assert (cfg.n_obs_steps,cfg.n_decoder_layers,cfg.n_encoder_layers,cfg.n_vae_encoder_layers,cfg.dim_model,cfg.n_heads,cfg.dim_feedforward)==(1,2,4,4,512,8,3200)
 assert (cfg.chunk_size,cfg.n_action_steps,cfg.kl_weight,cfg.optimizer_lr,cfg.optimizer_lr_backbone)==(120,30,10.,1e-4,1e-5)
 assert cfg.pretrained_path is not None and Path(cfg.pretrained_path).parent.name==ANCHOR and '--resume=true' in sys.argv
 m=mp(cfg,*a,**kw)
 n=sum(x.numel() for x in m.parameters() if x.requires_grad)
 assert n==56997384 and len(m.model.decoder.layers)==2
 print('R42_TWO_LAYERS_VERIFIED trainable=',n,'KL=',cfg.kl_weight,flush=True)
 return m
resume_loader=T.load_training_state
def audited_resume(checkpoint_dir,optimizer,scheduler):
 assert Path(checkpoint_dir).name==ANCHOR
 before=[g['lr'] for g in optimizer.param_groups]
 step,opt,sch=resume_loader(checkpoint_dir,optimizer,scheduler)
 assert step==int(ANCHOR) and len(opt.state)>0 and before==[g['lr'] for g in opt.param_groups]
 print('R42_RESUME_VERIFIED step='+str(int(ANCHOR))+' AdamW state loaded, learning rates unchanged',before,flush=True)
 return step,opt,sch
T.load_training_state=audited_resume
T.make_dataset=dataset;T.make_policy=policy
T.main()

