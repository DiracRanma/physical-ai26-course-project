import argparse,hashlib,json,os,pathlib,random,shutil,time,itertools,collections
from fractions import Fraction
from itertools import zip_longest
import numpy as np
import torch
import av
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from safetensors.torch import save_file
import draccus
from torch.utils.data import Dataset,DataLoader
P=pathlib.Path; ROOT=P(__file__).resolve().parent; AB=ROOT.parent/'angle40/sources'
BASE=ROOT.parent/'model'
BASE_SHA='58130242ffed352b3878de13608534fb1e01c1d959ff2730a0e91ff2ae8e075e'
OLD=[AB/'normal62',AB/'lighting24']
SEED=2612230841; C=('green_block','blue_block','red_block'); K=('action','action_is_pad','observation.state','observation.images.front','observation.images.wrist')
def read(p):return json.loads(p.read_text())
def need(x,m):
 if not x:raise RuntimeError(m)
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def cfg():
 opt=read(BASE/'config.json');need(opt.pop('type')=='act','wrong policy');opt.pop('use_peft',None); opt.update(device='cuda',pretrained_backbone_weights=None);c=draccus.decode(ACTConfig,opt)
 need(c.n_action_steps==1 and abs(c.temporal_ensemble_coeff-.01)<1e-8,'inference config changed');return c
PHASES=('retract','align','descend','close','lift')
PHASE_ORDER=('retract','align','align','descend','retract','descend','close','lift')
def convert():
 audit=read(ROOT/'clip-manifest.json'); need(len(audit['clips'])==10,'wrong clip count')
 cache=ROOT/'image-cache';cache.mkdir(exist_ok=True)
 records=[]
 for clip in audit['clips']:
  d=ROOT/'clips'/clip['dir']
  need(all(sha(d/n)==h for n,h in clip['sha256'].items()),'source hash mismatch')
  m=read(d/'result.json'); need(m['accepted'] and m['reason']=='qualified_preclose_lift' and m['proof']['policy_close_sent'] is False and m['label_scope']=='expert_actions_after_takeover_only','invalid intervention')
  need(m['peak_lift_mm']>=35 and m['target_color']==clip['target_color'] and m['expert_first_close_tick']>m['proof']['takeover_tick'],'missing verified lift')
  with np.load(d/'trace.npz',allow_pickle=False) as z:
   t=z['tick']; mask=z['expert_mask']; stages=z['stage']; q=z['joint_state']; a=z['action']
   idx=np.flatnonzero(mask); n=len(mask); start=int(idx[0])
   need(start>0 and np.array_equal(idx,np.arange(start,n)) and np.all(np.diff(t)==1),'noncontiguous expert mask')
   need(t[start]==m['proof']['takeover_tick']==m['proof']['policy_proposed_close_tick'] and len(idx)==m['expert_frames']==clip['expert_frames'],'takeover mismatch')
   need(q.shape==(n,9) and a.shape==(n,8) and np.isfinite(q).all() and np.isfinite(a).all(),'state/action invalid')
   need(set(stages[idx])==set(PHASES) and np.all(stages[:start]=='policy'),'expert stage invalid')
   cidx=C.index(clip['target_color']); block=z['block_xyz'][:,cidx,2]; base=block[0]
   need(len(block)>=20 and np.min(block[-20:]-base)>=.035,'stable lift evidence not reproduced')
   close=int(np.flatnonzero(t==m['expert_first_close_tick'])[0]); need(close>=start and stages[close]=='close' and np.all(a[start:close,7]>=0) and a[close,7]<0,'gripper close occurred before expert aligned')
  for view in ('front','wrist'):
   dest=cache/(clip['dir']+'-'+view+'.npy'); tmp=dest.with_suffix('.partial.npy')
   data=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.uint8,shape=(len(idx),480,640,3))
   count=0
   with av.open(str(d/(view+'.mp4'))) as video:
    st=video.streams.video[0];need((st.width,st.height,float(st.average_rate))==(640,480,60),'video mismatch')
    for i,f in enumerate(video.decode(video=0)):
     need(i<n,'video too long')
     if i>=start:data[i-start]=f.to_ndarray(format='rgb24')
     count=i+1
   need(count==n==m['frames_each_camera'],'video/trace count mismatch')
   data.flush();del data;tmp.replace(dest)
  groups={ph:np.flatnonzero(stages[idx]==ph).tolist() for ph in PHASES}
  need(all(groups.values()),'stage missing')
  records.append(dict(**clip,start=start,end=n-1,frames=n-start,phase_relative_indices=groups,action_horizon=120,mask='prefix excluded; pad only beyond last expert frame',image_files={v:sha(cache/(clip['dir']+'-'+v+'.npy')) for v in ('front','wrist')}))
  print('CLIP_VERIFIED',clip['dir'],n-start,groups.keys(),flush=True)
 need(sum(x['frames'] for x in records)==sum(x['expert_frames'] for x in audit['clips']),'frame count changed')
 write(ROOT/'data-audit.json',dict(clips=records,clip_manifest_sha256=sha(ROOT/'clip-manifest.json'),normal_episodes=86))
 (ROOT/'DATA_READY').touch();print('DAGGER10_DATA_VERIFIED',sum(x['frames'] for x in records),flush=True)
class Clips:
 def __init__(self,audit):
  self.clips=[]
  for c in audit['clips']:
   d=ROOT/'clips'/c['dir']
   need(all(sha(d/n)==h for n,h in c['sha256'].items()),'raw data changed')
   with np.load(d/'trace.npz',allow_pickle=False) as z:
    st=c['start'];q=z['joint_state'][st:].copy();a=z['action'][st:].copy()
   ims={}
   for v,h in c['image_files'].items():
    p=ROOT/'image-cache'/(c['dir']+'-'+v+'.npy');need(sha(p)==h,'image cache changed')
    ims[v]=np.load(p,mmap_mode='r');need(len(q)==len(ims[v])==c['frames'],'cache frame mismatch')
   self.clips.append((q,a,ims))
 def get(self,e,j):
  s,u,ims=self.clips[e]; idx=np.arange(j,j+120); pad=idx>=len(u);need(0<=j<len(u),'expert index out of range')
  x={'observation.state':torch.from_numpy(s[j]),'action':torch.from_numpy(u[np.minimum(idx,len(u)-1)]),'action_is_pad':torch.from_numpy(pad)}
  for v,im in ims.items():x['observation.images.'+v]=torch.from_numpy(im[j].copy()).permute(2,0,1).float()/255.
  return x
class Rows(Dataset):
 def __init__(self,d,rec,p):self.d=d;self.rec=rec;self.p=p.reshape(-1,3)
 def __len__(self):return len(self.p)
 def __getitem__(self,j):
  i,e,idx=map(int,self.p[j])
  if i==2:return self.rec.get(e,idx)
  x=self.d[i][idx];need(int(x['episode_index'])==e,'sample provenance mismatch');return {k:x[k] for k in K}
def prepare():
 need((AB/'SOURCES_READY').exists() and (ROOT/'DATA_READY').exists() and sha(BASE/'model.safetensors')==BASE_SHA,'missing verified sources')
 audit=read(ROOT/'data-audit.json');need(audit['clip_manifest_sha256']==sha(ROOT/'clip-manifest.json'),'manifest changed')
 for root in OLD:
  for l in (root/'SHA256SUMS').read_text().splitlines():
   h,f=l.split(maxsplit=1);need(sha(root/f.strip())==h,'normal data changed '+f)
 datasets=[];indices=[]
 for d,num in zip(OLD,[62,24]):
  info=read(d/'meta/info.json');need(info['total_episodes']==num and info['fps']==60,'dataset count/fps')
  ds=LeRobotDataset(d.name,root=d,video_backend='pyav',tolerance_s=.004,delta_timestamps={'action':[j/60 for j in range(120)]}); ep=np.asarray(ds.hf_dataset['episode_index'])
  if ep.dtype==object:ep=np.asarray([int(x) for x in ep])
  q=[np.flatnonzero(ep==j) for j in range(num)];need(all(len(v) and np.all(np.diff(v)==1) for v in q),'episode indexing')
  datasets.append(ds);indices.append(q)
 rec=Clips(audit);rng=np.random.default_rng(SEED);plan=np.empty((5000,16,3),dtype=np.int32)
 # Exact normal sample sequence from 4-clip arm, including episodes and frame indices.
 prior=ROOT.parent/'preclose-dagger4'
 prev=np.load(prior/'sampling.npy',allow_pickle=False)
 need(prev.shape==(5000,16,3) and sha(prior/'sampling.npy')==read(prior/'run.json')['plan_sha256'],'four-arm sampling mismatch')
 plan[:,:12]=prev[:,:12]
 for step in range(5000):
  for j in range(4):
   e=(step*4+j)%10
   phase=PHASE_ORDER[(step+j*2)%8];ids=audit['clips'][e]['phase_relative_indices'][phase]
   plan[step,12+j]=(2,e,rng.choice(ids))
 need(len({(int(k),int(e)) for k,e,_ in plan[:,:12].reshape(-1,3)})==86,'normal roster not covered')
 need(np.all(np.bincount(plan[:,12:,1].reshape(-1),minlength=10)==2000),'expert rotation unequal')
 p=ROOT/'sampling.npy'
 if not p.exists():np.save(p,plan)
 else:need(np.array_equal(np.load(p),plan),'sampling changed')
 return datasets,rec,plan
def train(smoke):
 need(torch.cuda.is_available(),'GPU unavailable');torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
 random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
 ds,rec,plan=prepare();c=cfg()
 student=ACTPolicy.from_pretrained(BASE,config=c).cuda().train();teacher=ACTPolicy.from_pretrained(BASE,config=c).cuda().requires_grad_(False).eval()
 pre,_=make_pre_post_processors(c,pretrained_path=str(BASE),preprocessor_overrides={'device_processor':{'device':'cuda'}},postprocessor_overrides={'device_processor':{'device':'cpu'}})
 groups=[[],[]]
 for n,p in student.named_parameters():
  if p.requires_grad:groups[int(n.startswith('model.backbone.'))].append(p)
 opt=torch.optim.AdamW([dict(params=groups[0],lr=3e-6),dict(params=groups[1],lr=3e-7)],weight_decay=1e-4)
 steps=2 if smoke else 5000
 meta=dict(name='R68-PreClose-DAgger10-KD2-FT5K',parent_model='R64 FT5K',base_sha256=BASE_SHA,teacher_sha256=BASE_SHA,method='DAgger-style expert realignment on actual preclose error states; accepted4+new6; normal-only selective KD; exact 4-arm normal sample sequence',steps=steps,normal_episodes=86,expert_clips=10,expert_frames=sum(x['frames'] for x in read(ROOT/'data-audit.json')['clips']),batch_size=16,normal_batch=12,expert_batch=4,normal_kd_weight=2.,main_lr=3e-6,backbone_lr=3e-7,weight_decay=1e-4,seed=SEED,plan_sha256=sha(ROOT/'sampling.npy'),data_audit_sha256=sha(ROOT/'data-audit.json'),clip_manifest_sha256=sha(ROOT/'clip-manifest.json'),phase_order=PHASE_ORDER,optimizer='AdamW',optimizer_initialization='fresh')
 if not smoke:write(ROOT/'run.json',meta)
 workers=0 if smoke else 4
 opts=dict(batch_size=16,num_workers=workers,pin_memory=bool(workers),drop_last=True)
 if workers:opts['prefetch_factor']=1
 dl=DataLoader(Rows(ds,rec,plan[:steps]),**opts)
 for step,raw in enumerate(dl,1):
  b=pre(raw);need(b['action'].shape==(16,120,8),'wrong action shape')
  def sl(lo):return {k:b[k][lo:lo+4] for k in K}
  opt.zero_grad(set_to_none=True); student.train(); losses=[]
  for lo in (0,4,8,12):
   bc,_=student.forward(sl(lo));need(torch.isfinite(bc),'nonfinite BC');(.25*bc).backward();losses.append(float(bc.detach()))
  student.eval();kdlog=0.;matched=0
  for lo in (0,4,8):
   inp=sl(lo);a=inp.pop('action');pad=inp.pop('action_is_pad');inp['observation.images']=[inp[k] for k in c.image_features]
   with torch.no_grad():
    y=teacher.model(inp)[0];diff=(y-a).abs();mask=(~pad)&(diff[:,:,:7].mean(-1)<=.35)&(diff[:,:,7]<=.5)
   z=student.model(inp)[0]
   if step==1:need(float((z-y).abs().max().detach())<1e-5,'teacher init mismatch')
   kd=((z-y).abs()*mask[...,None]).sum()/(mask.sum().clamp_min(1)*8)
   # Three equal normal slices, lambda=2.0. Never distill expert actions.
   need(torch.isfinite(kd),'nonfinite KD');(kd*(2/3)).backward();kdlog+=float(kd.detach())*(2/3);matched+=int(mask.sum())
  need(matched>0,'no eligible teacher actions');g=torch.nn.utils.clip_grad_norm_(student.parameters(),10.);need(torch.isfinite(g),'nonfinite gradient');opt.step()
  if step<=2 or step%50==0:print('PRECLOSE_KD_UPDATE',step,'old',round(sum(losses[:3])/3,6),'new',round(losses[3],6),'KDweighted',round(kdlog,6),'eligible',matched,flush=True)
  if not smoke and step in (1000,2500,5000):
   d=ROOT/'checkpoints'/f'{step:06d}';d.parent.mkdir(exist_ok=True);tmp=d.with_name('.'+d.name+'.partial');tmp.mkdir();out=tmp/'pretrained_model';out.mkdir()
   for p in BASE.iterdir():
    if p.is_file() and p.name!='model.safetensors':shutil.copy2(p,out/p.name)
   save_file({k:v.detach().cpu().contiguous() for k,v in student.state_dict().items()},out/'model.safetensors')
   torch.save(dict(optimizer=opt.state_dict(),step=step,python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),tmp/'training_state.pt')
   write(tmp/'meta.json',dict(**meta,checkpoint_step=step,model_sha256=sha(out/'model.safetensors')));tmp.rename(d)
 need(step==steps and sha(BASE/'model.safetensors')==BASE_SHA,'incomplete or source changed')
 print('PRECLOSE_KD_SMOKE_PASS' if smoke else 'PRECLOSE_KD_5K_COMPLETE',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['convert','smoke','train']);a=p.parse_args()
 if a.mode=='convert':convert()
 else:train(a.mode=='smoke')
