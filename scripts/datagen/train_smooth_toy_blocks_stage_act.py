"""Experimental ACT expert training: limit target steps, preserve grasp poses.

Only training action labels and sampling weights are changed. Source frames,
observations, binary gripper commands and recording files remain untouched.
"""
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.scripts import lerobot_train as entry
from train_toy_blocks_stage_act import stage_bounds,bounded_indices

CAP=np.array([.018,.025,.018,.035,.020,.060,.030],dtype=np.float64)


class SmoothStageDataset(LeRobotDataset):
    def _get_query_indices(self,abs_idx,ep_idx):
        bounds=self.stage_bound[ep_idx]
        idx,pad={},{}
        for key, offsets in self.delta_indices.items():
            js,mask=bounded_indices(abs_idx,bounds,offsets)
            idx[key]=js
            pad[f"{key}_is_pad"]=torch.tensor(mask,dtype=torch.bool)
        return idx,pad

    def _query_hf_dataset(self, query_indices):
        result=super()._query_hf_dataset(query_indices)
        if "action" in query_indices:
            result["action"]=torch.from_numpy(self.smoothed_actions[query_indices["action"]].copy())
        return result


class WeightedStageAnchors(torch.utils.data.Dataset):
    def __init__(self,base,keep):
        self.base,self.keep=base,tuple(keep)
        self.meta=base.meta
        self.num_episodes=len(base.stage_bound)
        self.num_frames=len(self.keep)
    def __len__(self):
        return self.num_frames
    def __getitem__(self,i):
        return self.base[self.keep[i]]


def smooth_window(actions, measured, local_close):
    new=actions.copy()
    prev=measured[:7].astype(float)
    for k in range(len(new)):
        out=prev+np.clip(actions[k,:7]-prev,-CAP,CAP)
        new[k,:7]=out
        prev=out
    if not np.array_equal(new[:,7],actions[:,7]):
        raise RuntimeError("Gripper labels changed")
    begin,end=max(0,local_close-20),min(len(new),local_close+30)
    max_close=float(np.max(np.abs(new[begin:end,:7]-actions[begin:end,:7])))
    assert max_close<1e-5,max_close
    steps=np.diff(np.vstack((measured[:7],new[:,:7])),axis=0)
    assert np.max(np.abs(steps)-CAP)<1e-5
    return new,max_close


def install():
    factory=entry.make_dataset
    stage=os.environ["TOY_BLOCK_STAGE"]
    plan=Path(os.environ["TOY_BLOCK_STAGE_INDEX"])
    report=Path(os.environ["TOY_BLOCK_STAGE_REPORT"])
    index=json.loads(plan.read_text())
    coords={e["episode_index"]:next(s for s in e["stages"] if s["object"]==stage) for e in index["episodes"]}

    def make_dataset(cfg):
        assert cfg.policy.type=="act" and not cfg.dataset.streaming and not cfg.resume
        assert not hasattr(cfg.policy,"drop_n_last_frames")
        root=Path(cfg.dataset.root)
        assert hashlib.sha256((root/"meta/info.json").read_bytes()).hexdigest()==index["info_sha256"]
        base=factory(cfg)
        assert type(base) is LeRobotDataset
        base._ensure_hf_dataset_loaded()
        bounds,n=stage_bounds(index,stage)
        assert base.num_episodes==len(bounds)==13
        source=base.hf_dataset.select_columns(["action","observation.state"]).with_format(None)[:]
        raw=np.asarray(source["action"],dtype=np.float32)
        q=np.asarray(source["observation.state"],dtype=np.float32)
        assert raw.shape==(32575,8) and q.shape==(32575,9)
        exp={}
        keep=[]
        weighted=[]
        smoothed=raw.copy()
        close_errors=[]
        changed=0
        original_jump=0.
        new_jump=0.
        for e,(left,right) in sorted(bounds.items()):
            m=base.meta.episodes[e]
            lo,hi=int(m["dataset_from_index"]),int(m["dataset_to_index"])
            start,end=lo+left,lo+right
            close=lo+coords[e]["close_frame"]
            assert lo<=start<close<end<=hi
            exp[e]=(start,end)
            keep.extend(range(start,end))
            # Twice the ordinary sampling weight for the final approach and
            # the first few closure frames; all non-target stages stay excluded.
            weighted.extend(range(max(start,close-100),min(end,close+12)))
            new,err=smooth_window(raw[start:end],q[start],close-start)
            smoothed[start:end]=new
            changed+=int(np.sum(np.max(np.abs(new[:,:7]-raw[start:end,:7]),axis=1)>1e-6))
            close_errors.append(err)
            original_jump=max(original_jump,float(np.max(np.abs(
                np.diff(np.vstack((q[start,:7],raw[start:end,:7])),axis=0)))))
            new_jump=max(new_jump,float(np.max(np.abs(
                np.diff(np.vstack((q[start,:7],new[:,:7])),axis=0)))))
        assert len(keep)==n
        base.__class__=SmoothStageDataset
        base.stage_bound=exp
        base.smoothed_actions=smoothed
        assert base.delta_indices and "action" in base.delta_indices
        first,last=base[keep[0]],base[keep[-1]]
        assert tuple(first["action"].shape)==(cfg.policy.chunk_size,8)
        assert tuple(first["observation.state"].shape)==(9,)
        assert tuple(first["observation.images.front"].shape)==(3,480,640)
        assert tuple(first["observation.images.wrist"].shape)==(3,480,640)
        assert int(last["action_is_pad"].sum())==cfg.policy.chunk_size-1
        note=dict(stage=stage,episodes=13,unique_anchors=n,extra_preclose_anchors=len(weighted),
          cap_rad_per_step=CAP.tolist(),changed_target_frames=changed,
          max_original_jump_deg=math.degrees(original_jump),max_limited_jump_deg=math.degrees(new_jump),
          max_grasp_window_joint_error_deg=math.degrees(max(close_errors)), gripper_labels_unchanged=True,
          clip_bounds_absolute_frame_exclusive=exp)
        report.write_text(json.dumps(note,indent=2)+"\n")
        print("STAGE_SMOOTH_VERIFIED",json.dumps(note),flush=True)
        return WeightedStageAnchors(base,keep+weighted)

    entry.make_dataset=make_dataset


if __name__=="__main__":
    install()
    entry.main()
