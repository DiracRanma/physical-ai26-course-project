"""Train one object expert without changing the original LeRobot data.

Use TOY_BLOCK_STAGE=green_block|blue_block|red_block and TOY_BLOCK_STAGE_INDEX.
The saved expert can still use the standard two camera/state observation format.
The experimental coordinator must explicitly select which expert is active.
"""
import hashlib
import json
import os
from pathlib import Path
import sys

ORDER=("green_block","blue_block","red_block")


def stage_bounds(index, name):
    if name not in ORDER or index["fps"]!=60:
        raise ValueError("Invalid object or dataset FPS")
    window={}
    total=0
    for episode in index["episodes"]:
        e=episode["episode_index"]
        stage=next(s for s in episode["stages"] if s["object"]==name)
        assert e not in window and stage["lift_audit"],(e,stage)
        left=stage["start_frame"]
        if name=="green_block":
            left=max(left,episode["arm_motion_threshold_frame"]-2)
        right=stage["end_frame_exclusive"]
        assert 0<=left<stage["close_frame"]<stage["release_frame"]<right<=episode["frame_count"]
        window[e]=(left,right)
        total+=right-left
    return window,total


def bounded_indices(abs_index, spans, deltas):
    start,end=spans
    points=[abs_index+d for d in deltas]
    return [max(start,min(end-1,j)) for j in points], [not start<=j<end for j in points]


def install_stage_dataset(name,index,report):
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.scripts import lerobot_train as entry

    original=entry.make_dataset

    class StageBoundedLeRobot(LeRobotDataset):
        def _get_query_indices(self,abs_idx,ep_idx):
            bounds=self.toy_blocks_stage_bounds[ep_idx]
            queries,padding={},{}
            for key, offsets in self.delta_indices.items():
                indices, pad=bounded_indices(abs_idx,bounds,offsets)
                queries[key]=indices
                padding[f"{key}_is_pad"]=torch.tensor(pad,dtype=torch.bool)
            return queries,padding

    class StageAnchors(torch.utils.data.Dataset):
        def __init__(self,base,keep):
            self.base,self.keep=base,tuple(keep)
            self.meta=base.meta
            self.num_episodes=len(base.toy_blocks_stage_bounds)
            self.num_frames=len(self.keep)

        def __len__(self):
            return self.num_frames

        def __getitem__(self,i):
            return self.base[self.keep[i]]

    def make_stage_dataset(cfg):
        assert cfg.policy.type=="act" and not cfg.dataset.streaming and not cfg.resume
        assert not hasattr(cfg.policy,"drop_n_last_frames"),"Use default ACT random sampler"
        base=original(cfg)
        assert type(base) is LeRobotDataset
        root=Path(cfg.dataset.root)
        assert hashlib.sha256((root/"meta/info.json").read_bytes()).hexdigest()==index["info_sha256"]
        bounds,n=stage_bounds(index,name)
        assert base.num_episodes==len(bounds)==13
        base._ensure_hf_dataset_loaded()
        exp={}
        keep=[]
        for e,(left,right) in sorted(bounds.items()):
            m=base.meta.episodes[e]
            lo,hi=int(m["dataset_from_index"]),int(m["dataset_to_index"])
            assert 0<=left<right<=hi-lo,(e,left,right,hi-lo)
            exp[e]=(lo+left,lo+right)
            keep.extend(range(*exp[e]))
        assert len(keep)==n
        base.__class__=StageBoundedLeRobot
        base.toy_blocks_stage_bounds=exp
        assert base.delta_indices and "action" in base.delta_indices
        first,last=base[keep[0]],base[keep[-1]]
        assert tuple(first["action"].shape)==(cfg.policy.chunk_size,8)
        assert tuple(first["observation.state"].shape)==(9,)
        assert tuple(first["observation.images.front"].shape)==(3,480,640)
        assert tuple(first["observation.images.wrist"].shape)==(3,480,640)
        assert int(last["action_is_pad"].sum())==cfg.policy.chunk_size-1
        report.write_text(json.dumps(dict(stage=name,episodes=len(bounds),anchors=n,
                                bounds_absolute_frame_exclusive=exp,
                                host_inputs=["observation.images.front","observation.images.wrist","observation.state"]),
                               indent=2)+"\n")
        print("STAGE_TRAINING_VERIFIED",name,len(bounds),n,flush=True)
        return StageAnchors(base,keep)

    entry.make_dataset=make_stage_dataset
    return entry


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--audit":
        index=json.loads(Path(sys.argv[2]).read_text())
        for block in ORDER:
            bounds,n=stage_bounds(index,block)
            assert len(bounds)==13
            for left,right in bounds.values():
                assert bounded_indices(right-1,(left,right),[0,1,99])==(
                    [right-1,right-1,right-1],[False,True,True])
            print(block,len(bounds),n)
    else:
        block=os.environ["TOY_BLOCK_STAGE"]
        index=json.loads(Path(os.environ["TOY_BLOCK_STAGE_INDEX"]).read_text())
        report=Path(os.environ["TOY_BLOCK_STAGE_REPORT"])
        assert not report.exists()
        install_stage_dataset(block,index,report).main()
