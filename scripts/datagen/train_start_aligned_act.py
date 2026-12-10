"""Train standard ACT from scratch on complete demonstrations, aligning first movement.

Only remove excess stationary starting anchors from the new seven episodes.
No footage, action, camera, controller, phase order, or observation feature
is changed, and the original dataset is left intact.
"""
import json
import os
from pathlib import Path
import torch

from lerobot.scripts import lerobot_train as entry


class StartAlignedDataset(torch.utils.data.Dataset):
    def __init__(self, base, indices):
        self.base = base
        self.indices = tuple(indices)
        self.meta = base.meta
        self.num_frames = len(self.indices)
        self.num_episodes = base.num_episodes

    def __len__(self):
        return self.num_frames

    def __getitem__(self, index):
        return self.base[self.indices[index]]


def install_aligned_factory():
    original = entry.make_dataset

    def make_aligned_dataset(cfg):
        assert cfg.policy.type == "act" and not cfg.dataset.streaming
        assert not hasattr(cfg.policy, "drop_n_last_frames"), "Requires ACT's standard sample sampler."
        assert not cfg.resume, "Use a new ACT run."
        base = original(cfg)
        assert base.num_episodes == 13 and base.num_frames == 32575
        base._ensure_hf_dataset_loaded()
        if base.delta_indices is not None:
            assert all(d >= 0 for offsets in base.delta_indices.values() for d in offsets), "Unexpected pre-start query."
        keep, manifest = [], []
        for ep in range(base.num_episodes):
            meta = base.meta.episodes[ep]
            start, end = int(meta["dataset_from_index"]), int(meta["dataset_to_index"])
            arm = torch.stack([torch.as_tensor(x) for x in base.hf_dataset[start:start + 100]["action"]])[:, :7]
            starts = torch.where(torch.linalg.vector_norm(arm - arm[0], dim=1) > 0.02)[0]
            assert len(starts), ep
            motion = int(starts[0])
            trim = max(0, motion - 2)
            assert trim == (0 if ep < 6 else 53), (ep, trim)
            keep.extend(range(start+trim,end))
            manifest.append(dict(episode_index=ep, first_motion_frame=motion,
                                 removed_idle_anchors=trim, start_anchor=start+trim, end_exclusive=end))
        assert len(keep)==32204
        example = base[keep[0]]
        assert tuple(example["action"].shape)==(100,8)
        assert tuple(example["observation.state"].shape)==(9,)
        assert tuple(example["observation.images.front"].shape)==(3,480,640)
        assert tuple(example["observation.images.wrist"].shape)==(3,480,640)
        print(f"START_ALIGNED_VERIFIED episodes=13 anchors={len(keep)} removed=371",flush=True)
        Path(os.environ["ALIGN_MANIFEST"]).write_text(json.dumps(dict(
            source_root=cfg.dataset.root, num_episodes=13, num_anchors=len(keep),
            unchanged="all 3 objects and all pick/place stages, frames and action targets beyond trimmed starts",
            method="skip excess idle sampling anchors; preserve original decoder, episode boundaries and normalization",
            episodes=manifest),default=str,indent=2)+"\n")
        return StartAlignedDataset(base,keep)

    entry.make_dataset=make_aligned_dataset


if __name__ == "__main__":
    install_aligned_factory()
    entry.main()
