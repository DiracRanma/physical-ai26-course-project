"""Toy Blocks bounded +/-25 degree evaluation with a mirrored green bridge (YAW25_HARD).

Derived from eval/toy_blocks_yaw25_eval.py at experiment/bounded-yaw25-20261222 (49ffa904). Unchanged: the official
reset is called first (XY, centre spacing, lighting), the conservative USD footprints, the 2 mm projected-gap check,
world-z rotation, at most 8 position draws, success. Changed: |green| ~ U(15, 25) degrees with its sign set per run by
YAW25_HARD_GREEN_SIGN (+1 or -1, required); blue and red ~ U(-25, 25) as before; a draw is accepted only if it is valid
with both green signs (toy_blocks_yaw25_hard_geometry.draw_mirrored), so the +1 and -1 runs of one seed share
positions, lighting and the blue and red yaws.
"""
import itertools
import math
import os
import random

import gymnasium as gym
import torch
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_mul
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from simulator.utils.domain_randomization import reset_objects_apart
from simulator.utils.scene_factors import env_prims
from toy_blocks_collection_eval import ToyBlocksCollectionEvalEnvCfg
from toy_blocks_yaw_geometry import EDGE_CLEARANCE_M, NAMES, hull
from toy_blocks_yaw25_hard_geometry import GREEN_ABS_DEG, draw_mirrored

TASK_ID = "Advanced-ToyBlocksCollection-Yaw25Hard-v0"
SIGN_ENV = "YAW25_HARD_GREEN_SIGN"
MAX_POSITION_DRAWS = 8

def _asset_outline(env, name):
    """Project a conservative union of collision bounds in the default grip pose."""
    root=env_prims(env.scene,name,[0])[0]
    if not root or not root.IsValid(): raise RuntimeError(f"invalid asset prim {name}")
    tm=Usd.TimeCode.Default()
    xc=UsdGeom.XformCache(tm)
    root_m=xc.GetLocalToWorldTransform(root)
    inv=root_m.RemoveScaleShear().GetInverse()
    bc=UsdGeom.BBoxCache(tm,[UsdGeom.Tokens.default_,UsdGeom.Tokens.proxy,UsdGeom.Tokens.render,UsdGeom.Tokens.guide])
    coords=[]
    for prim in Usd.PrimRange(root,Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI): continue
        if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False: continue
        local=bc.ComputeUntransformedBound(prim).ComputeAlignedRange()
        if local.IsEmpty(): continue
        x=xc.GetLocalToWorldTransform(prim)
        lo,hi=local.GetMin(),local.GetMax()
        for corner in itertools.product(*zip(lo,hi)):
            coords.append(tuple(inv.Transform(x.Transform(Gf.Vec3d(*corner)))))
    if not coords:
        # Some generated assets apply collision at runtime; a full object bound
        # is a conservative fallback, not an assumption about dimensions.
        bound=bc.ComputeUntransformedBound(root).ComputeAlignedRange()
        if bound.IsEmpty(): raise RuntimeError(f"no usable USD bounds for {name}")
        coords=[tuple(inv.Transform(root_m.Transform(Gf.Vec3d(*x))))
                for x in itertools.product(*zip(bound.GetMin(),bound.GetMax()))]
    xyz=torch.tensor(coords,device=env.device,dtype=torch.float32)
    q=env.scene[name].data.default_root_state[0,3:7].clone()
    q=q/torch.linalg.vector_norm(q)
    pts=quat_apply(q.expand(len(xyz),4),xyz).cpu().tolist()
    if not all(math.isfinite(x) for a in pts for x in a):
        raise RuntimeError(f"nonfinite asset footprint: {name}")
    outline=hull([tuple(a[:2]) for a in pts])
    width=max(math.dist(x,y) for x,y in itertools.combinations(outline,2))
    if not .004<width<.25: raise RuntimeError(f'implausible USD collision width {name}: {width:.5f} m')
    print(f'[yaw25] {name} conservative footprint diameter {width:.5f} m',flush=True)
    return outline

def reset_yaw25_apart(env,env_ids,pose_ranges,min_distance,max_retries):
    if env_ids is None:
        env_ids=torch.arange(env.num_envs,device=env.device,dtype=torch.long)
    sign=env.cfg.yaw25_hard_green_sign
    if sign not in (1,-1): raise RuntimeError(f"green sign {sign!r}: set {SIGN_ENV}")
    if not hasattr(env,"_yaw25_outlines"):
        env._yaw25_outlines={n:_asset_outline(env,n) for n in NAMES}
        seed=getattr(env.cfg,"seed",None)
        seed=int(seed) if seed is not None else 42
        if any(any(abs(v)>1e-9 for v in pose_ranges[n].get(axis,(0.,0.))) for n in NAMES for axis in ("roll","pitch","yaw")):
            raise RuntimeError("Official reset now has rotational offsets; inspect before applying world yaw")
        env._yaw25_rng=[random.Random((seed << 20)+0x595748+i) for i in range(env.num_envs)]
        env._yaw25_info={}
        env.scene._yaw25_info=env._yaw25_info
        env.scene._yaw25_outlines=env._yaw25_outlines
        print("[yaw25] footprints vertices:",{n:len(p) for n,p in env._yaw25_outlines.items()},"green sign",sign,flush=True)
    # Call the original reset first: same XY distribution, clearance, and velocities.
    reset_objects_apart(env,env_ids,pose_ranges,min_distance,max_retries)
    for local_id,e in enumerate(env_ids.tolist()):
        one=env_ids[local_id:local_id+1]
        for position_try in range(1,MAX_POSITION_DRAWS+1):
            poses={n:env.scene[n].data.root_pose_w[one].clone() for n in NAMES}
            centers={n:poses[n][0,:3].cpu().tolist() for n in NAMES}
            result=draw_mirrored(env._yaw25_rng[e],env._yaw25_outlines,centers,min_distance,sign)
            if result is not None: break
            if position_try<MAX_POSITION_DRAWS:
                reset_objects_apart(env,one,pose_ranges,min_distance,max_retries)
        if result is None:
            print("[yaw25] rejected centers/outlines",centers,env._yaw25_outlines,flush=True)
            raise RuntimeError(f"No collision-free yaw found in slot {e}; invalid start is not scored")
        angles,angle_tries=result
        for n in NAMES:
            p=poses[n];d=angles[n]/2
            world_z=p.new_tensor([[math.cos(d),0.0,0.0,math.sin(d)]])
            q=p[:,3:7]
            # Left multiplication rotates about WORLD z, preserving the red triangle's authored tilt.
            p[:,3:7]=quat_mul(world_z,q/torch.linalg.vector_norm(q,dim=1,keepdim=True))
            env.scene[n].write_root_pose_to_sim(p,env_ids=one)
        env._yaw25_info[e]=dict(yaw_draw_degrees={n:math.degrees(a) for n,a in angles.items()},
            position_draws=position_try,accepted_position_yaw_draws=angle_tries,green_sign=sign,
            green_abs_range_deg=list(GREEN_ABS_DEG),mirror_rule="accepted only if valid with both green signs",
            center_clearance_m=float(min_distance),projected_gap_m=EDGE_CLEARANCE_M)

@configclass
class ToyBlocksYaw25HardEnvCfg(ToyBlocksCollectionEvalEnvCfg):
    yaw25_hard_green_sign: int = 0   # set from YAW25_HARD_GREEN_SIGN in __post_init__; 0 is refused

    def __post_init__(self):
        super().__post_init__()
        sign=os.environ.get(SIGN_ENV)
        if sign not in ("1","-1"):
            raise RuntimeError(f"{SIGN_ENV} must be 1 or -1 (got {sign!r}); start this task with e2/yaw25_hard/rollout_yaw25_hard.py")
        self.yaw25_hard_green_sign=int(sign)
        term=self.events.domain_randomize_0
        if term.func is not reset_objects_apart or set(term.params["pose_ranges"])!=set(NAMES):
            raise RuntimeError("Official object reset signature changed; inspect before running yaw stress test")
        self.events.domain_randomize_0=term.replace(func=reset_yaw25_apart)

gym.register(id=TASK_ID,entry_point="isaaclab.envs:ManagerBasedRLEnv",disable_env_checker=True,
             kwargs={"env_cfg_entry_point":f"{__name__}:ToyBlocksYaw25HardEnvCfg"})

