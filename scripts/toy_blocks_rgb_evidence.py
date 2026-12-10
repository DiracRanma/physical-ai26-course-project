"""Conservative RGB/joint evidence for the experimental fixed-order router.

No simulator state other than the policy's ordinary two RGB images and nine
measured joints. Pixel geometry is calibrated for the standard 640x480 view.
Do not interpret image-plane orientation from this gate as true object yaw.
"""
import math
import numpy as np

try:
    from .toy_blocks_stage_router import Evidence
except ImportError:
    from toy_blocks_stage_router import Evidence


def color_mask(rgb, block):
    im=np.asarray(rgb)
    if im.shape!=(480,640,3):
        raise ValueError(f"Expected RGB 480x640x3; got {im.shape}")
    r,g,b=np.moveaxis(im.astype(np.int16),-1,0)
    if block=="green_block":
        return (g>=70)&(g-r>=30)&(g-b>=24)
    if block=="blue_block":
        return (b>=70)&(b-r>=23)&(b-g>=20)
    if block=="red_block":
        return (r>=82)&(r-g>=28)&(r-b>=28)&((g-b)<=32)
    raise ValueError(block)


def visible_shape(mask, roi, min_pixels):
    x0,y0,x1,y1=roi
    yy,xx=np.nonzero(mask[y0:y1,x0:x1])
    if len(xx)<min_pixels:
        return None
    # Trim isolated extreme pixels, not the central opening of the bridge.
    u=np.quantile(xx,[.03,.5,.97])+x0
    v=np.quantile(yy,[.03,.5,.97])+y0
    pts=np.vstack((xx-np.mean(xx),yy-np.mean(yy)))
    values,vec=np.linalg.eigh(pts@pts.T)
    yaw=float(np.arctan2(vec[1,-1],vec[0,-1])) if values[-1]>1.1*max(1,values[0]) else 0.
    return dict(cx=float(u[1]),cy=float(v[1]),width=float(u[2]-u[0]),height=float(v[2]-v[0]),
                bbox=(int(u[0]),int(v[0]),int(u[2])+1,int(v[2])+1),yaw=yaw,count=len(xx))


def dark_ring(rgb,mask,shape):
    x0,y0,x1,y1=shape["bbox"]
    left,top=max(0,x0-25),max(0,y0-25)
    right,bottom=min(640,x1+25),min(385,y1+25)
    region=rgb[top:bottom,left:right].astype(np.int16)
    outside=~mask[top:bottom,left:right]
    if outside.sum()<50:
        return 0.
    gray=(region.max(axis=2)<120)&(region.ptp(axis=2)<30)
    return float((gray&outside).sum()/outside.sum())


class CameraJointObserver:
    """Per-episode evidence, with open gripper and RGB both required before advance."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.start_front={}
        self.confirmed_wrist=set()

    def __call__(self, front, wrist, joint_pos, name):
        q=np.asarray(joint_pos)
        if q.shape!=(9,) or not np.isfinite(q).all():
            raise ValueError("Expected 9 finite measured joints")
        gap=float(q[-2]+q[-1])
        closed=True if gap<=.055 else False if gap>=.067 else None
        fm,wm=color_mask(front,name),color_mask(wrist,name)
        f=visible_shape(fm,(130,150,555,340),32)
        w=visible_shape(wm,(145,100,520,387),75)
        f_pose=f if f and f["cx"]<397 and f["cy"]>=256 else None
        if f_pose and closed is False and name not in self.start_front:
            self.start_front[name]=f_pose["cy"]
        elevated=(f is not None and name in self.start_front and f["cy"]<=self.start_front[name]-15)
        close_to_jaw=(w is not None and w["count"]>=450 and 185<=w["cx"]<=455
                      and w["bbox"][3]>=337 and w["cy"]>=230)
        held=None
        if closed is False:
            held=False
            self.confirmed_wrist.discard(name)
        elif closed is True and gap<.006:
            held=False
            self.confirmed_wrist.discard(name)
        elif closed is True and close_to_jaw and (elevated or name in self.confirmed_wrist):
            held=True
            self.confirmed_wrist.add(name)
        elif closed is True and f_pose and not elevated and w is None:
            held=False
        front_box=(f is not None and 418<=f["cx"]<=524 and 241<=f["cy"]<=310)
        wrist_box=(w is not None and w["cy"]<360 and dark_ring(wrist,wm,w)>=.58)
        in_box=None
        if closed is False:
            if f_pose:
                in_box=False
            elif front_box or wrist_box:
                in_box=True
        # The legacy router tolerance uses m/rad. For this gate only, use a
        # fixed log-friendly scaling (2 mm/pixel) and image-plane angle.
        xy_proxy=None if f_pose is None else (f_pose["cx"]*.002,f_pose["cy"]*.002)
        return Evidence(name,xy_m=xy_proxy,yaw_rad=None if f_pose is None else f_pose["yaw"],
                        confidence=0. if f_pose is None else .9,held=held,
                        gripper_closed=closed,in_box=in_box)


class JointSlewLimiter:
    """Experimental per-step command continuity; does not smooth the binary gripper."""
    def __init__(self,max_delta_rad):
        self.max_delta_rad=np.asarray(max_delta_rad,dtype=float)
        if self.max_delta_rad.shape!=(7,) or not np.isfinite(self.max_delta_rad).all() or (self.max_delta_rad<=0).any():
            raise ValueError("Seven positive finite joint limits required")
        self.reset()

    def reset(self):
        self.previous=None

    def apply(self,action,measured_arm):
        raw=np.array(action,dtype=np.float32,copy=True)
        measured=np.asarray(measured_arm,dtype=float)
        if raw.shape!=(8,) or measured.shape!=(7,) or not np.isfinite(raw).all() or not np.isfinite(measured).all():
            raise ValueError("Malformed arm action")
        prev=measured if self.previous is None else self.previous
        raw[:7]=prev+np.clip(raw[:7]-prev,-self.max_delta_rad,self.max_delta_rad)
        self.previous=raw[:7].astype(float,copy=True)
        return raw


def calibrated_close_agrees(*, finger_center_world, target_center_world, jaw_axis_world_yaw,
                             target_jaw_axis_world_yaw, xy_tol_m, z_tol_m, yaw_tol_rad):
    """Pure geometry check; caller must supply calibrated same-frame pose estimates.

    There is a 180-degree symmetry for the two-jaw axis. This function is
    intentionally NOT fed the image-plane proxy angle returned by the RGB gate.
    """
    tip=np.asarray(finger_center_world,dtype=float)
    target=np.asarray(target_center_world,dtype=float)
    if tip.shape!=(3,) or target.shape!=(3,) or not np.isfinite(tip).all() or not np.isfinite(target).all():
        return False
    if not all(math.isfinite(k) for k in (jaw_axis_world_yaw,target_jaw_axis_world_yaw,xy_tol_m,z_tol_m,yaw_tol_rad)):
        return False
    if min(xy_tol_m,z_tol_m,yaw_tol_rad)<=0:
        return False
    error=tip-target
    axial_error=abs((jaw_axis_world_yaw-target_jaw_axis_world_yaw+math.pi/2)%math.pi-math.pi/2)
    return bool(np.linalg.norm(error[:2])<=xy_tol_m and abs(error[2])<=z_tol_m and axial_error<=yaw_tol_rad)
