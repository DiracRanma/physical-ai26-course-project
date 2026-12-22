"""Pure bounded-yaw sampling; shared convex footprint checks with the 360 evaluator."""
import itertools
import math
from toy_blocks_yaw_geometry import NAMES, EDGE_CLEARANCE_M, world_xy, separated

YAW_LIMIT_DEG = 25.0

def draw_bounded(rng, outlines, centers, min_distance, tries=128):
    """Three independent uniform yaw draws, rejection only for physical spacing."""
    pairs = list(itertools.combinations(NAMES, 2))
    if any(math.dist(centers[a][:2], centers[b][:2]) + 1e-6 < min_distance for a,b in pairs):
        return None
    limit = math.radians(YAW_LIMIT_DEG)
    for trial in range(1, tries+1):
        angles = {name: rng.uniform(-limit, limit) for name in NAMES}
        polys = {name: world_xy(outlines[name], centers[name], angles[name]) for name in NAMES}
        if all(separated(polys[a], polys[b]) for a,b in pairs):
            return angles, trial
    return None

def relative_world_yaw_deg(q, q0):
    """Yaw of q*conj(q0) in world frame (wxyz, sign-invariant)."""
    w,x,y,z = q
    a,b,c,d = q0
    dw=w*a+x*b+y*c+z*d
    dz=-w*d-x*c+y*b+z*a
    return (math.degrees(2*math.atan2(dz,dw))+180)%360-180
