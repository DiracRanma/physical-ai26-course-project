"""Pure geometry for conservative planar start validation."""
import itertools
import math

NAMES = ("green_block", "blue_block", "red_block")
EDGE_CLEARANCE_M = 0.002

def hull(points):
    p = sorted(set(points))
    def cross(a,b,c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    def half(seq):
        out = []
        for q in seq:
            while len(out)>1 and cross(out[-2],out[-1],q)<=0:
                out.pop()
            out.append(q)
        return out
    poly=half(p)[:-1]+half(reversed(p))[:-1]
    if len(poly)<3: raise ValueError("degenerate asset footprint")
    return poly

def world_xy(poly, center, yaw):
    c,s=math.cos(yaw),math.sin(yaw)
    return [(center[0]+c*x-s*y,center[1]+s*x+c*y) for x,y in poly]

def separated(a,b,gap=EDGE_CLEARANCE_M):
    for poly in (a,b):
        for i,q in enumerate(poly):
            p=poly[i-1]
            dy,dx=q[1]-p[1],q[0]-p[0]
            length=math.hypot(dy,dx)
            if length==0: continue
            u,v=-dy/length,dx/length
            ap=[u*x+v*y for x,y in a]; bp=[u*x+v*y for x,y in b]
            if max(min(ap)-max(bp),min(bp)-max(ap))>=gap:
                return True
    return False

def draw(rng, outlines, centers, min_distance, tries=128):
    pairs=list(itertools.combinations(NAMES,2))
    if any(math.dist(centers[a][:2],centers[b][:2])+1e-6<min_distance for a,b in pairs):
        return None
    for trial in range(1,tries+1):
        angles={n:rng.uniform(-math.pi,math.pi) for n in NAMES}
        polys={n:world_xy(outlines[n],centers[n],angles[n]) for n in NAMES}
        if all(separated(polys[a],polys[b]) for a,b in pairs):
            return angles,trial
    return None
