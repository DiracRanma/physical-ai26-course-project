"""Pure mirrored-green yaw sampling for the YAW25_HARD evaluation (no Isaac Sim needed).

One draw gives |green| ~ U(15, 25) degrees and blue, red ~ U(-25, 25) degrees, independently. A draw is accepted only
if the projected footprints are separated (the unchanged 2 mm check of toy_blocks_yaw_geometry.separated) with green at
+|green| AND with green at -|green|. The run with green sign +1 and the run with sign -1 of the same seed and slot then
consume the same random numbers and accept the same draw, so the two scenes differ only in the sign of green's yaw.
"""
import itertools
import math

from toy_blocks_yaw_geometry import NAMES, separated, world_xy

YAW_LIMIT_DEG = 25.0
GREEN_ABS_DEG = (15.0, 25.0)


def draw_mirrored(rng, outlines, centers, min_distance, sign, tries=128):
    """Returns (angles in radians with green = sign * |green|, accepted trial), or None when no draw of `tries` is
    valid for both signs (the caller then redraws the positions)."""
    if sign not in (1, -1):
        raise ValueError(f"green sign must be +1 or -1, got {sign!r}")
    pairs = list(itertools.combinations(NAMES, 2))
    if any(math.dist(centers[a][:2], centers[b][:2]) + 1e-6 < min_distance for a, b in pairs):
        return None
    limit = math.radians(YAW_LIMIT_DEG)
    lo, hi = (math.radians(v) for v in GREEN_ABS_DEG)
    for trial in range(1, tries + 1):
        g = rng.uniform(lo, hi)
        rest = {name: rng.uniform(-limit, limit) for name in NAMES[1:]}
        ok = True
        for s in (1, -1):
            angles = {NAMES[0]: s * g, **rest}
            polys = {name: world_xy(outlines[name], centers[name], angles[name]) for name in NAMES}
            ok = ok and all(separated(polys[a], polys[b]) for a, b in pairs)
        if ok:
            return {NAMES[0]: sign * g, **rest}, trial
    return None
