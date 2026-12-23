"""The scripted expert's wrist reference for a block, and the hand's offset from it (numpy only).

Source: Cloud's pre-close expert interventions (HF dataset toy-blocks-r64-yaw25-preclose-dagger4-20261222 @ 2a7e0d58,
segments/*/result.json and trace.npz). Checked on those segments by scripts/analysis/dagger_verify.py:
  - jaw yaw = yaw of the panda_hand x axis about world z, + 90 degrees (= the jaw_yaw_deg column of jaw-joint-action.npz)
  - desired jaw yaw = the block's yaw offset (its rotation about world z from its default orientation) + JAW_CONST_DEG
    (green_block-reference-2: -158.349; red_block-reference-1: -89.53)
  - reference position = block root + Rz(block yaw offset) @ offset_m, offset_m = expert_variant.offset_m
    (green [-0.001, -0.004, 0.111] m; red [0.003, 0.0076, 0.117] m); |hand - reference| in xy gives result.json
    proof.wrist_reference_xy_error_mm

Frame of every position: the env frame (world axes, origin at the env origin): x, y horizontal, z up. The robot base
is at (3.30, 0.35) and faces +y, so +y is away from the robot and +x is to the robot's right.
Delta = hand (panda_hand body) minus the reference. For the green bridge (180-degree symmetric), delta yaw is folded
into (-90, 90]: a jaw turned by 180 degrees grips the bridge the same way. The reference point is the grasp centre and
does not move under that symmetry, so positions are not changed.
"""
from __future__ import annotations

import math

import numpy as np

Q0 = {"green_block": (0.707, 0.0, 0.0, 0.707), "blue_block": (0.707, 0.0, 0.0, 0.707),
      "red_block": (0.26788, -0.2733, 0.65215, 0.65441)}       # default orientations (toy_blocks_collection env cfg)
REFERENCE = {"green_block": {"name": "green_block-reference-2", "offset_m": (-0.001, -0.004, 0.111), "jaw_const_deg": -158.349,
                             "symmetry_deg": 180.0},
             "red_block": {"name": "red_block-reference-1", "offset_m": (0.003, 0.0076, 0.117), "jaw_const_deg": -89.53,
                           "symmetry_deg": 120.0}}


def wrap(a, period=360.0):
    """Angle in degrees -> (-period/2, period/2]."""
    v = (np.asarray(a, float) + period / 2) % period - period / 2
    return np.where(v == -period / 2, period / 2, v)


def qmul(a, b):
    w1, x1, y1, z1 = np.moveaxis(np.asarray(a, float), -1, 0)
    w2, x2, y2, z2 = np.moveaxis(np.asarray(b, float), -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], axis=-1)


def yaw_offset_deg(q, name):
    """Rotation of q about world z relative to the block's default orientation (sign-invariant), degrees."""
    q = np.asarray(q, float)
    q0 = np.asarray(Q0[name], float)
    q0 = q0 / np.linalg.norm(q0)
    r = qmul(q / np.linalg.norm(q, axis=-1, keepdims=True), q0 * np.array([1, -1, -1, -1]))
    return wrap(np.degrees(2 * np.arctan2(r[..., 3], r[..., 0])))


def jaw_yaw_deg(hand_q):
    """Yaw of the panda_hand x axis about world z, + 90 degrees."""
    w, x, y, z = np.moveaxis(np.asarray(hand_q, float), -1, 0)
    xx, xy = 1 - 2 * (y * y + z * z), 2 * (x * y + w * z)
    return wrap(np.degrees(np.arctan2(xy, xx)) + 90.0)


def reference(block_xyz, block_q, name):
    """(reference position (..., 3), desired jaw yaw (...)) for the block pose."""
    ref = REFERENCE[name]
    yo = yaw_offset_deg(block_q, name)
    c, s = np.cos(np.radians(yo)), np.sin(np.radians(yo))
    ox, oy, oz = ref["offset_m"]
    p = np.asarray(block_xyz, float).copy()
    p[..., 0] += c * ox - s * oy
    p[..., 1] += s * ox + c * oy
    p[..., 2] += oz
    return p, wrap(yo + ref["jaw_const_deg"])


def delta(hand_xyz, hand_q, block_xyz, block_q, name):
    """Hand minus reference: dict of dx, dy, dz (m, env frame), dyaw (deg, folded by the block's symmetry), xy (m)."""
    p, des = reference(block_xyz, block_q, name)
    d = np.asarray(hand_xyz, float) - p
    dyaw = wrap(jaw_yaw_deg(hand_q) - des, REFERENCE[name]["symmetry_deg"])
    return {"dx": d[..., 0], "dy": d[..., 1], "dz": d[..., 2], "dyaw": dyaw, "xy": np.hypot(d[..., 0], d[..., 1])}


def relative_jaw_deg(hand_q, name="green_block"):
    """The jaw yaw in block-yaw units: jaw yaw - JAW_CONST, folded by the symmetry. Following the block exactly gives
    the block's yaw offset; a jaw that never turns gives a constant."""
    return wrap(jaw_yaw_deg(hand_q) - REFERENCE[name]["jaw_const_deg"], REFERENCE[name]["symmetry_deg"])


def selftest() -> None:
    q0 = np.array(Q0["green_block"]) / np.linalg.norm(Q0["green_block"])
    for yo in (-25.0, -15.0, 0.0, 21.92):
        h = math.radians(yo) / 2
        q = qmul([math.cos(h), 0, 0, math.sin(h)], q0)
        assert abs(float(yaw_offset_deg(q, "green_block")) - yo) < 1e-6
        p, des = reference([3.4, 0.8, 0.39], q, "green_block")
        # a hand exactly at the reference with the desired jaw yaw has zero delta, also turned by 180 degrees
        hx = math.radians(float(des) - 90.0)
        for extra in (0.0, math.pi):
            hq = [math.cos((hx + extra) / 2), 0, 0, math.sin((hx + extra) / 2)]
            d = delta(p, hq, [3.4, 0.8, 0.39], q, "green_block")
            assert max(abs(float(d[k])) for k in ("dx", "dy", "dz", "dyaw")) < 1e-9, d
            assert abs(float(relative_jaw_deg(hq)) - yo) < 1e-6
    print("  wrist_reference self-test: yaw offset, reference, 180-degree fold -> OK")


if __name__ == "__main__":
    selftest()
