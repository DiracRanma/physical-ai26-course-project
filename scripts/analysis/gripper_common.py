"""Shared gripper event extraction and per-episode metrics.

Used by gripper_trace_cloud.py (finger joints from trace.npz) and
gripper_video_ella.py (finger opening estimated from wrist.mp4), so both groups
are scored with the same rules.

Input per episode: sample times t (s), finger opening w (m, sum of the two finger
joints; NaN = "closed on a block, pads hidden", see gripper_video_ella.py) and block
heights z (n_samples x 3, order green, blue, red).

Rules
- open  : w >= OPEN_M. Anything below is "closed" (closing or closed).
- A close event is a maximal run of closed samples. It ends when the gripper
  reaches OPEN_M again (a reopen), or at the episode end.
- Outcome of an event:
    lift  : some block rose >= LIFT_M above its height at the event start,
            between the event start and the reopen (+ LIFT_GRACE_S).
    pinch : no lift, but the fingers stopped on something (median w after the
            first 0.5 s of the event >= SHUT_M, or pads hidden by a block).
    empty : no lift and the fingers shut completely (median w < SHUT_M), i.e. an empty grasp.
    truncated: starts < TRUNC_S before the episode end; not counted as a close.
"""
import numpy as np

OPEN_M = 0.06    # fully open is 0.080; demos hold blocks at 0.029
SHUT_M = 0.012   # empty shut is ~0.0002; demos never go below 0.0289 while closed
LIFT_M = 0.02    # block rise that counts as lifted
LIFT_GRACE_S = 0.5
TRUNC_S = 1.0    # a close that starts less than this before the episode end is "truncated"
BLOCKS = ("green", "blue", "red")


def close_events(t, w, z):
    t = np.asarray(t, float)
    w = np.asarray(w, float)
    z = np.asarray(z, float)
    closed = ~(w >= OPEN_M)  # NaN (pads hidden by a block) counts as closed
    events = []
    i, n = 0, len(t)
    while i < n:
        if not closed[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and closed[j + 1]:
            j += 1
        reopened = j + 1 < n
        t_end = t[j + 1] if reopened else t[-1]
        # settled opening: skip the first 0.5 s while the fingers travel
        seg = w[i:j + 1][t[i:j + 1] >= t[i] + 0.5]
        if len(seg) == 0:
            seg = w[i:j + 1]
        hidden = np.isnan(seg)
        settled = np.nan if hidden.all() else float(np.nanmedian(seg))
        # block rise relative to the height just before closing
        k0 = max(i - 1, 0)
        win = (t >= t[i]) & (t <= t_end + LIFT_GRACE_S)
        rise = z[win].max(axis=0) - z[k0]
        b = int(np.argmax(rise))
        if not reopened and t[-1] - t[i] < TRUNC_S:
            outcome, block = "truncated", ""  # closing in the last second: outcome unknown
        elif rise[b] >= LIFT_M:
            outcome, block = "lift", BLOCKS[b]
        elif hidden.mean() > 0.5 or (not np.isnan(settled) and settled >= SHUT_M):
            outcome, block = "pinch", ""
        else:
            outcome, block = "empty", ""
        events.append({
            "t_close": float(t[i]), "t_reopen": float(t_end) if reopened else np.nan,
            "reopened": bool(reopened), "duration_s": float(t_end - t[i]),
            "settled_w_m": settled, "max_rise_m": float(rise[b]),
            "outcome": outcome, "block": block,
        })
        i = j + 1
    return events


def partial_reopens(t, w, rise_m=0.015):
    """Within closed runs: times the fingers re-open by >= rise_m from a local
    minimum without reaching OPEN_M, then close again (a re-squeeze)."""
    w = np.asarray(w, float)
    count, lo, rising = 0, None, False
    for x in w:
        if np.isnan(x) or x >= OPEN_M:
            lo, rising = None, False
            continue
        if lo is None or x < lo:
            if rising:
                count += 1
            lo, rising = x, False
        elif x - lo >= rise_m:
            rising = True
    return count


def episode_metrics(t, w, z):
    ev_all = close_events(t, w, z)
    ev = [e for e in ev_all if e["outcome"] != "truncated"]
    t = np.asarray(t, float)
    w = np.asarray(w, float)
    dt = np.median(np.diff(t))
    empty = [e for e in ev if e["outcome"] == "empty"]
    empty_re = [e for e in empty if e["reopened"]]
    last = ev[-1] if ev else None
    m = {
        "duration_s": float(t[-1] - t[0] + dt),
        "n_close": len(ev),
        "n_truncated": len(ev_all) - len(ev),
        "n_lift": sum(e["outcome"] == "lift" for e in ev),
        "n_pinch": sum(e["outcome"] == "pinch" for e in ev),
        "n_empty": len(empty),
        "n_empty_reopened": len(empty_re),
        "reopen_ratio_after_empty": (len(empty_re) / len(empty)) if empty else np.nan,
        "mean_s_to_reopen_after_empty": float(np.mean([e["duration_s"] for e in empty_re])) if empty_re else np.nan,
        "first_close_s": ev[0]["t_close"] if ev else np.nan,
        "last_close_s": last["t_close"] if last else np.nan,
        "last_close_hold_s": last["duration_s"] if last else np.nan,
        "ends_closed": bool(last and not last["reopened"]),
        # stuck: the episode ends with the gripper closed on nothing / on a block it never lifted
        "ends_closed_no_lift": bool(last and not last["reopened"] and last["outcome"] != "lift"),
        "last_close_outcome": last["outcome"] if last else "",
        "closed_fraction": float(np.mean(~(w >= OPEN_M))),
        "n_partial_reopen": partial_reopens(t, w),
        "blocks_lifted": ",".join(e["block"] for e in ev if e["outcome"] == "lift"),
        "close_times_s": ";".join(f"{e['t_close']:.2f}" for e in ev),
        "close_outcomes": ";".join(e["outcome"] for e in ev),
    }
    return m, ev_all
