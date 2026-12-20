"""Do the policies close the gripper at the demonstrations' close times, aligned or not?

Demo close / reopen times come from merged-62 action[:, 7] (scripted: -1 close, +1 open,
60 Hz). Model close events come from cloud_events.csv and ella_events.csv (written by
gripper_trace_cloud.py and gripper_video_ella.py). cloud_events.csv is derived from Cloud's private
evaluation data and is not in the repository: run gripper_trace_cloud.py first.

Outputs (in --out):
  demo_close_times.csv      one row per demo grasp (episode, block slot 1-3, close / reopen s)
  close_timing_vs_demo.csv  one row per model close event, with the nearest demo close slot
                            and the offset to it
  fig_c_close_times_vs_demo.png
Prints: demo timing, offsets by group and outcome, a uniform-time baseline for the
offsets, intervals between consecutive closes, and closed durations.

Usage (repo root):
  python scripts/analysis/gripper_demo_timing.py \
      --dataset datasets/glows/toy-blocks-merged-62-20261212 --out results/2026-12-18_gripper-behavior
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

OUTCOME_STYLE = {  # palette slots 1-3 + a distinct marker and hatch each (not colour alone)
    "lift": dict(color="#257de0", marker="o", hatch="", label="closed on a block, lifted it"),
    "empty": dict(color="#f47230", marker="X", hatch="////", label="closed on nothing (empty)"),
    "pinch": dict(color="#00b894", marker="D", hatch="....", label="closed on a block, no lift"),
}


def demo_times(dataset):
    fps = json.load(open(os.path.join(dataset, "meta/info.json")))["fps"]
    files = sorted(glob.glob(os.path.join(dataset, "data/**/*.parquet"), recursive=True))
    df = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "action", "observation.state"])
                    for f in files]).sort_values(["episode_index", "frame_index"])
    rows = []
    for ep, e in df.groupby("episode_index"):
        a = np.stack(e["action"].values)[:, 7]
        s = np.stack(e["observation.state"].values)
        w = s[:, 7] + s[:, 8]
        close = np.where((a[1:] < 0) & (a[:-1] >= 0))[0] + 1
        reopen = np.where((a[1:] >= 0) & (a[:-1] < 0))[0] + 1
        for k, c in enumerate(close):
            r = reopen[reopen > c]
            end = r[0] if len(r) else len(a)
            rows.append({"episode": int(ep), "slot": k + 1, "t_close": c / fps,
                         "t_reopen": end / fps if len(r) else np.nan, "closed_s": (end - c) / fps,
                         "min_w_closed_m": float(w[c:end].min()), "episode_s": len(a) / fps})
    return pd.DataFrame(rows)


def nearest(t, centres):
    d = t[:, None] - centres[None, :]
    k = np.abs(d).argmin(1)
    return k + 1, d[np.arange(len(t)), k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="datasets/glows/toy-blocks-merged-62-20261212")
    ap.add_argument("--out", default="results/2026-12-18_gripper-behavior")
    args = ap.parse_args()

    demo = demo_times(args.dataset)
    demo.to_csv(os.path.join(args.out, "demo_close_times.csv"), index=False)
    centres = demo.groupby("slot").t_close.median().values
    print("demos:", demo.episode.nunique(), "episodes,", len(demo), "grasps")
    print(demo.groupby("slot").agg(close_median=("t_close", "median"), close_min=("t_close", "min"),
                                   close_max=("t_close", "max"), closed_s=("closed_s", "median"),
                                   min_w_mm=("min_w_closed_m", lambda x: 1000 * x.min())).round(2).to_string())
    demo_interval = np.diff(centres).mean()

    cl = pd.read_csv(os.path.join(args.out, "cloud_events.csv"))
    el = pd.read_csv(os.path.join(args.out, "ella_events.csv"))
    cl["set"] = "Cloud " + cl.checkpoint
    el["set"] = "Ella E1b"
    ev = pd.concat([cl, el], ignore_index=True)
    ev = ev[ev.outcome != "truncated"].copy()
    ev["slot"], ev["offset_s"] = nearest(ev.t_close.values, centres)
    ev["abs_offset_s"] = ev.offset_s.abs()
    ev.to_csv(os.path.join(args.out, "close_timing_vs_demo.csv"), index=False)

    print(f"\ndemo close times (median per slot): {np.round(centres, 2)}; interval {demo_interval:.2f} s")
    print("\nOffset of each model close to the nearest demo close time (s):")
    print(ev.groupby(["set", "outcome"]).agg(n=("offset_s", "size"), median_offset=("offset_s", "median"),
                                             median_abs=("abs_offset_s", "median")).round(2).to_string())
    # first close of each episode vs the demo's first close
    first = ev.sort_values("t_close").groupby(["set", "episode"]).first().reset_index()
    print("\nFirst close per episode (s): ")
    print(first.groupby("set").t_close.describe()[["count", "mean", "min", "max"]].round(2).to_string())

    # baseline: same number of closes at uniform random times over 2 s .. 60 s
    rng = np.random.default_rng(0)
    print("\nUniform-time baseline for |offset| (closes after the first close of each episode):")
    for name, g in ev.groupby("set"):
        later = g[g.t_close > g.groupby("episode").t_close.transform("min")]
        if len(later) < 2:
            continue
        obs = later.abs_offset_s.mean()
        sims = np.array([np.abs(nearest(rng.uniform(2, 60, len(later)), centres)[1]).mean() for _ in range(20000)])
        print(f"  {name}: n={len(later)} observed mean |offset| {obs:.2f} s; uniform baseline mean "
              f"{sims.mean():.2f} s; share of baseline runs <= observed {np.mean(sims <= obs):.4f}")

    print("\nIntervals between consecutive closes in an episode (s):")
    iv = []
    for (s, e), g in ev.groupby(["set", "episode"]):
        t = np.sort(g.t_close.values)
        for a, b in zip(t[:-1], t[1:]):
            iv.append({"set": s, "episode": e, "interval_s": b - a})
    iv = pd.DataFrame(iv)
    if len(iv):
        print(iv.groupby("set").interval_s.describe()[["count", "50%", "min", "max"]].round(2).to_string())
    print(f"  demo interval: {demo_interval:.2f} s")
    print("\nClosed duration until reopen (s), reopened events only; demo:", round(demo.closed_s.median(), 2))
    print(ev[ev.reopened].groupby(["set", "outcome"]).duration_s.describe()[["count", "50%", "min", "max"]]
          .round(2).to_string())

    plot(ev, demo, centres, os.path.join(args.out, "fig_c_close_times_vs_demo.png"))


def plot(ev, demo, centres, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    sets = ["Cloud A10K", "Cloud A20K", "Cloud A50K", "Ella E1b"]
    rows = []
    for s in sets:
        for e in sorted(ev[ev.set == s].episode.unique()):
            rows.append((s, e))
    fig, ax = plt.subplots(figsize=(11, 0.28 * (len(rows) + 3) + 1.4))
    ink, ink2 = "#191919", "#666666"
    for c, (lo, hi) in zip(centres, demo.groupby("slot").t_close.agg(["min", "max"]).values):
        ax.axvspan(lo - 0.05, hi + 0.05, color="#e3e3e3", zorder=0, lw=0)
    # demo row: every demo close time
    y0 = len(rows) + 1
    ax.scatter(demo.t_close, np.full(len(demo), y0), marker="|", s=120, color=ink, lw=1, zorder=3)
    for k, c in enumerate(centres, 1):
        ax.text(c, y0 + 0.75, f"demo close #{k}\n{c:.2f} s", ha="center", va="bottom", fontsize=8, color=ink2)
    labels = [f"62 demos"]
    yt = [y0]
    prev = None
    for i, (s, e) in enumerate(rows):
        y = len(rows) - i - 1
        g = ev[(ev.set == s) & (ev.episode == e)]
        for outcome, st in OUTCOME_STYLE.items():
            gg = g[g.outcome == outcome]
            ax.scatter(gg.t_close, np.full(len(gg), y), marker=st["marker"], s=46, color=st["color"],
                       edgecolor="white", linewidth=0.8, zorder=4)
        if prev is not None and s != prev:
            ax.axhline(y + 0.5, color="#bdbdbd", lw=0.6)
        prev = s
        labels.append(f"{s}  {e.replace('episode-', 'ep')}")
        yt.append(y)
    ax.set_yticks(yt)
    ax.set_yticklabels(labels, fontsize=8, color=ink)
    ax.set_xlim(0, 60)
    ax.set_ylim(-1, y0 + 2.2)
    ax.set_xlabel("time in episode (s)", color=ink)
    ax.grid(axis="x", color="#ececec", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles = [Line2D([], [], ls="", marker=st["marker"], color=st["color"], markersize=8, label=st["label"])
               for o, st in OUTCOME_STYLE.items() if (ev.outcome == o).any()]
    handles.append(Line2D([], [], ls="", marker="|", color=ink, markersize=10, label="demo close (each demo)"))
    handles.append(plt.Rectangle((0, 0), 1, 1, color="#e3e3e3", label="range of demo close times"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.07 - 1.0 / (len(rows) + 6)), ncol=3,
              fontsize=8, frameon=False)
    ax.set_title("When does the gripper close? Each model close event vs the demonstrations' close times",
                 fontsize=10, color=ink, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
