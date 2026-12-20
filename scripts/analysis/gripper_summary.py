"""Combine the Cloud (trace) and Ella (video) gripper results: summary.csv and figures a, b.

Inputs (in --out, from gripper_trace_cloud.py, gripper_video_ella.py, gripper_demo_timing.py):
  cloud_episodes.csv, cloud_events.csv, cloud_timeseries.csv (not in the repository: derived from Cloud's
  private evaluation data; run gripper_trace_cloud.py first)
  ella_episodes.csv, ella_events.csv, ella_timeseries.csv, demo_close_times.csv
Outputs:
  summary.csv                    one row per episode, both groups, same columns
  fig_a_gripper_timeline.png     per-episode open / closed timeline, each close marked by outcome
  fig_b_metrics.png              empty closes per episode; share of empty closes reopened;
                                 share of empty closes carried to the box

Usage (repo root):
  python scripts/analysis/gripper_summary.py --out results/2026-12-18_gripper-behavior \
      --taxonomy results/2026-12-16_failure-taxonomy/failure_taxonomy.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gripper_common import OPEN_M  # noqa: E402
from gripper_demo_timing import OUTCOME_STYLE  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#ececec"
GROUP_STYLE = {  # condition identity: colour + hatch + marker (never colour alone)
    "Cloud": dict(color="#257de0", hatch="", marker="o", label="Cloud: no temporal ensembling, 30-step chunks"),
    "Ella": dict(color="#f47230", hatch="////", marker="s", label="Ella E1b: temporal ensembling, horizon 1"),
}
COLS = ["group", "checkpoint", "episode", "status", "duration_s", "n_close", "n_lift", "n_pinch", "n_empty",
        "n_empty_reopened", "reopen_ratio_after_empty", "mean_s_to_reopen_after_empty", "n_empty_visited_box",
        "n_empty_reopened_over_box", "first_close_s", "last_close_s", "last_close_hold_s", "ends_closed",
        "ends_closed_no_lift", "closed_fraction", "n_partial_reopen", "n_truncated", "blocks_lifted",
        "close_times_s", "close_outcomes",
        # Cloud only (full 60 Hz trace / policy command / forward kinematics)
        "n_close_60hz", "n_empty_60hz", "n_empty_reopened_60hz", "n_partial_reopen_60hz", "n_cmd_sign_changes",
        "tcp_rise_after_empty_m", "tcp_xy_travel_after_empty_m",
        # Ella only
        "frames_pads_hidden"]


def cloud_status(taxonomy):
    if not taxonomy or not os.path.exists(taxonomy):
        return {}
    t = pd.read_csv(taxonomy)
    t["checkpoint"] = t.checkpoint.str.split(" ").str[0]
    ok = (t[["green_result", "blue_result", "red_result"]] == "in_box").all(axis=1)
    return {(c, s): ("succeeded" if o else "failed") for c, s, o in zip(t.checkpoint, t.scene, ok)}


def build_summary(out, taxonomy):
    c = pd.read_csv(os.path.join(out, "cloud_episodes.csv"))
    st = cloud_status(taxonomy)
    c["status"] = [st.get((k, e), "") for k, e in zip(c.checkpoint, c.episode)]
    e = pd.read_csv(os.path.join(out, "ella_episodes.csv"))
    s = pd.concat([c, e], ignore_index=True)
    s = s[[k for k in COLS if k in s.columns]]
    s.to_csv(os.path.join(out, "summary.csv"), index=False)
    return s


def rows_of(s):
    return [(("Cloud" if g.startswith("Cloud") else "Ella"), k, e) for g, k, e in zip(s.group, s.checkpoint, s.episode)]


def plot_timeline(out, s, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    cts = pd.read_csv(os.path.join(out, "cloud_timeseries.csv"))
    ets = pd.read_csv(os.path.join(out, "ella_timeseries.csv"))
    cev = pd.read_csv(os.path.join(out, "cloud_events.csv"))
    eev = pd.read_csv(os.path.join(out, "ella_events.csv"))
    demo = pd.read_csv(os.path.join(out, "demo_close_times.csv"))
    rows = rows_of(s)
    fig, ax = plt.subplots(figsize=(12, 0.36 * len(rows) + 2.2))
    for lo, hi in demo.groupby("slot").t_close.agg(["min", "max"]).values:
        ax.axvspan(lo - 0.05, hi + 0.05, color="#e3e3e3", lw=0, zorder=0)
    labels, prev = [], None
    for i, (grp, ck, ep) in enumerate(rows):
        y = len(rows) - 1 - i
        if grp == "Cloud":
            ts = cts[(cts.checkpoint == ck) & (cts.episode == ep)]
            ev = cev[(cev.checkpoint == ck) & (cev.episode == ep)]
        else:
            ts = ets[ets.episode == ep]
            ev = eev[eev.episode == ep]
        t_end = ts.t.max() + 0.5
        ax.plot([0, t_end], [y, y], color="#c8c8c8", lw=1, zorder=1)  # open = thin line
        ax.plot([t_end, t_end], [y - 0.3, y + 0.3], color=INK2, lw=1, zorder=1)  # episode end
        for r in ev.itertuples():
            if r.outcome == "truncated":
                continue
            stl = OUTCOME_STYLE[r.outcome]
            end = r.t_reopen if r.reopened else t_end
            ax.barh(y, end - r.t_close, left=r.t_close, height=0.56, color=stl["color"], alpha=0.85,
                    hatch=stl["hatch"], edgecolor="white", linewidth=0.6, zorder=2)
            ax.scatter([r.t_close], [y], marker=stl["marker"], s=42, color=stl["color"], edgecolor=INK,
                       linewidth=0.7, zorder=4)
        if prev is not None and (grp, ck) != prev:
            ax.axhline(y + 0.5, color="#bdbdbd", lw=0.6)
        prev = (grp, ck)
        status = s[(s.checkpoint == ck) & (s.episode == ep)].status.iloc[0]
        tag = " (success)" if status == "succeeded" else ""
        name = f"Cloud {ck} {ep}" if grp == "Cloud" else f"Ella E1b {ep.replace('episode-', 'ep')}"
        labels.append(name + tag)
    ax.set_yticks(range(len(rows) - 1, -1, -1))
    ax.set_yticklabels(labels, fontsize=8, color=INK)
    ax.set_xlim(0, 61)
    ax.set_ylim(-0.8, len(rows) - 0.2)
    ax.set_xlabel("time in episode (s)", color=INK)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    used = set(cev.outcome) | set(eev.outcome)
    handles = [Patch(facecolor=st["color"], hatch=st["hatch"], edgecolor="white",
                     label=f"closed: {st['label'].replace('closed ', '')}") for o, st in OUTCOME_STYLE.items() if o in used]
    handles += [Line2D([], [], color="#c8c8c8", lw=1, label="open (fingers >= 60 mm)"),
                Patch(facecolor="#e3e3e3", label="demo close times (62 demos)")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, -0.05 - 0.6 / len(rows)), ncol=3,
              fontsize=8, frameon=False)
    ax.set_title("Gripper open / closed per episode. Bar = one close, from closing until it reopens "
                 "(or the episode ends); marker = moment of closing", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_metrics(s, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    s = s.copy()
    s["cond"] = np.where(s.group.str.startswith("Cloud"), "Cloud", "Ella")
    s["xlabel"] = np.where(s.cond == "Cloud", "Cloud " + s.checkpoint, "Ella E1b\n(A10K, TE)")
    order = ["Cloud A10K", "Cloud A20K", "Cloud A50K", "Ella E1b\n(A10K, TE)"]
    rng = np.random.default_rng(3)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))

    # (1) empty closes per episode: bar = mean, dots = episodes
    ax = axes[0]
    for x, lab in enumerate(order):
        g = s[s.xlabel == lab]
        st = GROUP_STYLE[g.cond.iloc[0]]
        m = g.n_empty.mean()
        ax.bar(x, m, width=0.62, color=st["color"], alpha=0.35, hatch=st["hatch"], edgecolor=st["color"], lw=0.8)
        ax.scatter(x + rng.uniform(-0.16, 0.16, len(g)), g.n_empty, marker=st["marker"], s=30, color=st["color"],
                   edgecolor=INK, linewidth=0.6, zorder=3)
        ax.text(x, max(m, g.n_empty.max()) + 0.6, f"mean {m:.1f}\n(n={len(g)} ep.)", ha="center", va="bottom",
                fontsize=8, color=INK)
    ax.set_ylabel("empty closes per episode", color=INK)
    ax.set_title("(1) Empty closes (closed on nothing)", fontsize=10, loc="left", color=INK)
    ax.set_ylim(0, s.n_empty.max() + 4)

    # (2) and (3): pooled shares over all empty closes of the group, label k / n
    for ax, num, title in ((axes[1], "n_empty_reopened", "(2) Empty closes that reopened afterwards"),
                           (axes[2], "n_empty_visited_box", "(3) Empty closes carried to the box")):
        for x, lab in enumerate(order):
            g = s[s.xlabel == lab]
            st = GROUP_STYLE[g.cond.iloc[0]]
            k, n = int(g[num].sum()), int(g.n_empty.sum())
            r = k / n if n else np.nan
            ax.bar(x, r, width=0.62, color=st["color"], alpha=0.8, hatch=st["hatch"], edgecolor="white", lw=0.8)
            ax.text(x, (r if n else 0) + 0.03, f"{k} / {n}\n({100 * r:.0f}%)" if n else "no empty\ncloses",
                    ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_ylim(0, 1.18)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
        ax.set_ylabel("share of all empty closes in the group", color=INK)
        ax.set_title(title, fontsize=10, loc="left", color=INK)
    for ax in axes:
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order, fontsize=8, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    handles = [Patch(facecolor=st["color"], alpha=0.8, hatch=st["hatch"], edgecolor="white", label=st["label"])
               for st in GROUP_STYLE.values()]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.suptitle("Gripper behaviour after closing on nothing: Cloud (6 scenes per checkpoint) vs Ella E1b (8 episodes)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/2026-12-18_gripper-behavior")
    ap.add_argument("--taxonomy", default="results/2026-12-16_failure-taxonomy/failure_taxonomy.csv")
    args = ap.parse_args()
    s = build_summary(args.out, args.taxonomy)
    plot_timeline(args.out, s, os.path.join(args.out, "fig_a_gripper_timeline.png"))
    plot_metrics(s, os.path.join(args.out, "fig_b_metrics.png"))
    s["set"] = np.where(s.group.str.startswith("Cloud"), "Cloud " + s.checkpoint, "Ella E1b")
    agg = s.groupby("set").agg(
        episodes=("episode", "size"), succeeded=("status", lambda x: int((x == "succeeded").sum())),
        closes=("n_close", "sum"), lifts=("n_lift", "sum"), empty=("n_empty", "sum"),
        empty_per_ep=("n_empty", "mean"), empty_reopened=("n_empty_reopened", "sum"),
        empty_to_box=("n_empty_visited_box", "sum"), empty_reopen_over_box=("n_empty_reopened_over_box", "sum"),
        s_to_reopen=("mean_s_to_reopen_after_empty", "mean"), ends_closed_no_lift=("ends_closed_no_lift", "sum"),
        last_hold_s=("last_close_hold_s", "median"), first_close_s=("first_close_s", "mean"))
    agg["reopen_ratio"] = agg["empty_reopened"] / agg["empty"]
    agg.round(2).to_csv(os.path.join(args.out, "summary_by_group.csv"))
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(agg.round(2).to_string())


if __name__ == "__main__":
    main()
