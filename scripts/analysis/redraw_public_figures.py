"""Redraw the public versions of three figures from committed data only.

The original figures also plotted Cloud rollouts and the 62 merged-62 demos one by one.
Those per-episode inputs are not in this repository. This script calls the original,
unchanged plotting code with the author's own (Ella) rows plus demo aggregates:

  results/2026-12-18_gripper-behavior/fig_a_gripper_timeline.png
      gripper_summary.plot_timeline, Ella E1b episodes only
  results/2026-12-18_gripper-behavior/fig_c_close_times_vs_demo.png
      gripper_demo_timing.plot, Ella E1b close events only
  e3/scenes_preview.png
      e3/preview_scenes.py, run without the merged-62 dataset (the grey points drop out)

Demo aggregates used (merged-62 action[:, 7], from gripper_demo_timing.py): in each of the
three close slots the demos close at exactly two times, 1 s apart
(5.75 / 6.75, 19.25 / 20.25, 32.75 / 33.75 s); the per-slot medians are 6.75, 20.25 and
33.75 s. These give the same grey bands, the same demo tick positions and the same
labels as the original figures.

Usage (repo root):
  python scripts/analysis/redraw_public_figures.py
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import gripper_demo_timing  # noqa: E402
import gripper_summary  # noqa: E402

GRIP = os.path.join(ROOT, "results/2026-12-18_gripper-behavior")
DEMO_CLOSE_S = {0: (5.75, 6.75), 1: (19.25, 20.25), 2: (32.75, 33.75)}  # slot -> the two demo close times
DEMO_CENTRES = np.array([6.75, 20.25, 33.75])  # per-slot medians


def demo_frame():
    return pd.DataFrame([(k, t) for k, ts in DEMO_CLOSE_S.items() for t in ts], columns=["slot", "t_close"])


def fig_a():
    s = pd.read_csv(os.path.join(GRIP, "summary.csv"))
    s = s[s.group.str.startswith("Ella")]
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("ella_timeseries.csv", "ella_events.csv"):
            pd.read_csv(os.path.join(GRIP, name)).to_csv(os.path.join(tmp, name), index=False)
        pd.DataFrame(columns=["checkpoint", "episode", "t"]).to_csv(os.path.join(tmp, "cloud_timeseries.csv"),
                                                                     index=False)
        pd.DataFrame(columns=["checkpoint", "episode", "t_close", "t_reopen", "reopened", "outcome"]).to_csv(
            os.path.join(tmp, "cloud_events.csv"), index=False)
        demo_frame().to_csv(os.path.join(tmp, "demo_close_times.csv"), index=False)
        gripper_summary.plot_timeline(tmp, s, os.path.join(GRIP, "fig_a_gripper_timeline.png"))


def fig_c():
    ev = pd.read_csv(os.path.join(GRIP, "close_timing_vs_demo.csv"))
    ev = ev[ev.set == "Ella E1b"]
    gripper_demo_timing.plot(ev, demo_frame(), DEMO_CENTRES, os.path.join(GRIP, "fig_c_close_times_vs_demo.png"))


def e3_scenes():
    missing = os.path.join(ROOT, "e3", "no-such-path")
    subprocess.run([sys.executable, os.path.join(ROOT, "e3", "preview_scenes.py"),
                    "--dataset", missing, "--miss-csv", missing + ".csv"], check=True, cwd=ROOT)


if __name__ == "__main__":
    fig_a()
    fig_c()
    e3_scenes()
