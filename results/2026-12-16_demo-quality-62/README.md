# 02 · Demonstration quality check (merged-62)

## Purpose
Are the 62 scripted demos clean (no empty closes or re-grasps, no pushed blocks, no jumps or odd durations), and do they all follow the same routine?

## Date, status
- Date: 2026-12-16 (from the file modification time 17:44; there is no date inside the files)
- Status: done

## Inputs
- Dataset: `datasets/glows/toy-blocks-merged-62-20261212` (the HF dataset of the same name; only `meta/` and `data/` are read, no videos)

## How to reproduce
```bash
python scripts/analysis/demo_quality.py \
    --dataset datasets/glows/toy-blocks-merged-62-20261212 \
    --out results/2026-12-16_demo-quality-62
```

## Outputs
| File | Description |
| --- | --- |
| `summary.txt` | Summary table over all 62 demos and the counts of flagged episodes (the per-episode list is not included) |
| `per_episode.csv` | not included: one row per demo (private HF dataset `physical-ai26-toy-blocks/toy-blocks-merged-62-20261212`, revision `9970de4e9eed710acc01ddbaf9dea2a2edb55379`): duration, number of closes, empty closes, close time / push distance / lift height per block, grasp order, flags |
| `demo_quality.png` | not included: distribution of each metric, drawn from the per-demo values (private HF dataset `physical-ai26-toy-blocks/toy-blocks-merged-62-20261212`, revision `9970de4e9eed710acc01ddbaf9dea2a2edb55379`); the summary is in `summary.txt` |
| `push_before_grasp.png` | not included: how far each block was pushed before its grasp, with single demos drawn as outliers (same dataset); the ranges are under Results |

## Results (from `summary.txt` and `per_episode.csv`; the latter is not included)
- 62 demos, 60 fps; mean duration 42.67 s (40.42–42.92 s).
- Every demo has 3 closes and **0 empty closes**; grasp order is green → blue → red in 62/62.
- Close times (median): green 6.75 s, blue 20.25 s, red 33.75 s (ranges 5.75–6.75, 19.25–20.25, 32.75–33.75 s).
- Pushed before the grasp: green at most 0.41 mm, blue always 2.09 mm, red at most 1.10 mm.
- Lift height: green about 221 mm, blue about 283 mm, red about 282 mm.
- Flagged 18/62: 13 with a large single-step joint jump (`largest_jump_outlier`, caused by the script switching phases), 6 with a duration of 40.42 s (`duration_outlier`); 62/62 have a single-step jump > 0.05 rad.

## Conclusion
The demos are clean but completely uniform: fixed order, fixed timetable (close times differ by less than 1 s), and no empty close or re-grasp at all. So the model cannot learn from this data what to do after an empty close, and time and stage are completely tied together in the data. This observation is the starting point of the hypothesis in [`../2026-12-18_gripper-behavior/`](../2026-12-18_gripper-behavior/).

## Limitations
- "Empty close" is judged from block height (a rise > 2 cm during the close counts as a grasp), not from video.
- The flag thresholds (robust z-score of 3, 0.05 rad) are rules of thumb.
- The date comes from file modification times.

## Related
- [`../verification-62/`](../verification-62/): coverage of the same dataset.
- [`../2026-12-18_gripper-behavior/`](../2026-12-18_gripper-behavior/): the demos' fixed timetable vs the model's close times.
- Index: [`../README.md`](../README.md)
