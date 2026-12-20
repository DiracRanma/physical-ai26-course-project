# 07 · Gripper behaviour: does the policy open and close by time or by alignment?

## Purpose
Test the hypothesis that the ACT policy opens and closes the gripper by time / phase rather than by whether it is aligned with the block. It should explain two phenomena: repeated empty closes in Cloud's evaluation without temporal ensembling (phenomenon A), and a gripper that stays closed in Ella's evaluation with temporal ensembling (horizon 1) (phenomenon B).

## Date, status
- Date: 2026-12-18
- Status: **in progress**. The analysis and report are done (a Claude Code draft) and await human review: the image judgements in `video_check_ella.png` and `video_check_ella_events.png`, and the conclusions of `GRIPPER_REPORT.md`.

## Inputs
- Cloud (no temporal ensembling): HF `physical-ai26-toy-blocks/toy-blocks-eval-evidence-20261212-13`, local `evidence/outputs/course/20261212-act120/eval-results/D-0{1,2,5}0000/D01–D06/trace.npz` (A10K, A20K, A50K, 6 scenes each)
- Cloud wrist videos (only to validate the video method): `D-0{1,2,5}0000/D0{1..6}/wrist.mp4` from the same HF repo, 18 files, downloaded to a temporary folder, not into the repo
- Ella E1b (temporal ensembling): HF `mimimaomao11/toy-blocks-ella-eval` `videos-E1b/episode-01–08` → local `outputs/ella-videos-E1b/` (8 episodes, recorded separately, not a subset of the 48-episode E1b run)
- Demos: `datasets/glows/toy-blocks-merged-62-20261212`
- Taxonomy: `results/2026-12-16_failure-taxonomy/failure_taxonomy.csv` (not included in the repository; see that folder's README)

## How to reproduce
```bash
# repository root; default output: results/2026-12-18_gripper-behavior
python scripts/analysis/gripper_trace_cloud.py    # Cloud trace.npz -> cloud_*.csv (not included in the repo)
python scripts/analysis/gripper_video_ella.py --validate --cloud-wrist <dir of the downloaded Cloud wrist.mp4 files>
python scripts/analysis/gripper_video_ella.py     # Ella videos -> ella_*.csv, contact sheets
python scripts/analysis/gripper_demo_timing.py    # demos -> demo_close_times.csv, close_timing_vs_demo.csv, fig_c
python scripts/analysis/gripper_summary.py        # summary.csv, summary_by_group.csv, fig_a, fig_b
python scripts/analysis/redraw_public_figures.py  # the repository's fig_a and fig_c (Ella only), from the committed files
```
`gripper_summary.py` was re-run on 2026-12-18 after the folders were reorganised; `summary.csv` and `summary_by_group.csv` are byte-identical to before the move (this refers to the full `summary.csv`; the copy in the repository keeps only Ella's rows, see Outputs).

## Outputs
| File | Description |
| --- | --- |
| `GRIPPER_REPORT.md` | **Full report**: data, method, results, verdict, implications for data improvement, limitations |
| `summary.csv` | One row per episode; only Ella's 8 rows are included. The 18 Cloud rows are per-episode records of Cloud's evaluation (private HF dataset `physical-ai26-toy-blocks/toy-blocks-eval-evidence-20261212-13`, revision `3c9d53bf2e964e112d380f2910d7b440a9ef49b4`) |
| `summary_by_group.csv` | Totals per group, including the three Cloud groups (same columns) |
| `fig_a_gripper_timeline.png` | Gripper open/close timeline per episode, with lifts and empty closes marked. The copy in the repository shows only Ella's 8 episodes (drawn by `scripts/analysis/redraw_public_figures.py` with the original plotting code; the grey bands are the demos' close-time ranges); the version with Cloud's 18 episodes is not included |
| `fig_b_metrics.png` | not included: empty closes per episode, share of empty closes reopened afterwards, share carried to the box, with each of Cloud's 18 episodes as a dot (private HF dataset `physical-ai26-toy-blocks/toy-blocks-eval-evidence-20261212-13`, revision `3c9d53bf2e964e112d380f2910d7b440a9ef49b4`); the per-group values are in `summary_by_group.csv` and `GRIPPER_REPORT.md` §4.1 |
| `fig_c_close_times_vs_demo.png` | Model close times vs demo close times. The copy in the repository shows only Ella's close events (drawn by `scripts/analysis/redraw_public_figures.py`; the demo row marks the two close times that occur in each slot); the version with Cloud's events is not included |
| `cloud_episodes.csv`, `cloud_events.csv`, `cloud_timeseries.csv`, `cloud_chunk_profile.csv`, `cloud_cmd_flips.csv` | not included: Cloud per episode / per close event / 0.5 s time series, gripper command inside chunks and command flips, computed from `trace.npz` of the private HF dataset `physical-ai26-toy-blocks/toy-blocks-eval-evidence-20261212-13`, revision `3c9d53bf2e964e112d380f2910d7b440a9ef49b4`; regenerate with `scripts/analysis/gripper_trace_cloud.py` |
| `ella_episodes.csv`, `ella_events.csv`, `ella_timeseries.csv` | Same for Ella; `*_step0.0833333.csv` is the 12 fps sensitivity analysis |
| `video_validation.csv`, `video_check_cloud_vs_truth.png` | not included: per-frame validation of the video method against Cloud's joint ground truth, and frames of Cloud's wrist videos (same private dataset); regenerate with `gripper_video_ella.py --validate`. The result is summarised in `GRIPPER_REPORT.md` (**Validation**) |
| `video_check_ella.png`, `video_check_ella_tiles.csv`, `video_check_ella_events.png` | Visual check of Ella's image judgements (**awaiting human review**) |
| `close_timing_vs_demo.csv` | Model closes compared with the demo close times; only Ella's 20 rows are included (the 50 Cloud rows are not, as for `summary.csv`) |
| `demo_close_times.csv` | not included: close and reopen times of every demo (private HF dataset `physical-ai26-toy-blocks/toy-blocks-merged-62-20261212`, revision `9970de4e9eed710acc01ddbaf9dea2a2edb55379`) |

## Results (from `GRIPPER_REPORT.md`, `summary_by_group.csv`)
| | Cloud A10K | Cloud A20K | Cloud A50K | Ella E1b (TE) |
| --- | --- | --- | --- | --- |
| Episodes (successes) | 6 (0) | 6 (0) | 6 (0) | 8 (2) |
| Empty closes | 5 | 6 | 35 | 12 |
| Reopened after an empty close | 0/5 | 0/6 | 31/35 (89%) | 8/12 (67%) |
| Carried to the box after an empty close | 0/5 | 0/6 | 0/35 | 8/12 (7 opened above the box) |

- Video method validation: open/closed judgement correct in 2,159 / 2,160 (99.95%), opening error MAE 1.0 mm.
- Of A50K's 227 "closed → open" command flips, 140 (62%) are at step 0 of a new action chunk (3.3% expected under a uniform distribution).
- Ella's median interval between consecutive closes is 12.75 s (demos 13.5 s); closes after the first are closer to the demo close times than uniform random (p ≈ 0.003).
- The smallest finger opening at a demo close is 28.9 mm; "empty close, fingers fully shut" (about 0.2 mm) never occurs in the training data.
- Ella: the 2 episodes whose first close lifted a block both succeeded; all 6 episodes whose first close was empty failed.

## Conclusion
The hypothesis is **partly supported**: with temporal ensembling, closes follow the demo timetable, and after an empty close the policy carries the empty gripper to the box as the routine says; without temporal ensembling the gripper command jumps towards "open" at the start of every new action chunk, but only A50K jumps past 0 and closes empty repeatedly. "Staying closed" is not specific to temporal ensembling (Cloud A10K/A20K without temporal ensembling also never release, 11/11). E2 may improve the alignment of the first grasp, but it cannot teach the model what to do after an empty close; we recommend a small trial of "empty close → open → re-grasp" recovery demos (a recommendation, not verified).

## Limitations
- Small samples (6 scenes per Cloud checkpoint, 8 Ella episodes); for example, the Wilson 95% interval of 8/12 is about 39–86%.
- Cloud and Ella differ in more than temporal ensembling: checkpoint, scenes, date and measurement method all differ, so the differences cannot be attributed to temporal ensembling.
- Ella has no command log; the gripper state is judged from the wrist video, validated on Cloud's videos.
- The uniform random baseline treats closes as independent events, so the p-value is optimistic.
- See sections 3.2 and 7 of `GRIPPER_REPORT.md`.

## Related
- [`../2026-12-16_failure-taxonomy/`](../2026-12-16_failure-taxonomy/): `gripper_summary.py` reads its `failure_taxonomy.csv` (not included).
- [`../2026-12-16_demo-quality-62/`](../2026-12-16_demo-quality-62/): the demos' fixed timetable (closes at 6.75 / 20.25 / 33.75 s).
- [`../2026-12-16_vision-check/`](../2026-12-16_vision-check/): the first close position partly follows the green bridge; the FK is imported by `gripper_trace_cloud.py`.
- [`../2026-12-17_eval-E1-E1d/`](../2026-12-17_eval-E1-E1d/): E1b's setup and success rate.
- [`../../e2/`](../../e2/): section 6 of this report discusses what E2 can and cannot improve.
- Index: [`../README.md`](../README.md)
