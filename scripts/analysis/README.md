# scripts/analysis · Analysis scripts

## Purpose
Analysis code for data verification and diagnosis. The code stays here; outputs go to `results/<date>_<experiment>/`. The table below lists what each script does and which experiment uses it.

## Date, status
- Date: 2026-12-16 to 2026-12-18 (per experiment)
- Status: in use. During the 2026-12-18 folder reorganisation only the docstrings and the result paths in the default `--out`/`--taxonomy` values were updated; no calculation logic changed.

## Inputs
- Demos: `datasets/glows/toy-blocks-merged-62-20261212`
- Cloud evaluation evidence: `evidence/outputs/course/20261212-act120/eval-results` (HF `physical-ai26-toy-blocks/toy-blocks-eval-evidence-20261212-13`)
- Ella's evaluations: `outputs/rollout/ella-eval/*.jsonl`, `outputs/ella-videos-E1b/` (HF `mimimaomao11/toy-blocks-ella-eval`)

## Scripts
| script | what it does | used by | main inputs → outputs |
| --- | --- | --- | --- |
| `demo_quality.py` | checks each demo: duration, number of closes, empty grasps, how far blocks are pushed before the grasp, lift height, action jumps; flags anomalous episodes | [`02 demo-quality-62`](../../results/2026-12-16_demo-quality-62/) | merged-62 `meta/`, `data/` → `summary.txt`, `per_episode.csv` (not included), 2 figures (not included) |
| `vision_check.py` | computes the TCP position at the first close with Franka FK and regresses it on the green-bridge start position (slope ≈1 means the policy uses the image, ≈0 means it does not); FK is first validated on the demos | [`04 vision-check`](../../results/2026-12-16_vision-check/); the FK is also imported by `gripper_trace_cloud.py` | merged-62, Cloud `trace.npz` → regression results and a figure (not included) |
| `factor_success.py` | success rate vs start factors (block position 3×3 cells, lighting 3×3), Fisher tests; the grid rule is also reused by `e2/` | [`05 eval-E1-E1d`](../../results/2026-12-17_eval-E1-E1d/) (`factor-analysis/`, `factor-analysis-E1c/`) | rollout `*.jsonl` → `summary.txt`, `per_episode.csv` |
| `eval_summary_stats.py` | the numbers in `EVAL_SUMMARY_20261217.md`: Wilson 95% CI, pairwise Fisher p, green-bridge position distribution of the training data (imports `factor_success.py`) | [`05 eval-E1-E1d`](../../results/2026-12-17_eval-E1-E1d/) | rollout `*.jsonl`, merged-62 → prints only |
| `gripper_common.py` | shared close-event and metric rules (open ≥ 60 mm, fully shut < 12 mm, lift = rise ≥ 20 mm) | [`07 gripper-behavior`](../../results/2026-12-18_gripper-behavior/) | imported by the two below |
| `gripper_trace_cloud.py` | gripper behaviour in Cloud's evaluations (no temporal ensembling): events, command inside chunks, command flip positions | 07 gripper-behavior | `trace.npz` → `cloud_*.csv` (not committed: derived from Cloud's private data) |
| `gripper_video_ella.py` | gripper opening from wrist video (white balance, pad template); `--validate` checks it against ground truth on Cloud's videos | 07 gripper-behavior | `wrist.mp4` (Ella; Cloud for validation) → `ella_*.csv`, `video_*` |
| `gripper_demo_timing.py` | demo close/open times; model close times vs demos and a uniform random baseline | 07 gripper-behavior | merged-62, `cloud_events.csv` (from `gripper_trace_cloud.py`, not committed), `ella_events.csv` → `demo_close_times.csv` (not included), `close_timing_vs_demo.csv` (Ella's rows only in the repository), fig c (see `redraw_public_figures.py`) |
| `gripper_summary.py` | combines the two groups' results | 07 gripper-behavior | the CSVs above, `results/2026-12-16_failure-taxonomy/failure_taxonomy.csv` (not included) → `summary.csv` (Ella's rows only in the repository), `summary_by_group.csv`, fig a (see `redraw_public_figures.py`), fig b (not included) |
| `redraw_public_figures.py` | redraws the repository's copies of fig a, fig c and `e3/scenes_preview.png` with the original plotting code, from the committed Ella files and demo close-time aggregates only | 07 gripper-behavior, `e3/` | `summary.csv`, `ella_*.csv`, `close_timing_vs_demo.csv` → `fig_a_gripper_timeline.png`, `fig_c_close_times_vs_demo.png`, `e3/scenes_preview.png` |
| `yaw72_verify.py` | checksums, integrity, yaw/position/lighting coverage, duplicates and first-grasp acceptance of Cloud's 72 yaw demos | [`15 yaw72-verify`](../../results/2026-12-22_yaw72-verify/) | the private 72-demo dataset → `summary.json`, per-scene CSVs (only `coverage_full.csv` committed) |
| `yaw25_verify.py` | the same checks for the ds8/ds12 bounded-yaw demos; measures green/red yaw and position from the grasp (FK calibrated on the 72 demos) | [`16 yaw25-verify`](../../results/2026-12-22_yaw25-verify/) | the private ds8/ds12 datasets → `summary.json` (committed), per-episode files and `train_scenes.json` (not committed) |
| `yaw_official192.py` | scratch-182 official seed-42 runs, train72 yaw coverage, overlap of the angle test sets | [`17 yaw-official192`](../../results/2026-12-22_yaw-official192/) | Cloud's angle-data package → `official192_runs.csv`, `summary.json` (committed), per-scene CSVs (not committed) |
| `yaw25_eval_tables.py` | tables and the green-yaw figure of the ±25° evaluation | [`18 yaw25-eval`](../../results/2026-12-23_yaw25-eval/) | `yaw25_result.json` → `runs.csv`, `comparisons.csv`, `green_yaw_bins.csv`, `figures/green-yaw-bins.png` |
| `r68_final_check.py` | overlap of the NORMAL_PAIRED and YAW25_HARD scenes with R64's and R68's training data (three yaw variants) and the primary comparison without the near duplicates | [`19 r68-final-check`](../../results/2026-12-23_r68-final-check/) | the private training datasets and R68's clips, the merged rollout JSONLs → per-scene overlap files (not committed), a summary of counts |

`03 failure-taxonomy` has no script here; the command that made its contact sheets is TBD.

## How to reproduce
Full commands are in each experiment's README ("How to reproduce"); run everything from the repository root.
```bash
python scripts/analysis/demo_quality.py --dataset datasets/glows/toy-blocks-merged-62-20261212 --out results/2026-12-16_demo-quality-62
python scripts/analysis/vision_check.py --dataset datasets/glows/toy-blocks-merged-62-20261212 \
    --evidence evidence/outputs/course/20261212-act120/eval-results --out results/2026-12-16_vision-check
uv run python scripts/analysis/eval_summary_stats.py
uv run python scripts/analysis/factor_success.py outputs/rollout/ella-eval/E1b-A10k-TE-48.jsonl \
    outputs/rollout/ella-eval/E1d-A50k-TE-48.jsonl --out results/2026-12-17_eval-E1-E1d/factor-analysis
# 07: in order
python scripts/analysis/gripper_trace_cloud.py && python scripts/analysis/gripper_video_ella.py \
  && python scripts/analysis/gripper_demo_timing.py && python scripts/analysis/gripper_summary.py
```

## Outputs
No outputs here; see the experiment folders in the table above.

## Results
See each experiment's README.

## Conclusion, limitations
- `eval_summary_stats.py` only prints to the screen and writes no file; the numbers in `EVAL_SUMMARY_20261217.md` were copied in by hand.
- `gripper_video_ella.py --validate` needs the 18 Cloud `wrist.mp4` videos downloaded from HF first (they are not in the repo).
- `factor_success.py`'s grid rule (a boundary value goes to the lower cell) differs from the strict rule on line 103 of `EVAL_SUMMARY_20261217.md`, so the counts differ (26/19/17 vs 17/11/17).

## Note on the `gripper_common.py` version
`gripper_common.py` is kept byte-identical to `e2/gripper_common.py`. On 2026-12-23 its one Chinese docstring gloss was translated to English (no code change), so its sha256 is now `02b82f27dd2e…`. The version that ran on the VM, sha256 `21f86cb17bcb…`, is the one recorded in the run logs on HF (`eval_today_run.log`, `eval_2d_run.log`, `t2_train_eval.log`, `verify_final.log` and their dry-run logs); see [`../../e2/README.md`](../../e2/README.md).

## Related
- Index: [`../../results/README.md`](../../results/README.md)
- [`../../e2/`](../../e2/): `preview_scenes.py`, `stage_breakdown.py` and `check_e2_dataset.py` reuse `factor_success.py`'s grid rule.
