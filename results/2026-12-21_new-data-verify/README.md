# 13 · New training data from Cloud: verification and re-grasp direction coverage

## Purpose
Cloud added two new datasets to the R59 and R64 training runs. This experiment does two things:
1. Verify both datasets with the same standard as [`../2026-12-19_store-verify/`](../2026-12-19_store-verify/). LeRobot data goes through store.py; non-LeRobot data is handled the way R40 was: only structure, dimensions, NaN and SHA-256 are verified.
2. Compare the "miss offsets" and green-bridge starts of the re-grasp segments with the t2 recovery demos and with where R42 actually failed, to see which directions have no demos.

## Date, status
- Date: 2026-12-21
- Status: done (awaiting human review). On 2026-12-21 the miss-offset estimates for the 7 episodes that failed in both R42 runs were added (wrist video, see "(a)"). Also on 2026-12-21, the checksum list Cloud added for R64's normal 12 (`verification/normal12/` at R64 revision `e6e2cdb`) was checked independently (see "Checksums of R64 t1 and normal 12").

## Inputs
All sources are in the HF organisation `physical-ai26-toy-blocks` (private). On 2026-12-21 only the non-video files were downloaded (R59 2.1 MB, R64 17 MB); **no videos were downloaded**. The videos not downloaded are R59's 16 (100.3 MB) and R64's 24 (612.9 MB). Video SHA-256 values were compared using HF's LFS metadata, reading only the metadata, not the content.

| short name | HF repo (commit) | content | format |
| --- | --- | --- | --- |
| R59 | `toy-blocks-r59-green-regrasp-directional8-20261219` (`f71c1c5`) | 8 re-grasp segments `episodes/0N-*/`: `recovery.npz`, `policy-trace.npy`, `result.json`, `front.mp4`, `wrist.mp4` | **not LeRobot** |
| R64 r63 | `r63/` in `toy-blocks-r64-firstgrasp-regrasp-kd-data-20261220` (`0b6c7f9`) | `toy-blocks-r63-first-grasp-pilot-3` (3 episodes) + `pilot30-3` (2 episodes) | two LeRobot v3 directories |
| R64 recovery | same repo, `recovery/recovery-return-dagger-{far-pilot,distance-bands}/results/T0xx/` | 8 re-grasp segments | same as R59 |
| R64 t1 | same repo, `t1/` | T1's trial + part1 (data, meta, videos, some logs) | LeRobot v3 |
| R64 normal 12 | same repo; `sources.json` lists only repo, revision and episode indices | 6 merged-62 episodes and 6 lighting-24 episodes (indices not listed here) | no data files included |
| R64 normal 12 checklist | same repo, `verification/normal12/` at revision `e6e2cdbb0cfa0b22defd9085bb61c99120e56399` (`e6e2cdb`, 2026-12-21, added after `0b6c7f9`) | `episodes.json` (per episode: source revision, Parquet row range, front/wrist video file and time range), `base62.sha256` (12 files), `light24.sha256` (8 files), `README.md` | downloaded to `outputs/r64-normal12/` (13.5 KB); not included in the repo |

Reference data:
- t2: `{trial,part1}-logs/t2_check.json` and each scene's `summary.json` from `toy-blocks-t2-recovery` (already downloaded in 09).
- R42 failures: [`../2026-12-19_failure-data-gap/episodes.csv`](../2026-12-19_failure-data-gap/episodes.csv), and E2d's `toy-blocks-ella-eval/E2d-cloud-decoder2-50k-TE001-48-diag/gripper/` (`gripper_events.csv`, `gripper_timeseries.csv`).
- Wrist videos of the R42 failures: `eval-videos/E2d-cloud-decoder2-50k-TE001-48-diag/episode-{02,13,21,24,30,31,38}/wrist.mp4` in the same repo (7 videos, 17 MB). Only these 7 were downloaded, into `outputs/ella-videos-E2d-fail/` (git-ignored).
- Calibration data for the estimator: `e3/miss_offsets_validation.csv` (2,102 Cloud wrist frames with FK ground truth; not included in the repo, regenerate with `e3/miss_offsets.py` from the private HF dataset `physical-ai26-toy-blocks/toy-blocks-eval-evidence-20261212-13`, revision `3c9d53bf2e964e112d380f2910d7b440a9ef49b4`) and `e3/miss_offsets.csv` (assumed hand yaw).
- Specs and P1 rollout logs as in 09 (`my_specs/object_pose.ttl`, `my_specs/image_augmentation.ttl`, `evidence/outputs/course/20261212-act120/eval-results/{P1-12,P1-A20k-12,P1-A50k-12}/rollout.jsonl`).

## How to reproduce
```bash
D=datasets/physical-ai26-toy-blocks; S=stores/2026-12-21_new-data-verify; O=results/2026-12-21_new-data-verify/raw
R64=toy-blocks-r64-firstgrasp-regrasp-kd-data-20261220
# 0. download everything except videos (HF uses the locally logged-in token)
for r in toy-blocks-r59-green-regrasp-directional8-20261219 $R64; do
  uv run python -c "import sys; from huggingface_hub import snapshot_download as s; s('physical-ai26-toy-blocks/'+sys.argv[1], repo_type='dataset', local_dir=sys.argv[2], ignore_patterns=['*.mp4'])" $r $D/$r; done
# 1. r63: merge the two directories locally into one view (for counting only), then run store.py with 09's standard
uv run python scripts/analysis/store_verify_extra.py combine --parts $D/$R64/r63/toy-blocks-r63-first-grasp-pilot-3 $D/$R64/r63/toy-blocks-r63-first-grasp-pilot30-3 --out $D/_combined/r63-all
SPEC="my_specs/object_pose.ttl my_specs/image_augmentation.ttl"
for x in "_combined/r63-all r63-all" "$R64/r63/toy-blocks-r63-first-grasp-pilot-3 r63-pilot" "$R64/r63/toy-blocks-r63-first-grasp-pilot30-3 r63-pilot30"; do
  set -- $x
  uv run python scripts/store.py ingest --dataset $D/$1 --stores $S --name $2
  uv run python scripts/store.py verify --store $S/$2 --spec $SPEC --format text --json $O/verify-$2.json > $O/verify-$2.txt
  for r in "P1-12 A10k" "P1-A20k-12 A20k" "P1-A50k-12 A50k"; do set -- $1 $2 $r
    uv run python scripts/store.py compare --store $S/$2 --spec $SPEC \
        --rollout-log evidence/outputs/course/20261212-act120/eval-results/$3/rollout.jsonl \
        --format text --json $O/compare-$2-$4.json > $O/compare-$2-$4.txt
  done
done
cp $S/r63-all/figures/*.png results/2026-12-21_new-data-verify/figures/r63-all/
# 2. HF file metadata (size, LFS sha256, git blob id; content not downloaded) -> raw/hf_files.json (kept locally, not included in the repo)
uv run python scripts/analysis/new_data_verify.py hfmeta --out results/2026-12-21_new-data-verify
# 3. the 7 episodes that failed in both R42 runs: download the wrist videos and estimate the miss offset of the first close (method of e3/miss_offsets.py)
uv run python -c "from huggingface_hub import hf_hub_download as h
for e in (1, 12, 20, 23, 29, 30, 37): h('physical-ai26-toy-blocks/toy-blocks-ella-eval', f'eval-videos/E2d-cloud-decoder2-50k-TE001-48-diag/episode-{e+1:02d}/wrist.mp4', repo_type='dataset', local_dir='outputs/ella-videos-E2d-fail')"
uv run python scripts/analysis/r42_miss_estimate.py --videos outputs/ella-videos-E2d-fail/eval-videos/E2d-cloud-decoder2-50k-TE001-48-diag \
    --out results/2026-12-21_new-data-verify
# 4. structure / SHA-256 / comparisons, miss offsets, figures (reads step 3's r42_miss_offsets.csv)
uv run python scripts/analysis/new_data_verify.py summary --out results/2026-12-21_new-data-verify
# 5. normal-12 checklist (R64 revision e6e2cdb): download the 4 manifest files, then check the 20 hashes and the 12 row ranges
uv run python -c "import sys; from huggingface_hub import snapshot_download as s; s('physical-ai26-toy-blocks/'+sys.argv[1], repo_type='dataset', revision='e6e2cdbb0cfa0b22defd9085bb61c99120e56399', allow_patterns=['verification/normal12/*'], local_dir=sys.argv[2])" $R64 outputs/r64-normal12
uv run python scripts/analysis/normal12_manifest_check.py outputs/r64-normal12/verification/normal12 . \
    results/2026-12-21_new-data-verify/normal12_manifest_check.json   # not included in the repository
```

## Outputs
| file | description |
| --- | --- |
| `raw/verify-{r63-all,r63-pilot,r63-pilot30}.{txt,json}` | raw store.py verify output (violation counts are taken from the JSON) |
| `raw/compare-<store>-{A10k,A20k,A50k}.{txt,json}` | store.py compare against the three P1 rollout logs |
| `raw/hf_files.json` | not included: file list, size, LFS sha256 and git blob id of the HF repo revisions in `summary.json` `hf_revisions` (including the private datasets `toy-blocks-r59-green-regrasp-directional8-20261219` and `physical-ai26-toy-blocks/toy-blocks-r64-firstgrasp-regrasp-kd-data-20261220`); written by step 2 |
| `summary.json` | all check results: R59 structure and hashes, R64↔R59, t1↔original, normal 12↔pinned revision, r63, t2 offsets, R42 failures, nearest distances. Per-record lists of Cloud's data (R59 and R64 recovery segments, r63 episodes, the normal-12 episodes and their starts, R59 segment names) are not included; counts and check results are |
| `regrasp_offsets.csv` | start and miss offset of each t2 episode. The R59 rows (private HF dataset `physical-ai26-toy-blocks/toy-blocks-r59-green-regrasp-directional8-20261219`, revision `f71c1c55c3db1d47285e4ae3d4932ca78ba26d5a`) and the R42 rows are not included; the R42 failures are in `r42_miss_offsets.csv` and `../2026-12-19_failure-data-gap/episodes.csv` |
| `figures/regrasp-coverage.png` | not included: (a) miss offset dx–dy; (b) green-bridge start dx–dy, with each R59 episode drawn as a point (private HF dataset `physical-ai26-toy-blocks/toy-blocks-r59-green-regrasp-directional8-20261219`, revision `f71c1c55c3db1d47285e4ae3d4932ca78ba26d5a`) next to t2 and the R42 failures; the ranges are in the tables under **Direction coverage** |
| `r42_miss_offsets.csv`, `r42_miss_estimate.json` | estimated offsets of the first close in the 7 R42 episodes; estimator settings, error, reproduction check (`scripts/analysis/r42_miss_estimate.py`) |
| `figures/r42-first-close-frames.png` | the 7 wrist frames used for the estimate (at the moment the fingers shut) |
| `figures/r63-all/` | r63 coverage heatmaps drawn by store.py |
| `raw/r64-normal12-manifest/` | not included: Cloud's normal-12 checklist (private HF dataset `physical-ai26-toy-blocks/toy-blocks-r64-firstgrasp-regrasp-kd-data-20261220`, revision `e6e2cdbb0cfa0b22defd9085bb61c99120e56399`, `verification/normal12/`) |
| `normal12_manifest_check.json` | not included: per-file and per-episode checks of Cloud's normal-12 checklist (private HF dataset `physical-ai26-toy-blocks/toy-blocks-r64-firstgrasp-regrasp-kd-data-20261220`, revision `e6e2cdbb0cfa0b22defd9085bb61c99120e56399`), written by `scripts/analysis/normal12_manifest_check.py`; the totals are in "Checksums of R64 t1 and normal 12" below |

Definitions:
- **Miss offset**: TCP minus the green-bridge root position (mm) at the moment the fingers shut. Same definition as `e3/miss_offsets.py` and `miss.actual_mm` in t2's `summary.json`.
  - **R59**: "the moment the fingers shut" is the first tick after `first_close_tick` where the finger opening (column 4 of `policy-trace.npy`) is < 12 mm. The green-bridge position is the `policy-trace` value at that tick.
  - **R59's TCP**: in segment 1 the close tick is within `recovery.npz`, so FK is computed directly from the 7 joints (the DH of `vision_check.py`; base pose (3.3, 0.35, 0.28) taken from the E2d rollout header). In the other 7 segments the close tick is 6–43 ticks before `recovery.npz` starts, so the panda_hand position from `policy-trace` is used, plus the "hand → TCP" vector computed by FK on the first frame of `recovery.npz`.
- **Green-bridge start dx/dy**: relative to (3.45, 0.82) m, as in 10 and t2. The edges of the evaluation's 3×3 cells are −30 / −10 / +10 / +30 mm.
- Columns of `policy-trace.npy`: tick, green-bridge xyz, finger opening (m), gripper command, panda_hand xyz. On ticks that overlap with `recovery.npz`, the hand and green-bridge positions differ by 0.0 mm between the two.

## Summary
| data | episodes | steps/frames | verification | result | violations (by design / real errors) | initial state |
| --- | --- | --- | --- | --- | --- | --- |
| R59 | 8 segments | 18,933 steps (2,340–2,437 per segment; 17,973 expert-labelled) | not LeRobot, handled like R40 | structure, dimensions, NaN, ticks, mask, counts all pass; SHA-256 42/42 match (26 local files + 16 videos via LFS) | — / 0 | starts with the policy's 120-step context (not used as labels). At takeover the fingers are closed at 0.2 mm, 50–121 mm from the green bridge; the first expert action is open |
| R64 recovery | 8 segments | same as R59 | SHA-256 compared file by file with R59 | **40/40 files identical** (3 local files + 2 videos per segment); `recovery-manifest.json` is bit-identical to R59's `training-manifest.json` | — / 0 | same as R59 |
| R64 r63 | 5 | 12,875 (2,575 each) | store.py verify/compare + integrity | all integrity checks pass; verify fails | 32 / 0 | normal start: fingers open, all 3 closes lift a block, no empty grasps |
| R64 t1 | 24 | 61,800 | SHA-256 compared with the original `toy-blocks-t1-green-rows` | **20/20 files identical**: 16 local files compared by sha256, 4 videos by LFS sha256 | — / 0 | (same as t1 in 09) |
| R64 normal 12 | 6 + 6 | 15,300 + 15,450 | Cloud's checklist (`verification/normal12/`, R64 `e6e2cdb`) checked against the source revisions | **20/20 SHA-256 match** (10 non-video files hashed locally, 10 videos via HF LFS sha256); **12/12 Parquet row ranges and video time ranges match**; frame counts equal 09's | — / 0 | (same as 09) |

**No real errors were found.** All 32 violations of r63 are cells with fewer than 3 episodes: the 5 episodes have only 2 distinct starts, so each block is short in 8 cells and lighting is short in 8 cells. This is by design.

### R59 (not LeRobot; handled like R40)
- **Structure**: 3 local files per segment, plus 2 videos (on HF only).
  - Fields and shapes of `recovery.npz`: `tick` (N), `state` (N×9), `action` (N×8), `block_xyz` (N×3×3), `hand_xyz` (N×3), `phase` (N), `expert_mask` (N). The dimensions of `state` and `action` match merged-62's `observation.state` and `action`.
  - `policy-trace.npy`: (takeover tick)×9.
- **Counts consistent**:
  - length of `recovery.npz` = `steps` in `episode-index.json` = `frames_each_camera` in `result.json`, 8/8.
  - number of `expert_mask` entries = `expert_labeled_steps`; the tick of the first True = `takeover_tick`; the mask is all False before and all True after.
  - ticks are contiguous (`policy-trace` starts at 1 and runs up to the takeover tick).
- **NaN/Inf**: 0.
- **result.json**: `accepted` and `official_success` true for 8/8.
- **Takeover distance**: recomputed as `hand_xyz` minus the green bridge (the same calculation as R64's `train.py`); it differs from `takeover_mm` by < 0.001 mm.
- **Lighting**: 8/8 within the evaluation range, spread over 5 cells.
- **SHA-256**:
  - all 42 entries of `SHA256SUMS.txt` match: 24 segment files, 2 top-level json files, 16 videos (HF LFS sha256).
  - the 5 hashes in each segment's `training-manifest.json` also match, 40/40.
- **What store.py cannot verify**:
  - there is no `meta/info.json` and no parquet, so ingest, verify and compare cannot run.
  - `factors` in `result.json` has the start positions and lighting, so the 3×3 binning was computed separately, not by store.py: green bridge x2y1 4 segments, x2y0 2 segments, x0y2 2 segments, 3/9 cells in total.
  - video content (frame counts, images) was not checked; R64's `train.py` checks frame counts, but that ran on Cloud's side and was not verified here.
- **Note**: `steps` in `result.json` (e.g. 2,793) is the step count of the whole episode, not the segment length. For the segment length use `frames_each_camera`.

### Are R64 recovery and R59 the same batch: **yes**
- Matched by `source_id`. For all 8 segments the sha256 of `result.json`, `recovery.npz` and `policy-trace.npy` are identical, and so are the LFS sha256 of `front.mp4` and `wrist.mp4`.
- R64's `reproduce/recovery-manifest.json` is bit-identical to R59's `training-manifest.json`; its sha256 `a14f5ef1…` also equals `recovery_manifest_sha256` recorded in R64's `run.json`.

### R64 r63 (LeRobot)
- All integrity checks pass:
  - episode and frame counts in info.json match the parquet; `index`, `frame_index` and `timestamp` are consistent (error ≤ 1.8 µs).
  - no NaN; the schema is the same as merged-62's.
  - lighting is within range and constant within each episode.
- Gripper: in every episode all 3 closes lift a block, minimum opening 28.9–29.0 mm, no empty grasps, no re-grasps. **r63 consists of normal complete demos (a first-grasp variant), not re-grasp segments.**
- Starts:
  - the 3 episodes of `pilot-3` share one start (blocks and lighting identical), and the 2 episodes of `pilot30-3` share another; both green-bridge starts are in the −x/−y cell x0y0.
  - actions differ within each directory (maximum difference 0.20–0.58), so these are not duplicate data.
- store.py verify: green, blue, red and lighting each have 1/9 cells with ≥ 3 episodes, 32 violations, all by design. All 5 green-bridge starts are in x0y0, a cell where merged-62 already has ≥ 3 episodes. P1 compare gives position 0/12 and lighting 0/12 for A10k, A20k and A50k (r63 is not trained alone; kept for the record under the standard).

### Checksums of R64 t1 and normal 12
- **t1**:
  - the 20 files in R64's `t1/` (data, meta, videos and some logs of trial and part1) are identical to the original `toy-blocks-t1-green-rows`@`c928fca`. This revision is the one recorded in `sources.json` and is also the local copy verified in 09.
  - the original repo's main is now at `eabaa5c`, which only adds a `README.md`; the data files are unchanged.
  - R64 did not copy the original's other 1,734 files (per-scene logs, jpg snapshots); these are not training data.
- **normal 12**:
  - R64 includes none of these 12 episodes' files. Up to R64 revision `0b6c7f9` it also had no checksum list, so its README's "matching local data and video checksums" could not be verified. On 2026-12-21 Cloud added `verification/normal12/` in R64 revision **`e6e2cdbb0cfa0b22defd9085bb61c99120e56399`** (`e6e2cdb`): `episodes.json` plus SHA-256 lists for the 20 source files (`base62.sha256` 12, `light24.sha256` 8). Cloud states these were computed on its Mac backups and checked against the pinned Hub files. The checks below were done independently (`normal12_manifest_check.json`, not included).
  - **Source revisions**: `episodes.json` names merged-62 `9970de4e9eed…` and lighting-24 `be8e24631f6b…`, the same as `sources.json`, with the same episode indices. Both are still the current main of their repos, and they are the revisions of the local copies verified in 09 (the commit in each file's HF download metadata).
  - **SHA-256: 20/20 match.**
    - 10 non-video files (data parquet, `meta/episodes` parquet, `info.json`, `stats.json`, `tasks.parquet` for each dataset): sha256 computed here from the local bytes of the 09 copies (downloaded from the pinned revisions); 10/10 equal the list. For the 8 parquet files the list also equals HF's LFS sha256.
    - 10 videos (merged-62: front 0–3, wrist 0–2; lighting-24: front 0–1, wrist 0): compared with HF's LFS sha256 at the pinned revision (metadata only); 10/10 equal the list. **The video bytes were not downloaded** (1.37 GB), so their sha256 was not computed here.
  - **Row ranges: 12/12 match.** For each episode, the rows with `index` in [`dataset_index_from`, `dataset_index_to_exclusive`) all have the listed `episode_index`, there are exactly `frames` of them, and they are all rows of that episode; `frame_index` runs 0…n−1; the range and length equal `meta/episodes`; no NaN in `observation.state`. Frame counts (merged-62: 5 × 2,575 and 1 × 2,425; lighting-24: 6 × 2,575) equal 09's per-episode frame counts (the per-episode entries are not included in the public `summary.json`).
  - **Video time ranges: 24/24 match** `meta/episodes` (file index, `from_timestamp`, `to_timestamp`), and each range × 60 fps equals the episode's frame count. The frames themselves were not decoded.
  - Not checked: `sampled_windows_10000_steps` (needs R64's `reproduce/sampling.npz`).
  - all episode indices are in range (0–61, 0–23).
- **The 12 selected episodes**:
  - the 6 from merged-62 all have I1T2 lighting.
  - the 6 from lighting-24 are spread over 6 different lighting cells.
  - 5 of the 12 green-bridge starts lie exactly on the ±30 mm boundary, which store.py treats as out of range (the same boundary issue as in 09).

## Direction coverage

The figure `figures/regrasp-coverage.png` is not included (it draws each R59 episode as a point); the tables below give the ranges per group.

### (a) Miss offset: which side of the green bridge the TCP is on when the fingers shut
| group | episodes | dx (mm) range (median) | dy (mm) range (median) | dz (mm) | \|dxy\| (mm) | dx > 0 | dy < 0 |
| --- | ---: | --- | --- | --- | --- | ---: | ---: |
| R59 (real policy misses) | 8 | −5.5 to +22.8 (+19.1) | −16.5 to −2.8 (−12.3) | −5.5 to −2.6 | 13.3–25.2 | 7/8 | 8/8 |
| t2 (script replaying Cloud/Ella miss points) | 16 | −4.2 to +60.1 (+21.6) | −40.2 to −2.1 (−22.0) | −15.1 to +33.8 | 20.2–60.7 | 15/16 | 16/16 |
| R42 failed in both runs (wrist-video estimate, error about 7–8 mm) | 7 | −24.0 to +17.0 (+4.2) | −32.4 to −9.7 (−17.2) | −17.6 to +68.7 | 16.3–40.3 | 4/7 | 7/7 |

- **How R42 was estimated**: E2d has no hand position, so it is estimated from wrist video as in `e3/miss_offsets.py`; the code only reuses that file's functions and does not change it (`scripts/analysis/r42_miss_estimate.py`).
  - Shut time: the first sample in the gripper csv after the first close where the opening is < 12 mm. In all 7 episodes the first close was empty (1–4 empty closes per episode), and the green bridge was never lifted.
  - Depth and position are estimated from the green-bridge silhouette in that frame, assuming the hand points straight down with yaw 103.6° (the median of Cloud's empty closes).
  - The estimator was refitted on the same 2,102 frames in `e3/miss_offsets_validation.csv` (not included in the repo). Re-estimating e3's original 8 Ella points with it gives a maximum difference of 0.005 mm from `e3/miss_offsets.csv`, so it is the same estimator as e3's.
  - **Error about 7–8 mm**: on 586 miss-like Cloud frames the mean absolute error is dx 8.4, dy 6.6, dz 5.7 mm; dx is biased by **+7.0 mm** on average (estimates skew toward +x). The table uses the uncorrected estimates.

| R42 start | start side | start dx/dy | estimated miss offset dx/dy/dz (mm) | dx minus the +7 bias | distance to the nearest R59 offset (mm) | nearest t2 offset (distance) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | +x | +14.2/−5.6 | +11.2/−12.6/−9.3 | +4.2 | 3.7 | T2-06 (3.6) |
| 12 | +x | +13.7/−5.9 | +11.5/−11.5/−7.5 | +4.4 | 3.0 | T2-06 (4.6) |
| 29 | +x | +19.4/−14.8 | +4.2/−19.0/−17.6 | −2.8 | 10.1 | T2-24 (4.5) |
| 20 | −x | −29.8/−7.4 | −20.9/−17.2/**+68.7** | −27.9 | 15.4 | T2-02 (19.4) |
| 23 | −x | −16.8/−22.3 | +17.0/−9.7/−4.4 | +9.9 | 2.1 | T2-20 (7.7) |
| 30 | −x | −26.5/−9.8 | −24.0/−32.4/−3.6 | −31.0 | 24.5 | T2-02 (20.6) |
| 37 | −x | −29.0/−23.7 | −1.7/−19.8/−16.1 | −8.7 | 5.2 | T2-02 (7.7) |

- Start 20's dz of +68.7 mm: the gripper closed about 7 cm above the green bridge (the bridge looks small and far away in the frame, see `figures/r42-first-close-frames.png`). This is outside the estimator's calibration range (dz < 60 mm), so this point's error may be larger. At start 30 the green bridge had already been pushed and rotated when the gripper closed.
- **R59's and t2's miss directions are equally narrow**: in all 24 the TCP is on the green bridge's −y side, and in 22 on its +x side. The 2 with dx < 0 are only −4 and −6 mm. So **there are no re-grasp demos with the TCP on the green bridge's +y side, or clearly on its −x side (dx < −6 mm)**.
- **R59's empty grasps pushed the green bridge**: at the close the bridge had already been pushed 6.5–20.6 mm, and by takeover 12–32 mm in total. Measured from the bridge's start position instead, the offsets are dx +7.5 to +25.1, dy −7.7 to +5.8 mm. By design t2 rejects attempts that push the bridge ≥ 3 mm (actual ≤ 2.8 mm). So R59 contains "green bridge pushed askew" states and t2 does not.
- **R59/t2 also start from different states than R42**:
  - At R59's takeover the policy has already moved the hand 50–121 mm away (direction −128° to −170°, i.e. the hand is on the green bridge's −x side, toward −y), with the fingers closed.
  - t2 starts recording right at the miss position (the hand is next to the green bridge).
- **t2's dz**: `dz_reached` is false for 16/16, meaning the hand did not get down to the planned height and stopped at the lowest reachable point. So t2's dz distribution is higher than Cloud's original empty grasps.

### (b) Green-bridge start: are there re-grasp demos on both sides where R42 failed
| R42 start that failed in both runs | start dx/dy (mm) | side | distance to the nearest R59 (mm) | R59 within ≤ 10 mm | nearest t2 (distance) | t2 within ≤ 10 mm |
| --- | --- | --- | --- | ---: | --- | ---: |
| 1 | +14.2/−5.6 | +x | 3.7 | 3 | T2-20 (9.0) | 2 |
| 12 | +13.7/−5.9 | +x | 4.1 | 3 | T2-13 (9.3) | 2 |
| 29 | +19.4/−14.8 | +x | 8.4 | 1 | T2-20 (8.3) | 1 |
| 20 | −29.8/−7.4 | −x | 23.0 | 0 | T2-12 (14.4) | 0 |
| 23 | −16.8/−22.3 | −x | 34.6 | 0 | T2-02 (12.2) | 0 |
| 30 | −26.5/−9.8 | −x | 25.6 | 0 | T2-02 (13.3) | 0 |
| 37 | −29.0/−23.7 | −x | 39.3 | 0 | T2-02 (0.8) | 1 |

- R59's 8 segments: 6 on the +x side (dx +14 to +29, dy −25 to +2), 2 on the −x side but both in the high row (dy > +15). **R59 has no segment with −x and dy < 0.**
- t2's 16 episodes: 9 on the +x side, 7 on the −x side; only 1 has −x and dy < 0 (T2-02, −29.0/−22.9).
- r63's 5 episodes (normal demos, not re-grasps) all happen to be in the −x/−y corner: 5 within 10 mm of start 37, and 3 within 10 mm of start 23.

## Conclusion
- **No real errors were found in either dataset**:
  - R59: structure, dimensions, NaN and counts pass for all 8 segments; SHA-256 42/42 match.
  - R64: recovery is **the same batch** as R59 (40/40 files and the manifest identical); t1 is 20/20 identical to the original revision; r63 passes all integrity checks, and its 32 verify violations are due to the small episode count (by design).
  - normal 12: Cloud's checklist (R64 revision `e6e2cdb`, `verification/normal12/`) matches: 20/20 SHA-256 (the 10 videos compared with HF's LFS OID, not recomputed locally) and 12/12 row ranges; the source revisions equal `sources.json`, the current main and the version verified in 09.
- **Do R59 + t2 cover both sides where R42 failed (by green-bridge start)**:
  - **The +x side is covered**: the 3 +x starts (1, 12, 29) each have 1–3 R59 segments and 1–2 t2 episodes within 10 mm.
  - **The −x side is only partly covered**: of the 4 −x starts (20, 23, 30, 37), only 37 has a t2 episode nearby (T2-02, 0.8 mm away); for 20, 23 and 30 the nearest re-grasp demos are 12–14 mm away and come from t2; R59's nearest are all more than 23 mm away.
  - **Direction with no demos**: re-grasp demos in the **−x low/middle rows**, i.e. green bridge at dx ≈ −15 to −30, dy ≈ −25 to −5 mm (x0y0 and the lower half of x0y1). R59 has 0 segments here and t2 only 1 episode, yet 4 of the 7 starts that failed in both runs are here. The r63 data R64 added sits exactly in this corner, but it consists of normal first-grasp demos, not re-grasps.
- **By miss offset (R42 is a wrist-video estimate, error about 7–8 mm)**:
  - All 7 R42 failures missed toward the green bridge's **−y side** (dy −9.7 to −32.4 mm), consistent with R59 and t2.
  - **The 3 +x starts (1, 12, 29)** missed toward +x or close to 0 (dx +4 to +11), within the range of R59/t2 (nearest demos 3.0–4.5 mm away): **covered**.
  - **The 4 −x starts**:
    - **20 and 30 missed toward the −x side** (dx −21 and −24 mm; −28 and −31 after removing the +7 mm bias), beyond the error. The nearest R59/t2 offsets are 15–25 mm away (2–3 times the error): **not covered**. Start 20 also closed in mid-air about 7 cm above the green bridge; neither R59 (dz −5.5 to −2.6) nor t2 (at most +33.8) has an empty grasp that high.
    - 37 has dx −1.7 (−8.7 corrected), about 5 mm from the nearest R59 offset: marginally covered.
    - 23 starts on the −x side but missed toward +x (+17.0), inside the R59 cluster: covered.
  - **Direction with no demos: empty grasps with the TCP on the green bridge's −x side (dx about −20 to −30 mm) and −y side**, matching R42's failures at −x starts (2 of 4 clearly, 1 marginally). The 24 miss offsets of R59 and t2 go no lower than dx −5.5 mm.
  - R59's own 2 segments with −x starts missed toward +x (about +19 to +23 mm), while R42 at −x starts mostly missed toward −x. So R59's miss directions do not represent R42's.

## Limitations
- **R42's miss offsets are estimates**: error about 7–8 mm (dx biased by +7.0 mm on average); R59's are FK (7/8 approximate), t2's are simulator records. The three groups differ in precision.
  - The estimate assumes the hand points straight down with yaw 103.6° (the median of Cloud's empty closes). R42's actual hand yaw was not recorded; a yaw difference of θ rotates the estimated offset direction by θ. Starts 20 and 30 have offsets of 27–40 mm, so the yaw would have to be off by more than 37° (start 30) or 51° (start 20) for dx to change sign; e3's validation frames only cover yaw differences within 25°.
  - Start 20 is outside the calibration range (dz +68.7 mm).
  - Only videos from Ella's run (E2d) were used; the R42-Cloud run has no videos, and the miss direction at the same start may differ there.
  - "Covered" is described with 8 mm (about the estimation error); this is not a preregistered rule.
  - Only the first close is estimated; later empty closes (1–4 per episode) are not.
- **7/8 of R59's TCPs are approximations**: the panda_hand position plus the hand → TCP vector from 6–43 ticks later. The horizontal component of this vector measures 0.4–4.2 mm, so the approximation error is within a few mm and does not affect the side.
  Segment 1 is exact FK.
- **Base pose**: the robot base for FK is taken from the E2d rollout header, not read from the R59 files. The FK TCP agrees with `hand_xyz` (z differs by about 0.103 m, xy by 0.4–4.2 mm), so the base pose should be correct.
- **R59's "miss offset" uses the green bridge at the close as reference**: the bridge had already been pushed 6.5–20.6 mm. The version relative to the start position is `miss_vs_green_start_mm` in `summary.json`.
- **t2's and R59's offsets differ in nature**: t2 is a script replaying Cloud/Ella miss points, with dz never reaching the planned value; R59 is a real policy miss. The R59 files do not state which model made the misses.
- **No videos were downloaded**: the integrity of the R59 and R64 videos was checked only via HF's LFS sha256, without decoding them or checking frame counts and images.
- **normal 12** (checklist from R64 revision `e6e2cdbb0cfa0b22defd9085bb61c99120e56399`, `verification/normal12/`):
  - **The 10 video SHA-256 values were not recomputed locally.** They were compared with the LFS OID that HF stores for each file at the pinned revision (merged-62 `9970de4`, lighting-24 `be8e246`). The LFS OID is the SHA-256 of the file content, but here it is HF's record, read as metadata; the videos were not downloaded (1.37 GB). Only the 10 non-video files were hashed from local bytes.
  - **`sampled_windows_10000_steps` in `episodes.json` was not checked.** Checking it needs R64's `reproduce/sampling.npz`, which was not read this time.
  - The list says the hashes come from Cloud's Mac backups. Whether the copy R64 actually trained on (`/home/glows/...`) has the same bytes still rests on Cloud's records (the list and `R64_DATA_PASS` in `run.log`).
- **Nearest distances use only the green bridge (x, y)**: blue/red positions and lighting are not considered. The samples are very small (7 R42 starts that failed in both runs, 8 R59 segments, 16 t2 episodes). "Covered" uses a 10 mm threshold for description; it is not a preregistered rule.
- **R64's evaluation results (`eval/`) were not checked**; they are outside the scope of this work.

## Related
- [`../2026-12-19_store-verify/`](../2026-12-19_store-verify/): the same standard; verification of merged-62, lighting-24, t1, t2 and R40.
- [`../2026-12-19_failure-data-gap/`](../2026-12-19_failure-data-gap/): the 7 starts that failed in both R42 runs.
- [`../2026-12-18_covariate-check/`](../2026-12-18_covariate-check/): the fixed +x and −y offsets of the grasp point.
- [`../../e3/`](../../e3/): source of t2's miss offsets (`miss_offsets.py`).
- Index: [`../README.md`](../README.md)
