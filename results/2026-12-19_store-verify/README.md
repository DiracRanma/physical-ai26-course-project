# 09 · store.py verification of the five training datasets

## Purpose
Five datasets will be used for the next training runs. Each one is verified with exactly the same store.py commands and specs as [`../verification-62/`](../verification-62/), to find real data errors (which must be fixed before training) and to label separately the violations that are by design.

## Date, status
- Date: 2026-12-19
- Status: done (awaiting human review)

## Inputs
All from the HF organisation `physical-ai26-toy-blocks` (private). On 2026-12-19 only `meta/`, `data/` (parquet) and small logs/manifests were downloaded; **no videos were downloaded**, and store.py does not need videos. Local location: `datasets/physical-ai26-toy-blocks/<repo>/` (git-ignored).

| short name | HF repo (path) | format |
| --- | --- | --- |
| merged-62 | `toy-blocks-merged-62-20261212` | LeRobot v3 (parquet, info.json and episodes have the same SHA-256 as the older local copy in `datasets/glows/`) |
| light24 | `toy-blocks-lighting-supplement-24-20261217` | LeRobot v3 |
| R40 | `02-R40-placement/` in `toy-blocks-r42-reproduction-evidence` | **not LeRobot** (see the R40 section below) |
| t1 | `trial/` (2 episodes) + `part1/` (22 episodes) in `toy-blocks-t1-green-rows` | two separate LeRobot v3 directories |
| t2 | `trial/` (1 episode) + `part1/` (15 episodes) in `toy-blocks-t2-recovery` | two separate LeRobot v3 directories |

- Specs: `my_specs/object_pose.ttl`, `my_specs/image_augmentation.ttl` (unmodified; evaluation range ±3 cm, 3×3 cells, ≥3 episodes per cell; lighting intensity 2500–8000, colour temperature 3000–6500 K, 3×3, ≥3 episodes per cell)
- Rollout logs (for compare, same as verification-62): `evidence/outputs/course/20261212-act120/eval-results/{P1-12,P1-A20k-12,P1-A50k-12}/rollout.jsonl`
- Stores are in a separate directory, `stores/2026-12-19_store-verify/<name>/`; the original `stores/toy-blocks-merged-62-20261212` was not touched.

## How to reproduce
```bash
D=datasets/physical-ai26-toy-blocks; S=stores/2026-12-19_store-verify; O=results/2026-12-19_store-verify/raw
SPEC="my_specs/object_pose.ttl my_specs/image_augmentation.ttl"
# t1, t2: trial/ and part1/ are merged locally into one view (trial first; part1's episode_index and index shifted after it; for counting only, not uploaded)
for t in "t1 toy-blocks-t1-green-rows" "t2 toy-blocks-t2-recovery"; do set -- $t
  python scripts/analysis/store_verify_extra.py combine --parts $D/$2/trial $D/$2/part1 --out $D/_combined/$1-all; done
for x in "toy-blocks-merged-62-20261212 merged62" "toy-blocks-lighting-supplement-24-20261217 light24" \
         "_combined/t1-all t1-all" "_combined/t2-all t2-all" "toy-blocks-t1-green-rows/part1 t1-part1" \
         "toy-blocks-t1-green-rows/trial t1-trial" "toy-blocks-t2-recovery/part1 t2-part1" "toy-blocks-t2-recovery/trial t2-trial"; do
  set -- $x
  uv run python scripts/store.py ingest --dataset $D/$1 --stores $S --name $2
  # verify: same specs as verification-62
  uv run python scripts/store.py verify --store $S/$2 --spec $SPEC --format text --json $O/verify-$2.json > $O/verify-$2.txt
  # compare: the same three P1 rollout logs and parameters as verification-62
  for r in "P1-12 A10k" "P1-A20k-12 A20k" "P1-A50k-12 A50k"; do set -- $1 $2 $r
    uv run python scripts/store.py compare --store $S/$2 --spec $SPEC \
        --rollout-log evidence/outputs/course/20261212-act120/eval-results/$3/rollout.jsonl \
        --format text --json $O/compare-$2-$4.json > $O/compare-$2-$4.txt
  done
done
# episode and frame counts, 3×3 counts (read from the verify JSON), gripper, integrity checks, R40, combined counts with merged-62
uv run python scripts/analysis/store_verify_extra.py summary --out results/2026-12-19_store-verify
```

## Outputs
| file | description |
| --- | --- |
| `raw/verify-<store>.txt` / `.json` | raw verify output for each store (text / full JSON). The text version lists only the first few lines per category; **violation counts are taken from the JSON**. The merged-62 and lighting-24 outputs are not included: their warnings list the start positions of single episodes (private HF dataset `physical-ai26-toy-blocks/toy-blocks-merged-62-20261212`, revision `9970de4e9eed710acc01ddbaf9dea2a2edb55379`; private HF dataset `physical-ai26-toy-blocks/toy-blocks-lighting-supplement-24-20261217`, revision `be8e24631f6b8be3f8f3f60a112715d15e0c29af`); their counts are in `summary.json` |
| `raw/compare-<store>-{A10k,A20k,A50k}.txt` / `.json` | raw compare output of each store against the three P1 rollout logs |
| `summary.json` / `summary.md` | all numbers from `store_verify_extra.py summary`. The per-episode entries and per-episode warnings of merged-62 and lighting-24 and the per-clip entries of R40 are not included; t1 and t2 keep theirs |
| `figures/<store>/` | coverage heatmaps drawn by store.py (3 block positions + lighting), for stores merged62, light24, t1-all, t2-all |

`<store>`: `merged62`, `light24`, `t1-all`, `t2-all` (merged views), plus `t1-part1`, `t1-trial`, `t2-part1`, `t2-trial` (the original, unmerged directories, for reference).

## Summary
Violations = number of VIOLATIONs in the store.py verify JSON (3 block positions + lighting). Coverage = store.py's 3×3 cells; "≥3" is the spec's standard, "≥1" means at least one episode.

| dataset | episodes | frames | verify | violations (by design / real errors) | green-bridge position coverage ≥3 (≥1) | lighting coverage ≥3 (≥1) | minimum gripper opening | reopen after close (re-grasp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| merged-62 (baseline) | 62 | 158,750 | failed (position passed, lighting failed) | 8 / 0 | 9/9 (9/9) | 1/9 (1/9) | 28.9 mm | none |
| light24 | 24 | 61,800 | failed | 22 / 0 | 1/9 (1/9) | 8/9 (8/9) | 28.4 mm | none |
| R40 placement corrections | 3 segments | 674 steps | **cannot run** (not LeRobot) | — / 0 | — (no start position) | — (no lighting field) | 32.1 mm | no empty-grasp re-grasp; 3/3 segments are holding the green bridge → release (normal placement) |
| t1 (trial 2 + part1 22) | 24 | 61,800 | failed | 14 / 0 | 6/9 (6/9) | 6/9 (9/9) | 28.6 mm | none |
| t2 (trial 1 + part1 15) | 16 | 40,320 | failed | 25 / 0 | 3/9 (8/9) | 3/9 (8/9) | 0.2 mm | **yes, 16/16**: closed at 0.2 mm at the start → open → re-grasp |

**No real errors were found**: every violation is "some cells have fewer than 3 episodes", caused by each dataset's collection range or episode count (item by item below). All five pass the integrity checks: episode/frame counts in info.json match the parquet; `index` is 0..N−1, each episode's `frame_index` starts at 0 and is contiguous, timestamp = frame_index/60 (error ≤1.8 µs); no NaN/Inf; lighting is constant within each episode and inside the evaluation range; the non-image features (name, shape, dtype) of the four LeRobot datasets are identical to merged-62's; R40's SHA-256 values match its manifest.

**Combined** (store.py cell counts added up; episodes on a boundary are not counted, see Limitations):
- Lighting: merged-62 covers only 1 cell (all 62 episodes at intensity 4333–6167, colour temperature 5333–6500 K). Adding light24 gives 9/9 cells ≥3; all four LeRobot datasets together also give 9/9.
- Green-bridge position: merged-62 alone is already 9/9. With all four added, each cell has 5–20 episodes: low row (y 0.79–0.81) 7 / 7 / 5, middle row 11 / 10 / 13, high row 11 / 20 / 13. All 24 t1 episodes are in the middle/high rows.

## Compare with merged-62
store.py's `compare` accepts only rollout logs (evaluation episodes); it cannot compare two datasets directly. So there are two parts:
1. **compare with the same standard**: each store is compared against the three P1 rollout logs of verification-62 (`raw/compare-*`).
2. **dataset vs dataset**: `summary` adds up store.py's per-cell counts and counts how many episodes of each dataset fall in cells merged-62 already covers with ≥3 (duplicates) and how many fall in cells where merged-62 is short (gap filling).

| dataset | P1 episodes covered (position / lighting / both axes, 12 episodes per group) | green bridge: in cells merged-62 already covers | lighting: in cells merged-62 already covers |
| --- | --- | --- | --- |
| merged-62 | A10k, A20k, A50k all 12 / 2 / 2 | — | — |
| light24 | all 0 / 10 / 0 | 8/8 (episodes in range) | 0/24 (all fill gaps) |
| t1 | A10k 0 / 9 / 0, A20k 2 / 9 / 2, A50k 1 / 9 / 0 | 24/24 | 3/24 |
| t2 | all 0 / 2 / 0 | 16/16 | 1/16 |

- **merged-62 reproduced**: the text reports of all three compares are line-for-line identical to `../verification-62/results-*.txt` except for the store path; the JSON differs only in the store path and IRIs. Position 12/12, lighting 2/12, consistent with the conclusion of 01.
- The supplementary datasets show "position 0/12" in their own compares because each covers few cells on its own; they will not be used alone for training, and these rows are only kept for the record under the same standard.
- For green-bridge position, all three supplementary datasets fall in cells merged-62 already covers: they add episodes within cells (t1 in the middle/high rows), lighting (light24, t1, t2) and states (t2's post-miss state), not new position cells.

## Per dataset

### merged-62 (baseline)
- verify: each of the 3 blocks covers 9/9 cells with ≥3 (pass); lighting only 1/9 cells (fail). This reproduces verification-62 (same specs, same compare output).
- 8 violations: all empty lighting cells, **by design**: merged-62 was collected under fixed lighting (already found in 01; light24 exists to fill these 8 cells).
- 26 WARNINGs (not violations): the start positions of 13 green bridges and 13 blue blocks lie exactly on the edge of the evaluation range (the ±3 cm grid points); float32 error puts them ≤0.011 mm outside the boundary, so store.py treats them as out of range and does not count them. Not a data error (see Limitations).
- Other: 56 episodes have 2575 frames and 6 have 2425 frames (from `toy-blocks-merged-13-20261210` in `source_manifest.json`; of those 13, 7×2575 + 6×2425 = 32,575 frames). One episode's task text is worded differently ("pick up the green object, the blue object and the red object …"); the other 61 say "pick up the bridge, the cylinder and the triangle …". This is outside verification-62's standard, and ACT does not read the task text, so it does not affect training.
- Gripper: 3 closes per episode, each lifting a block; minimum opening 28.9 mm (28.9–29.4 per episode); no empty grasps, no re-grasps (consistent with 02).

### light24 (lighting supplement)
- verify: lighting 8/9 cells ≥3 (exactly 3 per cell); position green 1/9, blue 2/9, red 3/9.
- 22 violations, all **by design**:
  - Lighting 1: the only missing cell (intensity 4333–6167, colour temperature 5333–6500 K) is the cell holding merged-62's 62 episodes. The README states "3 episodes for each of the 8 lighting cells that were short".
  - Position 21: this dataset only supplements lighting, so each block uses only 3 positions (`XY-00002..00004` in `lighting_manifest.json`, 8 episodes each).
- 24 WARNINGs: 16 green and 8 blue on the edge of the evaluation range (as in merged-62, ≤0.011 mm outside). Of the 3 green-bridge positions, 2 are on the edge, so store.py counts only 8 episodes.
- Position source: this dataset's README says "Simulator pose was used for collection, not as a policy input", i.e. it was collected **with the true simulator poses, like t1/t2** (the task description listed only t1 and t2).
- The README also mentions that "the index of one parquet batch was rebuilt"; `index`, `frame_index` and `timestamp` all check out as consistent.
- Gripper: 3 closes per episode, each lifting a block; minimum 28.4 mm; no empty grasps, no re-grasps.

### R40 placement corrections (`02-R40-placement/`)
- **Format (not a LeRobot dataset; not converted)**: 3 segments (two named after merged-62 scenes, one after a lighting-24 scene), each with one `clip-00-green_block/` folder:
  - `expert.npz`: `ticks` (N), `action` (N×8), `state` (N×9)
  - `result.json`: `scene`, `accepted`, `stop`, `ticks`, `trigger_tick`, `stages` (raise, carry, lower, release), `release_xyz`, `final_xyz`, `events` (per step: tick, stage, green_box, grip, fingers, target)
  - `front.mp4`, `wrist.mp4` (not downloaded)
  - top-level `expert_manifest.json`: steps per segment and SHA-256 of the four files; `total_episodes` 89, `total_frames` 221,224 (= 86 full demos 220,550 + 674)
- **What store.py cannot verify**: `ingest` needs `meta/info.json`, `object_position.<block>` fields and `data/` parquet, none of which exist, so position coverage, lighting coverage, verify and compare cannot run. The segments are taken over by a script midway through an ACT run (`trigger_tick` 781–959); at their start the green bridge is already in the gripper, so there is no start position to bin, and the files contain no lighting values. The scene names appear to point to some merged-62/light24 scene, but the files do not say so, and position or lighting were not inferred from them.
- **Checked separately** (`store_verify_extra.py`):
  - steps 240 + 243 + 191 = **674**, consistent across the npz, `ticks` in `result.json`, and the manifest
  - `ticks` contiguous from `trigger_tick`
  - action 8-D, state 9-D, the same as merged-62's `action` and `observation.state`
  - no NaN
  - all 3 segments `accepted: true`, `stop: green_settled_in_box`
  - SHA-256 of `expert.npz` and `result.json` match the manifest (6/6)
- Gripper: holding the green bridge at the start (opening 32.1–33.0 mm), opening to 80 mm in the release stage; only 1 close per segment, which is the release of the green bridge; no empty-grasp re-grasp.
- Violations recorded as "— / 0": no spec can be checked, and the checked items have no errors.

### t1 (green bridge, middle/high rows)
- Both parts were found: `trial/` (2 episodes) and `part1/` (22 episodes), 24 episodes and 61,800 frames in total, 2575 frames each. The numbers in the table come from the local merged view `t1-all`; unmerged results are in `raw/verify-t1-part1.*` and `raw/verify-t1-trial.*`.
- verify: green 6/9, blue 6/9, red 4/9, lighting 6/9 (≥1: 9/9).
- 14 violations, all **by design**:
  - Green 3: all 3 cells of the low row are empty, because E2/T1 collected only the middle and high rows (`t1_check.json`: middle 12, high 12, low 0). The 6 middle/high cells have 4 episodes each.
  - Lighting 3: the 24 episodes are stratified over 9 cells (each run of 9 consecutive scenes visits each cell once), so each cell can only have 2–3 episodes; 3 cells have only 2. All 9 cells have at least 1.
  - Blue 3, red 5: blue and red positions were not T1's design target; 24 episodes cannot fill 9 cells with 3 each.
- The task description expected "true simulator poses": the `source` field in the collection records `*-logs/<scene>/summary.json` is "T1 scripted demonstration (true block poses, eval-range lighting)" for 24/24. store.py does not check the position source, so this **produces no violation**; `object_position.*` is the simulator state in every dataset, so the data themselves cannot show the difference.
- Gripper: 3 closes per episode, each lifting a block; minimum 28.6 mm; no empty grasps, no re-grasps.

### t2 (missed-grasp recovery)
- Both parts were found: `trial/` (1 episode) and `part1/` (15 episodes), 16 episodes and 40,320 frames in total, 2520 frames each (by design; T1/merged-62 have 2575). part1 had 25 attempts in total; only successful ones were saved.
- verify: green 3/9 (≥1: 8/9), blue 3/9, red 2/9, lighting 3/9 (≥1: 8/9).
- 25 violations, all **by design**:
  - Lighting 6: 1 empty cell, which is the "covers only 8/9" the task description expected; the missing cell is intensity 2500–4333, colour temperature 5333–6500 K (the collection-side `t2_check.json` also says "lighting covers 8 of 9 cells"). The scene table has 3 scenes in this cell (T2-03, T2-15, T2-22); in `attempts.jsonl` all failed and were not saved. The other 5 cells have only 1–2 episodes: 16 episodes cannot fill 9 cells with 3 each.
  - Green 6: 1 empty cell (x 3.46–3.48, y 0.79–0.81), and 5 other cells with 1–2 episodes. **This empty cell was not on the task description's list**: the scene table originally covered all 9 cells, but the 3 scenes in this cell (T2-03, T2-09, T2-23, all `low-x2`) all failed and were not saved, the same cause as the missing lighting cell (T2-03 belongs to both missing cells). I classed it as by design; please confirm. Failures concentrated in these two conditions may mean the recovery motion is harder to complete there, but this was not analysed further.
  - Blue 6, red 7: likewise too few episodes.
- The task description expected "gripper closed at the start": in 16/16 the first frame has a finger opening of 0.2 mm and the first action is open (+1), after which the gripper opens (>30 mm) and re-grasps. store.py does not check the gripper, so this **produces no violation**; it was computed separately. All 3 recorded closes lift a block; there is no empty grasp within the recording (the empty grasp happened before recording started).
- The task description expected "true simulator poses": `source` for 16/16 is "T2 scripted recovery demonstration (unrecorded miss, true block poses, eval-range lighting)"; likewise no violation.
- Start positions: store.py takes each episode's first frame as its start position, and t2's first frame is **after** the unrecorded empty grasp. In the collection records, `green_push_before_regrasp_mm` is 0–0.6 mm for 15 episodes and 2.4 mm for 1, so the binning is not affected.

## Conclusion
- merged-62's results match verification-62 (position 9/9 pass, lighting 1/9; P1 compares identical line for line), so the standard is consistent.
- None of the five has real errors. verify fails for all of them, always because "some cells have fewer than 3 episodes", caused by each dataset's collection range and episode count; this is by design. The supplementary datasets were never meant to reach 9 cells × 3 episodes on their own.
- Combined, lighting is 9/9 (merged-62 + light24 is enough). Green-bridge position is 9/9, with t1 thickening the middle/high rows. t2 is the only one of the five with "close → open → re-grasp" segments (16/16).
- Points to watch before training, not errors:
  - t1 and t2 each come as two directories, trial/part1; both must be included in training (24 and 16 episodes).
  - t2 has 2520 frames per episode and starts with the fingers closed. If the training pipeline checks the gripper open/close order (e.g. `[1,-1,1,-1,1,-1,1]` in `build_staged_demo_index.py`, mentioned in the E3 README), confirm that t2 passes.
  - R40 is not in LeRobot format; add it as separate samples, the way `03-training` does.

## Limitations
- store.py only checks which cell each episode's first-frame block positions and lighting fall in (≥3 per cell). Gripper, trajectories, images and position source are outside its standard; these are computed separately by `store_verify_extra.py` (definitions as in `demo_quality.py`: close = action dimension 8 < 0; no block rising >2 cm during a close = empty grasp; opening = sum of the two finger joints).
- "Reopen after close" counts only re-grasps: opening after an empty grasp, or opening after the fingers were already closed (<12 mm) at the start. Lifting a block and releasing it is the normal routine and is not counted.
- Boundary issue: episodes whose position lies exactly on the ±3 cm grid points are ≤0.011 mm outside the boundary due to float32 error, so store.py treats them as out of range and excludes them from coverage (merged-62 green 13, blue 13; light24 green 16, blue 8). This undercounts these two datasets' cells but does not change merged-62's 9/9 position conclusion; light24's green bridge has only 3 positions even if counted. verification-62 has the same situation.
- The merged views of t1 and t2 are local merges (episode_index renumbered), not files on HF. The merge checked that features, fps and tasks are identical; the original unmerged directories were also each run through verify/compare.
- "True pose vs camera estimate" cannot be seen in the recorded data (`object_position.*` is always the simulator state); it rests only on the `source` field of the collection records (t1, t2) and the README (light24). That merged-62 used camera estimates comes from the task description and was not verified from the data here.
- No videos were downloaded and image content was not checked (e.g. whether the lighting actually shows in the images; the T1 collection side recorded this separately).
- Running P1 compares on the supplementary datasets alone has no real meaning (they will not be trained alone); it is only kept for the record under the same standard. The dataset-vs-dataset comparison adds up store.py's cell counts; it is not a built-in store.py feature.

## Related
- [`../verification-62/`](../verification-62/): the standard and baseline results reused here.
- [`../2026-12-16_demo-quality-62/`](../2026-12-16_demo-quality-62/): demo quality of merged-62 (source of the gripper definitions).
- [`../../e2/`](../../e2/) (T1), [`../../e3/`](../../e3/) (T2): collection design of the supplementary datasets.
- Index: [`../README.md`](../README.md)
