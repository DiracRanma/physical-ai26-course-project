# 72 first-grasp demonstrations with varied yaw, position and lighting: verification

## Purpose
Cloud added `toy-blocks-firstgrasp-yaw-xy-light-72-20261221`: 72 scripted-expert demonstrations in which all three blocks are lifted on their first grasp, with the blocks' tabletop rotation (yaw), positions and lighting varied by design. Before it is used for training, this folder checks:
1. Integrity and checksums.
2. What the angle fields mean and how the angles are distributed.
3. Coverage of position × angle × lighting.
4. Leakage into the 12 held-out all-angle test scenes.
5. Duplicates with t1.
6. Whether every episode really lifts each block on the first close, with no empty grasp.
7. Whether any block tipped over or was knocked.

## Date, status
- Date: 2026-12-22 (run on the night of 2026-12-21/22)
- Status: done except item 4 (no held-out scene list available; see "Leakage"). Awaiting human review. Not committed.

## Inputs
| Input | Source | Used for |
| --- | --- | --- |
| Dataset | HF `physical-ai26-toy-blocks/toy-blocks-firstgrasp-yaw-xy-light-72-20261221` at revision `b67355f8e6fb5e2e50ea42e384918c7c0b90d40c` (= main on 2026-12-21; 32 files: 30 listed in `SHA256SUMS.txt`, plus that file and `.gitattributes`) | everything |
| Downloaded | all non-video files (18.8 MB); front videos of `shards/pilot` (184 MB) and `shards/extension-3` (175 MB), only to look at the 3 flagged episodes | |
| Not downloaded | 6 videos (989 MB): the 4 wrist videos and the front videos of `extension-1` and `extension-2` | |
| Reference code | GitHub `DiracRanma/physical-ai26-course-project`, branch `experiment/all-angle-first-grasp-20261221` @ `46eba53`, read only: `eval/toy_blocks_all_yaw360_eval.py`, `eval/toy_blocks_yaw_geometry.py`, `scripts/rollout_all_yaw360.py` (yaw definition `q · conj(q0)` about world z; 2 mm projected-outline gap; 8 cm centre spacing) | angle definition |
| t1 | local copy of `toy-blocks-t1-green-rows` (`trial/` 2 + `part1/` 22 episodes), as verified in `../2026-12-19_store-verify/` | duplicate check |
| Specs | `my_specs/object_pose.ttl`, `my_specs/image_augmentation.ttl` (the same as 12/19) | store.py verify, 3×3 grids |
| Default orientations `q0` | `packages/simulator/src/simulator/tasks/toy_blocks_collection/toy_blocks_collection_env_cfg.py`: green and blue `(0.707, 0, 0, 0.707)`, red `(0.26788, −0.2733, 0.65215, 0.65441)` (the triangle's authored tilt) | angles |

The shards record only `action`, `observation.state` (7 joints + 2 fingers) and the two cameras. They have **no per-frame object positions or lighting columns**. The start pose of each block and the lighting are only in `SCENES.json`.

## How to reproduce
```bash
D=outputs/yaw72-b67355f; O=results/2026-12-22_yaw72-verify; S=stores/2026-12-22_yaw72-verify
# 1. non-video files at the pinned revision (front videos of pilot and extension-3 only for step 4)
uv run python -c "from huggingface_hub import snapshot_download as s; s('physical-ai26-toy-blocks/toy-blocks-firstgrasp-yaw-xy-light-72-20261221', repo_type='dataset', revision='b67355f8e6fb5e2e50ea42e384918c7c0b90d40c', ignore_patterns=['*.mp4'], local_dir='$D')"
# 2. local view with object_position.* / lighting.rect_light from SCENES.json (store.py needs these columns), then store.py as on 12/19
uv run python scripts/analysis/yaw72_verify.py view --dataset $D --out outputs/yaw72-view/all72
uv run python scripts/store.py ingest --dataset outputs/yaw72-view/all72 --stores $S --name yaw72
uv run python scripts/store.py verify --store $S/yaw72 --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl \
    --format text --json $O/raw/verify-yaw72.json > $O/raw/verify-yaw72.txt
# 3. checksums, integrity, angles, coverage, duplicates, first-grasp checks
uv run python scripts/analysis/yaw72_verify.py summary --dataset $D --out $O   # add --holdout <json> once the 12 scenes are available
# 4. front-camera frames of the episodes with an extra approach (needs those shards' front videos)
uv run python scripts/analysis/yaw72_verify.py frames --dataset $D --out $O
```
The absolute repository prefix that store.py writes into `raw/verify-yaw72.*` was removed (paths are repository-relative).

## Outputs
| File | Content |
| --- | --- |
| `summary.json` | not included: all results below, plus the sha256 of every file of Cloud's private dataset; the results are reported in this README |
| `raw/verify-yaw72.{json,txt}` | store.py verify output |
| `figures/store-verify/` | not included: store.py coverage figures (the start position of every episode of Cloud's private dataset) |
| (not included) | `SCENES.json`, `SHA256SUMS.txt` and the dataset README are not copied here, because the dataset is private; get them from the pinned HF revision |
| `scenes_angles.csv` | not included (per-episode data of Cloud's private dataset): per episode: start xyz of each block, yaw from the quaternion, recorded yaw, folded yaw, residual tilt, roll, pitch, lighting |
| `scenes_cells.csv` | not included (per-episode data of Cloud's private dataset): each episode's cells |
| `coverage_full.csv` | the full 9 × 3 × 9 table (243 cells, counts only) |
| `first_grasp_acceptance.csv` | not included (per-episode data of Cloud's private dataset): per episode and close: block in pick order, closest grasp point, finger opening, slip, TCP rise, number of approaches |
| `nearest_within_72.csv`, `nearest_vs_t1.csv` | not included (per-episode data of Cloud's private dataset): nearest scene for each episode |
| `figures/extra-approach-frames.jpg` | not included: front-camera frames of the private HF dataset `physical-ai26-toy-blocks/toy-blocks-firstgrasp-yaw-xy-light-72-20261221`, revision `b67355f8e6fb5e2e50ea42e384918c7c0b90d40c` between the previous close and the close that needed a second approach (3 episodes); written by `scripts/analysis/yaw72_verify.py` |

## Results

### Summary
| Check | Result |
| --- | --- |
| Checksums | **30/30 listed files match.** 24 hashed here from local bytes (22 non-video + 2 front videos), 6 videos via HF's LFS sha256 at the pinned revision. `SHA256SUMS.txt` and `.gitattributes` are not in the list. |
| Counts | 72 episodes, 183,670 frames = README and `SCENES.json` (pilot 18 / 47,012; ext-1 18 / 44,953; ext-2 18 / 46,117; ext-3 18 / 45,588); `info.json` = data in every shard |
| Integrity | per shard: `episode_index` 0–17, `index` 0…n−1, `frame_index` contiguous from 0, timestamp = frame/60 (max error 1.8 µs), one task, **0 NaN/inf** in action and state, `meta/episodes` ranges and lengths = data, video time ranges × 60 = lengths and contiguous; `SCENES.json` frame counts = data |
| store.py verify | **coverage spec met**: green, blue and red each 9/9 cells (≥ 3 per cell), lighting 9/9 cells |
| Angles | recorded yaw = yaw from the start quaternion (≤ 0.008°) → **realized (measured at reset), not nominal**; degrees, relative to the default orientation |
| Coverage (green cell × angle × light) | 59 of 243 cells filled, max 3 per cell; green cell × angle: 25/27 filled; green cell × light: 27/81 filled (position and light intensity are confounded by design) |
| Leakage (12 held-out scenes) | **not done**: no list of the 12 scenes was found |
| t1 duplicates | **none**: the closest t1 episode has a block 12.1 mm away; no identical action sequences |
| Duplicates within the 72 | none: 4 pairs have all three blocks within 5 mm, but each pair differs by ≥ 27° in folded yaw and in lighting |
| First close | **72/72**: exactly 3 closes, each holds a block (28.8–32.5 mm opening, slip ≤ 0.5 mm, TCP rise ≥ 56.9 mm); **0 empty closes**; first close is always green |
| Contacts before a grasp | **3/72**: an open-gripper approach moved the block; the arm rose and approached again before the first close of that block (seen on the front video) |
| Start tilt | none: green and red 0.00° from "default turned about z"; blue 5.67° ± 0.02° in all 72 (a fixed resting pose, not tipping) |

### Angles
- Fields: `SCENES.json` → `realized_target_offsets.<block>.yaw_deg` (degrees) plus `x_mm`/`y_mm` (offset from the centre of the spec area), and `initial_simulated_objects.<block>.initial_quat_wxyz`. The yaw of `q · conj(q0)` about world z equals `yaw_deg` to within 0.0014° (green), 0.008° (blue) and 0.0034° (red). So **all three blocks have a recorded, measured yaw**. No separate nominal (assigned) yaw is recorded, so realized and assigned values cannot be compared.
- `x_mm`/`y_mm` equal the start position minus the area centre to within 0.03 mm for green and red. For blue they differ by up to 2.1 mm, a term that turns with the yaw (the cylinder's recorded point is not its root).
- Raw yaw covers almost the full circle for every block: green −176.1° to 169.6°, blue −170.2° to 168.7°, red −171.1° to 175.4°.

Folded by symmetry:

| Block | Period | Folded range | Sixths of the range (counts) | negative / near 0 / positive |
| --- | ---: | --- | --- | --- |
| green bridge | 180° → (−90°, 90°] | −84.3° to 85.1° | 11, 15, 10, 11, 11, 14 | 26 / 21 / 25 (cut at ±30°) |
| red triangle | 120° → (−60°, 60°] | −59.3° to 56.8° | 9, 14, 13, 13, 7, 16 | 23 / 26 / 23 (cut at ±20°) |
| blue cylinder | not applicable | — | raw quarters: 18, 18, 18, 18 | — |

The "near 0" bin is the middle third of the folded range: ±30° for green, ±20° for red.

### Coverage
Green cell = 3×3 over the spec area (x 3.42–3.48 m, y 0.79–0.85 m); `x0` is low x, `y0` low y. Light cell `iIcC` = intensity bin I (2500–8000) × colour-temperature bin C (3000–6500 K).

Green cell × green angle (episodes):

| green cell | negative | near 0 | positive | total |
| --- | ---: | ---: | ---: | ---: |
| x0y0 | 3 | 1 | 5 | 9 |
| x1y0 | 2 | 3 | 1 | 6 |
| x2y0 | 2 | 4 | 3 | 9 |
| x0y1 | 3 | 3 | 3 | 9 |
| x1y1 | 3 | 4 | 2 | 9 |
| x2y1 | 4 | 2 | **0** | 6 |
| x0y2 | 3 | **0** | 3 | 6 |
| x1y2 | 4 | 1 | 4 | 9 |
| x2y2 | 2 | 3 | 4 | 9 |

- Empty: **x2y1 / positive** and **x0y2 / near 0**. 8 more cells have only 1–2 episodes.
- Lighting: 8 episodes in each of the 9 light cells. Green angle × light: all 27 cells filled (1–4 each).
- **Green position and light intensity are confounded.** Each green cell appears with only one intensity bin, though with all three colour-temperature bins. For example, x0y0 has only low intensity and x0y1 only high. As a result, 54 of the 81 green cell × light cells are empty. `SCENES.json` groups TR1–TR9 do the same: each group uses three green cells (3 + 3 + 2 episodes per group).
- Full 9 × 3 × 9 table: 59 of 243 cells filled, 184 empty, at most 3 per cell (`coverage_full.csv`).
- Blue and red cells: all 9 filled for each (6–12 per cell). No block or light value lies outside the spec ranges.
- `SCENES.json` records one coverage amendment: one scene uses a blue y position that "does not cover the originally assigned blue-Y bin".

### Leakage into the 12 held-out all-angle scenes
**Not done.** The reference branch (`46eba53`) contains the 360° stress-test task, the spacing and outline-gap check (`toy_blocks_yaw_geometry.py`) and a compare helper. It contains **no list of held-out scenes**; its own docs say "The example seed is not a held-out scene manifest", and that the branch "does not distribute … realized evaluation starts". No HF dataset in the organisation has such a file either. The dataset itself only states `holdout_episode_count_in_export: 0`.

`yaw72_verify.py summary --holdout <json>` does the check once the 12 scenes are available. It needs each block's xyz and yaw plus the lighting, and reports the nearest training episode (max block distance, max folded yaw difference, lighting difference) and any "nearly identical" match (all blocks ≤ 5 mm, green and red folded yaw ≤ 5°, lighting ≤ 5% of range).

### Duplicates with t1 (and within the 72)
- **t1**: the 72 were compared with the 24 t1 episodes on the start xy of all three blocks, the folded yaw (t1 uses yaw 0, per `e2/collect_t1.py`) and the lighting. The closest pair differs by at least 12.1 mm in some block (and by 41° in yaw). **No pair has all three blocks within 5 mm**, and no action sequence is identical. Cloud's "no third-party T1 examples" is consistent with this.
- **Within the 72**: no two action sequences are identical. 4 pairs have all three blocks within 5 mm (closest 2.7 mm), but each pair differs by ≥ 27° in folded yaw and by 66% of one lighting range (intensity or colour temperature). So **no two scenes are nearly identical**.

### First-grasp acceptance
Green height is not in the data, so it was replaced by the gripper plus forward kinematics. The TCP height comes from the 7 joint angles with the Franka DH model of `scripts/analysis/vision_check.py`.

Rules:
- A close is a run of gripper command −1. It is **empty** if the finger opening goes below 12 mm (`gripper_common.py`).
- It is a **stable lift** if, once the fingers settle, the opening stays within 2 mm and the TCP rises at least 20 mm with the fingers closed.
- An **approach** is a dip of the TCP to within 25 mm of the close height, separated from the next dip by a rise above 50 mm.

| Measure | Result |
| --- | --- |
| Episodes with exactly 3 closes, each a stable lift, no empty close | **72/72** |
| First close = green, stable lift | 72/72; TCP 6.2 mm or less from green's root in xy, TCP rise ≥ 56.9 mm |
| Finger opening while holding | green 31.3–32.5 mm, blue 29.0–30.3 mm, red 29.2–31.2 mm; never below 28.8 mm; slip ≤ 0.49 mm |
| Start of each episode | fingers 80.0 mm open, first gripper command +1 (open) in all 72 |
| `SCENES.json` (Cloud's own measures) | `all_three_in_box` 72/72; post-close lift 366–379 steps; tool-angle error ≤ 1.6°; 45 unlabeled context frames dropped from each episode |
| More than one approach before a close | **3/72**: 2 before blue, 1 before red |
| Block grasped away from its start | 2 episodes by about 38–50 mm (blue in one, red in the other); 4 more by 10–13 mm; the other 66 by 7.3 mm or less |

How "away from its start" is measured: each block's grasp point is fixed in its own frame. The median over all episodes is green (0.1, 0.6) mm, red (3.0, 7.5) mm and blue (−26.9, −5.1) mm from the root; the cylinder is grasped about 27 mm from its root. The distance is from the TCP at the close to that point, using the start pose.

So, measured this way, every episode lifts each block on its first close, with no empty close. But **3 episodes are not clean single approaches.** In each, the open gripper came down on the target block, moved it, rose, and approached again before closing.

### Tipping and collisions
- **Start poses**: no tipping. Measured as rotation away from "default orientation turned about world z":
  - green and red: ≤ 0.002°. Red keeps its authored tilt: roll 90.0°, pitch 45.0°.
  - blue: 5.67° ± 0.02°, constant in all 72 episodes (roll 0.0°, pitch −5.6° to −5.7°). Because it is the same everywhere, it is the cylinder's resting pose relative to the config quaternion, not a fall.
  - Start heights are identical within each block (green 0.3943 m, blue 0.3849 m, red 0.3647 m).
- **During the episode**: the dataset has no object poses after the start, so roll and pitch cannot be computed over time from quaternions. What could be checked:
  - In 3 episodes the first approach disturbed a block: in one it rolled the blue cylinder about 9 cm against red; in one it knocked blue away so that it appears to tip onto its end (by eye), and red also moved; in one it turned the red triangle.
  - Each of the three was then grasped on the first close and lifted stably. These three were found from the trajectories and confirmed by eye on the front camera (`figures/extra-approach-frames.jpg`, not included).
  - The other 69 episodes have one approach per block, and each block is grasped within 13 mm of its start grasp point. That leaves no sign of a collision, but small pushes (under about 13 mm) cannot be ruled out without video. The front videos of `extension-1` and `extension-2` (2 of the 4 episodes at 10–13 mm) were not looked at.

## Conclusion
- **The data are intact.**
  - 30/30 listed checksums match.
  - Counts, indices, timestamps and metadata are consistent.
  - There is no NaN.
  - store.py's position and lighting coverage spec is met: 9/9 cells for each block and for lighting.
- **The yaw fields are realized values**, in degrees, relative to the default orientation, for all three blocks. Folded by symmetry, green and red spread over the whole folded range; blue's raw yaw is uniform over the circle.
- **Coverage has two gaps and one confound.**
  - Green position × green angle has 2 empty cells: x2y1 positive and x0y2 near 0.
  - Green position is confounded with light intensity, so position and light effects cannot be separated within this set.
- **No duplicates with t1 and none within the 72.**
- **Every episode lifts each block on its first close, with no empty grasp**, as Cloud states. However, 3 episodes contain an open-gripper contact that moved or tipped a block, followed by a re-approach.
  - These are not "regrasp" episodes in the sense of an empty close.
  - They do teach "approach again after disturbing the block".
  - Whether to keep them is a training decision. They are listed here so it can be made deliberately.
- **Leakage into the 12 held-out scenes could not be checked.** The list is not in the branch or on HF.

## Limitations
- **The held-out check was not done** (see above). Its result could change whether this set is safe to train on before an all-angle evaluation.
- **The lift is inferred, not measured on the block.** The dataset has no object heights, so "stable lift" uses the finger opening and the TCP height from forward kinematics. The FK model is the one validated in `vision_check.py`; the green-close offset here is ≤ 6.2 mm. A block that slipped out while the fingers stayed at ~30 mm would not be detected; the opening never changed by more than 0.49 mm while lifting.
- **Collisions are only partly checked.** Without per-frame object poses, only the start tilt is measured. Contacts were found from extra approaches and from grasps away from the start point. Only the pilot and extension-3 front videos (3 flagged episodes) were looked at, and only by eye. 6 videos (989 MB) were not downloaded.
- **The `scenes_cells` / coverage bins are this analysis's choices.** These are the spec's 3×3 grids, and middle-third angle bins cut at ±30° for green and ±20° for red. The "nearly identical" thresholds (5 mm, 5°, 5% of the lighting range) are not preregistered.
- **t1's yaw is assumed to be 0** for every block, as stated in `e2/collect_t1.py`; t1 records no quaternions.
- **The store.py run uses a local view.** `object_position.*` and `lighting.rect_light` were filled from `SCENES.json` per episode, because the shards do not have them; store.py therefore checks `SCENES.json`'s start poses, not values recorded in the frames. The view is local only (`outputs/yaw72-view/`).
- `SCENES.json`'s `source_artifact_sha256` (the raw `trajectory.npz`, `result.json` and videos) could not be checked: those files are not published.

## Related
- [`../2026-12-19_store-verify/`](../2026-12-19_store-verify/): the procedure and specs used here; t1's verification
- [`../2026-12-21_verify-final/`](../2026-12-21_verify-final/): the latest evaluations (official seed 42 and Cloud's fixed scenes)
- Script: [`../../scripts/analysis/yaw72_verify.py`](../../scripts/analysis/yaw72_verify.py)
