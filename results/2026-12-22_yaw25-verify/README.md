# Verification of Cloud's bounded-yaw (±25°) first-grasp demonstrations

Date: 2026-12-22. Script: `scripts/analysis/yaw25_verify.py`.

> **In the repository: this README and `summary.json` (aggregates only).** The other files the script writes hold
> per-episode data, file hashes or video frames of Cloud's private datasets and are not included (git-ignored):
> `episodes.csv`, `train_scenes.json`, `nearest_ds12_vs_ds8.csv`, `checksums.csv`, `figures/blue-grasp-frames.jpg`.

| | `toy-blocks-yaw25-firstgrasp-8-20261222` (ds8, used by R65) | `toy-blocks-yaw25-midrange-firstgrasp-12-20261222` (ds12, planned for R66) |
| --- | --- | --- |
| Revision | `1bb653ea` | `a3975317` |
| Checksums (`SHA256SUMS.json`, audit `files_sha256`, Hub LFS, local) | 9/9 match | 9/9 match |
| Files not in `SHA256SUMS.json` | `.gitattributes`, `README.md`, `SHA256SUMS.json` | same |
| Episodes / frames: data = `info.json` = audit = each MP4 | 8 / 20,407 | 12 / 30,589 |
| Frames per episode (= audit) | 2,526–2,618 | 2,536–2,592 |
| Index, frame index, timestamps (60 Hz), meta/episodes, video ranges | consistent (timestamp error ≤ 2e-6 s) | consistent |
| Non-finite values (action, state, stats) | 0 | 0 |
| First grasp: exactly 3 closes (green, blue, red), none empty, each a stable lift | **8/8** | **12/12** |
| Close frames = audit `first_close_frame` | 24/24 | 36/36 |
| Sign combinations of the three yaws | all 8 | 6 of 8 |
| Lighting (intensity, K) | 4 settings, all in range | 2 settings, both in range |

## How the angles were checked

The datasets record joints, actions and images only. Object poses are not stored. The angles come from
`provenance/dataset-audit.json` (`yaw_deg`), and the design from `provenance/scene-design.json`.

To measure them independently:
- The scripted expert aims the gripper using the block's simulator orientation. So the gripper yaw at the close
  (forward kinematics on the recorded joints) measures the block yaw, up to a constant.
- The constant and the grasp point in the block frame were calibrated on the 72 earlier demos, which do have measured
  quaternions.
- Calibration result: the green bridge is tracked within 0.34° (sd 0.08°).

| Colour | Result |
| --- | --- |
| **Green** | The grasp-measured yaw agrees with the recorded yaw within **0.14° (ds8)** and **0.25° (ds12)**, so the recorded green angles are real measurements. The grasp-measured position agrees with the design position within 2.5 mm, except one ds8 demo (see below). |
| **Red** | In these demos the gripper does not follow red's yaw. Instead, the recorded yaw with the design position predicts the red grasp point within 1.8 mm in 19 of 20 demos, consistent with the recorded yaw. |
| **Blue** | The gripper yaw at the blue close is constant (134.6°–135.2°) in all 20 demos. The cylinder lies on its side and is grasped at a point that varies along it. So neither blue's yaw nor its position can be checked from the data. Frames of three demos (`figures/blue-grasp-frames.jpg`, not included) show no visible movement of blue before its grasp. |

**One ds8 demo was re-drawn.**
- Its recorded yaws differ from its design by 2.2° to 4.7°. The grasp confirms the recorded green value within
  0.12°.
- Its green grasp point is 15 mm from the design position, so the design positions of this demo were not the
  realized ones.
- The other 19 demos have recorded yaws equal to the design.

## Angle distribution (recorded yaw; green also measured)

| Colour | Dataset | Range | [−25, −15) | [−15, −5) | [−5, 5) | [5, 15) | [15, 25] |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| green | ds8 | −24.5 … +24.5 | 4 | 0 | 0 | 1 | 3 |
| blue | ds8 | −24.5 … +24.5 | 3 | 1 | 0 | 0 | 4 |
| red | ds8 | −24.5 … +24.5 | 4 | 0 | 0 | 1 | 3 |
| green | ds12 | −12.7 … +23.2 | 0 | 4 | 1 | 2 | 5 |
| blue | ds12 | −20.9 … +22.6 | 4 | 4 | 0 | 3 | 1 |
| red | ds12 | −23.4 … +20.4 | 5 | 1 | 0 | 2 | 4 |

- **ds8:** six of the eight demos have all three yaws at ±24.5°; the other two are not. Nothing is
  between −5° and +5°.
- **ds12:** each focus colour is within 1.4° of its target.
  - Green has no demo below −12.7°.
  - No colour has a demo in [−5°, 5°), except one green demo at +4.99°.
- No yaw is outside ±25°.

## Overlap

- **ds12 vs ds8:** no near duplicate. The nearest pair has D 2.59: positions within 13.0 mm,
  yaws within 19.1°.
  - Rule: D = max over blocks of (xy distance / 5 mm) and (yaw difference / 10°); a near duplicate has D ≤ 1.
- **The 48 evaluation scenes vs these demos** can only be checked after the evaluation runs. Use
  `e2/yaw25_eval/yaw25_tools.py overlap --train train_scenes.json --datasets ds8` (add ds12 for R66); the result is in
  [`../2026-12-23_yaw25-eval/`](../2026-12-23_yaw25-eval/).
  - `train_scenes.json` (not included) uses grasp-measured positions for green and red, grasp-measured green yaw, the recorded red
    yaw, and the design blue position and recorded blue yaw.

## Limitations

- No object pose is stored, so the measurements are indirect:
  - Green is measured well.
  - Red is consistent.
  - Blue is unverified.
- First grasps are judged from the gripper and the TCP height:
  - closes come from the gripper command;
  - "empty" means the fingers closed below 12 mm;
  - "stable" means the TCP rose ≥ 20 mm with the fingers steady within 2 mm.
  - All 60 closes had finger openings of 29–32 mm, TCP rises of ≥ 58 mm, and slips of ≤ 0.4 mm.
- Lighting diversity is small: 4 settings in ds8 and 2 in ds12.

## Reproduce

```bash
uv run --no-sync python -I scripts/analysis/yaw25_verify.py --ds8 <ds8 download> --ds12 <ds12 download> \
    --calib-dataset outputs/yaw72-b67355f --calib-scenes results/2026-12-22_yaw72-verify/raw/dataset \
    --out results/2026-12-22_yaw25-verify
```
