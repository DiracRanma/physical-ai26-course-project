# Scratch-182 official seed 42, train72 angle coverage, and overlap of the angle test sets

Date: 2026-12-22. Analysis of Cloud's package "angle data and official evaluation" (zip sha256 `bbc3db5b4c6e…`,
9 files), read with `python -I`, no simulator run. Script: `scripts/analysis/yaw_official192.py`.

**In the repository: this README, `official192_runs.csv` and `summary.json`.** The per-scene files hold values
derived from Cloud's private data (train72 starts, stress12 starts, HO nominal conditions) and are not included
(git-ignored); see Files.

## Summary
| item | result |
| --- | --- |
| Scratch-182 seed 42 (10K / 50K / 70K / 100K) | 0/48, 1/48, 9/48, 24/48 (as reported) |
| 70K vs 100K | Fisher exact two-sided p = 0.0024 |
| Paired with V1-R53 / V1-R64 | 4 starts each (rows 0–3) → **no decision** (< 24 pairs) |
| First-close analysis | **not possible**: no diagnostics in the package |
| train72 yaw coverage (measured quaternions) | green (180° symmetry) 12/12 15° bins filled, min 2, largest gap 14.0°; red (120°) 8/8 bins, min 7, largest gap 11.6°; blue not applicable |
| stress12 vs train72 (whole scene) | no near duplicate; closest D = 3.7 (smallest max-of-three xy distance 11.0 mm) |
| HO01–HO12 (nominal) vs train72 (whole scene) | no near duplicate (0 of 12); closest D = 1.95 |
| **green block alone** | **4 of 12 HO scenes** and **1 of 12 stress scenes** have a train72 scene with green within 5 mm and 10° |
| stress12 vs HO | different sets: no near duplicate (closest D = 4.3; for every HO scene the nearest stress scene is ≥ 21.7 mm away on some block) |
| Cloud's XY screen (`stress12-vs-train72-xy.csv`) | reproduced exactly (same nearest scene, same distance to 0.01 mm, 0 candidates) |

## 1. Official seed 42, scratch-182 model
Headers of all four JSONLs: official `eval_sha256` `e14a0997c2c7…`, seed 42, 4 envs, 60 s, 48 episodes.
`official192/100000.jsonl` is byte-identical to `official-seed42-100k.jsonl` on the model repository
`toy-blocks-act-scratch182-firstgrasp-100k-20261222` (sha256 `9896c5e7d6df…`).

| run | successes | rate | Wilson 95% |
| --- | ---: | ---: | --- |
| SCRATCH-10K | 0/48 | 0.0% | 0.0–7.4% |
| SCRATCH-50K | 1/48 | 2.1% | 0.4–10.9% |
| SCRATCH-70K | 9/48 | 18.8% | 10.2–31.9% |
| SCRATCH-100K | 24/48 | 50.0% | 36.4–63.6% |
| V1-R53 (R53 50K, ours) | 45/48 | 93.8% | 83.2–97.9% |
| V1-R64 (R64 FT5K, ours) | 46/48 | 95.8% | 86.0–98.8% |

- **70K vs 100K:** 9/48 vs 24/48, Fisher exact two-sided p = 0.0024. Training was still improving at 100K.
  These are two checkpoints of one training run on the same seed, so this is a difference between checkpoints,
  not between independent models.
- **Pairing** (`e2/yaw-firstgrasp-prereg/analyze_yaw_firstgrasp.py`, starts within 0.1 mm and light within 1.0):
  every scratch checkpoint pairs with V1-R53 and V1-R64 on exactly **4 starts** (rows 0–3, the first round).
  Later rounds drift because the episodes before them ended differently. With fewer than 24 pairs, every
  comparison is **no decision**:

  | new | control | pairs | b (only new) | c (only control) | p |
  | --- | --- | ---: | ---: | ---: | ---: |
  | SCRATCH-10K | V1-R53 / V1-R64 | 4 / 4 | 0 / 0 | 3 / 4 | 0.25 / 0.125 |
  | SCRATCH-50K | V1-R53 / V1-R64 | 4 / 4 | 0 / 0 | 3 / 4 | 0.25 / 0.125 |
  | SCRATCH-70K | V1-R53 / V1-R64 | 4 / 4 | 0 / 0 | 2 / 3 | 0.5 / 0.25 |
  | SCRATCH-100K | V1-R53 / V1-R64 | 4 / 4 | 0 / 0 | 2 / 3 | 0.5 / 0.25 |

- **First-close analysis (empty first close, green stably lifted): not possible.** The package has no
  diagnostics (no `block-positions.json`, gripper CSV or `trace.npz`).

## 2. Angle coverage of train72
- Yaw is computed from `initial_simulated_objects.*.initial_quat_wxyz` as the world-z twist of
  `q · conj(q0)`. `q0` is the scene's default orientation (`toy_blocks_collection_env_cfg.py`: green and blue
  Rz(90°), red `(0.26788, −0.2733, 0.65215, 0.65441)`). It is the same formula as `rollout_all_yaw360.py`.
  Check: these `q0` reproduce stress12's logged `object_world_yaw_offset_deg` from its quaternions to < 0.001°.
- `realized_target_offsets` was **not used**, as instructed. For reference, its `yaw_deg` agrees with the
  measured yaw within 0.01° for every block of all 72 scenes. The requested yaw was realized at reset.
- Folding: green modulo 180° (bridge), red modulo 120° (triangle). Blue (cylinder) is not applicable. The
  measured blue quaternions also contain a tilt of up to 5.7°.

Green, folded to [−90°, 90°), 15° bins:

| bin | −90 | −75 | −60 | −45 | −30 | −15 | 0 | 15 | 30 | 45 | 60 | 75 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| scenes | 5 | 6 | 7 | 8 | 8 | **2** | 7 | 4 | 7 | 4 | 8 | 6 |

Red, folded to [−60°, 60°), 15° bins:

| bin | −60 | −45 | −30 | −15 | 0 | 15 | 30 | 45 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| scenes | 7 | 10 | 10 | 9 | 10 | 9 | 7 | 10 |

Every bin is filled. The largest gap between neighbouring folded angles is 14.0° for green and 11.6° for red.
The thinnest green bin is [−15°, 0°), with 2 scenes. Per-scene values: `train72_angles.csv` (not included).

## 3. Overlap with train72
Distance per pair of scenes, per block:
- xy distance between start centres
- for green and red, the folded yaw difference

Joint score `D = max(xy_g/5 mm, xy_b/5 mm, xy_r/5 mm, Δyaw_g/10°, Δyaw_r/10°)`. `D ≤ 1` means a near
duplicate: every block within 5 mm and green and red within 10°. Light is reported but not part of `D`.

- **stress12 (measured, R64 FT5K's 0/12 run)**: no scene has a whole-scene near duplicate in train72. The
  closest is D = 3.7. No scene has all three blocks within 5 mm of any train scene, which matches Cloud's
  screen. Green alone: 1 of 12 stress scenes has a train72 green within 5 mm and 10°. `nearest_stress12_vs_train72.csv` (not included).
- **HO01–HO12 (nominal only)**: positions = block centre + nominal offset. The centres are green (3450, 820),
  blue (3330, 820), red (3390, 720) mm; train72's requested offsets map onto its measured positions with these
  centres within 0.03 mm (blue: 2.2 mm, its tilt). Yaw = nominal `yaw_offset_deg`; every `yaw_sector` agrees
  with it (8 sectors of 45°).
  - No whole-scene near duplicate (0 of 12); closest D = 1.95.
  - **Green alone, 4 of 12 HO scenes are near duplicates of a train72 green** (within 5 mm and 10°). For a test of
    the *first grasp* (green), these four scenes are not new for green.
  - Which HO scenes these are, and their conditions, are not listed: the held-out test scenes are not published.
  - `nearest_HO_vs_train72_nominal.csv` (not included).
- **stress12 and HO are different sets:** the closest HO–stress pair has D = 4.3. Max-of-three xy ≥ 21.7 mm
  for every HO scene, and no green-only near duplicate. `nearest_HO_vs_stress12.csv` (not included).

## Limitations
- Official seed 42 shares only the first round of starts across models, so the scratch run cannot be
  compared start by start with R53 or R64 (4 pairs). The rates above are unpaired.
- No diagnostics, so the first-grasp behaviour of the scratch model cannot be scored.
- HO scenes have nominal conditions only. Their actual starts, after reset and settling, are not known. The
  HO comparison assumes the same block centres and offset frame as train72; this holds for train72 itself.
- The near-duplicate thresholds (5 mm, 10°) are a choice. The full distances are in the per-scene CSVs (not included).
- Symmetry: green 180°, red 120°, blue ignored, as instructed. Any asymmetry of the real parts (for example the
  bridge's two ends) is not modelled.
- stress12 was run with an earlier 360° eval file (`eval_sha256` `689ab540…`, 2 envs). This is not the
  branch version (`daab7927…`) that the planned 360° evaluation uses.

## Files
| file | content |
| --- | --- |
| `official192_runs.csv` | successes, Wilson interval, header checks per run (incl. V1-R53, V1-R64) |
| `official192_pairs.csv` | not included: the paired starts (rows 0–3) of every scratch × control comparison |
| `train72_angles.csv` | not included: per train scene: positions, measured yaw, folded yaw, export-field yaw |
| `nearest_stress12_vs_train72.csv`, `nearest_HO_vs_train72_nominal.csv`, `nearest_HO_vs_stress12.csv` | not included: nearest scene by `D`, by max-of-three xy, and for green alone |
| `check_cloud_xy_screen.csv` | not included: Cloud's XY screen vs ours, per scene |
| `summary.json` | all numbers above |
