# YAW-FG amendment 3: R68 against R64 FT5K, on the official task (NORMAL_PAIRED) and on YAW25_HARD

Written 2026-12-23. This amends `e2/yaw-firstgrasp-prereg/PREREGISTRATION.md` (sha256 `211c5c31…`) and amendment 2
(`AMENDMENT-2.md`, sha256 `503908d6…`). Neither file is changed. Where this amendment says nothing, amendment 2 applies.

This amendment must be uploaded to the same folder of `physical-ai26-toy-blocks/toy-blocks-ella-eval` before any
rollout below starts. The runner (`e2/r68_paired/run_r68_paired.sh`) stops if this file, amendment 2 or the
preregistration is missing on Hugging Face or differs from its pinned sha256.

## 1. What was known when this was written

This amendment is not blind to the results below.

- **R68** (`toy-blocks-act-r68-preclose-dagger10-kd2-ft5k-20261223`): Cloud's model trained with the 10 pre-close expert
  corrections. It is amendment 2's "10-segment correction model" (DG10).
  - Official seed 42, 48 episodes: 48/48. Its `evaluation/official48/rollout.jsonl` has 48 rows marked succeeded.
  - Cloud's ±25° run, 48 scenes: 39/48 (`evaluation/yaw25-48/rollout.jsonl`: 39 succeeded, 9 failed).
    - Against R64: 6 scenes only R68 succeeds, 3 only R64 succeeds, exact McNemar p = 0.51.
    - Against R67: 4 only R68, 0 only R67.
    - These are Cloud's scenes, not YAW25_EVAL's or YAW25_HARD's.
  - R68's model repository later gained commit `31c7800a`.
    - It adds evaluation files only. All six checkpoint files are byte-identical to `76fcf8ff`, including
      `model.safetensors` with sha256 `9afa5aac3820e9d3…`.
    - The run stays pinned to `76fcf8ff`.
  - R68's 6 new expert corrections (beyond the 4 verified for amendment 2) have not been verified locally yet.
- **R69** (`toy-blocks-act-r69-preclose-geometry-localdecoder-kd2-ft5k-20261223`): official 38/48, Cloud's ±25° run
  24/48. R69 is not evaluated here.
- **R67 is removed.** Time is limited, and in both of Cloud's tests R67 scored below R68: official 42/48 against 48/48,
  and ±25° 35/48 against 39/48. No YAW25_HARD scene was run with R67.
- **The amendment 2 run stopped at its trace check** (`YAW25_HARD/tracecheck.json`). R64-FT5K ran YAW25_HARD seed
  532925, green +1, three times: once with the trace and twice without.
  - The starts were identical in all three runs.
  - The outcomes were identical too: 1 of 4 succeeded, the same episode each time.
  - The block trajectories differed by up to 0.54 m between the run with the trace and the first run without it.
    The two runs without the trace also differed, by up to 0.50 m.
  - These 3 episodes from one YAW25_HARD seed and sign were seen before this amendment. They are not used: the run
    below starts again from a new output folder.
- No other YAW25_HARD or NORMAL_PAIRED result existed when this was written.

## 2. Changes

- **Models and order:**
  1. NORMAL_PAIRED: R68 against R64-FT5K, alternating seed by seed.
  2. YAW25_HARD: R64-FT5K and R68, alternating seed by seed.
  - R67, DG10 under that name, and R65 are not run. R69 is not tested.
  - Both models are required: a failure of either one stops the run.
- **YAW25_HARD with R68 as the primary model.** Amendment 2's R67 endpoints apply to R68 instead.
  - Primary: R68 against R64-FT5K, all three blocks in the box, paired exact McNemar, at least 40 pairs.
  - Secondary: green first-grasp stable lift, the slope difference R68 − R64-FT5K, and the negative-angle drop check.
  - H2 now reads: if the corrections work, R68's slope is larger.
  - Scenes, checks, labels, thresholds and definitions are unchanged.
- **The trace check is not repeated, and it no longer stops the run.**
  - Amendment 2's criterion asked for block trajectories within 0.1 mm with and without the trace. Two runs without
    the trace already differ by far more than that (§1), so no run could pass it.
  - The trace only reads data and keeps a copy of each action. The self-test with a fake environment still checks that
    actions and state are bit-identical with and without it.
  - Both models run with the same trace settings in both stages, so every comparison is between equally treated runs.
- **The trace is recorded for NORMAL_PAIRED as well**, with the same settings for both models.

## 3. NORMAL_PAIRED

### 3.1 Scenes, code and settings

- **Task:** the official evaluation file `eval/toy_blocks_collection_eval.py` (sha256 `e14a0997…`), with its own reset,
  distributions and success. No yaw change.
- **Seeds:** 532931–532942 × 4 environments = 48 scenes per model, scene id `np-<seed>-<slot>`.
  - None of these seeds was used before. The earlier seeds were VERIFY_FINAL 532901–532912, YAW25_EVAL 532913–532924
    and YAW25_HARD 532925–532930.
  - This is not seed 42 and not the official leaderboard.
- **Code:** Cloud's runner at `49ffa904`, started by `scripts/rollout_normal_paired.py`.
  - The launcher is copied into the checkout from `e2/r68_paired/` (sha256 pinned in the runner).
  - It forces the official task and refuses `--task` and `--green_sign`.
  - It adds the read-only trace of `rollout_yaw25_hard.py`, unchanged.
  - It records each block's quaternion and measured yaw in the start factors.
- **Settings:** as in amendment 2:
  - one rollout process per seed and model, `--num_envs 4 --eval_rounds 4`;
  - one action per step, temporal ensembling 0.01, 60 s, 60 Hz;
  - diagnostics on;
  - the trace every 3 control steps plus every gripper command change;
  - one technical rerun for an incomplete process.
- **Starts:** the pairwise starts check of YAW25_EVAL (positions within 0.1 mm, lighting within 1.0, yaw within 0.1°).
  A scene whose starts differ between the two models is left out of the comparison.

### 3.2 Endpoints

**Primary: R68 against R64-FT5K, all three blocks in the box**

- Paired by scene, exact McNemar.
- b = scenes only R68 succeeds; c = scenes only R64-FT5K succeeds.
- Labels from the preregistration:
  - p < 0.05: "improved" or "worse";
  - |b − c| ≥ 3 with p ≥ 0.05: "directionally better" or "directionally worse (not significant)";
  - otherwise: "no measurable effect".
- Fewer than 40 valid pairs: "no decision".

**Submission rule (written before the run):** R68 is submitted unless its NORMAL_PAIRED decision is "worse" or
"directionally worse (not significant)". Any other outcome submits R68, including "no decision" (fewer than 40 pairs).
The YAW25_HARD result does not enter this rule.

**Descriptive, from the trace** (paired counts with exact McNemar p-values, no decision):

- **First close, stable lift.** The first close event lifts a block and holds it. The hold is tested with
  `analyze_yaw_firstgrasp._stable_after`, baseline the block's height at 1.0 s.
- **Brief empty close, then a new close.** An empty close that reopens within 1.0 s and is followed by another close.
- **First close empty, then a new close.**
- **First close outcome per model:** lift by block, pinch, empty, or no close.
- **Sustained lift** of each block (amendment 2's rule).

### 3.3 Definitions

- **Close events:** `gripper_common.close_events` on the whole trace.
  - lift: a block rises at least 20 mm;
  - pinch: the fingers stay at or above 12 mm without a lift;
  - empty: the fingers shut below 12 mm and nothing is lifted;
  - truncated: a close in the last second; left out.
- **TCP:** the panda_hand origin plus 0.1034 m along the hand z axis (Isaac Lab's Franka TCP offset), in the env frame.
- **TCP yaw:** the yaw of the hand x axis about world z, plus 90° (amendment 2's jaw yaw).
- **Block yaw:** the rotation about world z relative to the block's default orientation.
- TCP pose, nearest block, its yaw and the finger width at the first close command are listed per episode in
  `closes.csv`. They are not tested.

## 4. Not independent, not pooled, not official

- The 48 scenes of each stage come from 12 seeds (NORMAL_PAIRED) or 24 groups (YAW25_HARD); they are not fully
  independent.
- They are not pooled with other runs, Cloud's included.
- Neither stage is an official score.

## 5. Reporting

- `NORMAL_PAIRED/`:
  - `REPORT.md`, `normal_paired_result.json`, `closes.csv`, `starts.json`;
  - both models' JSONL, console logs, diagnostics and traces, and `parts/` after every seed;
  - `DONE`, with the submission decision.
- `YAW25_HARD/`: as amendment 2 (`REPORT.md`, `yaw25_hard_result.json`, `firstclose.csv`, `starts.json`, `mirror.json`,
  `figures/`), then `ALL_DONE`.
  - `tracecheck.json` from the stopped amendment 2 run is kept unchanged.
- The overlap of the scenes with each model's training data is checked locally afterwards, as a sensitivity analysis
  only (private data).
