# YAW-FG amendment 2: paired mirrored-green evaluation (YAW25_HARD) of R67 and the 10-segment model against R64 FT5K

Written 2026-12-23. This amends `e2/yaw-firstgrasp-prereg/PREREGISTRATION.md` (on Hugging Face since 2026-12-21,
sha256 `211c5c31…`), alongside amendment 1 (`AMENDMENT-1.md`, sha256 `98cbbab0…`). Neither file is changed.

This amendment must be uploaded to the same folder of `physical-ai26-toy-blocks/toy-blocks-ella-eval` before any
rollout below starts. The runner (`e2/yaw25_hard/run_yaw25_hard.sh`) stops if the file is missing on Hugging Face or
differs from its pinned sha256.

## 1. What was known when this was written

This amendment is not blind to the results below.

- **R67:** its model card reports the official seed-42 evaluation as **42/48**. Its `evaluation/official48/rollout.jsonl`
  agrees: 42 succeeded, 6 failed.
  - R67's ±25° result is unknown. Cloud is running that evaluation, and the card claims no ±25° score.
  - R67's 4 training clips are byte-identical to the 4 verified corrections below.
- **No result of the 10-segment model existed** when this was written.
- **±25° evaluation (YAW25_EVAL, amendment 1), 48 scenes each** (seeds 532913–532924): R64-FT5K 39, R65 36, R66 40.
  - Primary R65 vs R64-FT5K: b = 1, c = 4, p = 0.375, "directionally worse (not significant)".
- **Cloud's own ±25° run, another 48 scenes:** R64 36, R65 32.
- **R64-FT5K's success by green bridge yaw in YAW25_EVAL:** +15° to +25°: 2/8; −25° to −15°: 10/13.
- **Cloud's diagnostics of 8 R65 scenes:** in the 3 with a positive green angle, every first grasp failed; in the 5 with
  a negative angle, every one succeeded.
  - How these 8 were selected has not been confirmed. They are a clue only.
- **The 10-segment model prioritises angle corrections.** That was decided after the results above were seen.
- **R67 changes the data, the sampling ratio and the learning rate at the same time.** A difference cannot be
  attributed to any one of them.
- **Cloud's 4 pre-close expert corrections** (`toy-blocks-r64-yaw25-preclose-dagger4-20261222` @ `2a7e0d58`) were
  verified locally before this was written (`scripts/analysis/dagger_verify.py`). The expert wrist reference in §4.2
  was read from them.

## 2. Changes to the preregistration

- New scenes, models and comparisons (§3, §4). The preregistered labels, the exact McNemar test and the stable-lift
  rule of `analyze_yaw_firstgrasp.py` are used unchanged.
- **Minimum pairs:** 40, as in amendment 1.
- **Lift baseline:**
  - Lifts are measured from each block's height at 1.0 s, when it has settled after the reset drop.
  - Amendment 1 used the first sample (t = 0), taken before the drop, 5.6 cm higher. On the YAW25_EVAL data both
    baselines give the same result for every block in every episode (432 of 432).
- **First close:** the first close is read from a read-only trace (§3.2), not from wrist video.

## 3. Evaluation

### 3.1 Models

| key | model | role | revision, weight sha256 |
| --- | --- | --- | --- |
| R64-FT5K | `toy-blocks-act-r64-r59-firstgrasp-regrasp-kd-ft5k-20261220` | control | `e89fc313…`, `58130242…` (as in amendment 1) |
| R67 | `toy-blocks-act-r67-preclose-dagger-kd2-ft5k-20261223` (step 5,000) | primary | `c30f9861…`, `165ba982…` |
| DG10 | the 10-segment correction model, step 5,000 (Cloud) | secondary | filled in before the run |
| R65 | `toy-blocks-act-r65-yaw25-kd2-ft5k-20261222` | descriptive, only if there is time | `2b3183a2…`, `3103c632…` (as in amendment 1) |

- A model whose revision or weight sha256 is blank in the runner is never run. R64-FT5K and R67 are required.
- The pinned revision and weight sha256 of every model are recorded in the runner, the console logs and every JSONL
  header.
- **Order:**
  1. R64-FT5K and R67, alternating seed by seed.
  2. DG10.
  3. R65.
  - After each phase, the groups, the checks and `REPORT.md` are uploaded. Stopping during a later phase does not change
    the earlier results.

### 3.2 Scenes, code and settings

**Scenes**
- Seeds 532925–532930 × 4 slots = **24 groups**. None of them overlaps YAW25_EVAL's seeds 532913–532924.
- Each group is run twice: once with the green bridge at +|g| and once at −|g|.
  - |g| is drawn uniformly from 15° to 25°.
  - The two runs share the positions, the lighting, and the blue and red yaws. Blue and red are drawn uniformly from
    −25° to +25°, as before.
  - That makes **48 scenes per model**: `y25h-<seed>-<slot><p|n>`, group `y25h-<seed>-<slot>`.
- Spacing and success are unchanged:
  - the official reset (XY ±30 mm, centres at least 80 mm apart, lighting);
  - the 2 mm projected-outline gap;
  - at most 8 position draws;
  - the official success check.
- **One addition:** a draw is accepted only if it passes the spacing check **with both green signs**.
  - The +1 and −1 runs then use the same random numbers and accept the same draw.
  - Without this, a draw valid for one sign could be redrawn for the other, and the pair would be lost.
- Every start is checked on measured values:
  - **Green's |yaw| is outside 15–25° or has the wrong sign:** the run stops. Such a start is not scored.
  - **The +/− scenes of a group do not match:** the group is left out of the sign comparison (§3.3).

**Code**
- Cloud's branch `experiment/bounded-yaw25-20261222` at `49ffa904`: the runner, the official eval file and the geometry,
  unchanged.
- Three new files from `e2/yaw25_hard/`, derived from that branch (diffs in the README):
  - `toy_blocks_yaw25_hard_eval.py`, from `eval/toy_blocks_yaw25_eval.py`;
  - `toy_blocks_yaw25_hard_geometry.py`;
  - `rollout_yaw25_hard.py`, from `scripts/rollout_yaw25.py`.
- **The trace is read-only.** Every 3 control steps, and at every step where the gripper command changes sign, it
  records:
  - the hand (`panda_hand`) position and quaternion;
  - the 7 arm joints and the 2 finger joints, and the finger opening;
  - the policy's action and gripper command;
  - the three blocks' positions and quaternions.
  - One compressed file per episode: `trace-3step.npz`.
- **Trace check:**
  - Before the evaluation, R64-FT5K seed 532925 (green +1) runs once without the trace.
  - Its real run, with the trace, must give the same outcomes, starts and block trajectories (within 0.1 mm).
  - Otherwise the run stops.
- The analysis runs on the VM, with `e2/gripper_common.py` downloaded next to the analysis script. This fixes the
  YAW25_EVAL step 8 failure.

**Settings**
- As amendment 1: ACT chunk 120, n_action_steps 1, temporal ensembling 0.01, 4 envs, 60 s, 60 Hz, one fresh process per
  seed, sign and model, one technical rerun of an incomplete process.

**Starts and exclusions**
- **Starts across models:** per pair of models and scene, positions 0.1 mm, lighting 1.0, measured yaw 0.1°. A comparison
  excludes only the scenes where its own two models' starts differ.
- **Mirror check within a model:** per group, the + and − scenes must agree on positions (0.1 mm), lighting (1.0), blue
  and red yaw (0.1°) and |green| (0.1°), and green's signs must be opposite.
  - This matters only for the sign comparison within a model.
- **A seed without a valid start** for a required model is dropped for every model.

### 3.3 Hypotheses and endpoints

**Primary: R67 vs R64-FT5K, all three blocks in the box**
- Paired by scene, exact McNemar, the preregistered labels:
  - p < 0.05: improved / worse;
  - |b − c| ≥ 3 with p ≥ 0.05: directionally better / worse (not significant);
  - otherwise: no measurable effect.
- Fewer than 40 valid pairs: **no decision**.
- b = scenes only R67 succeeds; c = scenes only R64-FT5K succeeds.

**Secondary** (each reported over all scenes and separately for green + and green −)
1. **Green first-grasp stable lift, R67 vs R64-FT5K**, paired exact McNemar, same labels.
   - Definition: the first close event and its stable lift as in `analyze_yaw_firstgrasp.py`:
     - `gripper_common.close_events` on the 0.5 s grid of the finger opening and the block heights;
     - `_stable_after` on every trace sample, with green's height at 1.0 s as the reference.
2. **Slope difference, R67 − R64-FT5K.**
   - The slope (§4.2), with a 95% CI from a paired bootstrap over the 24 groups.
3. **DG10 vs R64-FT5K:** all three in the box (same rule, 40 pairs), and 1 and 2 for DG10.
4. **Negative angles:** for R67 and for DG10 vs R64-FT5K on the green − scenes, c − b ≥ 3 is flagged as a drop.
   - These are 24 pairs, fewer than 40: descriptive.

**Hypotheses**
- **H1: R64-FT5K's slope is near 0.** Supported if its 95% CI includes 0 and its upper bound is below 0.5.
- **H2: if the corrections work, R67's slope is larger.** Supported if the 95% CI of R67 − R64-FT5K is above 0.
- Neither hypothesis changes the primary decision.

**Descriptive**
- R65 vs R64-FT5K.
- Within each model, green + vs green − per group (groups that pass the mirror check), exact McNemar p.
- The first-close tables and figures (§4).

### 3.4 Overlap with the training data

- The evaluation scenes are compared with each model's training starts locally after the run, because those datasets
  are private.
- Same rule as amendment 1 §3.4 (D = max of xy / 5 mm and yaw / 10°; near duplicate if D ≤ 1; whole scene and green
  alone).
- This is a sensitivity analysis only.

## 4. The first close of the green bridge

### 4.1 Which close

- **The first close** is the first control step whose gripper command is negative (close).
- **The pose is the state before that step:** the hand has not yet reacted to the command.
- **Rows used:** only episodes whose first close is nearest the green bridge (hand xy to block root xy). The others are
  counted.

### 4.2 Definitions

- **Frame:** the env frame (world axes, origin at the env origin).
  - x and y are horizontal, z is up.
  - The robot base is at (3.30, 0.35) and faces +y. So +y is away from the robot and +x is to its right.
- **Expert wrist reference** (`e2/yaw25_hard/wrist_reference.py`; read from Cloud's 4 corrections, §1):
  - **Position:** green root + Rz(green yaw offset) · (−0.001, −0.004, 0.111) m.
  - **Desired jaw yaw:** green yaw offset − 158.349°.
  - **Jaw yaw:** the yaw of the hand's x axis + 90°.
  - The green yaw offset is green's rotation about world z from its default orientation.
- **ΔX, ΔY, ΔZ, Δyaw:** hand minus the reference.
  - Δyaw is folded into (−90°, 90°], because the bridge is 180°-symmetric.
  - The reference point is the grasp centre, so it is not changed by the symmetry.
- **Slope:**
  - the OLS slope of the jaw yaw relative to the expert constant (jaw yaw + 158.349°, folded into (−90°, 90°]) at the
    first close, against green's yaw at 1.0 s;
  - over the model's 48 scenes;
  - 1 = the gripper turns with the bridge, 0 = it does not turn.
  - **CI:** 95% percentile bootstrap, resampling the 24 groups (both signs of a group together, the same groups for
    every model), 10,000 resamples, seed 20261223.
- **Pushed before the close:** between 1.0 s and the first close, green moved ≥ 2 mm in xy or turned ≥ 1°.

### 4.3 Reporting

- **Tables by model, green sign and episode outcome:**
  - medians and interquartile ranges of ΔX, ΔY, ΔZ, Δyaw and |Δxy|;
  - pushed counts;
  - green first-grasp stable lift counts.
- **Figures:**
  - jaw yaw against green yaw, per model, with slope 1 and slope 0 drawn;
  - ΔX against ΔY.

## 5. Not independent, not pooled, not official

- **The 48 scenes come from 24 groups.** The + and − scenes of a group share everything but green's sign, so they are
  not independent.
  - The McNemar tests treat scenes as pairs across models, which is valid for the cross-model comparisons.
  - The bootstrap resamples groups.
- **Not pooled:** these results are not pooled with YAW25_EVAL, Cloud's runs or the official benchmark.
- **Not official:** this is not an official leaderboard result.

## 6. Reporting

On Hugging Face, `YAW25_HARD/`, updated after each phase:
- `REPORT.md`, `yaw25_hard_result.json`;
- `firstclose.csv` (per episode);
- `starts.json`, `mirror.json`, `tracecheck.json`;
- `figures/`;
- the merged JSONLs, console logs, block positions and traces;
- `ALL_DONE` at the end.
