# YAW-FG amendment 1: paired ±25° yaw evaluation of R65 and R66 against R64 FT5K

Written 2026-12-22. This amends `e2/yaw-firstgrasp-prereg/PREREGISTRATION.md`, which has been on Hugging Face
(`physical-ai26-toy-blocks/toy-blocks-ella-eval`) since commit `d27d4884` (2026-12-21 16:41 UTC, sha256 `211c5c31…`).
That file is not changed.

This amendment must be uploaded to the same folder before any rollout below starts. The runner
(`e2/yaw25_eval/run_yaw25_eval.sh`) stops if the file is missing on Hugging Face or differs from its pinned sha256.

## 1. What was known when this was written

This amendment was written after the following results had been seen. It is not blind to them.

### R65 (Cloud's model card)

- **Official benchmark, seed 42:** 45/48.
- **Cloud's ±25° evaluation, seed 42**, same eval file as below:
  - 7/12 in 12 rounds;
  - 32/48 in 48 rounds.
  - 8 of the 48 starts overlap the 12. Of the 40 non-overlapping starts, 29 succeeded.
- **Failure breakdown in the 48-round run:**
  - First colour without a sustained lift: green 8, blue 5, red 2.
  - Green yaw +15° to +25°: 5 of 11 episodes had no sustained green lift.
- **Official R64 vs R65 on seed 42, from the model card:**
  - 20 starts matched. On those, 18 both succeeded, 1 only R65, 0 only R64, 1 neither.
- **Cloud's failure analysis of the 12-round ±25° run** (teammate message, 2026-12-22):
  - The 5 failed scenes are 2, 5, 6, 7 and 9.
  - The block not stably lifted: green bridge in scenes 2 and 5, blue cylinder in scenes 6 and 7, red triangle in
    scene 9.

### R66 (model card at revision `f0d41254`, plus a teammate message)

- **Training:** R65 fine-tuned for 5,000 more steps on 86 normal demos plus 20 bounded-yaw first-grasp demos: R65's 8
  and the 12 midrange demos.
  - Same recipe as R65: batches of 8 normal + 8 bounded-yaw samples, knowledge distillation on normal samples only
    (weight 2.0), the same learning rates. R65 is the frozen teacher.
  - No DAgger segments were used.
- **±25° evaluation: 29/48** (teammate message, 2026-12-22).
  - It is believed to be Cloud's seed-42 ±25° evaluation. Cloud has not confirmed this yet.
  - The model card does not report it. It says the official and ±25° evaluations are "running; final results pending".
- **Official benchmark:** no result is known.

### R64 FT5K

- **Official benchmark, seed 42:** 46/48 in VERIFY_FINAL. The R65 card quotes 44/48 from an earlier run.
- **±25° evaluation:** no success rate has been found. This is the missing control.
  - Cloud collected 4 expert-takeover segments with R64 on ±25° scenes (`toy-blocks-r64-yaw25-preclose-dagger4-20261222`).
    They were not used to train R65 or R66.
- **360-degree stress test:** 0/12 on seed 42, with an earlier eval version (sha256 `689ab540…`). Reference only.

### SCRATCH (the preregistration's "NEW" model, trained from scratch on 182 first-grasp demos)

- Official seed-42 results for all four checkpoints are known:
  - 10K: 0/48.
  - 50K: 1/48.
  - 70K: 9/48.
  - 100K: 24/48.

### Training demos

Verified locally (results/2026-12-22_yaw25-verify).

- **R65's 8 bounded-yaw demos** (`toy-blocks-yaw25-firstgrasp-8-20261222`):
  - All 8 have three first grasps, each a stable lift.
  - They cover all 8 sign combinations.
  - Six of the eight have all three yaws at ±24.5°.
- **The 12 midrange demos added for R66** (`toy-blocks-yaw25-midrange-firstgrasp-12-20261222`):
  - All 12 have three first grasps.
  - Their angles are between −23.4° and +23.2°.

## 2. Changes to the preregistration

1. **The original primary comparison (NEW-50K vs R53-50K on the 48 fixed scenes) will not be run.**
   - This was decided after NEW-50K scored 1/48 on seed 42. It is a deviation, not a result.
   - No claim about NEW-50K on the standard task is made.
2. **SCRATCH is not evaluated further in this amendment.**
   - The original selection rule (highest seed-42 successes) would select NEW-100K (24/48).
   - The fixed-48 result that the preregistration requires for the selected checkpoint will not be produced.
   - SCRATCH's seed-42 scores are reported as known results only.
3. **The original yaw-benefit analysis is not run.** That analysis was NEW-50K vs R64-FT5K on Cloud's held-out scenes
   HO01–HO12.
4. **A 360-degree evaluation that was drafted is not run.** That draft compared ANGLE-FT5K and SCRATCH-100K with R64
   FT5K on 24 scenes.
   - Reasons for items 3 and 4:
     - Cloud's current model, R65, was trained for bounded ±25° yaw. The missing evidence is R64 FT5K on the same ±25°
       scenes.
     - HO01–HO12 exist only as nominal values, and 4 of the 12 have green-only near duplicates in earlier training
       data.
5. **The new comparison is §3.**
   - Labels, the exact McNemar test and the start tolerances are unchanged from `PREREGISTRATION.md`. They are
     implemented by `analyze_yaw_firstgrasp.py` (sha256 `09762038…`), called from `yaw25_tools.py analyze`.
   - The preregistration's first-close metrics need the wrist video, and this evaluation's runner does not record
     video. They are not reported. Per-colour sustained lift (§3.3) is used instead.

## 3. Evaluation

### 3.1 Models (pinned)

| label | Hugging Face model repo | revision | model.safetensors sha256 |
| --- | --- | --- | --- |
| R65 | `toy-blocks-act-r65-yaw25-kd2-ft5k-20261222` | `2b3183a2` | `3103c632…` |
| R64-FT5K (control) | `toy-blocks-act-r64-r59-firstgrasp-regrasp-kd-ft5k-20261220` | `e89fc313` | `58130242…` |
| R66 (secondary) | `toy-blocks-act-r66-yaw25-midrange12-kd2-ft5k-20261222` | `f0d41254` | `54a0f1e8…` |

R65 was fine-tuned from this R64 FT5K checkpoint (`training_meta.json` base_sha256 `58130242…`). R66 was fine-tuned
from this R65 checkpoint (base_sha256 `3103c632…`). All three have the same config and normalizer files.

### 3.2 Scenes, code and settings

**Scenes**
- 48 scenes: seeds 532913–532924 × 4 slots, scene ID `yaw25-<seed>-<slot>`.
- One fresh rollout process per seed and model, `--num_envs 4 --eval_rounds 4` (one round).
- Run order: seed by seed. Each seed is run for R64-FT5K, then R65, then R66, before the next seed.
- All three models run in the same session on one VM.
- None of these seeds is seed 42, which Cloud used for R65's earlier ±25° runs.

**Code**
- Cloud's branch `experiment/bounded-yaw25-20261222` at commit `49ffa904`, used unchanged:
  - Launcher `scripts/rollout_yaw25.py`.
  - Runner `scripts/rollout_yaw25_runner.py`, which has the diagnostics option.
  - Eval file `eval/toy_blocks_yaw25_eval.py`, sha256 `44e85b8d…`.
- The eval inherits the official eval file (sha256 `e14a0997…`): positions ±30 mm, lighting, success rule.
- It then turns each block about world z by an independent uniform draw in [−25°, +25°]. Draws are redrawn only for
  physical spacing.

**Settings**
- chunk 120, n_action_steps 1, `--policy_action_horizon 1`, temporal ensembling 0.01, 4 envs, 60 s, 60 Hz.
- The settings are checked three times:
  - when each model is loaded (`EVAL_POLICY_CONFIG`);
  - before every rollout (`YAW25_EVAL_CONFIG`, which includes the weight sha256);
  - in every console log (`EVAL_POLICY_CONFIG_USED`).
- The launcher itself refuses a checkpoint without temporal ensembling 0.01 and any action horizon other than 1.
- Diagnostics: block positions every 0.25 s and front and wrist JPEG frames. No video.

**Starts and exclusions**
- Starts are checked for each pair of models. In a comparison, a scene counts only if both models ran it and their
  logged starts agree:
  - every block position within 0.1 mm;
  - lighting within 1.0;
  - measured world yaw of every block within 0.1°.
- Scenes that fail this check are excluded from that comparison and listed.
- **The primary comparison's valid scenes depend only on R65 and R64-FT5K.** R66 starts that differ, R66 errors and
  R66 seeds that did not finish do not change them.
- A seed whose reset finds no valid start for R64-FT5K is dropped for every model, and no seed replaces it. The
  starts are drawn before the policy acts, so the same seed should fail for every model. The runner stops if R64-FT5K
  and R65 disagree on this.
- R64-FT5K and R65 are required: if either fails after one technical rerun, the run stops.
- R66 is secondary. If it cannot be loaded, or a seed fails after one technical rerun, this is logged and the run goes
  on without it, or without that seed.

### 3.3 Hypotheses

**Primary: R65 vs R64-FT5K, all three blocks in the box**
- Paired by scene ID, exact two-sided McNemar on success, with the preregistered labels:
  - p < 0.05: improved / worse.
  - |b − c| ≥ 3 with p ≥ 0.05: directionally better / worse (not significant).
  - Otherwise: no measurable effect.
- **Fewer than 40 valid pairs: no decision.**
- Thresholds for "improved": with c = 0 it needs b ≥ 6; with c = 1, b ≥ 8; with c = 2, b ≥ 10; with c = 3, b ≥ 12.
  - b = pairs where only R65 succeeds; c = pairs where only R64 succeeds.

**Secondary (descriptive only, no decision label)**
1. **Sustained lift per colour.**
   - Definition: the block's height in the box frame stays more than 2 cm above its first sample for at least 1.0 s
     without a break. Samples are every 0.25 s.
   - Reported per model, plus the paired 2 × 2 table per colour with an exact McNemar p-value, and the first colour
     without a sustained lift.
2. **Success by green bridge yaw.**
   - The yaw is measured at the start, in 10° bins: [−25, −15), [−15, −5), [−5, 5), [5, 15), [15, 25].
   - Reported per model.

**Secondary: R66**
- R66 runs in the same session, on the same scenes, with the same code and settings.
- R66 vs R64-FT5K is **secondary**: same test, labels and 40-pair minimum, reported as secondary, on the scenes valid
  for that pair.
- R66 vs R65 is descriptive.
- The per-colour sustained-lift tables and the green yaw bins are also reported for R66.

### 3.4 Overlap with the training demos

After the run, every evaluation scene is compared locally with R65's 8 bounded-yaw training demos, and for R66 also
with the 12 midrange demos. The demo datasets are private, so this check does not run on the VM and its per-scene
output is not uploaded.

**Demo starts**
- Green and red positions and green yaw are measured from the scripted expert's grasp (forward kinematics, calibrated
  on 72 earlier demos with measured poses; green yaw within 0.34°).
- Red yaw is the recorded value. With the design position, it predicts the red grasp point within 1.8 mm in 19 of the
  20 demos.
  - The exception is Y25-02-1 (6.7 mm). That demo was re-drawn, and its design positions were not the realized ones
    (green is 15 mm off).
- Blue position and yaw are the recorded design values and cannot be verified. In Y25-02-1 the blue position may be
  off by a similar amount.

**Rule**
- D = max over blocks of (xy distance / 5 mm) and (yaw difference / 10°).
- A whole-scene near duplicate has D ≤ 1.
- A green-only near duplicate is the same test on green alone.

**Use**
- The primary result uses all valid scenes.
- Two sensitivity analyses are reported descriptively:
  - without whole-scene near duplicates;
  - without green-only near duplicates.

## 4. Reporting

- Report every run's successes with a Wilson 95% interval.
- Report every comparison's 2 × 2 table, b, c, the exact p-value and the label.
- Report the starts check for each pair, excluded scenes, dropped seeds, technical reruns and the overlap
  sensitivity analyses.
- If R66 is incomplete, report how many scenes it ran and which seeds are missing, and why.
- Results from these 48 scenes are not pooled with Cloud's seed-42 ±25° runs or with official-benchmark results.
- This is not the official leaderboard, and every header records `official_leaderboard: false` and
  `task_variant: bounded_yaw25`.
- In the merged JSONLs, the local checkpoint path in the header is replaced by the checkpoint name and its weight
  sha256.
- Results go to `YAW25_EVAL/` on Hugging Face, and the diagnostics frames go to `eval-videos/`.
  - Each seed's results are uploaded to `YAW25_EVAL/parts/` when all models have run it.
  - `YAW25_EVAL/ALL_DONE` is uploaded when the run is complete.
