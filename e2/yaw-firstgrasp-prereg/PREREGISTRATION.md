# YAW-FG preregistration: single-decoder first-grasp model trained on 182 demos

Written 2026-12-22, before any result of the new model exists, and uploaded to
`physical-ai26-toy-blocks/toy-blocks-ella-eval` (`e2/yaw-firstgrasp-prereg/`) together with
`analyze_yaw_firstgrasp.py`, which implements every rule below. The upload time is recorded in the repository
index. The script was tested only on existing runs and on synthetic held-out inputs. Any change to this file
or the script after the first evaluation result exists is listed in the report as a deviation, with its reason.

## Questions
1. **Non-inferiority (primary):** do the new data make the standard task (three blocks in the box, official
   evaluation) worse?
2. **Yaw benefit:** does the new model do better on all-angle scenes, the case the new data were collected for?

The official evaluation does not randomize block yaw, so question 1 can only show harm or no harm. Question 2
needs the all-angle held-out scenes.

## Model, training and data
| | NEW (this experiment) | R53 50K (control) |
| --- | --- | --- |
| Architecture | ACT, 1 decoder layer, 4 encoder layers, dim 512, ResNet-18, chunk 120, VAE (kl 10) | same |
| Optimizer | lr 1e-4, backbone lr 1e-5, weight decay 1e-4 | same |
| Training seed | same as R53 (**R53's seed to be confirmed by Cloud**) | |
| Initialization | from scratch | from scratch |
| Steps | 100K, checkpoints kept at 10K, 50K, 70K, 100K | 50K |
| Data | merged-62 + lighting-24 + R40's 3 expert placement segments (= R53's Lighting86 + expert3) **+ yaw72 + T1-24** = 182 | Lighting86 + expert3 |

yaw72 is `toy-blocks-firstgrasp-yaw-xy-light-72-20261221` @ `b67355f8`. According to Cloud, the two training
sets **differ only by yaw72 and T1-24**. An effect therefore belongs to the two additions together. It cannot be
attributed to either one alone. Every other training value must equal R53's; any other difference is reported
as a deviation.

Evaluation settings for every checkpoint: `n_action_steps` 1, temporal ensembling coefficient 0.01 (written
into the checkpoint config and read back, as in VERIFY_FINAL).

## Common evaluation settings
- Official evaluation file `eval/toy_blocks_collection_eval.py`, `eval_sha256`
  `e14a0997c2c786ecbf1511824ad2f3ed17d164f7793d1e38441e28088ddb0813`; 4 parallel environments; 60 s per episode.
- **Fixed scenes:** 48 scenes, seeds 532901–532912 × environment slots 0–3; one rollout process per seed with
  `--seed S --num_envs 4 --eval_rounds 4`. Runs: **NEW-50K** (required, primary), and the selected checkpoint if
  it is not NEW-50K.
- **Seed 42:** `--seed 42 --num_envs 4 --eval_rounds 48`, 48 episodes. Runs: NEW-10K, NEW-50K, NEW-70K, NEW-100K.
- **All-angle held-out scenes:** the scene list comes from Cloud (see "Yaw benefit"). Runs: every NEW
  checkpoint that is evaluated there, R64 FT5K, R53 50K.
- Each run is evaluated **once**. Only technical failures (crash, hang, missing or incomplete JSONL) may be
  rerun, and every rerun is logged. Nothing is rerun to change a result.

## Controls
| Label | Fixed 48 | Seed 42 | All-angle held-out |
| --- | --- | --- | --- |
| R53-50K | Cloud's `evaluation-48.jsonl`, 44/48 | VERIFY_FINAL `V1-R53-50k-seed42-48`, 45/48 | from Cloud |
| R64-FT5K | — | VERIFY_FINAL `V1-R64-ft5k-seed42-48`, 46/48 | from Cloud (reported 0/12) |

## Decision labels (every comparison that has a decision)
On paired episodes, `b` = pairs where **only NEW** succeeds and `c` = pairs where **only the control** succeeds.
The exact two-sided McNemar p-value (binomial on `b + c`, p = 0.5) decides:
- p < 0.05 and `b > c`: **improved**
- p < 0.05 and `c > b`: **worse**
- p ≥ 0.05 and `b − c ≥ 3`: **directionally better (not significant)**
- p ≥ 0.05 and `c − b ≥ 3`: **directionally worse (not significant)**
- otherwise: **no measurable effect**

For reference, p < 0.05 needs `b ≥ 6` when `c = 0`, `b ≥ 8` when `c = 1`, `b ≥ 10` when `c = 2`, `b ≥ 12` when
`c = 3` (symmetrically for "worse").

**Ceiling note.** If the control fails on fewer than 6 paired episodes, "improved" cannot be reached. If it
fails on fewer than 3, "directionally better" cannot be reached either. The script prints this note, and such
a result is never read as evidence that the data do not help.

## Pairing
- **Fixed scenes and seed 42:** episodes are paired by their **logged starts, not by episode index**. Two
  episodes match when every coordinate of the three block start positions (`factors.object_position`, green,
  blue, red) differs by at most **0.1 mm**, and the light intensity and colour temperature
  (`factors.lighting.rect_light`) each differ by at most **1.0** (the VERIFY_FINAL `starts_check` tolerances).
  One-to-one: each NEW episode, in row order, takes the closest unused control episode within the tolerances. A
  matched pair whose recorded instructions differ is set aside and listed.
- The report states the **number of pairs** and lists the unpaired rows.
- Expected: the fixed scenes reproduce the same 48 starts in every run (VERIFY_FINAL: 48/48). On seed 42, only
  the first round is shared for sure; two different models have paired on 28–32 of 48 starts (V1-R53 vs V1-R64:
  32), and two runs of the same model on 36–44.
- **Held-out scenes:** paired by scene ID (see "Yaw benefit").

## Primary: non-inferiority on the fixed scenes
**NEW-50K vs R53-50K on the 48 fixed scenes** (same architecture, learning rate, training seed and steps; the
data differ by yaw72 and T1-24). Fixed in advance; it does not depend on the checkpoint selection.

- Metric: three blocks in the box (JSONL `status == "succeeded"`). Report each run's successes with a Wilson
  95% interval, the paired 2×2 table, `b`, `c`, and the exact McNemar p-value.
- Label: as in "Decision labels"; no decision with fewer than 24 pairs.
- Reading: **worse** = the new data made the standard task worse; **directionally worse (not significant)** =
  possible harm, flagged; any other label = no evidence of harm at this sample size (not proof of equivalence).
- **Bias, stated in advance.** Cloud chose R53's 50K checkpoint on these 48 scenes, so R53's 44/48 is biased
  upward. The comparison is therefore **conservative for NEW**: a "no harm" result is stronger than it looks,
  and a "worse" result may partly reflect that selection. R53 failed on 4 of the 48 scenes, so "improved"
  cannot be reached here (ceiling note).

## Secondary: seed 42
- **NEW-50K vs R53-50K on seed 42**, paired by starts; labels as above; **no decision with fewer than 24 pairs**.
  R53 failed on 3 of the 32 starts it shared with V1-R64, so the ceiling note is expected.
- NEW-50K vs R64-FT5K on seed 42: descriptive.
- Every NEW checkpoint's seed-42 success with its Wilson interval.

### First-close metrics (descriptive, where both runs have diagnostics)
From the first non-truncated close of each episode (close events from `e2/gripper_common.py`: open when the
finger opening `w ≥ 0.06 m`; a close is a run of closed samples; a close starting less than 1 s before the
episode end is truncated and skipped):
1. **First close empty**: that close's outcome is `empty`, i.e. no block rose 2 cm and the settled finger
   opening is below 0.012 m. Lower is better. (On the four VERIFY_FINAL groups this agrees with the
   `settled_w_m < 0.005` rule of `E2t2/PREREGISTRATION.md` on every episode.)
2. **Green stably lifted on the first close**: all of
   - the first close's outcome is `lift` with block `green` (`gripper_common`: green rose at least 2 cm above its
     height just before the close);
   - green's z is more than **2 cm above the episode's first sample** (the lift rule of
     `scripts/analysis/verify_final_posthoc.py`, `LIFT_M = 0.02`) in one **continuous run** of samples lasting
     **at least 1.0 s**, between that close and its reopen (or the last sample if the gripper never reopens);
   - that run still holds **within 1.0 s of the reopen** (or of the last sample). A block carried to the box is
     lowered into it just before the gripper opens; a block that slips out of a closed gripper ends the run
     early and fails.
   Higher is better. Calibration on existing runs (`block-positions.json`, ~4 Hz): every green first-close lift
   in V1-R53, V1-R64, V2-R42 and V2-E2t2 stayed above the line for 4.75–6.0 s and ended 0–0.75 s before the
   reopen; every other first close stayed above it for 0 s.

Counts per run, the paired 2×2 and the exact McNemar p-value are reported. These metrics have no decision.
Cloud's R53 fixed-scene run has no diagnostics, so on the primary pairs they are reported for NEW only.

## Checkpoint selection
- **Rule:** the NEW checkpoint with the most seed-42 successes. Ties: fewer first-close empty closes (only when
  every tied checkpoint has diagnostics); remaining ties: the earlier step.
- Its seed-42 score is the **selection score**, labelled as biased upward by the choice.
- The selected checkpoint **must** also be reported on the 48 fixed scenes. A report with only the selection
  score is incomplete; the script warns when the fixed-scene run is missing. If the selected checkpoint is not
  NEW-50K, its comparisons with the controls are descriptive.

## Yaw benefit: all-angle held-out scenes
- **Scenes:** the all-angle held-out list from Cloud (12 scenes so far), in the
  `scripts/analysis/yaw72_verify.py --holdout` format: `scene_id`, `light`, and for green, blue, red `xyz` and
  `yaw_deg`. Before analysis, `yaw72_verify.py summary --holdout` checks that no held-out scene is a near
  duplicate of a yaw72 demo; the result is reported.
- **Pairing:** by scene ID. Each run's episode line carries `scene_id` (if it does not, rows are mapped to the
  scene list in order, with a warning). Where the JSONL logs starts, they must match the scene list (0.1 mm,
  light 1.0); a mismatched row is excluded and listed. If more than half of a run's rows mismatch, the frames
  are taken to differ: the check is skipped and flagged. Yaw is not logged and cannot be checked this way.
- **Comparisons:** every evaluated NEW checkpoint vs R64-FT5K and vs R53-50K, success (three blocks in the
  box), exact McNemar on the paired scenes, labels as above, first-close metrics where diagnostics exist.
- **Headline test, fixed in advance:** NEW-50K vs R64-FT5K. All other held-out comparisons are descriptive and
  reported with raw p-values (no correction for multiple comparisons).
- **Smallest detectable difference.** With `c = 0`, p < 0.05 needs at least 6 scenes where only NEW succeeds.
  Against R64-FT5K at 0/12, NEW must succeed on **at least 6 of 12** held-out scenes (p = 0.031; 5/12 gives
  p = 0.063). That is a difference of 50 percentage points: smaller real gains cannot be detected with 12
  scenes. With 24 scenes the same 6 scenes are 25 points, with 48 scenes 12.5 points.
  **Recommendation: extend the held-out set to 24–48 scenes** before claiming a yaw benefit or its absence.

## Outputs of `analyze_yaw_firstgrasp.py`
`runs.csv`, `pairs_primary_fixed48.csv`, `pairs_seed42.csv`, `pairs_yaw_holdout.csv`, `first_close.csv`,
`summary.json`, `report.md`. Input problems (wrong episode count or seed, non-official `eval_sha256`, missing
header, partial diagnostics, fixed-scene seeds other than 532901–532912, held-out rows without a scene or with
mismatched starts, missing fixed-scene run of the selected checkpoint) are listed under "Input warnings" at the
top of the report.

## What Cloud provides (per run)
1. **Rollout JSONL** with `factors` (`object_position` of the three blocks, `lighting.rect_light`) per episode,
   plus `scene_id` on held-out runs.
2. **Diagnostics folder**: `rollout_four_recorded.py --toy_blocks_diagnostics_dir` output, or per-episode
   `trace.npz` (`joint_pos`, `block_xyz`, `commands`, 60 Hz). Folders are named `episode-NN`, where `NN` is the
   episode's row in the JSONL plus 1 (`episode-01` = first episode line), not a scene name.
3. **Rollout log**.
4. **Checkpoint revision** (model repository and revision, or `model.safetensors` sha256).

## Limitations (stated in advance)
- The official evaluation does not vary yaw; the yaw benefit rests on the held-out scenes, which are few.
- The data differ by yaw72 and T1-24 together; an effect cannot be assigned to either.
- R53's fixed-scene score is biased upward by its checkpoint selection (conservative for NEW).
- Ceiling: R53 failed on 4/48 fixed scenes and 3/48 seed-42 episodes, so "improved" is out of reach on the
  standard task.
- Seed-42 cross-model pairing gives about 28–32 of 48 starts, and the shared starts are not a random sample.
- Starts are matched on logged block positions and lighting only; block yaw is not logged.
- One training seed and one evaluation per run. Hardware and rollout script may differ between NEW and the
  VERIFY_FINAL controls (RTX 4090, `rollout_four_recorded.py`).
- yaw72 contains 3 episodes with contact or a re-approach before the grasp (`results/2026-12-22_yaw72-verify/`).
- The stable-lift thresholds were calibrated on existing runs, not on yaw-rotated grasps.
