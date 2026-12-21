# VERIFY_FINAL preregistration

Written 2026-12-21, before any of the evaluations below were run. `run_verify_final.sh` uploads this file to
`physical-ai26-toy-blocks/toy-blocks-ella-eval` as `VERIFY_FINAL/PREREGISTRATION.md` before the first rollout.
Before every evaluation group and before the analysis, the script checks that the file on HF is byte-identical
to this one, and stops if it is not.

## Common evaluation settings (every group)
- Rollout `scripts/rollout_four_recorded.py` on Cloud's branch `experiment/toy-blocks-two-view-20261210`.
  Official evaluation file `eval/toy_blocks_collection_eval.py` (main's version, `eval_sha256` `e14a0997c2c7…`).
- One action per inference step (`n_action_steps` 1 in the checkpoint config and `--policy_action_horizon 1`),
  ACT temporal ensembling coefficient 0.01, 4 parallel environments, 60 s per episode, `--toy_blocks_diagnostics_dir`.
- Before each group the script prints `EVAL_POLICY_CONFIG` (values read back after loading the checkpoint the
  way the rollout does). After each rollout process it checks the rollout's own `[SyncPolicy]` line and the
  `temporal_ensemble_coeff` in the config the rollout loaded. Any mismatch stops the run (`FAILED:<n>`).
- Each group is evaluated **once**. Only technical failures (crash, hang, missing or incomplete JSONL) may be
  rerun, and every rerun is written to the log. Nothing is rerun to change a result.

## Models (`physical-ai26-toy-blocks`, revisions pinned in the script)
| Label | Repository | Decoder layers |
| --- | --- | ---: |
| R53 50K | `toy-blocks-act-decoder1-lighting86-expert3-50k-temporal001-20261219` | 1 |
| R64 FT5K | `toy-blocks-act-r64-r59-firstgrasp-regrasp-kd-ft5k-20261220` | 1 |
| R42 50K | `toy-blocks-act-decoder2-lighting86-expert3-50k-temporal001-20261218` | 2 |
| E2t2 50K | `toy-blocks-act-decoder2-r42data-t2recovery16-50k-20261219` (repository root = 50K) | 2 |

E2t2's `config.json` holds the training values (`n_action_steps` 30, `temporal_ensemble_coeff` null). As in
`e2t2/run_t2_train_eval.sh`, they are set to 1 and 0.01 before evaluation. The other three configs already
have these values. The script writes the same values to all four and checks them.

## V1: official seed 42 (same procedure as 2d)
- `--seed 42 --num_envs 4 --eval_rounds 48 --episode_length_s 60`: 48 episodes (12 rounds of 4).
- Groups: **V1-R53** (R53 50K), **V1-R64** (R64 FT5K).
- Reported scores: R53 **44/48**, R64 **45/48**. Neither was measured on seed 42. R53's score comes from
  Cloud's 48 fixed scenes (seeds 532901–532912), and these scenes were also used to choose the 50K checkpoint
  in Cloud's step sweep. R64's score comes from seed 26021948.
- Rule, with `d = V1 successes − reported successes`:
  - `d ≤ −4`: the report states that the original score may include selection or scene effects.
  - `−3 ≤ d ≤ 3`: consistent with the original score.
  - `d ≥ 4`: reported as higher than the original; no selection claim is made.

## V2: Cloud's fixed scenes
- 48 scenes: seeds 532901–532912 × environment slots 0–3. For each seed, a fresh rollout process runs
  `--seed S --num_envs 4 --eval_rounds 4` (one round of 4 episodes), the scenes Cloud recorded in R53's
  `evaluation-48.jsonl`. Scene IDs follow Cloud's `by-scene.csv`: `batch-BB-K` with `BB = S − 532900` and
  `K = slot + 1`.
- Groups: **V2-R42** (R42 50K), **V2-E2t2** (E2t2 50K).
- **Pairing**: by scene ID. In addition, the logged starts must agree: every coordinate of the three block
  start positions within 0.1 mm, and light intensity and color temperature within 1. A scene whose starts
  disagree between the two runs is excluded and listed.

### Primary metric
McNemar comparison of R42 and E2t2 on the paired scenes:
- `b` = scenes where **only E2t2** succeeds (JSONL `status == "succeeded"`)
- `c` = scenes where **only R42** succeeds
- the exact two-sided binomial p-value on `b` and `c` (reported; the decision below uses only the counts)

### Secondary metrics
1. Of the paired scenes where R42 fails, the number where E2t2 succeeds.
2. **Recovery episodes** in V2-E2t2, with the same definition as `E2t2/PREREGISTRATION.md`. An episode counts
   when both hold:
   - **First close is empty**: the first close of the episode in `gripper/gripper_events.csv` has
     `settled_w_m < 0.005` (opening below 5 mm, estimated from the wrist video).
   - **Green bridge lifted afterwards**: after that close's `t_close`, the green bridge's z in
     `block-positions.json` rises more than 2 cm above the episode's first sample.
   - The "in the box" judgment is not used.
   The same count for V2-R42 is reported for context. It is not used in the decision.

### Decision
- **Supports recovery demonstrations**: `b − c ≥ 4` **and** at least 1 recovery episode in V2-E2t2.
- **No measurable effect**: `|b − c| ≤ 2`.
- **Inconclusive**: every other outcome:
  - `b − c = 3`
  - `b − c ≥ 4` with no recovery episode in V2-E2t2
  - `c − b ≥ 3` (R42 ahead; reported as such, and it does not support recovery demonstrations)
- Special cases:
  - Fewer than 40 paired scenes: the decision is "inconclusive" (the counts are still reported).
  - Gripper CSV or block positions missing for V2-E2t2, so that recovery episodes cannot be counted: the
    decision can be at most "inconclusive" (`|b − c| ≤ 2` is still reported as no measurable effect).

## V2-R53: conditional anchor
- After V2-R42, its 48 logged starts are compared, scene by scene, with Cloud's record in R53's
  `evaluation-48.jsonl` (same seed and slot, same tolerances as the pairing above).
- **All 48 agree**: V2-R53 is skipped. This shows the fixed-scene procedure reproduces Cloud's scenes.
- **Otherwise**: R53 50K is evaluated on the same 48 scenes (**V2-R53**). It is compared scene by scene with the
  50K column of Cloud's `by-scene.csv`: scenes with the same outcome, Cloud-only successes, ours-only successes.
- This anchor is descriptive. It does not change the V2 decision, which pairs our own two runs.

## Lift-only stage analysis (every group)
- A block counts as **lifted** when its z, over all samples and the last sample before reset, rises more than
  2 cm above its first sample.
- No "in the box" judgment is used.
- Per episode, the table lists which blocks were lifted, and the first block not lifted in the scripted
  order green → blue → red.

## Limitations (stated in advance)
- One evaluation per group and one training seed per model.
- Starts are matched only on logged block positions and lighting; unlogged state, such as block yaw, is not.
- The 48 V2 scenes were used by Cloud to choose R53's checkpoint, so a V2-R53 result is not an unbiased
  estimate for R53. R42 and E2t2 were not selected on these scenes.
- V1 shares only the first round (episodes 0–3) of starts across models. Later rounds depend on how earlier
  episodes went, so V1 results of different models are not paired comparisons.
