> **English translation.** The preregistered original is in Chinese: HF `physical-ai26-toy-blocks/toy-blocks-ella-eval`, `E2t2/PREREGISTRATION.md` (the same file as `e2t2/PREREGISTRATION.md`), commit `81a118be2031782749ebde3f8a0b29ee901607e4`, sha256 `a95ab8cc2cebed9fc866de256d8b0dc2277759ad03042f19f240c35dd091ae8e`. It was uploaded on 2026-12-19, before training and evaluation, and the evaluation script checked that original byte for byte. Rules, thresholds and numbers are unchanged; only the language differs. If the two ever disagree, the original is authoritative. `r42_reference_starts.json`, mentioned below, is not included in the GitHub repository; it is `E2t2/r42_reference_starts.json` at the same HF commit (private).

# E2t2 preregistration: do missed-grasp recovery demos (t2, 16 episodes) help?

Written 2026-12-19, before training and evaluation. Uploaded before the evaluation starts to `E2t2/PREREGISTRATION.md` in HF `physical-ai26-toy-blocks/toy-blocks-ella-eval`. Before running the rollout, the evaluation script checks that this file on HF is byte-identical to its local copy, and stops if it differs (the check was made on the Chinese original; see the note above).

## Experiment
- **New model**: exactly the same training setup as R42 (`toy-blocks-r42-reproduction-evidence/03-training`). The only difference is that the training data adds the 16 episodes of `toy-blocks-t2-recovery` (`trial/` 1 episode + `part1/` 15 episodes). Trained from scratch for 50K steps; the 50K checkpoint is evaluated.
- **Evaluation**: one official evaluation run, done the same way as 2d.
  - `scripts/rollout_four_recorded.py`, the official `eval/toy_blocks_collection_eval.py` (the version on main)
  - seed 42, 4 envs, 48 episodes, 60 seconds
  - `n_action_steps` 1, `--policy_action_horizon 1`, temporal ensembling coefficient 0.01
  - `--toy_blocks_diagnostics_dir`
  - name `E2t2-r42data-t2recovery16-50k-TE001-48`
- **Evaluated only once.** Only a technical interruption (e.g. a crash, or no 48-episode JSONL produced) may be rerun, and this must be noted in the results. No rerun to improve the result.

## Reference starts (the two R42 runs)
- The two R42 runs are Cloud's `01-public48/50K-seed42.jsonl` (40/48) and Ella's `E2d-cloud-decoder2-50k-TE001-48.jsonl` (39/48).
- The two runs paired on 44 identical starts; see `results/2026-12-19_failure-data-gap/`.
- Full three-colour coordinates and lighting are in `r42_reference_starts.json` in the same folder (uploaded to `E2t2/r42_reference_starts.json`).
- Episode indices are only labels and are **not used for pairing**.

**The 7 starts that failed in both runs** (originally 0/7, the same in both runs):

| R42 episode | green bridge (x, y) m | lighting (intensity, K) |
| --- | --- | --- |
| 1 | (3.4642, 0.8144) | (2869.3, 4202.8) |
| 12 | (3.4637, 0.8141) | (7527.7, 3014.4) |
| 20 | (3.4202, 0.8126) | (6528.9, 4318.3) |
| 23 | (3.4332, 0.7977) | (2584.8, 6140.0) |
| 29 | (3.4694, 0.8052) | (7668.3, 3761.1) |
| 30 | (3.4235, 0.8102) | (5778.6, 5256.5) |
| 37 | (3.4210, 0.7963) | (3084.2, 5670.7) |

**The 35 starts that succeeded in both runs**: R42 episodes 0, 2–6, 8–10, 13–19, 21, 22, 24–28, 31–36, 38–43 (coordinates in `r42_reference_starts.json`).

## Pairing rule
- Each episode of the new evaluation is paired with a reference start by the start xyz of the green, blue and red blocks (each coordinate within ≤ 0.1 mm) plus lighting intensity and colour temperature (within ≤ 1); pairing must be one-to-one.
- Reference starts that cannot be paired are not counted; the denominator is the number actually paired, and this is stated in the results.

## Metrics
1. **Primary metric**: of the 7 "failed in both runs" starts, the number the new model succeeds on (JSONL `status == "succeeded"`). Originally 0/7.
2. **Secondary metric (recovery episodes)**: of the 48 episodes, the number meeting both conditions:
   - **First close is empty**: the episode's first close in `gripper/gripper_events.csv` has `settled_w_m < 0.005` (opening < 5 mm, estimated from the wrist video)
   - **The green bridge is lifted afterwards**: after that close's time `t_close`, the green bridge z in `block-positions.json` is > 2 cm above the episode's first sample
   - The "went into the box" judgement of `stage_breakdown.py` is not used
3. **Safety metric**: of the 35 "succeeded in both runs" starts, the number the new model succeeds on.

## Interpretation (decided first, results read later)
- **Supports** that recovery demos help: primary metric ≥ 3 (at least 3 of the 7 succeed), **and** secondary metric ≥ 1
- **Does not support**: primary metric 0–1, **and** secondary metric = 0
- **Insufficient evidence**: every other case, including:
  - primary metric 2
  - primary metric ≥ 3 but secondary metric = 0
  - primary metric 0–1 but secondary metric ≥ 1
- **Side effect**: safety metric < 30 (fewer than 30 of the 35 succeed). Judged and reported separately from the three outcomes above.
- Special cases:
  - If < 5 of the 7 reference starts are paired, the interpretation is always "insufficient evidence".
  - If < 35 of the 35 are paired, the side-effect threshold becomes "> 5 failures among the paired starts".
  - If the gripper csv or block-positions is missing and the secondary metric cannot be computed, the interpretation can only be "insufficient evidence" (the side effect is judged as usual).

## Limitations (stated in advance)
- Only one training seed (seed 42) and only one evaluation. The results on the 7 starts may also be affected by initial state not recorded in the logs (e.g. block orientation) and by run-to-run differences.
- The normalisation statistics of the new and old models differ: t2 consists of complete demos, merged into the LeRobot dataset following 03-training, so the statistics are recomputed from 102 episodes. R42's were computed from 86 episodes.
