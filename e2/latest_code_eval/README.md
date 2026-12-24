# LATEST_CODE_EVAL: R68 and R64 re-evaluated with the course's latest code (60e3e6e)

This README was written and uploaded **before** the evaluation ran. Results are added by the run as
`REPORT.md`, `paired.json`, `episodes.csv` and the per-model folders; this file is not changed afterwards.
(Exception: this copy in `e2/latest_code_eval/` has one section added at the end, "Correction to the run script",
after the evaluation. `LATEST_CODE_EVAL/README.md` is the copy uploaded before the run, unchanged.)

## Why

All our earlier evaluations used the course code at **c167fd0** (2026-11-27), or our fork built on it.
The course repository (HCIS-Lab/physical-ai26-course-project) is now at **60e3e6e** (2026-12-14, merge of PR #4,
"fix/control-consistency-and-seeding"). This run evaluates the submitted model (R68) and the previous candidate (R64)
with that code. The course's evaluation file itself did not change.

## Changes c167fd0..60e3e6e that affect the Toy Blocks evaluation

1. **Joint damping during rollout** (`packages/simulator/src/simulator/utils/control.py`, new;
   `tasks/template/single_arm_franka_cfg.py`): `use_joint_position_actions()` now sets damping
   `FRANKA_JOINT_DAMPING = 10` on every actuator group (7 arm joints and the gripper), in the environment configuration.
   Before, rollout ran with the Franka asset defaults (**arm 4, gripper 100**), while every demonstration was recorded
   with damping 10 (the data-collection state machine wrote it at runtime; that line is now removed because the
   configuration sets it). Rollout now matches the conditions the policies were trained on. Arm stiffness is unchanged (80).
2. **Re-render after every reset** (`num_rerenders_on_reset = 5`): before, the first observation after a reset could
   still show the previous episode's lighting and object poses.
3. **Seed-to-scene mapping** (`utils/domain_randomization.py`, `scripts/rollout.py`): object offsets, lighting and the
   instruction form are now drawn from an RNG keyed by (seed, factor, counted episode index) (BLAKE2b). Episode *i*'s
   scene depends only on the seed and *i*, not on `--num_envs`, `--eval_rounds` or how fast earlier episodes finished;
   an auto-reset of an environment that finishes early restores its current scene instead of consuming the next one.
   **Consequence: `--seed 42` produces different scenes than with c167fd0.**
4. **Final partial round** (`scripts/rollout.py`): with 50 episodes on 4 environments, the last round has 2 counted
   episodes; the 2 extra environments are marked done and can neither keep the round alive nor be counted.

Not relevant to this evaluation: GR00T instruction-tensor padding (we evaluate ACT), the Cutlery Arrangement
evaluation and its randomization, the documentation, and the state machines (data collection only).

Unchanged between c167fd0 and 60e3e6e (verified byte by byte): `eval/toy_blocks_collection_eval.py`
(sha256 `e14a0997c2c7…`), `Makefile`, `scripts/install_sim_host.sh`, `scripts/sim_env.sh`, `requirements-sim.txt`,
`pyproject.toml`, `uv.lock`, `.gitmodules` and the Isaac Lab submodule. The environment is therefore installed exactly as
before (`make install-sim`, then `source scripts/sim_env.sh`), but in a fresh checkout of 60e3e6e: an environment built in
an older checkout would import that checkout's `simulator` package (damping 4/100), and the run checks that it does not.

## Setup

- Code: a clone of HCIS-Lab/physical-ai26-course-project, detached at `60e3e6e2…` (checked: full commit id, no local
  changes to tracked files, sha256 of `scripts/rollout.py` and `eval/toy_blocks_collection_eval.py`).
  **Neither file is modified.**
- Launcher: `e2/latest_code_eval/latest_probe.py` loads the official `scripts/rollout.py` as a module and calls its
  `main()`. It only reads: it wraps `reset_rollout_round` (to read the PhysX joint damping before and after each reset)
  and `LeRobotSyncPolicy` (to print the loaded policy's horizon settings), and the environment's `step` method on the
  instance (which keeps the camera frames the policy received for the first 3 successful episodes, for the screenshots).
  Observations, actions, resets and scoring are those of the official file. Both models run with the same launcher.
- Settings: official evaluation file, seed 42, 50 episodes, 4 environments, 60 s per episode, 60 Hz,
  `--policy_action_horizon 1` (n_action_steps 1), `temporal_ensemble_coeff 0.01` in the evaluated `config.json`
  (chunk size 120, one decoder layer). One process per model; the scenes are the same for both models.
- Order: R68 first; its results are uploaded as soon as it finishes (`R68_DONE`), then R64 (`R64_DONE`), then the paired
  analysis (`ALL_DONE`).
- Damping check: after every reset, before every later reset and after the first auto-reset, the launcher reads the
  damping of all 9 joints in all 4 environments from PhysX. The run stops if any value is not 10.
  The readings are in each model's `damping.json` and in the log.
- A run that crashes before writing its 50 episodes is repeated once (`TECHNICAL_RERUN` in the log). A run that is
  complete is never repeated.

| model | Hugging Face repo | revision | model.safetensors sha256 |
| --- | --- | --- | --- |
| R68 (submitted) | physical-ai26-toy-blocks/toy-blocks-act-r68-preclose-dagger10-kd2-ft5k-20261223 | `76fcf8fff9c2341b44456f7afb4fec72d4e6ac38` | `9afa5aac3820e9d364383ea8d58903ef4e3f4986ea8b75a0a0385fca9be7cf36` |
| R64 (FT5K) | physical-ai26-toy-blocks/toy-blocks-act-r64-r59-firstgrasp-regrasp-kd-ft5k-20261220 | `e89fc313bc87b6adc239668cb7e29969c54186c4` | `58130242ffed352b3878de13608534fb1e01c1d959ff2730a0e91ff2ae8e075e` |

## Results known before this run (old code, 48 episodes each)

All with the course code before 60e3e6e (damping 4/100 during rollout, old seed mapping), the same official
evaluation file, 4 environments, 60 s, n_action_steps 1, temporal ensembling 0.01.

| model | evaluation | three blocks in the box | source |
| --- | --- | ---: | --- |
| R68 | official, seed 42 | 48/48 | R68 model repo, `evaluation/official48/result.json` |
| R68 | official, seed 20261223 | 47/48 | R68 model repo, `evaluation/official48-seed20261223/result.json` |
| R68 | official task, seeds 532931–532942 × 4 (NORMAL_PAIRED) | 44/48 | this dataset, `NORMAL_PAIRED/REPORT.md` |
| R68 | mirrored green bridge, 15–25° yaw (YAW25_HARD) | 18/48 | this dataset, `YAW25_HARD/REPORT.md` |
| R64 | official, seed 42 | 44/48 | R64 model repo, `evaluation/official48-seed42/result.json` |
| R64 | official, seed 42 (rerun) | 46/48 | this dataset, `VERIFY_FINAL/REPORT.md` (V1-R64) |
| R64 | official, seed 20261223 | 41/48 | R64 model repo, `evaluation/official48-seed20261223/result.json` |
| R64 | official task, seeds 532931–532942 × 4 (NORMAL_PAIRED) | 46/48 | this dataset, `NORMAL_PAIRED/REPORT.md` |
| R64 | mirrored green bridge, 15–25° yaw (YAW25_HARD) | 22/48 | this dataset, `YAW25_HARD/REPORT.md` |

Paired on the same scenes with the old code: NORMAL_PAIRED R68 vs R64 b = 0, c = 2, exact McNemar p = 0.500
("no measurable effect", so R68 was submitted); YAW25_HARD b = 4, c = 8, p = 0.388.

## What can and cannot be compared

- **This run changes the course code version, so the seed-42 scenes differ from the old seed-42 scenes.** The new
  episodes must not be paired with, or compared episode by episode to, any old seed-42 run (including R68's 48/48).
  The analysis checks this: it counts how many new starts equal a start of R68's old-code seed-42 run
  (`old_vs_new_starts.json`; expected: none).
- Within this run, R68 and R64 see the same 50 scenes (checked per episode: block positions, lighting, instruction), so
  they are paired: exact McNemar on the discordant pairs, plus a Wilson 95% interval for each model.
- Against the old results, only the success rates can be set side by side, with their intervals. The code, the scenes
  and the episode count (50 vs 48) all differ.

## Submission

**R68 is the current submitted model.** This evaluation does not change the submission by itself. If R68's result with
the latest code is clearly lower than its earlier results, the two team members will discuss the submission again.
No threshold was fixed in advance; the decision is theirs.

## Files written by the run (`LATEST_CODE_EVAL/`)

- `run.log`: the run's log, uploaded after every step (markers: `STEP_DONE:<n>`, `DAMPING_LIVE`, `DAMPING_CHECK`,
  `R68_DONE`, `R64_DONE`, `ALL_DONE:LATEST`; on failure `FAILED:<step> <reason>`)
- `R68/`, `R64/`: `rollout.jsonl` (the official per-episode log; the checkpoint path replaced by a label),
  `console.log`, `result.json` (success, Wilson 95%), `damping.json`, `probe.json`, `config.json` (as evaluated)
- `R68/screenshots/`: front and wrist camera frames of successful R68 episodes: grasp, transport, all three blocks in
  the box (`screenshots.json` says which episode and time each frame comes from)
- `starts.json`, `paired.json`, `episodes.csv`, `old_vs_new_starts.json`, `REPORT.md`
- marker files `R68_DONE`, `R64_DONE`, `ALL_DONE` (or `FAILED`)
- The scripts: `e2/latest_code_eval/` (`run_latest_code_eval.sh`, `latest_tools.py`, `latest_probe.py`, this README)

All files are in English and contain no local paths or tokens (every text file is scanned before upload).

## Correction to the run script (2026-12-24, before any evaluation)

The first attempt on the VM stopped at step 4 (`FAILED:4`, environment check), before any model was evaluated.
This was a false failure in the script, not a problem with the environment. Both attempts are in `LATEST_CODE_EVAL/run.log`.

- Step 4 checks the simulator environment by importing `isaaclab`, `leisaac`, `lerobot`, `av`, `PIL` and `simulator`
  outside Isaac Sim, then printing `FRANKA_JOINT_DAMPING` from `simulator.utils.control`. The script expected that value
  on the first line of the output (`head -1`).
- On the VM, leisaac prints `[leisaac] ERROR: Failed to import: ModuleNotFoundError("No module named 'pxr'")` while
  being imported. `pxr` (USD) is only available once Isaac Sim is running, and the rollout starts Isaac Sim before it
  imports leisaac, so this message does not matter for the evaluation. It was the first line of the output, so the check
  read the wrong line: `FAILED:4 environment still not ready: FRANKA_JOINT_DAMPING imported as [leisaac] ERROR: ...`.
  The first attempt had already finished `make install-sim`; the second attempt found the environment ready and skipped it.
- Fix: line 271 of `run_latest_code_eval.sh` now accepts the value on any line of the output:
  `grep -qx '10.0' "$WORK/env_ready.txt"`. The check is just as strict: it still needs a line that is exactly `10.0`,
  the value of `FRANKA_JOINT_DAMPING` imported from this checkout. No other line changed.
- sha256 of `run_latest_code_eval.sh`: `56fa5ec7c0890b5debe3a8efe1f91751c2af3e5fe9c82b8b226d36786f4d6cd4` before
  (the first upload, HF commit `b53a0cf1569dd878b2540e942e52358334079ca9`), `bf5bc1b433e20fffab2fd5522aa3a3181f8c93beaddd1943880d070a9741bc6e`
  after (the version that ran the evaluation, uploaded here after the run).
- Nothing that affects the results changed: `scripts/rollout.py`, the evaluation file, `latest_probe.py`,
  `latest_tools.py`, the models, the settings, and the PhysX damping check during the run (every joint 10 in all 26
  readings per model, see `damping.json`) are all as described above.
- `README_SHA256` in `run_latest_code_eval.sh` is the sha256 of this README as uploaded before the run
  (`085342a259d7…`, identical to `LATEST_CODE_EVAL/README.md`). This copy differs only by this section and the note at
  the top, so a rerun that downloads this folder from HF stops at step 3 on that check. To rerun, use the README.md of
  HF commit `b53a0cf1569dd878b2540e942e52358334079ca9` (or `LATEST_CODE_EVAL/README.md`). A rerun is not needed: the
  evaluation finished (`ALL_DONE:LATEST`).
