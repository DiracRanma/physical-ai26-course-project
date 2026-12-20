# E3 / T2: Recovery demos after an empty close

## Purpose
The training data has no "gripper fully closed on nothing" state: every closed frame in merged-62 has a finger opening ≥ 28.9 mm, while an empty close is about 0.2 mm. In evaluation the first grasp decides the episode, and after an empty close the model faces a state it has never seen. E3 collects **recovery demos**: recording starts in the empty-close state, then the gripper opens, re-aligns, grasps the green bridge, and finishes all three blocks. A later training run can then test whether adding these demos lets the model recover after an empty close.

**Naming**: the experiment is E3 and the collection is T2 (following E2's T1). Files live in `e3/`; file names and environment variables use `t2` / `T2_` (e.g. `T2_SCENE_START`), so `E2_*` variables left over from a T1 run in the same shell have no effect on T2.

## Date, status
- Date: 2026-12-18
- Status (updated 2026-12-21): **collection finished on the VM**: 27 attempts, 16 episodes saved (`trial/` 1, `part1/` 15), HF `physical-ai26-toy-blocks/toy-blocks-t2-recovery` (`t2_run.log`); 10 re-grasps did not hold the block (7 in the low row), and 1 empty close pushed the green bridge 5 mm. The HF repos have moved from `mimimaomao11/` to the organisation `physical-ai26-toy-blocks/`. The description below is kept as written before the run.
  The local dry run passed steps 1–6 and `ALL_DONE`. HF holds only `t2_run_dryrun.log`; no `t2_run.log` or T2 demos yet.

## Relationship to E2
- **E3 training data = E2 (T1) training data + T2 recovery demos.** T2 holds recovery demos only: no normal-start demos, and no randomisation of phase durations.
- `collect_t2_recovery.py` is a copy of `e2/collect_t1.py`: lines 48–297 are unchanged apart from the names of the time and attempt limit variables (`T2_TIME_LIMIT_MIN`, `T2_MAX_ATTEMPTS`), so lighting (T1-a) and true positions for all three blocks (T1-b) work as in T1. Only the header (scene list) and the tail (empty close, recovery, recording control) are new.
- The data format (features, fps, image size) is the same as merged-62, so the datasets can be merged directly; `check_t2_dataset.py` checks this.
- `run_t2_on_vm.sh` is designed to run **after T1 on the same VM**: if the environment is already installed it skips `make install-sim`; step 2 stops if a T1 collection or evaluation is still running.

## Design (approach A)
Each attempt:
1. Place the three blocks (green: ±30 mm, covering all three rows; blue and red: ±25 mm; yaw 0 for all), settle for 60 steps, set the light. **Not recorded.**
2. **Empty close (not recorded)**: the scripted controller's hover → descend → close, but aimed at "green-bridge position + miss offset" (see the next section), with hand yaw drawn from 104° ± 5°. Keep closing until the finger opening is < 12 mm (at least 10 steps, at most 60).
3. **Re-attach the recorder**: first hold the gripper closed for `_skip_frames` steps (fixed at 5 in leisaac; the recorder skips these frames after a reset), so the first saved frame is "observation = fingers closed, action = open".
4. **Recovery (recorded)**: the controller starts over and fully repeats hover (rise to 30 cm) → align → grasp the green bridge → put it in the box, then blue and red, as in T1. Finally settle for 90 steps.
5. Only successful attempts are saved; failed ones are discarded by `env.reset()`, as in T1.

Pausing and resuming recording: `env.recorder_manager` is temporarily replaced with `RecorderManager(None, env)` (Cloud's `OverheadStateMachine.setup` does the same) and swapped back in a `try/finally`. T2 episodes are **2520 frames** (2430 controller steps + 90 settle); T1 / merged-62 episodes are 2575.

### Why A and not B
- **A (chosen)**: first produce a real empty close in the simulator, then record from that state. Images, joint states and physical contacts are all real; the data format is unchanged, so it merges directly with T1 and merged-62.
- **B (rejected)**: synthesise empty-close segments on the training side, or modify training samples with something like `StageAnchors`. Feasible, but images and finger states would have to be fabricated separately, with a higher risk of not matching a real empty close; also `build_staged_demo_index.py` checks the gripper open/close sequence `[1,-1,1,-1,1,-1,1]`, which would have to change too.

### Miss offsets (`miss_offsets.py`)
- Offset = TCP − green-bridge position at the moment the fingers close. TCP = panda_hand + R·(0, 0, 0.1034 m).
- Sources: Cloud's evaluation has 46 empty closes, computed by forward kinematics on `trace.npz` (exact). Ella's has 12, estimated from wrist video (log-linear depth regression; validated on 586 empty-close-like Cloud wrist frames, error dx 8.4, dy 6.6, dz 5.7 mm, with a dx bias of about +7 mm).
- T2 uses the 21 points that are **the first close of an episode and aimed at the green bridge** (16 Cloud, 5 Ella): dx median +21.6 mm (IQR 13–36), dy −14.7 (−19 to −9), dz −20.3 (−27 to +1), |dxy| 26 (14–63). The demos' normal grasp point is at (+1.4, −4.4, −3.8) mm with hand yaw 116 ± 5°; the median hand yaw of Cloud's empty closes is 103.6°.
- Each scene takes one point plus ±3 mm uniform jitter, unweighted; each run of 21 consecutive scenes uses every point exactly once. dz follows the sampled value; if it cannot be reached (table contact or IK), the hand stops at the lowest reachable height and the summary records the actual dz (`actual_dz_mm`, `lowest_dz_mm`, `dz_reached`).

### Re-grasp uses the true position (`use_truth`)
In the recovery phase the scripted demo aligns to the green bridge's **true position** in the simulator (read again after the empty close), and likewise for blue and red (as in T1-b). **This only affects how the scripted demo finds the blocks, not the model's inputs**: the dataset still records the front and wrist images and the robot state, and the model never sees the true positions.

### Scenes and lighting
- 36 scenes, seed 20261220, sha256[:12] **`6cc77a37cbcd`** (printed by `preview_scenes.py`, checked by `run_t2_on_vm.sh`).
- Green bridge: the evaluation's 3×3 grid (dx and dy edges at −30 / −10 / +10 / +30 mm), each cell once per 9 consecutive scenes, at least 1 mm from the cell edges; 4 per cell over the 36 scenes.
- Lighting: as in T1, stratified over the evaluation range (intensity 2500–8000, colour temperature 3000–6500 K) on a 3×3 grid, each cell once per 9 consecutive scenes.
- If every attempt succeeds, collection stops at scene 17 with 16 episodes: green-bridge rows 6/6/6, lighting 9/9 cells, 18 of the 21 miss points used.

### Collection and gates (`run_t2_on_vm.sh`)
- Target 16 successful demos: a 2-scene trial, then the main collection up to 16. The dataset is uploaded to the private HF `mimimaomao11/toy-blocks-t2-recovery`.
- The trial gate is the same as T1's: stop and wait for a decision if success < 50% or the mean attempt > 6 minutes (`T2_SKIP_TRIAL_GATE=1` continues).
- The collection script also checks two things; an attempt failing either counts as failed, is not saved and does not count toward the 16: (1) the first recorded frame has finger opening < 12 mm; (2) the green bridge moved < 3 mm during the empty close.
- After every step the log is uploaded to HF `toy-blocks-ella-eval/t2_run.log`; progress markers `STEP_DONE:<n>`, `FAILED:<n>`, `ALL_DONE`, `T2_TOTAL`, `T2_SUMMARY`.

## Known risks
- **Opening the gripper may push the green bridge**: after the empty close the fingers are right next to it. Recorded as `green_push_before_regrasp_mm`, but not gated.
- **Miss points with small |dxy| may actually grasp or touch the green bridge**: those attempts fail on "green bridge moved ≥ 3 mm" or "opening ≥ 12 mm", so the real success rate may be lower than T1's.
- **Ella's 5 points are estimates**: error about 6–8 mm, dx bias about +7 mm.
- **Cloud's dz of about −21 mm may be the table height** (the hand cannot go lower), not necessarily the height the model wanted; not verified.
- **T2 episodes start differently from T1**: no 60-frame idle at the start; they begin in the empty-close state. Mind the start-of-episode distribution when training on a mix.
- **`build_staged_demo_index.py` would reject T2 episodes**: the gripper open/close sequence has one extra edge (it starts closed → open). Staged training needs separate handling.
- **Time**: each attempt has about 455 extra unrecorded steps (empty close + settle), about 17% longer than T1. If the trial mean exceeds 6 minutes, the gate stops.
- **`_skip_frames`**: relies on the value 5 at leisaac's pinned commit (24d3bcd); step 3 of `run_t2_on_vm.sh` prints the actual value, and the collection script reads it from the recorder rather than hard-coding it.

## How to reproduce
```bash
# locally, no Isaac Sim needed
python3 e3/miss_offsets.py --cloud-wrist <Cloud wrist-video dir>   # e3/miss_offsets.csv, .png, _validation.csv (.png and _validation.csv are not included in the repo)
python3 e3/preview_scenes.py                     # scene list and checks (CHECKS: PASS with the full `miss_offsets.csv`, see Files; sha256[:12] 6cc77a37cbcd), draws e3/scenes_preview.png
DRY_RUN=1 bash e3/run_t2_on_vm.sh                # only prints the commands that would start Isaac Sim or make install-sim; runs nothing; log in ~/t2_run_dryrun.log

# upload the scripts to HF
hf upload mimimaomao11/toy-blocks-ella-eval e3 e3 --repo-type dataset --exclude "__pycache__/*"

# on the VM (after T1, same VM, inside tmux)
conda deactivate 2>/dev/null; conda deactivate 2>/dev/null; read -rsp "HF token: " HF_TOKEN && export HF_TOKEN && curl -fsSL -H "Authorization: Bearer $HF_TOKEN" -o ~/run_t2_on_vm.sh https://huggingface.co/datasets/mimimaomao11/toy-blocks-ella-eval/resolve/main/e3/run_t2_on_vm.sh && bash ~/run_t2_on_vm.sh

# afterwards
python3 e3/check_t2_dataset.py <T2 dataset dir> --attempts <attempts.jsonl> --json <out.json> --require-cells 9
```
On a fresh VM, start as in `e2/E2_RUNBOOK.md` (ssh, `tmux new -s t2`). After an interruption, run the same line again: collection parts whose log already has `T2_STOP` are reused, not rerun.

## Files
| file | description |
| --- | --- |
| `miss_offsets.py` | computes miss offsets from Cloud's (forward kinematics) and Ella's (wrist-video estimate) evaluations, and validates the estimation error |
| `miss_offsets.csv` | offsets of Ella's 12 closes (wrist-video estimates). The full file has 58 closes; the 46 Cloud rows (forward kinematics on Cloud's evaluation, private HF dataset `physical-ai26-toy-blocks/toy-blocks-eval-evidence-20261212-13`, revision `3c9d53bf2e964e112d380f2910d7b440a9ef49b4`) are not included; regenerate the full file with `miss_offsets.py --cloud-wrist`. T2's `MISS_POINTS` are the 21 first-close, green-targeted rows of the full file (5 of them are in this copy), so `preview_scenes.py` reports a `MISS_POINTS` mismatch against this copy |
| `miss_offsets_validation.csv` | not included: per-frame error of the wrist-video estimate on 2,102 frames of Cloud's wrist videos, with FK ground truth from `trace.npz` (private HF dataset `physical-ai26-toy-blocks/toy-blocks-eval-evidence-20261212-13`, revision `3c9d53bf2e964e112d380f2910d7b440a9ef49b4`); regenerate with `miss_offsets.py --cloud-wrist` |
| `miss_offsets.png` | not included: offset distribution (first close vs later closes), with each of Cloud's 46 closes drawn next to Ella's (private HF dataset `physical-ai26-toy-blocks/toy-blocks-eval-evidence-20261212-13`, revision `3c9d53bf2e964e112d380f2910d7b440a9ef49b4`); Ella's values are in `miss_offsets.csv` |
| `collect_t2_recovery.py` | T2 collection script (includes the 36 scenes, lighting and miss plan; the `BEGIN/END T2 SCENES` block). `MISS_POINTS` in that block are the author's own measurements: the 21 first-close, green-targeted offsets that `miss_offsets.py` computed (16 by forward kinematics on Cloud's evaluation traces, 5 wrist-video estimates from Ella's videos). The script is kept exactly as it was run for T2 |
| `preview_scenes.py` | previews and checks the scene list without Isaac Sim (reproducible, stratified, in range, miss points consistent with the CSV) |
| `scenes_preview.png` | preview of green-bridge positions, lighting, miss offsets and yaw. The copy in the repository was drawn without the merged-62 dataset (`scripts/analysis/redraw_public_figures.py` runs `preview_scenes.py` without it), so the merged-62 start positions are not in the first panel |
| `check_t2_dataset.py` | post-collection check of the T2 dataset: same format as merged-62, first frame closed with action = open, positions and spacing, lighting, consistency with the attempt records; exit code 0 = passed |
| `run_t2_on_vm.sh` | one-command VM run: checks → install (if needed) → 2-demo trial → collect to 16 → check → upload; supports `DRY_RUN=1` |

Planned on HF (not yet produced): `toy-blocks-t2-recovery` (`trial/`, `part1/` and logs), and `t2_run.log` in `toy-blocks-ella-eval`.
