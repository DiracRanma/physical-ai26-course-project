# 06 · E2: mid/high-row green demos + E1e evaluation

## Purpose
The E1–E1d factor analysis found 46–62% success when the green bridge starts at dy −30 to −10 mm (low row) and 0–17% elsewhere. E2 collects about 24 scripted demos in the middle row (dy −10 to +10) and the high row (dy +10 to +30), so that a later run can test directly whether more data raises success in those two rows. The same VM run also does E1e: a 48-episode temporally-ensembled evaluation of `toy-blocks-act-bluelift-lighting86-ft10k-20261217`, logging block positions per episode to find each episode's first failing stage.

## Date, status
- Date: 2026-12-18 (from file modification times 02:00–09:31)
- Status (updated 2026-12-21): the original E2 (fixed lighting) was **not run**; it was replaced by the "T1 version" below. T1 collection is done: 24/24 episodes, HF `physical-ai26-toy-blocks/toy-blocks-t1-green-rows` (`t1_run.log`); evaluations 2b 2/48, 2a 0/48 (`eval_today_run.log`), 2c not run; 2d (`run_eval_2d.sh`, Cloud R42) 39/48. The HF repos have moved from `mimimaomao11/` to the organisation `physical-ai26-toy-blocks/`. The description below is kept as written before the run.

## Inputs
- Scripts: this folder, uploaded to `e2/` of the private HF repo `mimimaomao11/toy-blocks-ella-eval`; on the VM, `run_all_on_vm.sh` downloads them from there
- Scene list: the `BEGIN/END E2 SCENES` block in `collect_e2_green_rows.py`, 30 scenes, seed 20261218, sha256[:12] `7b61e169d277`
- Training data for comparison: `datasets/glows/toy-blocks-merged-62-20261212`
- E1e model: HF `toy-blocks-act-bluelift-lighting86-ft10k-20261217` (SHA256SUMS checked; the copy is switched to `temporal_ensemble_coeff=0.01`, `n_action_steps=1`)
- VM: GlowsAI L40S, image `img-nlb95mqg`; code from Cloud's `experiment/toy-blocks-two-view-20261210` branch, eval file from main's `eval/toy_blocks_collection_eval.py`

## How to reproduce
```bash
# locally, no Isaac Sim needed
python e2/preview_scenes.py                      # prints the scene list and checks, draws e2/scenes_preview.png (needs the merged-62 dataset)
DRY_RUN=1 bash e2/run_all_on_vm.sh               # only prints the commands that would start Isaac Sim or make install-sim; runs nothing

# the real run on the VM: follow "After the VM boots: 3 lines" in E2_RUNBOOK.md
# afterwards
python e2/check_e2_dataset.py <E2 dataset dir> --attempts <attempts.jsonl> --json <out.json>
python e2/stage_breakdown.py outputs/e1e-diag --jsonl <E1e-lighting86-TE-48.jsonl> --csv <out.csv> --md <out.md>
```
`preview_scenes.py` was re-run after the 2026-12-18 folder reorganisation: the stdout is identical (apart from the `Wrote <path>` line, which differs because the output location changed), and the sha256 of the drawn `scenes_preview.png` matched both the pre-move file and the copy then in `e2/` (the figure is not in the repository, see Outputs).

## Outputs
| file | description |
| --- | --- |
| `E2_RUNBOOK.md` | VM runbook: the 3 lines after boot, uploading the scripts, the 7 steps, progress markers, completion checklist |
| `run_all_on_vm.sh` | one-command VM run: environment checks → install → trial → main collection → E1e evaluation and upload; supports `DRY_RUN=1` |
| `collect_e2_green_rows.py` | E2 demo collection script (includes the 30-scene list) |
| `check_e2_dataset.py` | post-collection check of the E2 dataset (no Isaac Sim needed): same format as merged-62 so it can be merged, lighting 5000 / 5600 K, green bridge in the middle/high rows, blue/red positions and spacing, episode length; exit code 0 = all passed |
| `stage_breakdown.py` | each episode's first failing stage from `block-positions.json` (green not lifted → green not in box → … → success) |
| `preview_scenes.py` | previews and checks the scene list without Isaac Sim |
| `scenes_preview.png` | not included: planned E2 green-bridge positions vs the start of each of the 62 merged-62 demos (private HF dataset `physical-ai26-toy-blocks/toy-blocks-merged-62-20261212`, revision `9970de4e9eed710acc01ddbaf9dea2a2edb55379`), on the evaluation's 3×3 grid; `preview_scenes.py` draws it from a local copy of the dataset |

Planned on HF (not yet produced): `toy-blocks-e2-green-rows` (`trial/`, `part1/`, `part1-logs/`), and in `toy-blocks-ella-eval`: `e2_run.log`, `E1e-lighting86-TE-48.jsonl`/`.log`, `e1e-diag/`.

## Results (quoted from the output of `preview_scenes.py`; E2 and E1e not yet run)
- `CHECKS: PASS`; 30 scenes, seed 20261218, sha256[:12] `7b61e169d277`.
- Attempts per row: middle 12, high 18, low 0 (not collected). If every attempt succeeds, collection stops at 24 and keeps the first 24 scenes: middle 12, high 12.
- merged-62 green bridge low/middle/high = 26/19/17 episodes → 26/31/29 after adding 24 E2 episodes (points on a boundary go to the lower row).
- Note: `EVAL_SUMMARY_20261217.md` uses a strict boundary rule (episodes on a boundary go into no row) and counts 17/11/17; the two sets of numbers differ only in the counting rule.

## Conclusion
No results yet. After E2, answering "does extra middle/high-row data raise the success rate in those rows" needs a retrain on merged-62 + E2 and a new evaluation; E1e gives the lighting86 model's success rate under temporal ensembling and each episode's failing stage.

## Limitations
- E2 demos are still scripted, all successful and on a fixed schedule; `2026-12-18_gripper-behavior` points out that they cannot teach the policy what to do after an empty grasp.
- E1e evaluates the lighting86 model, not a model trained on E2 data; retraining and evaluating with E2 data is not scheduled yet (TBD).
- The trial gate (stop if success < 50% or > 6 minutes per attempt) and the 150-minute limit may leave E2 short of 24 episodes; the log records `E2_TOTAL`.

## T1 collection and today's evaluations (2026-12-18)
After E2 was changed to the T1 version, today's runs on one VM are, in order: T1 collection (`run_t1_on_vm.sh`), then three evaluations (`run_eval_today.sh`). The original E2 files (`collect_e2_green_rows.py`, `run_all_on_vm.sh`) are unchanged.

**T1 collection** (`collect_t1.py`, copied from `collect_e2_green_rows.py` with only two changes)
- **Lighting**: `fixed_light()` (5000 / 5600 K) is no longer used. Each scene uses the official evaluation range (intensity 2500–8000, colour temperature 3000–6500 K, the same as `randomize_light_conditions` in `eval/toy_blocks_collection_eval.py`). Sampling is stratified over the 3×3 lighting cells: each run of 9 consecutive scenes visits each cell exactly once, uniform within the cell, seed 20261219. The light is set the same way as in the evaluation (writing the RectLight's USD attributes: intensity, colour temperature, grey 0.75) and read back immediately to confirm; the summary also records the values the recorder actually read (the source of the `lighting.rect_light` field) and the mean RGB of the front image after settling, to confirm the lighting really reaches the image. Cell counts over the 30 scenes: 4/3/3, 3/3/3, 4/3/4.
- **Block positions**: the scripted demos always use the true simulator positions, for all three blocks. The original E2 estimated the green bridge with the top + front cameras (`two_estimate`; `use_truth`/`use_two` were never enabled) and blue/red with the top camera, both relying on HSV thresholds, which under extreme lighting can misestimate or abort the whole collection for lack of pixels. The true positions use the same format as the estimates (block xy, the same grasp height, yaw only), taken once per block per episode. The camera estimate of the green bridge is still computed once and only recorded in `camera_check`; its failure does not affect the episode.
- **This only affects how the scripted demo finds the blocks, not the policy's inputs**: the dataset still records the front and wrist images and the robot state, and the policy never sees the true positions.
- Everything else is unchanged: 30 scenes (sha256[:12] `7b61e169d277`), 150-minute limit, the 2-demo trial gate, progress output. The dataset is uploaded to the private HF `mimimaomao11/toy-blocks-t1-green-rows`. `check_e2_dataset.py --lighting grid9` checks that lighting is constant within each episode, inside the evaluation range and as planned, and that the main collection covers all 9 cells; the default mode (E2) gives output bit-identical to the old version.

**Today's evaluations** (`run_eval_today.sh`, order 2b → 2a → 2c, each 48 episodes, seed 42, 4 envs, 60 s, Cloud's `rollout_four_recorded.py` + `--toy_blocks_diagnostics_dir`, main's official eval file)

| group | model | execution | result file |
| --- | --- | --- | --- |
| 2b | `toy-blocks-act-bluelift-lighting86-ft10k-20261217` | temporal ensembling coefficient +0.01, `n_action_steps=1`, horizon 1 | `E2b-lighting86-TE001-48.jsonl` |
| 2a | A10K (root of `toy-blocks-act-checkpoints-20261212-13`) | no temporal ensembling, `n_action_steps=1`, horizon 1 (re-predict every step) | `E2a-A10k-replan-noTE-48.jsonl` |
| 2c | A50K (`checkpoints/act120-a-full/050000`) | temporal ensembling coefficient −0.01 (favours new predictions), `n_action_steps=1`, horizon 1 | `E2c-A50k-TEnew-48.jsonl` |

- Direction of the temporal ensembling coefficient (LeRobot 0.4.4 `ACTTemporalEnsembler`, verbatim): "The weights are calculated as wᵢ = exp(-temporal_ensemble_coeff * i) where w₀ is the oldest action." A positive coefficient favours old predictions, a negative one new predictions. At 0.01 (chunk 120) the weight ratio of the oldest to the newest prediction is about 3.3 : 1; −0.01 is exactly the reverse. Step 4 of the script verifies this again on the VM's LeRobot.
- After each group, results are uploaded to `mimimaomao11/toy-blocks-ella-eval`: the JSONL and console log, plus under `<RUN>-diag/` each episode's `block-positions.json`, the gripper open/close CSV computed from `wrist.mp4` (`gripper_wrist.py`; same method as `scripts/analysis/gripper_video_ella.py`, with row-for-row identical output on the 8 E1b videos), and the `stage_breakdown` and `factor_success` tables. No videos or images are uploaded.

| new file | description |
| --- | --- |
| `collect_t1.py` | T1 collection script: evaluation-range lighting (stratified sampling) + true block positions |
| `run_t1_on_vm.sh` | one-command T1 VM run: install → 2-demo trial → collect to 24 → check → upload; no evaluation; supports `DRY_RUN=1` |
| `run_eval_today.sh` | one-command evaluation VM run: install → 2b → 2a → 2c; supports `DRY_RUN=1` |
| `gripper_wrist.py`, `gripper_common.py` | copies of the gripper video analysis in `scripts/analysis/`, plus a `--diag` mode (CSV output only) |
| `factor_success.py` | a copy of `scripts/analysis/factor_success.py`, for use on the VM |

Commands on the VM: open only one VM and run T1 collection → evaluations in order. First `tmux new -s run`, then paste this line inside tmux; the next script runs even if the previous one fails (e.g. at the trial gate). On the same VM, when the evaluation script finds that `~/physical-ai26-course-project/.git` and `.venv-sim/bin/python` already exist, it neither clones nor runs `make install-sim` (the log prints `SETUP_CLONE=reuse SETUP_INSTALL=skip`).
```bash
conda deactivate 2>/dev/null; conda deactivate 2>/dev/null; read -rsp "HF token: " HF_TOKEN && export HF_TOKEN && U=https://huggingface.co/datasets/mimimaomao11/toy-blocks-ella-eval/resolve/main/e2 && curl -fsSL -H "Authorization: Bearer $HF_TOKEN" -o ~/run_t1_on_vm.sh "$U/run_t1_on_vm.sh" && curl -fsSL -H "Authorization: Bearer $HF_TOKEN" -o ~/run_eval_today.sh "$U/run_eval_today.sh" && { bash ~/run_t1_on_vm.sh; bash ~/run_eval_today.sh; }
```

### Update: one VM for T1 → T2 → evaluations (`run_today_all.sh`)
This replaces the line above. `run_today_all.sh` runs `run_t1_on_vm.sh` → `e3/run_t2_on_vm.sh` → `run_eval_today.sh` in order, all three downloaded from HF `toy-blocks-ella-eval` into `~/today-scripts/`.
- **A failed script does not stop the next one.** At the end it prints a `TODAY SUMMARY`: each script's exit code, minutes and end marker (`ALL_DONE`/`FAILED:<n>`/`EVAL_TODAY_INCOMPLETE`), plus `T1_TOTAL`, `T2_TOTAL`, `T2_SUMMARY`, the success count of each evaluation group, and whether T2 and the evaluations reused the clone and skipped the install. The last line is `TODAY_ALL_DONE` or `TODAY_INCOMPLETE <names>`. The log is `~/today_all.log`, uploaded to HF as `today_all.log` after each script.
- **The HF token is entered only once** and exported to all three.
- **Reusing the environment**: all three already detect it: an existing `.git` means no clone; T2 checks that `.venv-sim` can import isaaclab, leisaac, lerobot and simulator (this checkout), the evaluation script checks `.venv-sim/bin/python`, and if these hold, `make install-sim` is skipped.
- **T2 trial limit of 8 minutes**: `e3/run_t2_on_vm.sh` hard-codes 6 minutes as `TRIAL_MAX_MEAN_S=360`, with no environment variable to change it (`e3/` is not changed). So `run_today_all.sh` handles it: if T2 stops with `FAILED:5 trial gate: mean attempt <s>s > 360s` (T2 checks the success rate first, so this line means the rate passed) and `<s>` ≤ 480, T2 is run again with `T2_SKIP_TRIAL_GATE=1`; the trial part already has `T2_STOP` and is reused, not collected again. A low success rate or a mean above 8 minutes still stops T2. `TODAY_T2_TRIAL_MAX_S` changes this limit.
- After an interruption, paste the same line again; each script reuses what it already finished. `TODAY_RUN="t2 eval"` runs only some of them.

First `tmux new -s today`, then paste this line inside tmux:
```bash
conda deactivate 2>/dev/null; conda deactivate 2>/dev/null; read -rsp "HF token: " HF_TOKEN && export HF_TOKEN && curl -fsSL -H "Authorization: Bearer $HF_TOKEN" -o ~/run_today_all.sh https://huggingface.co/datasets/mimimaomao11/toy-blocks-ella-eval/resolve/main/e2/run_today_all.sh && bash ~/run_today_all.sh
```
2026-12-18 fix: `show … | grep -q` (5 places) and `echo "$PREVIEW" | grep -q` (2 places) in `run_t1_on_vm.sh`, and `awk … | grep -q .` (1 place) in `run_eval_today.sh`, now use here-strings. Under `pipefail`, `grep -q` exits early at the first match, the command before it can then die of SIGPIPE, and the whole pipeline is wrongly reported as failed.

## Note on the `gripper_common.py` version
On 2026-12-23 the one Chinese gloss in the docstring of `gripper_common.py` was translated to English (no code change; the syntax trees, string text aside, are identical). Its sha256 is now `02b82f27dd2e…`. The version that ran on the VM has sha256 `21f86cb17bcb…`: that hash is recorded in the run logs on HF (`eval_today_run.log`, `eval_2d_run.log`, `t2_train_eval.log`, `verify_final.log` and their dry-run logs) and in `yaw25_hard.log` and `r68_paired.log`, and pinned in `e2/verify_final/run_verify_final.sh`, `e2/yaw25_hard/run_yaw25_hard.sh` and `e2/r68_paired/run_r68_paired.sh`, which fetch the file from HF `physical-ai26-toy-blocks/toy-blocks-ella-eval` (`e2/gripper_common.py`, first uploaded in commit `68fec8e20b4784c520bb51817080d6ea7c1323aa`). Those run scripts are kept unchanged; to rerun one, fetch `e2/gripper_common.py` from HF at a revision that still has the pinned version.

## Related
- [`../results/2026-12-17_eval-E1-E1d/`](../results/2026-12-17_eval-E1-E1d/): the basis for E2 (green-bridge dy effect, training-data density).
- [`../results/2026-12-18_gripper-behavior/`](../results/2026-12-18_gripper-behavior/): what E2 can and cannot improve.
- [`../scripts/analysis/factor_success.py`](../scripts/analysis/factor_success.py): `preview_scenes.py` and `stage_breakdown.py` reuse its grid rule.
- Index: [`../results/README.md`](../results/README.md)
