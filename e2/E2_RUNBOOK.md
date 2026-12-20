# E2 Runbook: mid/high-row green demos + E1e evaluation

## After the VM boots: 3 lines

GlowsAI → L40S → image **`img-nlb95mqg`**. Once the VM is up, from your own computer:

```bash
ssh glows@<VM IP>          # the connect command on the GlowsAI page
tmux new -s e2
conda deactivate 2>/dev/null; conda deactivate 2>/dev/null; read -rsp "HF token: " HF_TOKEN && export HF_TOKEN && curl -fsSL -H "Authorization: Bearer $HF_TOKEN" -o ~/run_all_on_vm.sh https://huggingface.co/datasets/mimimaomao11/toy-blocks-ella-eval/resolve/main/e2/run_all_on_vm.sh && bash ~/run_all_on_vm.sh
```

- Line 3 asks you to paste an HF token with write access (input is hidden). The token lives only in this shell's environment variables and is not written to any file or log.
- Detach from tmux with `Ctrl-b` then `d`, and the VM keeps running; to come back, `ssh` in and run `tmux attach -t e2`.
- **Why `conda deactivate`:** the image's conda environment ships Isaac Sim / Isaac Lab (`/home/glows/projects/IsaacLab`). Without leaving it, `python` resolves to the image's Isaac Lab instead of this repository's `.venv-sim` and the code on Cloud's branch. The result can be failed imports or, worse, a run with the wrong task config and no error. The E1d log shows paths from the image's Isaac Lab. A new tmux shell reactivates conda base, so deactivate inside tmux. Step 2 of the script checks again and stops if conda is still active.

## Before the first run

These 5 files must be in `e2/` of `mimimaomao11/toy-blocks-ella-eval` (private), uploaded from the local `e2/`:

`run_all_on_vm.sh`, `collect_e2_green_rows.py`, `check_e2_dataset.py`, `preview_scenes.py`, `stage_breakdown.py`

```bash
for f in run_all_on_vm.sh collect_e2_green_rows.py check_e2_dataset.py preview_scenes.py stage_breakdown.py; do
  .venv/bin/hf upload mimimaomao11/toy-blocks-ella-eval "e2/$f" "e2/$f" --repo-type dataset
done
```

## What the script does

`run_all_on_vm.sh` writes all output to `~/e2_run.log` and uploads it to `mimimaomao11/toy-blocks-ella-eval/e2_run.log` after every step.

| step | what happens | time |
| --- | --- | --- |
| 1 | check that the user is `glows`; start the log | — |
| 2 | conda check: stop if `CONDA_PREFIX` is set or `python` points into `/home/glows/projects/IsaacLab` | — |
| 3 | install uv if missing; HF preflight (token role, read the model and scripts, create the private `toy-blocks-e2-green-rows`); clone the fork, check out `experiment/toy-blocks-two-view-20261210`; `make install-sim`; confirm that `python` is `.venv-sim`, that `simulator` comes from this checkout, and that the green block's default position equals the evaluation centre | 15–25 min |
| 4 | download the 3 E2 scripts from HF, check syntax and the scene-list hash `7b61e169d277`, put them in `scripts/datagen/` and `e2/` | < 1 min |
| 5 | trial: scenes 0 and 1 (`--num_demos 2`, `E2_MAX_ATTEMPTS=2`), verified and uploaded to `trial/`. **Stops if success < 50% or the mean attempt > 6 minutes**, waiting for your decision | 10–20 min |
| 6 | main collection: from scene 2, target 24 − (trial successes) demos, 150-minute limit; run Cloud's `verify_two_view_batch.py` and `check_e2_dataset.py`, upload to `part1/`, `part1-logs/`. Check failures, a failed collection or fewer than 24 demos are only logged; **step 7 always runs** | ≤ 150 min |
| 7 | download `toy-blocks-act-bluelift-lighting86-ft10k-20261217`, check SHA256SUMS, make a copy switched to temporal ensembling (`temporal_ensemble_coeff=0.01`, `n_action_steps=1`), evaluate 48 episodes with `scripts/rollout_four_recorded.py` from Cloud's branch (plus `--toy_blocks_diagnostics_dir outputs/e1e-diag`) and main's `eval/toy_blocks_collection_eval.py`, upload `E1e-lighting86-TE-48.jsonl` and `.log`; then upload each episode's `block-positions.json` and the `stage_breakdown.py` table to `e1e-diag/` (no videos or images) | about 40–50 min |

- Step 7 first checks that the eval file matches `origin/main` (and uses main's version if not), and that `rollout_four_recorded.py` only **adds** code to main's `scripts/rollout.py` (diagnostics recorder, snapshot option) without changing the policy, action or JSONL code. On 2026-12-18 that was 121 lines added and 0 changed; if that changes later, the log prints `ROLLOUT_DIFFERS_FROM_MAIN`.
- `stage_breakdown.py` gives each episode's first failing stage (green not lifted → green not in box → blue not lifted → … → success): a rise above 2 cm counts as lifted, and a final position inside the eval file's box ranges (box frame, 1 cm extra z headroom) counts as in the box.
- Eval command: `python scripts/rollout_four_recorded.py --task eval/toy_blocks_collection_eval.py --policy_type lerobot-act --policy_checkpoint_path checkpoints/lighting86-te --policy_action_horizon 1 --seed 42 --num_envs 4 --eval_rounds 48 --episode_length_s 60 --toy_blocks_diagnostics_dir outputs/e1e-diag --headless --enable_cameras --device cuda`
- The collection time limit counts from the start of the collection script (`E2_TIME_LIMIT_MIN`, default 150 minutes), not from VM boot. It is checked before each attempt, so the last attempt can run slightly over.

## Watching progress

Markers in the log: `STEP_DONE:<n>`, `FAILED:<n> <reason>`, `ALL_DONE`, plus the step-6 markers that do not stop the run: `STEP6_CHECK_FAILED`, `STEP6_COLLECT_FAILED`, `E2_TOTAL`. Each collection attempt prints a line:

```
E2_ATTEMPT_DONE {"attempt": ..., "success": true, "elapsed_min": 18.3, "attempt_s": 301, "mean_attempt_s": 298, "accepted": 4, ..., "est_attempts_left": 21}
```

On the VM: `grep -E "STEP_DONE|FAILED|ALL_DONE|E2_ATTEMPT_DONE" ~/e2_run.log | tail`
Without logging in: open `e2_run.log` on HF (updated after every step).

## When it stops

| message | meaning and what to do |
| --- | --- |
| `FAILED:2 conda active` | run `conda deactivate; conda deactivate` first, then rerun `bash ~/run_all_on_vm.sh` |
| `FAILED:5 trial gate: ...` | the trial was too slow or its success rate too low; the trial data and logs are already uploaded. Decide after reading the log; to continue, run `E2_SKIP_TRIAL_GATE=1 bash ~/run_all_on_vm.sh` |
| `STEP6_CHECK_FAILED <reason>` | does not stop: part1 data is uploaded anyway (marked CHECK FAIL) and step 7 runs. Decide later from `part1-logs/verify.json` and `e2_check.json` whether the data is usable |
| `STEP6_COLLECT_FAILED <reason>` | does not stop: 0 successful demos (or the collector crashed midway with no successful attempt), so the step-6 upload is skipped and step 7 runs. The error message is in `e2_run.log` |
| `WARN: E2_SHORTFALL collected n of 24` | does not stop: fewer than 24 demos within 150 minutes; the evaluation still runs. The `E2_TOTAL` line gives the actual count and the scene to resume from next time |
| other `FAILED:<n>` | read the last lines of the log |

Rerunning the same command skips work already done (collection parts whose log already has `E2_STOP`, an E1e JSONL that already has 48 episodes).

## Release only after confirming

After `ALL_DONE` (or a decision to stop), press Release on GlowsAI only when every item is checked:

- [ ] `e2_run.log` on HF ends with `ALL_DONE` (or the `FAILED` you decided to stop at)
- [ ] for every part the log shows `missing on HF: []` and `private=True`
- [ ] `trial/`, `part1/`, `part1-logs/` are visible on the `mimimaomao11/toy-blocks-e2-green-rows` page
- [ ] `E1e-lighting86-TE-48.jsonl`, plus 48 `episode-NN/block-positions.json` files and `stage_breakdown.md` under `e1e-diag/`, are visible on `mimimaomao11/toy-blocks-ella-eval`

After Release the data, logs and `.venv-sim` on the VM are gone. The VM keeps billing even after the script stops, so release as soon as everything is confirmed.

## Time and credit estimate

| item | estimate | basis |
| --- | --- | --- |
| install | 15–25 min | downloads the Isaac Sim 5.1 wheels and the IsaacLab submodule; not measured |
| trial | 10–20 min | start-up and calibration 3–8 min plus 2 attempts (the trial stops above 6 min per attempt) |
| main collection | about 70–150 min | 22 attempts × 3–6 min plus start-up; capped at 150 min |
| evaluation | about 40–50 min | E1's 48-episode evaluation took 38 min (`auto_eval.log` 10:09→10:48); this run adds per-episode videos and frames; not measured |
| **total** | **about 2.3–4 h** | one VM |

- The real time per attempt is **not measured yet**; the trial measures it (`attempt_s` in `E2_ATTEMPT_DONE`). Above 6 minutes the script stops at step 5 instead of spending the full 150 minutes.
- **Credits** = VM hours × the GlowsAI L40S hourly rate (see the rate on the GlowsAI page).
