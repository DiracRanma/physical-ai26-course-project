# 20 · LATEST_CODE_EVAL: R68 and R64 FT5K with the course's latest code (60e3e6e)

## Purpose
All earlier evaluations used the course code at `c167fd0` (2026-11-27), or our fork built on it. The course repository
(HCIS-Lab/physical-ai26-course-project) is now at `60e3e6e` (2026-12-14), which changes the rollout:

- joint damping 10 on every arm and gripper joint, as in the demonstrations (before: arm 4, gripper 100);
- a re-render after every reset;
- scenes keyed by seed and episode index, so `--seed 42` now gives different scenes.

The evaluation file itself is unchanged. This folder re-evaluates the submitted model R68 and the previous candidate
R64 FT5K with that code, pairs them on the same 50 scenes, and recomputes the HF report locally.
The full list of changes is in [`../../e2/latest_code_eval/README.md`](../../e2/latest_code_eval/README.md).

## Date, status
- Evaluation run: 2026-12-24 on a GlowsAI VM (NVIDIA GeForce RTX 4090), runner
  [`e2/latest_code_eval/run_latest_code_eval.sh`](../../e2/latest_code_eval/run_latest_code_eval.sh) (sha256 `bf5bc1b433e2…`).
  - The first attempt stopped at a false environment check (`FAILED:4`) before any evaluation; the fix of line 271 is
    described in the scripts' README.
  - The second attempt ran 02:15–03:46 UTC: R68 02:17–03:03, R64 FT5K 03:03–03:46, then the analysis (`ALL_DONE:LATEST`).
- Recompute: 2026-12-24, locally. Status: done.

## Inputs
| item | source |
| --- | --- |
| Evaluation results | HF `physical-ai26-toy-blocks/toy-blocks-ella-eval` (private) @ `d0c0104cda72` (the state after the run): `LATEST_CODE_EVAL/` (per-model `rollout.jsonl`, `console.log`, `result.json`, `damping.json`, `probe.json`, `config.json`; R68 screenshots; the analysis files; `run.log`) |
| Code | HCIS-Lab/physical-ai26-course-project @ `60e3e6ec4c34`, unchanged; pinned sha256: `scripts/rollout.py` `0179bb5a0c15…`, `eval/toy_blocks_collection_eval.py` `e14a0997c2c7…` |
| Scripts | [`e2/latest_code_eval/`](../../e2/latest_code_eval/), byte-identical to HF @ `1bb8a66b3a67`: `latest_tools.py` (`5adea4210b6f…`), `latest_probe.py` (`005c9c73cedb…`), `run_latest_code_eval.sh` (`bf5bc1b433e2…`) |
| Models | R68 `toy-blocks-act-r68-preclose-dagger10-kd2-ft5k-20261223` @ `76fcf8fff9c2` (weight sha256 `9afa5aac3820…`); R64 FT5K `toy-blocks-act-r64-r59-firstgrasp-regrasp-kd-ft5k-20261220` @ `e89fc313bc87` (`58130242ffed…`); both private |
| Old-code seed-42 starts (comparison only) | R68 model repo `evaluation/official48/rollout.jsonl` @ `4fe2c57b74cd` (sha256 `8e1a4cf1e25c…`) |

Settings: official evaluation file, seed 42, 50 episodes, 4 environments, 60 s, 60 Hz, `--policy_action_horizon 1`,
`temporal_ensemble_coeff 0.01` (chunk 120, one decoder layer). One process per model. The launcher
[`latest_probe.py`](../../e2/latest_code_eval/latest_probe.py) runs the official `scripts/rollout.py` unchanged and only
reads: the PhysX joint damping before and after every reset, the policy's horizon settings, and camera frames for the
screenshots.

## How to reproduce
```bash
# 1. results and scripts
hf download physical-ai26-toy-blocks/toy-blocks-ella-eval --repo-type dataset --revision d0c0104cda7214fa79aaf2a92ce074b64b67904f \
    --include 'LATEST_CODE_EVAL/*' 'e2/latest_code_eval/*' --local-dir outputs/latest
hf download physical-ai26-toy-blocks/toy-blocks-act-r68-preclose-dagger10-kd2-ft5k-20261223 evaluation/official48/rollout.jsonl \
    --revision 4fe2c57b74cdb7a88c84e4fadac48f5fa65330ed --local-dir outputs/latest/old
# 2. recompute (standard library only), as the runner does; L=outputs/latest/LATEST_CODE_EVAL, T=e2/latest_code_eval/latest_tools.py
python3 -I $T check-run --name R68 --jsonl $L/R68/rollout.jsonl --console $L/R68/console.log \
    --eval-sha256 e14a0997c2c786ecbf1511824ad2f3ed17d164f7793d1e38441e28088ddb0813 --out R68-result.json \
    --repo physical-ai26-toy-blocks/toy-blocks-act-r68-preclose-dagger10-kd2-ft5k-20261223 \
    --rev 76fcf8fff9c2341b44456f7afb4fec72d4e6ac38 --weight-sha256 9afa5aac3820e9d364383ea8d58903ef4e3f4986ea8b75a0a0385fca9be7cf36
python3 -I $T damping --name R68 --console $L/R68/console.log --out damp/R68-damping.json
#    the same two for R64 (repo ...-r64-r59-firstgrasp-regrasp-kd-ft5k-20261220, rev e89fc313..., weight 58130242...)
python3 -I $T starts --a $L/R68/rollout.jsonl --b $L/R64/rollout.jsonl --name-a R68 --name-b R64 --out ana/starts.json
python3 -I $T old-starts --new $L/R68/rollout.jsonl --old outputs/latest/old/evaluation/official48/rollout.jsonl \
    --new-label "R68 @ 60e3e6e, seed 42" \
    --old-label "R68 old code, seed 42 (R68 model repo evaluation/official48/rollout.jsonl @ 4fe2c57b)" --out ana/old_vs_new_starts.json
python3 -I $T analyze --runs R68=$L/R68/rollout.jsonl R64=$L/R64/rollout.jsonl --new R68 --control R64 \
    --starts ana/starts.json --out-dir ana --damping-dir damp --old-starts ana/old_vs_new_starts.json
```
To rerun the evaluation itself, see [`e2/latest_code_eval/README.md`](../../e2/latest_code_eval/README.md) (one command
on the VM; about 90 minutes with an installed environment).

## Outputs
| file | content |
| --- | --- |
| `REPORT.md` | the VM's report (identical to the recompute): results, starts, paired table, damping |
| `R68/result.json`, `R64/result.json` | per model: successes, Wilson 95% interval, settings, model revision and weight sha256 |
| `episodes.csv` | one row per episode (50): both models' status, whether the starts are identical, instruction, block positions, lighting |
| `screenshots/` | R68 episode 0 (succeeded), front and wrist camera: grasp, transport, all three blocks in the box (6 frames) |
| on HF only | `rollout.jsonl`, `console.log`, `damping.json`, `probe.json`, `config.json` per model; `paired.json`, `starts.json`, `old_vs_new_starts.json`; the frames of R68 episodes 1 and 2; `run.log` |

## Results

### Recompute
- All derived files on HF are byte-identical to the local recompute: both `result.json` and `damping.json`, and
  `starts.json`, `old_vs_new_starts.json`, `paired.json`, `episodes.csv`, `REPORT.md`.
- A separate calculation straight from the two JSONLs, without `latest_tools.py`, gives the same counts, b, c,
  p and intervals.

### Success (three blocks in the box)
| model | success | Wilson 95% | failed episodes |
| --- | ---: | --- | --- |
| R68 | 43/50 (86.0%) | 73.8%–93.0% | 3, 5, 18, 25, 35, 36, 44 |
| R64 FT5K | 44/50 (88.0%) | 76.2%–94.4% | 3, 5, 14, 18, 25, 44 |

### Paired (the same 50 scenes)
- Starts: 50/50 identical (block positions, lighting and instruction are exactly equal).
- Both succeeded 42; only R68 succeeded b = 1 (episode 14); only R64 FT5K succeeded c = 2 (episodes 35, 36); both
  failed 5.
- Exact McNemar p = 1.0.

### Checks during the run
- PhysX joint damping: 10 on all 9 joints in all 4 environments, in all 26 readings per model (after every reset,
  before every later reset, after the first auto-reset). `FRANKA_JOINT_DAMPING` = 10, `num_rerenders_on_reset` = 5.
- Policy as loaded: chunk 120, n_action_steps 1, temporal_ensemble_coeff 0.01 (both models).
- Old vs new scenes: 0 of the 50 new seed-42 starts equal one of the 48 old-code seed-42 starts (nearest block
  difference: min 10.5 mm, median 16.6 mm), as expected from the new seed mapping.

### Context: the results known before this run (old code; not paired, not comparable scene by scene)
| model | old code (48 episodes) | latest code (50 episodes) |
| --- | --- | --- |
| R68 | official seed 42: 48/48 (92.6%–100%); seed 20261223: 47/48 (89.1%–99.6%); NORMAL_PAIRED: 44/48 (80.4%–96.7%) | 43/50 (73.8%–93.0%) |
| R64 FT5K | official seed 42: 44/48 (80.4%–96.7%) and 46/48 (86.0%–98.8%); seed 20261223: 41/48 (72.8%–92.8%); NORMAL_PAIRED: 46/48 (86.0%–98.8%) | 44/50 (76.2%–94.4%) |

### Screenshots (R68, episode 0)
Instruction: "pick up the bridge, the cylinder and the triangle and place them into the storage box." The episode
succeeded at 39.1 s.

| moment | front | wrist |
| --- | --- | --- |
| grasp (7.0 s; the green bridge 53 mm above its start, gripper closed) | ![grasp, front](screenshots/R68-ep00-1-grasp-front.jpg) | ![grasp, wrist](screenshots/R68-ep00-1-grasp-wrist.jpg) |
| transport (9.5 s; the green bridge halfway to the box, 122 mm up) | ![transport, front](screenshots/R68-ep00-2-transport-front.jpg) | ![transport, wrist](screenshots/R68-ep00-2-transport-wrist.jpg) |
| three in the box (39.1 s; the last frame before the success step) | ![three in the box, front](screenshots/R68-ep00-3-three-in-box-front.jpg) | ![three in the box, wrist](screenshots/R68-ep00-3-three-in-box-wrist.jpg) |

The moments are chosen from the probe's state samples (every 0.25 s):
- grasp: the first sample with a block at least 30 mm above its start while the gripper command is "close";
- transport: that block still held, closest to halfway to the box;
- three in the box: the last frame before success.

## Conclusion
- **With the latest code, R68 and R64 FT5K cannot be told apart:** 43/50 vs 44/50 on the same 50 scenes, b = 1,
  c = 2, p = 1.0. Five scenes fail for both models.
- **Compared with the old code:**
  - R68's 43/50 is lower than its old seed-42 48/48. The intervals barely overlap (73.8%–93.0% vs 92.6%–100%).
  - It is in line with R68's old NORMAL_PAIRED 44/48.
  - The code, the scenes and the episode count all differ, so the difference cannot be attributed to the code change.
- **Submission:** R68 remains the submitted model. As written before the run, whether this result counts as "clearly
  lower" is for the two team members to decide; no threshold was fixed in advance.

## Limitations
- **One run per model:** GPU runs are not bit-reproducible. Earlier, the same weights run twice disagreed on 2/84
  matched starts (14 `2026-12-21_verify-final`). With 50 episodes the intervals are about ±10 percentage points.
- **Launcher:** the scored episodes come from the official `scripts/rollout.py` loaded by a read-only launcher, not from
  `python scripts/rollout.py` directly. The launcher only reads (damping, policy settings, frames), and both models used it.
- **Screenshots:** frames were kept for the first three successful R68 episodes (0, 1, 2) only. They illustrate a
  success, not the failures.
- **Not the course's grading run:** the course may grade on other hardware or with another seed.

## Related
- [`../2026-12-23_r68-final-check/`](../2026-12-23_r68-final-check/): R68 vs R64 FT5K under the old code (NORMAL_PAIRED, YAW25_HARD)
- [`../2026-12-21_verify-final/`](../2026-12-21_verify-final/): old-code seed-42 checks of R64 FT5K, and the rerun variation
- [`../../e2/latest_code_eval/`](../../e2/latest_code_eval/): the runner, the launcher, the tools, and the changes c167fd0..60e3e6e
