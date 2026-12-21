# VERIFY_FINAL: seed-42 check of R53 / R64, and R42 vs E2t2 on Cloud's 48 fixed scenes

Date: 2026-12-21. Status: written and dry-run locally; **not yet run on the VM**.
Judgment rules: [`PREREGISTRATION.md`](PREREGISTRATION.md), uploaded to HF `VERIFY_FINAL/PREREGISTRATION.md`
before the first rollout and checked byte-identical before every group and before the analysis.

## What is run
| Group | Model | Scenes | Question |
| --- | --- | --- | --- |
| V1-R53 | R53 50K (decoder 1) | official seed 42, 48 episodes (as 2d) | Does R53's reported 44/48 hold on seed 42? |
| V1-R64 | R64 FT5K (decoder 1) | official seed 42, 48 episodes | Does R64's reported 45/48 hold on seed 42? |
| V2-R42 | R42 50K (decoder 2) | Cloud's 48 fixed scenes | Paired baseline |
| V2-E2t2 | E2t2 50K (decoder 2) | Cloud's 48 fixed scenes | Do the t2 recovery demonstrations help, scene by scene? |
| V2-R53 | R53 50K | Cloud's 48 fixed scenes | Only if V2-R42's starts do not all match Cloud's record |

Every evaluation uses one action per step (`n_action_steps` 1, `--policy_action_horizon 1`), temporal ensembling
0.01, 4 envs, 60 s, and the official eval file (main's version, sha256 `e14a0997c2c7…`).

## How Cloud's fixed scenes are reproduced
Sources: `toy-blocks-r53-decoder1-training-step-sweep-48-20261220` (README, `R53_STEP_SWEEP_RESULTS_ZH.md`,
`by-scene.csv`, `steps.txt`, `scope.txt`) and R53's model repo (`evaluation-48.jsonl`, `evaluation-summary.json`).
- **Seeds** 532901–532912 (`by-scene.csv`, `evaluation-48.jsonl`).
- **4 environments, 1 round per seed**: slots 0–3 per seed, 12 × 4 = 48.
- **Starts and lighting are recorded per scene** in R53's `evaluation-48.jsonl` (`batch`, `seed`, `episode` = slot,
  three block xyz, light intensity and color temperature, outcome). `by-scene.csv` maps `batch-BB-K` to seed and
  slot, with outcomes only. Its 50K column agrees with `evaluation-48.jsonl` on all 48 scenes.
- **The command is not recorded** in either repo. The procedure used here: one fresh `rollout_four_recorded.py`
  process per seed with `--seed S --num_envs 4 --eval_rounds 4`. Basis:
  - In all 11 earlier seed-42 runs, episodes 0–3 (the first round) have identical starts, whatever the model.
    Later rounds drift.
  - Cloud's R64 scripts (`eval/public12-ft5k/run.sh`, `eval/public48-ft5k/eval.sh`) use the same rollout flags.
- **The procedure checks itself**: after V2-R42, its 48 starts are compared with Cloud's record. If all match,
  V2-R53 is skipped; otherwise R53 is run as an anchor and compared with `by-scene.csv` scene by scene.
  Either way, V2's R42-vs-E2t2 pairing is between our own two runs, on the same seeds and slots.

## Run on the VM
Paste into a tmux session on the GlowsAI VM (Isaac Sim 5.1 image). The 2026-12-21 run was on an **NVIDIA GeForce RTX 4090** (24 GB), as `nvidia-smi` in `verify_final.log` and each group's rollout log shows; earlier versions of this README said L40S. The token is read with `read -s` and not shown.
The script's sha256 is checked before it runs:
```bash
conda deactivate 2>/dev/null; conda deactivate 2>/dev/null; read -rsp "HF token: " HF_TOKEN && echo && export HF_TOKEN && curl -fsSL -H "Authorization: Bearer $HF_TOKEN" -o ~/run_verify_final.sh https://huggingface.co/datasets/physical-ai26-toy-blocks/toy-blocks-ella-eval/resolve/main/e2/verify_final/run_verify_final.sh && echo "d765356e24e97f4f99e1d56e7242c14ead7e051daad91555efb7a4796ead533f  $HOME/run_verify_final.sh" | sha256sum -c - && bash ~/run_verify_final.sh
```
- **Log**: `/home/glows/verify_final.log`, uploaded to `toy-blocks-ella-eval/verify_final.log` after every step and group.
- **Markers**: `STEP_DONE:1`…`11`, `EVAL_DONE:<name>` per group, `ALL_DONE`; on failure `FAILED:<n> <reason>`.
  `EVAL_POLICY_CONFIG <name>` is printed before each group and `EVAL_POLICY_CONFIG_USED <name>` after each rollout
  process. Any mismatch stops the run.
- **Resume**: paste the same line again. Finished groups and finished seeds are kept. An interrupted seed is rerun
  once as a technical rerun, and the rerun is written to the log.
- **Disk**: about 15 GB.

| Step | What |
| --- | --- |
| 1–3 | User, GPU busy check, conda check; HF token and read checks; reuse or clone Cloud's branch, `make install-sim` only if `.venv-sim` is not ready |
| 4 | Tools and preregistration from HF `e2/verify_final/` (sha256 pinned in the script); eval file and rollout checks; Cloud's record (pinned revisions); **preregistration upload** |
| 5 | Four models at pinned revisions (Hub sha256; E2t2 also against `SHA256SUMS`, R64 against `checkpoint-meta.json`); config set to 1 / 0.01; loaded like the rollout does (weights + processors) |
| 6–7 | V1-R53, V1-R64 |
| 8 | V2-R42 (12 processes) + starts check against Cloud's record → `VERIFY_FINAL/starts_check.json` |
| 9 | V2-E2t2 (12 processes) |
| 10 | V2-R53, only if step 8 found a mismatch |
| 11 | `eval-videos/VIDEOS_UPLOADED_VERIFY_FINAL`, analysis → `VERIFY_FINAL/REPORT.md`, `VERIFY_FINAL/verify_final_result.json` → `ALL_DONE` |

Per group on HF `toy-blocks-ella-eval`:
- `VERIFY_FINAL/<name>.jsonl` and `<name>.log`
- `VERIFY_FINAL/<name>-diag/`: block positions, gripper CSV, lift-only stage table
- `eval-videos/<name>-diag/`: videos, images, json

Names: `V1-R53-50k-seed42-48`, `V1-R64-ft5k-seed42-48`, `V2-R42-50k-fixed48`, `V2-E2t2-50k-fixed48`, `V2-R53-50k-fixed48`.

**Time**: about 5–6 h when V2-R53 is skipped, about 7–8 h when it runs.
- One 48-episode process (V1) took 48–61 min in earlier runs.
- A fixed-scene group is 12 processes of about 8 min each: about 3 min of Isaac Sim startup plus a 4–5 min round.
  That is about 1.5–1.8 h per group.
- Uploads and analysis add about 5 min per group.

## Environment notes
- Clone, checkout and `.venv-sim` work as in `e2t2/run_t2_train_eval.sh`.
- No `store.py` step is needed here (no new data). The E2t2 lesson is applied to every helper environment
  (`hf`, upload scripts, gripper analysis, Hub tools): they run without `VIRTUAL_ENV`, `PYTHONPATH` and
  `PYTHONHOME`, with `.venv-sim/bin` off `PATH`, in `uv run --isolated`. This way they cannot pick up
  `.venv-sim`'s pinned packages.
- R64 FT5K loads like the others. Its files are the usual six (`config.json`, `model.safetensors`, pre/post
  processor json + normalizer/unnormalizer safetensors) plus `checkpoint-meta.json`.
  - Its config already has 1 decoder layer, `n_action_steps` 1 and TE 0.01.
  - `pretrained_backbone_weights` is null: the backbone comes from `model.safetensors`, nothing is downloaded.
  - `model.safetensors` matches `weight_sha256` in `checkpoint-meta.json`.
  - Its normalizer stats are byte-identical to R53's and R42's.

## Files
| File | Purpose |
| --- | --- |
| `run_verify_final.sh` | VM script (also the DRY_RUN entry point) |
| `verify_final_tools.py` | Model download and checks, config, load check, JSONL checks, merge of the 12 seed runs, lift-only table, starts check, preregistration, analysis |
| `PREREGISTRATION.md` | Judgment rules, fixed before the evaluations |

## DRY_RUN (local, 2026-12-21)
`DRY_RUN=1 bash e2/verify_final/run_verify_final.sh`: exit 0, `STEP_DONE:1`…`11`, `EVAL_DONE` for all five
groups, `ALL_DONE`.

**What actually ran:**
- HF reads with the local token.
- Download and sha256 checks of all four models.
- Config rewrite (E2t2: 30 / null → 1 / 0.01).
- `EVAL_POLICY_CONFIG` load check of all four models with their processors.
- Cloud's record check: by-scene.csv agrees with evaluation-48.jsonl on 48/48.
- Post-processing and analysis on earlier results:
  - E2d stood in for V1 and V2-R42, E2t2 for V2-E2t2, each split into 12 × 4 episodes and merged back.
  - The `EVAL_POLICY_CONFIG_USED` check ran on their console logs.
  - Lift-only tables were produced.
  - Starts check: 0/48 for E2d against Cloud, which exercised the V2-R53 branch. Cloud's record against itself
    gave 48/48, the skip branch.
  - In the analysis, E2d and E2t2 paired on only 12 scenes, so the "fewer than 40 paired scenes" rule gave
    "inconclusive".

**Printed only, not run:** Isaac Sim rollouts, the gripper analysis (it needs the wrist videos), and every upload.
