# 11 · E2t2: R42 setup + 16 t2 recovery demos, trained from scratch to 50K and evaluated

## Purpose
[`../results/2026-12-19_failure-data-gap/`](../results/2026-12-19_failure-data-gap/) concluded that the gap is in "behaviour after a missed grasp", which supports recovery demos. This experiment tests that directly:
- Use Cloud's R42 training setup without changing a single parameter, add only the 16 t2 episodes to the training data, and train from scratch to 50K.
- Use the official evaluation (seed 42, 48 episodes) to see whether the 7 starts that failed in both R42 runs improve.

## Date, status
- Date: 2026-12-19
- Status: **run completed on the VM (2026-12-19)**. Result: 37/48; per the preregistration, judged **insufficient evidence** (the new evaluation reproduced only 8 of the 42 R42 reference starts, and only 1 of the 7 that failed in both runs). The analysis is in HF `toy-blocks-ella-eval/E2t2/README.md`. The first run failed at step 6 (store.py picked up pyparsing 3.0.9 from `.venv-sim`); after isolating store.py's environment the rerun completed. The description below is kept as written before the run, together with the local DRY_RUN results.
- Interpretation rules: [`PREREGISTRATION.md`](PREREGISTRATION.md) (English translation; the original, in Chinese, was uploaded on 2026-12-19 to `E2t2/PREREGISTRATION.md` on HF, sha256 `a95ab8cc2ceb…`, commit `81a118be`). Step 4 (before training) and step 10 (before evaluation) of the VM script both check it; it must be byte-identical, otherwise the script stops.

## R42 settings copied (source: `toy-blocks-r42-reproduction-evidence/03-training`)
Checked item by item against the known settings provided: **all consistent, no mismatches**.

| item | R42 (03-training) | E2t2 |
| --- | --- | --- |
| decoder layers | 2 (asserted in `train_r42.py`) | same (assertion kept) |
| chunk_size | 120 (`n_action_steps` 30 during training) | same |
| batch, seed, steps | 16, 42, 10K + resumed to 50K | same |
| learning rate | main model 1e-4, ResNet18 backbone 1e-5 | same |
| ResNet18 weights | `ResNet18_Weights.IMAGENET1K_V1` (`resnet18-f37072fd.pth`) | same; sha256 checked after download |
| resume | AdamW state and RNG restored from 10K (`--resume=true`, `load_training_state`; asserts the learning rate is unchanged) | same |
| other | encoder 4 layers, VAE encoder 4 layers, dim 512, 8 heads, FFN 3200, KL 10, dropout 0.1, weight decay 1e-4, grad clip 10, no scheduler, no image augmentation, 4 workers, pyav, 56,997,384 trainable parameters | same (assertions kept) |
| save frequency | every 2K in the first stage, every 5K in the second | same; 10K, 20K and 50K uploaded |
| run environment variables | `HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, `WANDB_MODE=disabled`, `PYTHONUNBUFFERED=1`, `OMP_NUM_THREADS=4` | same |

The training commands are copied verbatim from `run_r42.sh` and `run_extend_50k.sh`; only the data path, output path and job name are changed. The three Python scripts differ from the R42 originals only in:
- the number of full demos, changed from 86 to 102
- a switch `E2T2_SMOKE` for a small local test, which is not set on the VM

(see the DRY_RUN section below for the `diff -u` result)

**What could not be copied exactly**:
1. **Python environment.** R42 used `$HOME/isaacsim/python.sh` plus an unpublished `pydeps` (the script comment says "audited new Transformers"), so the exact package versions cannot be known. E2t2 uses the `.venv-sim` from Cloud's branch.
   - lerobot is 0.4.4, which the script checks. Every field of R42's `train_config.json` matches 0.4.4 exactly, so the lerobot version should be the same.
   - torch/transformers versions may differ, so the numbers will not be bit-identical.
2. **GPU non-determinism**: even with an identical environment, training results are not bit-identical.
3. **`sha256sum -c r42-code.sha256` in `run_r42.sh`** (the file is not published) is replaced by E2t2's own code hash check. The section of `run_extend_50k.sh` that waits for other collection processes to finish (specific to the R42 machine) is replaced by a GPU-busy check.
4. **Normalisation statistics**: t2 consists of complete demos and, following 03-training, is merged with the 86 episodes via `aggregate_datasets`, so the statistics are computed from 102 episodes. This is an unavoidable consequence of adding data. The DRY_RUN measured the effect as small:
   - finger joint means 0.0273/0.0277 → 0.0273/0.0276
   - gripper action mean −0.0060 → −0.0088; standard deviations unchanged

## Merging the data
Exactly as in `prepare_r42.py`:
- **Full demos** are merged with LeRobot `aggregate_datasets`, in the order merged-62, light24 (as in R42), then t2 trial, t2 part1.
- **The three R40 segments** are, as in R42, not merged into the dataset but read by the training wrapper `Combined`.

| part | episodes | frames |
| --- | ---: | ---: |
| merged-62 | 62 | 158,750 |
| lighting-supplement-24 | 24 | 61,800 |
| t2 trial + part1 | 1 + 15 | 2,520 + 37,800 |
| R40 three segments | 3 segments | 674 |
| **total** | | **261,544 = 221,224 + 40,320** ✔ |

Any failed check writes `FAILED:<n>` and stops:
- merged-62 and light24 on HF are identical to the sha256 list of 03-training (20/20 files).
- t2's features (including video info) are identical to merged-62's.
- Each dataset's episode count, frame count, frame_index contiguity and finite values are as expected.
- t2's first frame has finger opening 0.2 mm and its first action is open; the training pipeline has no gripper-sequence check or filter, and R42's `drop_n_last_frames` assertion stays absent. After merging, `prepare_r42_t2.py` reads t2's first frame from the merged data and confirms it is still closed.
- The sha256 of the 4 files of each of the three R40 segments match `expert_manifest.json`.

## How to run
Paste this line inside tmux on a GlowsAI L40S (Isaac Sim 5.1 image). The token is entered with `read -s` and not shown:
```bash
conda deactivate 2>/dev/null; conda deactivate 2>/dev/null; read -rsp "HF token: " HF_TOKEN && export HF_TOKEN && curl -fsSL -H "Authorization: Bearer $HF_TOKEN" -o ~/run_t2_train_eval.sh https://huggingface.co/datasets/physical-ai26-toy-blocks/toy-blocks-ella-eval/resolve/main/e2t2/run_t2_train_eval.sh && bash ~/run_t2_train_eval.sh
```
- **After an interruption**: paste the same line again. Finished parts are reused (merged data, 10K, 50K, JSONL). An interrupted training stage is moved aside and rerun from the start of that stage (the first stage from scratch, the second from 10K), to keep the same "restore at 10K and resume" path as R42.
- **Log**: `/home/glows/t2_train_eval.log`, uploaded to `toy-blocks-ella-eval/t2_train_eval.log` after every step (every 20 minutes during training).
- **Markers**: `STEP_DONE:1`…`12`, `TRAIN_DONE` (after step 8), `EVAL_DONE` (after step 11), `ALL_DONE`; on failure `FAILED:<n> <reason>`.
- **Disk**: about 30 GB needed (sources 1.9 GB, merged 1.9 GB, 13 checkpoints about 9 GB).
- **Time**: there is no R42 record of training time to go by; evaluation takes about 1.5–2 hours.

| step | what happens |
| --- | --- |
| 1–3 | user, GPU-busy and conda checks; HF token and permissions; reuse or clone Cloud's branch, `make install-sim` if needed |
| 4 | fetch the scripts from HF `e2t2/`; store.py and specs taken from commit `b87be77` (the same as verification-62); **upload the preregistration** |
| 5 | download the sources (pinned revisions, Hub hash checked file by file) and the three R40 segments; pre-merge checks |
| 6 | merge → integrity checks + store.py ingest/verify → private dataset `toy-blocks-r42data-plus-t2recovery16-20261219` (including the three R40 segments and the store.py report), sha256 checked file by file |
| 7–8 | train 0→10K, 10K→50K → `TRAIN_DONE` |
| 9 | 10K/20K/50K (`pretrained_model` + `training_state`), `SHA256SUMS`, model card → private model repo `toy-blocks-act-decoder2-r42data-t2recovery16-50k-20261219`, sha256 checked file by file |
| 10 | check the preregistration; set the 50K checkpoint to TE 0.01 and 1 action per step; decoder layer check; `rollout_four_recorded.py` (seed 42, 4 envs, 48 episodes, 60 s, `--toy_blocks_diagnostics_dir`); upload the JSONL, block-positions, gripper csv and stage analysis |
| 11 | videos → `eval-videos/E2t2-r42data-t2recovery16-50k-TE001-48-diag/`, marker `eval-videos/VIDEOS_UPLOADED_E2T2` → `EVAL_DONE` |
| 12 | pair with the two R42 runs (Cloud `01-public48`, Ella `E2d`) by three-colour coordinates + lighting; compute the three metrics and apply the interpretation rules → `E2t2/README.md`, `E2t2/e2t2_result.json` → `ALL_DONE` |

## Files
| file | description |
| --- | --- |
| `run_t2_train_eval.sh` | the one-shot VM script (also the DRY_RUN entry point) |
| `prepare_r42_t2.py` | R42's `prepare_r42.py` + the two t2 sources |
| `train_r42_t2.py`, `resume_r42_t2_10k_to50k.py` | R42's `train_r42.py`, `resume_depth2_10k_to50k.py`, with only the episode count changed |
| `e2t2_tools.py` | download and hash checks, pre-merge checks, integrity checks, upload with sha256 checks, model card, preregistration, analysis and README generation |
| `PREREGISTRATION.md` | the preregistration (English translation of the original on HF) |
| `r42_reference_starts.json` | not included: coordinates and lighting of the 7 + 35 reference starts, taken from the R42 evaluation runs; private HF dataset `physical-ai26-toy-blocks/toy-blocks-ella-eval`, file `E2t2/r42_reference_starts.json`, revision `81a118be2031782749ebde3f8a0b29ee901607e4`. If `--starts` points to a missing file, `e2t2_tools.py prereg` and `analyze` stop with an error that says where to get it |

## DRY_RUN results (local, 2026-12-19)
`DRY_RUN=1 bash e2t2/run_t2_train_eval.sh`: exit 0, `STEP_DONE:1`…`12`, `TRAIN_DONE`, `EVAL_DONE`, `ALL_DONE`.

**Actually executed**:
- **HF reads**: with the local token, read-only, no uploads.
- **Pre-merge checks**: with the meta/data of the four sources and the Hub's video hashes; all passed.
- **Merge, integrity checks, store.py**: only with the 1 t2 trial episode (its 17 MB of video was downloaded).
- **Small CPU training test**: 0→2 steps, then restoring AdamW/RNG at step 2 and resuming to 4 steps. This actually ran R42's data audit, the 2-layer and parameter-count assertions, and the resume assertions.
- **Decoder layer check**: PASS.
- **Analysis self-test**: using the existing E2d results as the "new evaluation" gave primary metric 0/7, safety metric 35/35, recovery episodes 0, verdict "does not support", as expected (the 7 starts were picked from E2d in the first place).

**Only printed, not executed**:
- the Isaac Sim evaluation
- GPU training
- all uploads (preregistration, dataset, checkpoints, evaluation results, videos, log)

## Note on translated files
On 2026-12-23 the Chinese text of this experiment was translated to English. Rules, thresholds, numbers and code logic are unchanged. The versions that actually ran are on HF `physical-ai26-toy-blocks/toy-blocks-ella-eval`:
- `e2t2_tools.py`: its output strings (verdicts, the template of the auto-generated `E2t2/README.md`) were translated, and one function was added: `read_starts()` stops with a clear English error when `r42_reference_starts.json` is missing (the file is not in the GitHub repository). Apart from that function and its two calls, the syntax trees, string text aside, are identical. The version that ran on the VM, sha256 `683db7d8d398…`, is `e2t2/e2t2_tools.py` at commit `81a118be2031782749ebde3f8a0b29ee901607e4`; its sha256 is recorded 3 times in `t2_train_eval.log`.
- `PREREGISTRATION.md` is the English translation. The preregistered original (sha256 `a95ab8cc2ceb…`) is `E2t2/PREREGISTRATION.md` at the same commit; the evaluation script checked that original byte for byte.
- The raw VM outputs `E2t2/e2t2_result.json` (first uploaded in commit `13e9f91f608019b3f31a4a8395d89c9c0243f424`) and `t2_train_eval.log` were produced by the original `e2t2_tools.py`, with the verdict in Chinese; those original versions stay in the HF history. `E2t2/README.md` on HF is the English version of the auto-generated README.
- `run_t2_train_eval.sh` already ran and is unchanged. It fetches `e2t2_tools.py` and `PREREGISTRATION.md` from HF `e2t2/` and records their sha256 in the log, so once the English versions are on HF, a rerun would not reproduce the logged hashes.
