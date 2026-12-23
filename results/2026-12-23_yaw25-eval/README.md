# 18 · Paired ±25° yaw evaluation: R65 and R66 vs R64 FT5K (YAW-FG amendment 1)

## Purpose
Do the bounded-yaw first-grasp demos help? R65 (R64 FT5K data + 8 demos with block yaws up to ±25°) and R66 (+ 12
more mid-range demos) were each evaluated on the same 48 starts with block yaws within ±25°, paired with R64 FT5K
by scene. Rules, labels and the analysis were fixed before the run in
[`../../e2/yaw-firstgrasp-prereg/AMENDMENT-1.md`](../../e2/yaw-firstgrasp-prereg/AMENDMENT-1.md) (labels from
[`PREREGISTRATION.md`](../../e2/yaw-firstgrasp-prereg/PREREGISTRATION.md)). R65 vs R64 FT5K is the primary
comparison, R66 vs R64 FT5K the secondary one.

## Date, status
- Run: 2026-12-22 on the VM (an NVIDIA GeForce RTX 4090), with [`../../e2/yaw25_eval/run_yaw25_eval.sh`](../../e2/yaw25_eval/run_yaw25_eval.sh)
  (sha256 `7f71ca123a45…`). Steps 1–7 completed: 12 seeds × 4 environments = 48 scenes per model, no technical
  reruns, no dropped seeds, every checkpoint loaded with chunk 120, 1 action per step, temporal ensembling 0.01.
- **Step 8 (analysis) failed on the VM** before producing any result: `analyze_yaw_firstgrasp.py` imports
  `gripper_common`, which the script had not put on the Python path (`ModuleNotFoundError`). The preregistration and
  the amendment had just been checked byte-identical on HF.
- The analysis was then run locally on 2026-12-23 with the same pinned files and unchanged rules (below).
- Status: done. This is not the official leaderboard (`official_leaderboard: false`, `task_variant: bounded_yaw25`).

## Inputs
| item | source |
| --- | --- |
| Evaluation results | HF `physical-ai26-toy-blocks/toy-blocks-ella-eval` (private) @ `81eb55d69f` (the VM's last commit, "FAILED:8"), `YAW25_EVAL/`: 3 merged JSONLs, `*-diag/episode-NN/block-positions.json` and `lift.json`, `parts/` (per-seed JSONL and console logs), `starts.json`; log `yaw25_eval.log` |
| Analysis code | `e2/yaw25_eval/yaw25_tools.py` (sha256 `06b843f8767e…`), `e2/yaw-firstgrasp-prereg/analyze_yaw_firstgrasp.py` (`09762038f6bb…`), `e2/gripper_common.py` (`21f86cb17bcb…`, the version on HF that the VM scripts pin) |
| Rules | `e2/yaw-firstgrasp-prereg/PREREGISTRATION.md` (`211c5c311aff…`), `AMENDMENT-1.md` (`98cbbab0a348…`) |
| Overlap with the training demos | Cloud's private datasets `toy-blocks-yaw25-firstgrasp-8-20261222` (ds8, R65) and `toy-blocks-yaw25-midrange-firstgrasp-12-20261222` (ds12, R66), as measured in [`../2026-12-22_yaw25-verify/`](../2026-12-22_yaw25-verify/); per the amendment, the per-scene overlap output is not uploaded |

## How to reproduce
```bash
# 1. download YAW25_EVAL/ at the VM's last commit
hf download physical-ai26-toy-blocks/toy-blocks-ella-eval --repo-type dataset --revision 81eb55d69f \
    --include 'YAW25_EVAL/*' --local-dir outputs/yaw25
R=outputs/yaw25/YAW25_EVAL
# 2. starts check (identical to the VM's starts.json)
uv run --no-sync python -I e2/yaw25_eval/yaw25_tools.py starts --out outputs/yaw25/starts_local.json \
    --runs R64-FT5K=$R/Y25-R64-FT5K-yaw25-48.jsonl R65=$R/Y25-R65-yaw25-48.jsonl R66=$R/Y25-R66-yaw25-48.jsonl
# 3. overlap (needs the private training-scene list written by scripts/analysis/yaw25_verify.py)
T=results/2026-12-22_yaw25-verify/train_scenes.json
uv run --no-sync python -I e2/yaw25_eval/yaw25_tools.py overlap --jsonl $R/Y25-R65-yaw25-48.jsonl --train $T --datasets ds8 --out outputs/yaw25/overlap-R65-ds8.json
uv run --no-sync python -I e2/yaw25_eval/yaw25_tools.py overlap --jsonl $R/Y25-R66-yaw25-48.jsonl --train $T --datasets ds8 ds12 --out outputs/yaw25/overlap-R66-ds8+ds12.json
# 4. the amendment analysis; PYTHONPATH is the only difference from the VM's step 8
PYTHONPATH=e2 uv run --no-sync python -I e2/yaw25_eval/yaw25_tools.py analyze \
    --prereg-script e2/yaw-firstgrasp-prereg/analyze_yaw_firstgrasp.py --starts $R/starts.json \
    --runs R64-FT5K=$R/Y25-R64-FT5K-yaw25-48.jsonl:$R/Y25-R64-FT5K-yaw25-48-diag \
           R65=$R/Y25-R65-yaw25-48.jsonl:$R/Y25-R65-yaw25-48-diag R66=$R/Y25-R66-yaw25-48.jsonl:$R/Y25-R66-yaw25-48-diag \
    --overlap R65=outputs/yaw25/overlap-R65-ds8.json R66=outputs/yaw25/overlap-R66-ds8+ds12.json \
    --out results/2026-12-23_yaw25-eval/raw
# 5. tables and figure
uv run --no-sync python -I scripts/analysis/yaw25_eval_tables.py --result results/2026-12-23_yaw25-eval/raw/yaw25_result.json \
    --out results/2026-12-23_yaw25-eval
```
`python -I` ignores `PYTHONPATH`; with the project environment, run step 4 without `-I` or with
`.venv/bin/python -B`. Checks done on 2026-12-23: 48 episodes and 48 diagnostics folders per model; the local starts
check equals the VM's `starts.json`; the sustained-lift counts recomputed from `block-positions.json` equal the VM's
`lift.json` for all three models.

## Outputs
| file | content |
| --- | --- |
| `raw/REPORT.md`, `raw/yaw25_result.json` | the amendment analysis as written by `yaw25_tools.py analyze` (aggregates only) |
| `runs.csv` | per model: successes, Wilson 95% interval, sustained lift per colour, first block without a sustained lift |
| `comparisons.csv` | R65 and R66 vs R64 FT5K: paired 2 × 2 table, b, c, exact McNemar p, label |
| `green_yaw_bins.csv` | successes by green bridge yaw at the start, per model (descriptive) |
| `figures/green-yaw-bins.png` | the same as a figure |

Per-episode results stay on HF (private).

## Results
Starts: every pair of models had 48/48 identical starts (positions ≤ 0.1 mm, light ≤ 1.0, measured yaw ≤ 0.1°), so no
scene was excluded and every comparison has 48 pairs.

| model | successes | Wilson 95% | green sustained lift | blue | red |
| --- | ---: | --- | ---: | ---: | ---: |
| R64 FT5K (control) | 39/48 | 68.1–89.8% | 42/48 | 42/48 | 39/48 |
| R65 (primary) | 36/48 | 61.2–85.1% | 38/48 | 37/48 | 36/48 |
| R66 (secondary) | 40/48 | 70.4–91.3% | 43/48 | 40/48 | 41/48 |

| comparison | pairs | both succeeded | b (only new) | c (only control) | both failed | exact McNemar p | label |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **R65 vs R64 FT5K (primary)** | 48 | 35 | 1 | 4 | 8 | 0.375 | **directionally worse (not significant)** |
| R66 vs R64 FT5K (secondary) | 48 | 37 | 3 | 2 | 6 | 1.000 | no measurable effect |
| R66 vs R65 (descriptive) | 48 | 35 | 5 | 1 | 7 | 0.219 | — |

Labels (preregistered): exact McNemar p < 0.05 → improved / worse; |b − c| ≥ 3 with p ≥ 0.05 → directionally better /
worse (not significant); otherwise no measurable effect; at least 40 pairs.

**Sensitivity to near duplicates of training demos** (descriptive; D = max over blocks of xy / 5 mm and yaw
difference / 10°, near duplicate if D ≤ 1):
- No evaluation scene is a whole-scene near duplicate of a training demo (closest D 3.13 for ds8, 3.10 for ds8 + ds12).
- Without the green-only near duplicates the results do not change: R65 1 scene removed, 47 pairs, b = 1, c = 4,
  p = 0.375; R66 5 scenes removed, 43 pairs, b = 3, c = 2, p = 1.000.

**Sustained lift per colour, paired** (descriptive): R65 vs R64 FT5K, only new / only control: green 0 / 4, blue 0 / 5,
red 1 / 4. R66 vs R64 FT5K: green 2 / 1, blue 1 / 3, red 3 / 1.

**Success by green bridge yaw** (descriptive, every episode; the last bin includes +25°):

| green yaw (°) | R64 FT5K | R65 | R66 |
| --- | ---: | ---: | ---: |
| [−25, −15) | 10/13 | 7/13 | 10/13 |
| [−15, −5) | 11/11 | 11/11 | 11/11 |
| [−5, 5) | 7/7 | 7/7 | 7/7 |
| [5, 15) | 9/9 | 8/9 | 9/9 |
| [15, 25] | 2/8 | 3/8 | 3/8 |

![Success by green bridge yaw](figures/green-yaw-bins.png)

## Conclusion, limitations
- Adding the 8 bounded-yaw demos (R65) did not help on these 48 scenes: the primary comparison is directionally
  worse, not significant (b = 1, c = 4). Adding the 12 mid-range demos as well (R66) shows no measurable effect
  (b = 3, c = 2).
- Failures concentrate at large green yaws for every model: 3–6 failures of 13 in [−25°, −15°) and 5–6 of 8 in
  [15°, 25°], none in [−15°, 5°). Compared with R64 FT5K, R65 fails 3 more times in [−25°, −15°) and once more in
  [5°, 15°), and once less in [15°, 25°].
- One training seed per model, one evaluation of 48 scenes; with 5 or fewer discordant pairs the test can only detect
  large effects.
- The scenes and the models' training data are Cloud's; the evaluation, the starts check and the analysis are ours.
  The results are not pooled with Cloud's seed-42 ±25° runs or with official-benchmark results.
- The analysis ran locally, not on the VM. The rules and the pinned files are the same; only `PYTHONPATH` differs.

## Related
- [`../2026-12-22_yaw25-verify/`](../2026-12-22_yaw25-verify/): verification of the ds8 and ds12 demos used by R65 and R66
- [`../2026-12-22_yaw72-verify/`](../2026-12-22_yaw72-verify/), [`../2026-12-22_yaw-official192/`](../2026-12-22_yaw-official192/): the earlier yaw data and the scratch-182 official run
- [`../../e2/yaw25_eval/`](../../e2/yaw25_eval/): the VM script and tools; [`../../e2/yaw-firstgrasp-prereg/`](../../e2/yaw-firstgrasp-prereg/): the rules
- Index: [`../README.md`](../README.md)
