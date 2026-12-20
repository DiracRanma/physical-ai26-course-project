# E1 Evaluation Summary (2026-12-17)

Owner: Ella (data verification & improvement)
Training data: `toy-blocks-merged-62-20261212` (62 episodes)
Rollout logs: HF dataset `mimimaomao11/toy-blocks-ella-eval` → `outputs/rollout/ella-eval/`
Spec: `my_specs/object_pose.ttl`, `my_specs/image_augmentation.ttl`
All numbers computed by script: `scripts/store.py compare`, `scripts/analysis/factor_success.py`, `scripts/analysis/eval_summary_stats.py`; covariate check: `scripts/analysis/covariate_check.py`, `scripts/analysis/covariate_push.py` (`results/2026-12-18_covariate-check/`)

---

## 1. Setup and success rate

Each run: 48 episodes, seed 42, `Public-ToyBlocksCollection-Eval-v0`, 60 s episodes, 4 envs.

| Run | Checkpoint | Setting | Eval file | Success | Rate | Wilson 95% CI |
| --- | --- | --- | --- | --- | --- | --- |
| E1 | `checkpoints/A10k` | action chunks (horizon 30) | `toy_blocks_collection_eval.py` | 1/48 | 2.1% | 0.4–10.9% |
| E1b | `checkpoints/A10k-te` | temporal ensemble (coeff 0.01, n_action_steps 1) | `toy_blocks_collection_eval.py` | 9/48 | 18.8% | 10.2–31.9% |
| E1c | `checkpoints/A10k-te` | TE + lighting limited to training range | `toy_blocks_eval_lightID.py` | 10/48 | 20.8% | 11.7–34.3% |
| E1d | `checkpoints/A50k-te` | A50K + TE | `toy_blocks_collection_eval.py` | 14/48 | 29.2% | 18.2–43.2% |

Actual lighting in E1c: intensity 4511–5496, 5302–5895 K (other runs: 2562–7980, 3014–6473 K).

Pairwise comparison (two-sided Fisher exact):

| Comparison | Success | p |
| --- | --- | --- |
| E1 vs E1b (temporal ensemble) | 1/48 vs 9/48 | **0.015** |
| E1b vs E1c (lighting in range) | 9/48 vs 10/48 | 1.00 |
| E1b vs E1d (A10K → A50K) | 9/48 vs 14/48 | 0.34 |

---

## 2. Coverage check (`store.py compare`)

Numbers quoted from `results/2026-12-17_eval-E1-E1d/compare/compare-<run>.txt`.

| Run | object_pose covered | success in | outside | lighting covered | success in | success outside |
| --- | --- | --- | --- | --- | --- | --- |
| E1 | 48/48 (100%) | 1/48 | 0/0 | 6/48 (12%) | 0/6 | 1/42 |
| E1b | 48/48 (100%) | 9/48 | 0/0 | 6/48 (12%) | 0/6 | 9/42 |
| E1c | 48/48 (100%) | 10/48 | 0/0 | 46/48 (96%) | 10/46 | 0/2 |
| E1d | 48/48 (100%) | 14/48 | 0/0 | 6/48 (12%) | 1/6 | 13/42 |

- Object pose: all 9/9 cells have ≥3 training episodes for each block; every rollout is covered.
- Lighting: training data covers only 1 of 9 lighting cells (intensity 4333–6167, 5333–6500 K), so only 6/48 runs of E1/E1b/E1d are covered. Covered runs did not do better (E1b 0/6 vs 9/42; E1d 1/6 vs 13/42). In E1b, 3 of these 6 runs fall in the high band, where success is lowest, so part of E1b's 0/6 is explained by position; within the favourable low band, covered runs succeed 1/4 and uncovered runs 13/22 (E1b+E1d). The sample is too small to conclude, but there is no sign that covered runs do better.
- In E1c, 2 runs had a colour temperature below 5333 K, a cell without training data, hence 46/48 rather than 48/48.

---

## 3. Factor analysis (`factor_success.py`)

Full output: `results/2026-12-17_eval-E1-E1d/factor-analysis/summary.txt` (E1b + E1d), `results/2026-12-17_eval-E1-E1d/factor-analysis-E1c/summary.txt`.

### Green block dy −30…−10 mm vs the rest

dy is the offset from the nominal position (3.45, 0.82).

| Run | dy −30…−10 mm | rest | Fisher p |
| --- | --- | --- | --- |
| E1b | 6/13 (46%) | 3/35 (9%) | **0.0073** |
| E1d | 8/13 (62%) | 6/35 (17%) | **0.0048** |
| E1b + E1d pooled | 14/26 (54%) | 9/70 (13%) | **0.0001** |
| E1c (separate) | 10/19 (53%) | 0/29 (0%) | **1.4×10⁻⁵** |
| E1 (reference) | 1/17 | 0/31 | 0.35 |

- The effect is significant in E1b, E1d and E1c **separately**, so it is unlikely to be a multiple-comparison artefact. All 10 successes in E1c are in this band.
- No effect repeats across runs for green dx or for the blue and red blocks (E1b red dx +10…+30 p=0.018, but E1d p=0.52, so it does not repeat).

### Lighting has no consistent effect

- For E1b and E1d separately, every intensity and colour-temperature bin has Fisher p ≥ 0.09.
- Pooled, 5333–6500 K gives p=0.047 (4/34 vs 19/62), but neither run shows it alone (E1b 0.46, E1d 0.095). That bin is the training colour range, so the direction is the opposite of "lack of coverage causes failure".
- Pooled success for lighting covered by training data is 1/12, and 22/84 for lighting not covered.

---

## 4. Conclusions

**(a) Temporal ensembling is the main improvement.**
A10K goes from 1/48 (2%) to 9/48 (19%), p=0.015, the only significant pairwise difference. Adjusting for whether the green block is in the low band, temporal ensembling has OR 16.6 (95% CI 1.9–146, LR p=0.001), but it rests on E1's single success, so the CI is wide. A10K→A50K (19%→29%, p=0.34) has OR 2.1 (0.7–6.0, p=0.18) after adjusting for position, still not significant; on the 25 scenes shared by the two runs A50K scores 12/25 and A10K 3/25 (McNemar p=0.012), in the same direction, but the shared scenes are not a random pairing, so this is only suggestive.

**(b) Limited lighting coverage (1 of 9 cells) is shown by E1c *not* to be the main cause.**
Limiting lighting to the training range leaves success almost unchanged (9/48 → 10/48, p=1.00). Block positions differ between runs (see limitations), and E1c drew more favourable positions (green dy −30…−10 mm: 19/48 vs 13/48 in E1b). Stratified by position, lighting still shows no benefit: 6/13 vs 10/19 in the favourable band (p=1.00) and 3/35 vs 0/29 elsewhere (p=0.24). Standardised for position, E1c is 17.0% and E1b 19.6%; in a logistic regression adjusting for the low band, limiting the lighting has OR 0.72 (0.21–2.43, p=0.60).

**(c) Failures depend on where the green block starts.**
Success is 46–62% when the green block starts at dy −30…−10 mm and 0–17% elsewhere, significant in each run. With the same strict edge rule as below (the 27 episodes with dx or dy exactly on a ±10 mm grid line go to no cell; ±30 mm grid points go to the outer cells), every training cell holds 2–6 episodes and no cell is empty (low row 5/3/5, mid 3/2/4, high 4/3/6, dx low to high). Our reading is that the model does adjust its grasp position to what it sees, but in y it follows the block by only about 0.5–0.7, the grasp point is biased toward −y overall (about 17–24 mm on average), and there is also a fixed +x offset; the partial following in y and the −y bias cancel in the low row, so success falls continuously with y. Evidence: in failed runs the green block is pushed in an almost fixed direction (52–57° in 4 runs, start dy −29 to −6 mm), which fits "the gripper aims at the block plus a fixed offset" rather than a fixed world point; y follows the block only partly (slope about 0.7 from the recordings; 0.46–0.64 in vision-check). This is still an inference: the push analysis covers only 4 runs.

- Relation to training density: In the training data (merged-62) the green block mostly sits on a 10 mm grid, and 17 episodes lie exactly on the dy = −10 and +10 band edges. Counting only episodes strictly inside a band (the 17 edge episodes go to no band; the ±30 mm grid points go to the low/high bands), the low/mid/high bands hold **17 / 11 / 17** episodes. (The earlier 26/19/17 put edge points into the lower band, which made the low band look densest.) The low and high bands hold the same amount of data (17 vs 17), yet pooled E1b+E1d success is 14/26 (54%) vs 3/29 (10%), a 5× difference (Fisher p=0.001), so data density does not look like the main cause. The grid points are symmetric too: of the 17 high-band episodes only 1 is at +11.4 mm, the rest at +20 (7), +30 (7), +20.8 and +25.2; the low band has −30 (7), −20 (7), −26.8, −23.5 and −14.8. The high band is not crowded near the midline. The low-band effect is robust to the cut: with the upper edge at −15 or −5 mm, pooled E1b+E1d still gives p ≤ 0.006. The mid band holds the least data (11 episodes, all at dy = 0) and its success is also low (6/41, 15%), but not significantly different from the high band (p=0.73). E1c shows the same pattern: low 10/19, mid 0/12, high 0/17. For dx the same counting gives 17/11/20 episodes with success 6/26, 9/36 and 8/34, no difference. E2 adds about 12 demos each to the mid and high bands to test directly whether more data raises success there.
- Supporting evidence: `results/2026-12-16_vision-check/` shows that at the first gripper close, the A10K/A20K TCP follows the green block in y by only about half (slope 0.46–0.51) and is biased toward low y (mean −17…−24 mm), consistent with success only when the green block is at low y. That analysis used a different 6-scene evaluation without temporal ensembling, so it is supporting evidence only.

**→ Recommendation for E2 data collection:**
Record demonstrations with the green block spread over the full ±3 cm range (especially dy −10…+30 mm), including demos where the gripper starts at an offset position and corrects back toward the block, so that the model learns to adjust its grasp point to the block position it sees.

---

## 5. Limitations

- **Sample size:** 48 episodes per run; the 95% CIs are roughly ±10 points wide, so differences of about 10 points (e.g. E1b vs E1d) cannot be detected.
- **Single seed:** All runs use seed 42. Even so, block start positions differ between runs (median difference from E1 of 11–15 mm, max 56 mm), so between-run comparisons are not paired by position. The first round (4 episodes) is identical in all four runs and then drifts; some scenes recur at other indices (E1b–E1d 25, E1b–E1c 21, E1–E1d 16, E1–E1b 8). Lighting in E1/E1b/E1d is identical episode by episode (it follows the index, not the position drift). Standardising for position changes each run's success rate by ≤ 2.3 points (E1c −3.8), so the position mix is not the main source of the between-run differences (see `results/2026-12-18_covariate-check/`).
- **Multiple comparisons:** Many cells and bins are tested, so a single p<0.05 should be treated with care. Only effects that repeat in each run separately (green dy) are used; the pooled colour-temperature p=0.047 does not repeat and is not used.
- **E1c eval file:** E1c uses `toy_blocks_eval_lightID.py` instead of the official `toy_blocks_collection_eval.py`.
- **Correlation, not causation:** The mechanism in (c) is an inference: the push directions in the recordings support "a fixed offset relative to the block" over "a fixed world point", but they come from only 4 runs and there is no TCP log; it needs E2 or an evaluation with joint logs to confirm.
- **Run-to-run noise:** The same checkpoint, scene and execution mode can still give different outcomes (one case between the recordings and E1b), so paired evaluations are also noisy.
