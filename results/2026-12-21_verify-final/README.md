# 14 · VERIFY_FINAL: seed-42 recheck of R53 / R64, R42 vs E2t2 on Cloud's fixed scenes, and two post hoc analyses

## Purpose
1. Record the preregistered VERIFY_FINAL results ([`../../e2/verify_final/PREREGISTRATION.md`](../../e2/verify_final/PREREGISTRATION.md)):
   - **V1**: do R53's and R64 FT5K's reported scores hold on the official seed 42?
   - **V2**: do the t2 recovery demos (E2t2) beat R42 scene by scene on Cloud's 48 fixed scenes?
2. Post hoc (not in the preregistration):
   - R42 and E2t2 each paired with R53 on the same 48 fixed scenes.
   - **Retry analysis**: after an empty close, do later closes move the gripper closer to the green bridge, and does R64 FT5K (trained with re-grasp demos) do this more than R53 / R42 / E2t2 (no re-grasp training)?
   - **Rerun analysis**: how much does the same model differ between two official seed-42 runs?

## Date, status
- Date: 2026-12-21. Evaluations ran 2026-12-21 (VERIFY_FINAL log `ALL_DONE` at 05:53 UTC); analyses the same day.
- Status: done, awaiting human review.

## Inputs
All in the HF organisation `physical-ai26-toy-blocks` (private).

| what | repo @ revision | files | size downloaded |
| --- | --- | --- | --- |
| Our four evaluations | `toy-blocks-ella-eval` @ `7e26411` | `VERIFY_FINAL/` (4 JSONL + logs, `*-diag/` block positions, gripper CSVs, lift tables, `REPORT.md`, `PREREGISTRATION.md`, `verify_final_result.json`, `starts_check.json`) | 21 MB |
| Wrist videos | same | `eval-videos/<group>-diag/episode-XX/wrist.mp4` for the 20 episodes of the retry analysis only (V1-R53 3, V1-R64 2, V2-R42 8, V2-E2t2 7) | 36 MB |
| Cloud's R64 seed-42 runs | `toy-blocks-r64-firstgrasp-regrasp-kd-data-20261220` @ `5132382a516d9a775766d272b105181cebe6938c` | `evaluations/official-seed42/{r64-ft5k,r64-ft10k}/` (`rollout.jsonl`, `rollout.log`, `eval.sh`, `SHA256SUMS-VM.txt`), `README.md` (reported scores) | 0.2 MB |
| Cloud's R53 run on the fixed scenes | `toy-blocks-act-decoder1-lighting86-expert3-50k-temporal001-20261219` @ `18426f0` (the revision pinned in `run_verify_final.sh`) | `evaluation-48.jsonl`, `evaluation-summary.json` | 19 KB |
| 12/19 R42 pairing | [`../2026-12-19_failure-data-gap/episodes.csv`](../2026-12-19_failure-data-gap/episodes.csv) | R42-Ella (E2d) vs R42-Cloud, 44 pairs | local |
| Estimator calibration | `e3/miss_offsets_validation.csv` (not included: per-frame data from Cloud's private `toy-blocks-eval-evidence-20261212-13`), [`../../e3/miss_offsets.csv`](../../e3/miss_offsets.csv) | as in [`../2026-12-21_new-data-verify/`](../2026-12-21_new-data-verify/) | local |

Checks on the inputs:
- `VERIFY_FINAL/PREREGISTRATION.md` on HF is byte-identical to `e2/verify_final/PREREGISTRATION.md`.
- Cloud's three files per run match their `SHA256SUMS-VM.txt` (FT5K and FT10K).
- Cloud's FT5K `eval.sh` checks `model.safetensors` sha256 `58130242…`, the same as the LFS sha256 of `model.safetensors` in `toy-blocks-act-r64-r59-firstgrasp-regrasp-kd-ft5k-20261220` @ `e89fc31`, the checkpoint our V1-R64 evaluated. **Both R64 FT5K runs used the same weights.**
- GPU, from each rollout log: all four of our groups ran on an **NVIDIA GeForce RTX 4090**. Cloud's FT5K and FT10K seed-42 runs ran on an **NVIDIA RTX 6000 Ada Generation**. For 12/19's R42 pair, E2d ran on an L40S; Cloud's R42 run has no log.
- Rollout scripts differ: we used `scripts/rollout_four_recorded.py` (Cloud's branch `experiment/toy-blocks-two-view-20261210`), and Cloud's `eval.sh` uses `scripts/rollout.py`. Both use the same eval file (sha256 `e14a0997…`), `--seed 42 --num_envs 4 --eval_rounds 48 --episode_length_s 60 --policy_action_horizon 1`.

## How to reproduce
```bash
E=outputs/verify-final/ella-eval; C=outputs/verify-final/r64-5132382; R=outputs/verify-final/r53-18426f0
# 1. VERIFY_FINAL (non-video), Cloud's seed-42 runs + README, R53's fixed-scene record
uv run python -c "import sys; from huggingface_hub import snapshot_download as s, hf_hub_download as h
s('physical-ai26-toy-blocks/toy-blocks-ella-eval', repo_type='dataset', revision='7e26411ed4bf9d5c21ecc7d3d637db9472a53e07', allow_patterns=['VERIFY_FINAL/*'], local_dir=sys.argv[1])
s('physical-ai26-toy-blocks/toy-blocks-r64-firstgrasp-regrasp-kd-data-20261220', repo_type='dataset', revision='5132382a516d9a775766d272b105181cebe6938c', allow_patterns=['evaluations/official-seed42/*', 'README.md'], local_dir=sys.argv[2])
for f in ('evaluation-48.jsonl', 'evaluation-summary.json'): h('physical-ai26-toy-blocks/toy-blocks-act-decoder1-lighting86-expert3-50k-temporal001-20261219', f, revision='18426f0421351532cba880f543688e80952da5dc', local_dir=sys.argv[3])" $E $C $R
# 2. wrist videos of the failed episodes with >= 2 empty closes (20 files, 36 MB)
uv run python -c "import sys, glob, pandas as pd; from huggingface_hub import hf_hub_download as h
for f in sorted(glob.glob(sys.argv[1] + '/VERIFY_FINAL/*-diag/gripper/gripper_episodes.csv')):
    d = pd.read_csv(f)
    for ep in d[(d.status != 'succeeded') & (d.n_empty >= 2)].episode:
        h('physical-ai26-toy-blocks/toy-blocks-ella-eval', f'eval-videos/{d.group[0]}-diag/{ep}/wrist.mp4', repo_type='dataset', revision='7e26411ed4bf9d5c21ecc7d3d637db9472a53e07', local_dir=sys.argv[1])" $E
# 3. all tables and post hoc analyses
uv run python scripts/analysis/verify_final_posthoc.py all --ella $E --cloud-r64 $C --r53 $R --out results/2026-12-21_verify-final
```
The script reuses `estimate()` from [`scripts/analysis/r42_miss_estimate.py`](../../scripts/analysis/r42_miss_estimate.py) and the estimator in [`e3/miss_offsets.py`](../../e3/miss_offsets.py), both unchanged. The V2 counts are recomputed from the JSONLs and checked against `verify_final_result.json`; the script stops if they differ.

## Outputs
| file | description |
| --- | --- |
| `summary.json` | `tables` (V1 with Wilson intervals, V2, post hoc vs R53), `rerun`, `retry` (per-group summary, all-episode context, estimator error). Per-episode lists of Cloud's runs (failed episodes, unpaired episodes, per-scene R53 outcomes) are not included |
| `v2_scenes.csv` | per fixed scene: R42 and E2t2 (ours) outcome; the R53 column (Cloud's run) is not included |
| `rerun_r64_pairs.csv` | not included: V1-R64 (ours) vs Cloud's FT5K seed 42, episode by episode (Cloud's run: private HF dataset `physical-ai26-toy-blocks/toy-blocks-r64-firstgrasp-regrasp-kd-data-20261220`, revision `5132382a516d9a775766d272b105181cebe6938c`); the counts are in `summary.json` `rerun` and in post hoc 2 below |
| `retry_closes.csv` | every close in the 20 retry episodes: outcome, time, green lifted before?, what the wrist camera sees, estimated offset (empty closes only), calibration-range flag, kind |
| `retry_episodes.csv` | one row per retry episode: first empty close (offset if estimable), later empty closes (times, what is in view) |
| `figures/retry-close-frames.jpg` | wrist frame at every empty close of the 20 episodes, one row per episode, labelled with the estimate or the reason there is none |
| `raw/` | copies of the inputs: our 4 JSONLs, `REPORT.md`, `PREREGISTRATION.md`, `verify_final_result.json`, `starts_check.json`. Cloud's files are not included: R64 FT5K/FT10K `rollout.jsonl`, `eval.sh`, `SHA256SUMS-VM.txt` (private HF dataset `physical-ai26-toy-blocks/toy-blocks-r64-firstgrasp-regrasp-kd-data-20261220`, revision `5132382a516d9a775766d272b105181cebe6938c`, `evaluations/official-seed42/`) and R53's `evaluation-48.jsonl`, `evaluation-summary.json` (private HF model `physical-ai26-toy-blocks/toy-blocks-act-decoder1-lighting86-expert3-50k-temporal001-20261219`, revision `18426f0421351532cba880f543688e80952da5dc`); step 1 downloads them to `outputs/verify-final/` |

## Results

### V1: official seed 42 (preregistered)
| model | run by (GPU) | seed 42 | rate (Wilson 95%) | originally reported | reported on | d | verdict |
| --- | --- | ---: | --- | --- | --- | ---: | --- |
| R53 50K | us (RTX 4090) | 45/48 | 93.8% (83.2–97.9%) | 44/48 (80.4–96.7%) | Cloud's 48 fixed scenes, also used to choose the 50K checkpoint | +1 | consistent (preregistered rule, \|d\| ≤ 3) |
| R64 FT5K | us (RTX 4090) | 46/48 | 95.8% (86.0–98.8%) | 45/48 (83.2–97.9%) | seed 26021948 (`eval/public48-ft5k`) | +1 | consistent (preregistered rule) |
| R64 FT5K | Cloud (RTX 6000 Ada) | 44/48 | 91.7% (80.4–96.7%) | 45/48 | seed 26021948 | −1 | within ±3 (rule applied post hoc; it was written for our runs) |
| R64 FT10K | Cloud (RTX 6000 Ada) | 39/48 | 81.3% (68.1–89.8%) | — (Cloud's R64 README reports no earlier 48-episode FT10K score) | — | — | — |

- Failed episodes of our runs (0-based): R53 1, 23, 25; R64 FT5K 10, 25. Cloud's runs failed 4 (FT5K) and 9 (FT10K) episodes; their per-episode results are not included.
- All four intervals overlap. V1 runs of different models share only the first round of starts (preregistration), so they are **not** paired comparisons, and FT5K vs FT10K is not tested here.
- R64 FT5K's earlier 12-episode result (seed 591923) was 11/12 (64.6–98.5%).

### V2: R42 vs E2t2 on Cloud's 48 fixed scenes (preregistered)
- Starts check: all 48 V2-R42 starts match Cloud's R53 `evaluation-48.jsonl` (blocks ≤ 0.1 mm, lighting ≤ 1), so V2-R53 was skipped. Paired scenes: 48/48, none excluded.
- R42 39/48 = 81.3% (68.1–89.8%); E2t2 37/48 = 77.1% (63.5–86.7%).

| | E2t2 succeeded | E2t2 failed |
| --- | ---: | ---: |
| **R42 succeeded** | 31 | c = 8 |
| **R42 failed** | b = 6 | 3 |

- Only E2t2 (b): batch-01-1, 05-4, 07-1, 09-4, 11-2, 12-1. Only R42 (c): batch-02-2, 04-2, 09-3, 10-2, 10-3, 11-4, 12-3, 12-4.
- b − c = −2; exact two-sided McNemar p = 0.791.
- Secondary: E2t2 succeeded in 6 of the 9 scenes where R42 failed (and failed in 8 of the 39 where R42 succeeded). Recovery episodes (first close empty, green bridge lifted afterwards): **0** in V2-E2t2, 0 in V2-R42.
- **Preregistered decision: no measurable effect (|b − c| ≤ 2).** The t2 recovery demos did not change the success rate measurably, and E2t2 produced no recovery episode.

### Post hoc: R42 and E2t2 each paired with R53 on the same scenes
R53 here is **Cloud's** run (`evaluation-48.jsonl`, 44/48 = 91.7%, 80.4–96.7%). The starts match ours on 48/48 scenes. Cloud chose R53's 50K checkpoint on these same scenes, so R53's score is biased upward here, and it was run on different hardware.

| pair | both succeeded | only first | only R53 | both failed | exact McNemar p |
| --- | ---: | ---: | ---: | ---: | ---: |
| R42 vs R53 | 37 | 2 | 7 | 2 | 0.180 |
| E2t2 vs R53 | 34 | 3 | 10 | 1 | 0.092 |

- Both point the same way (R53 ahead by 5 and 7 scenes), but neither is significant, and these comparisons were not preregistered.

### Post hoc 1: do retries move the gripper closer to the green bridge?
**Selection**: every failed episode with ≥ 2 empty closes: V1-R53 3 of 3 failures, V1-R64 2 of 2, V2-R42 8 of 9, V2-E2t2 7 of 11. That makes 20 episodes and 67 empty closes.

**Method**: for each empty close, the wrist frame at the moment the fingers shut goes through e3's estimator, unchanged (via `r42_miss_estimate.estimate`, hand yaw assumed 103.6°).
- **Error about 7–8 mm**: on 586 miss-like Cloud frames the mean absolute error is dx 8.4, dy 6.6, dz 5.7 mm, with dx biased by +7.0 mm.
- **Calibration range**: closes estimated at dz > 60 mm (above the range where that error was measured) are flagged `>cal`.
- **Green-targeted**: an estimate counts only when green was not yet lifted (block positions, > 2 cm), its silhouette is in view and not cut by the frame edge, and |dxy| < 60 mm (e3's rule).
- **What is in view**: each empty-close frame is also labelled with the blocks or storage box visible (colour pixel counts; `retry_closes.csv`, checked by eye in `figures/retry-close-frames.jpg`).

**Per group (descriptive only; samples are very small)**:

| group | re-grasp training | episodes | empty closes | first empty close green-targeted: horizontal miss \|dxy\| (mm) | later empty closes | later with a green estimate | later with green in view* | what the wrist sees at later empty closes |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| V1-R53 (R53 50K) | no | 3 | 10 | 2 episodes: 19.1, 36.1 (1 episode lifted green first) | 7 | 0 | 0 | table 3, red 2, blue 1, green already in the box 1 |
| V1-R64 (R64 FT5K) | **yes** | 2 | 5 | **none**: both episodes lifted green on the first close | 3 | 0 | 0 | red 2, table 1 |
| V2-R42 (R42 50K) | no | 8 | 25 | 5 episodes: 17.0, 17.1, 18.7, 19.8, 33.9 (1 clipped, 2 lifted green first) | 17 | 0 | 0 | table 9, red 3, blue 3 (1 over the box), box 1, green already in the box 1 |
| V2-E2t2 (E2t2 50K) | no (t2 recovery demos, not re-grasp segments) | 7 | 27 | 5 episodes: 23.3, 23.3, 23.3, 26.7, 41.9 (2 lifted green first) | 20 | 0 | 0 | blue 8 (1 over the box), table 7, box 3, red 1, green already in the box 1 |

\* green in view while green was still on the table. "Green already in the box" frames show green after it was delivered; these are not green retries.

No first-close estimate is above the calibration range. The three `>cal` estimates (dz +140, +154 and +158 mm; R53 ep 26, R42 ep 46, E2t2 ep 48) are later closes over the box, after green was already delivered.

**Per episode** (`retry_episodes.csv`, times in s):

| group | episode | close outcomes | first empty close | later empty closes (time: what the wrist sees) |
| --- | --- | --- | --- | --- |
| V1-R53 | 02 | empty, pinch, empty, empty, pinch, empty | 5.0 s, dx/dy +4.5/−18.6, \|dxy\| 19.1 | 18: blue; 33.5: table; 51: table |
| V1-R53 | 24 | empty, lift (blue), lift (red), empty | 5.0 s, −13.3/−33.5, 36.1 | 56: table |
| V1-R53 | 26 | lift (green), empty, pinch, empty ×3 | 18.5 s, green already lifted | 24.5: green in box; 32.5: red; 46.5: red |
| V1-R64 | 11 | lift (green), empty, empty | 18.5 s, green already lifted (blue next to the fingers) | 33.5: table |
| V1-R64 | 26 | lift (green), empty ×3 | 18.5 s, green already lifted (blue next to the fingers) | 34: red; 49: red |
| V2-R42 | 01 | empty, lift (blue), empty, empty | 7.0 s, +11.1/−13.0, 17.1 | 33.5: table; 39.5: blue over box |
| V2-R42 | 17 | empty ×3, pinch, empty ×2 | 7.0 s, +12.2/−11.8, 17.0 | 19.5: blue; 32.5, 45, 58: table |
| V2-R42 | 20 | lift (green), empty, lift (red), empty | 19.5 s, green already lifted | 49.5: table |
| V2-R42 | 25 | empty, lift (blue), empty, empty | 7.0 s, green cut by the frame edge (no estimate) | 32.5: red; 48: table |
| V2-R42 | 36 | empty, lift (blue), lift (red), empty, pinch | 6.5 s, −21.1/−26.5, 33.9 | 47.5: table |
| V2-R42 | 41 | empty, empty, lift (blue), lift (red) | 7.0 s, +15.6/−10.3, 18.7 | 12: box |
| V2-R42 | 42 | empty, empty, pinch, empty, pinch ×2, empty, pinch | 6.5 s, +16.5/−11.0, 19.8 | 19: blue; 33, 47.5: table |
| V2-R42 | 46 | lift (green), empty ×4 | 19 s, green already lifted | 32.5, 46.5: red; 53: green in box |
| V2-E2t2 | 06 | empty, pinch, empty, pinch ×2, empty, pinch, empty ×2 | 5.5 s, −10.9/−20.6, 23.3 | 19, 32.5, 46: blue; 39: box |
| V2-E2t2 | 14 | lift (green), pinch, empty, pinch, empty ×2 | 18.5 s, green already lifted | 32, 45.5: table |
| V2-E2t2 | 35 | empty ×3, pinch ×2, empty ×2 | 6.0 s, −26.8/−32.2, 41.9 | 13: box; 19.5, 32.5: blue; 46: table |
| V2-E2t2 | 38 | empty ×2, pinch, empty ×2, pinch | 5.5 s, −10.7/−20.7, 23.3 | 18.5: blue; 32.5, 46.5: table |
| V2-E2t2 | 39 | empty ×3 | 6.0 s, −16.5/−20.9, 26.7 | 19: blue; 33: table |
| V2-E2t2 | 47 | empty ×2, lift (blue), empty ×3 | 6.0 s, −15.2/−17.7, 23.3 | 12.5: box; 32.5: red; 39.5: blue over box; 47: table |
| V2-E2t2 | 48 | lift (green), empty, pinch, empty, lift (red) | 19.5 s, green already lifted | 25: green in box |

**What this shows**:
- **No model made a second green-targeted close in any of these 20 episodes.** In every episode where the first close missed green, the later empty closes come mostly at about 19, 32–33 and 45–47 s (a few at 12–13 s over the box and at 39–58 s), the demo schedule for the next blocks (07: closes follow the demo schedule). At those closes the wrist camera sees blue, red, the box or empty table, never green still on the table.
- So "distance at the first close vs at later closes" can only be measured at the first close. **The "last minus first" difference cannot be computed for any model**: there is no second green estimate in any episode.
- Across all 48 episodes of each group, no episode whose first close missed green lifted green afterwards (`retry.context_all_episodes`): R53 0 of 2, R64 0 of 0, R42 0 of 7, E2t2 0 of 5. This matches V2's preregistered recovery count of 0.
- **R64 FT5K never missed green on its first close (0/48 episodes).** Its two failures lifted green on the first close, then closed empty next to blue (18.5 s) and red (33.5–49 s). In episode 11 the blue cylinder ends off the table (z 0.34 m below the box frame in the last sample).
- Side note (descriptive): the first-close misses lie on the green bridge's −y side in all 12 estimates. E2t2's 5 also lie on its −x side (dx −10.7 to −26.8). 4 of R42's 5 lie on the +x side (+11.1 to +16.5).

**Answer**: **no.** None of the four models showed green-directed retries in these episodes, so there is nothing to compare. R64 FT5K did not move toward the green bridge on retries. It never needed a green retry (0/48 first-close misses), and its failures were empty closes at the blue and red stages. With 2 R64 episodes and 0 green misses, this evaluation cannot tell whether R64's re-grasp training changes retry behaviour. Testing that needs scenes where R64 misses green on the first close.

### Post hoc 2: how much does the same model differ between two runs?
Pairing as in 12/19: one-to-one by the xyz starts of all three blocks (≤ 0.1 mm) and lighting intensity and colour temperature (≤ 1).

| model | run A | run B | pairs | both succeeded | only A | only B | both failed | disagree | unpaired (A / B) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| R64 FT5K | ours, V1-R64 (RTX 4090), 46/48 | Cloud (RTX 6000 Ada), 44/48 | 40 | 38 | 0 | 0 | 2 | **0** | episodes 32–39 in both: A 8/8 succeeded, B 6/8 |
| R42 50K (12/19) | Ella E2d (L40S), 39/48 | Cloud (GPU not recorded), 40/48 | 44 | 35 | 1 | 1 | 7 | **2** | episodes 44–47 in both |
| **pooled** | | | **84** | 73 | | | 9 | **2 (2.4%, Wilson 0.7–8.3%)** | |

- **Paired disagreement**: R64 0/40 (0.0–8.8%), R42 2/44 = 4.5% (1.3–15.1%).
- **R64's unpaired episodes**: in episodes 32–39 both runs have the same lighting per episode index, but the block starts differ by 25–57 mm. The same block layouts appear at other indices under different lighting, so they stay unpaired. The whole 46 vs 44 difference comes from these 8 + 8 unpaired episodes. All 40 pairs have the same episode index. Cloud's own R64 README reports the same pattern for R59 vs R64 (40 comparable episodes).
- **Rerun disagreement**: on matched starts, two official seed-42 runs of the same weights gave a different outcome on **2 of 84 paired starts (2.4%, 95% CI 0.7–8.3%)**. Both disagreements are R42 starts.
- The two runs in each pair differ in GPU, machine and (for R64) rollout script. This rate is "rerun on another machine", not "same machine, same process". Score differences of 1–2 episodes out of 48 come at least as much from **which starts a run draws** (rounds that drift) as from outcome changes on the same start.

## Conclusion
- **V1 (preregistered)**: R53 45/48 and R64 FT5K 46/48 on seed 42 are consistent with their reported 44/48 and 45/48. Cloud's own seed-42 runs gave FT5K 44/48 and FT10K 39/48. All Wilson intervals overlap; none of these are paired comparisons.
- **V2 (preregistered)**: R42 39/48 vs E2t2 37/48, b = 6, c = 8, p = 0.791, 0 recovery episodes → **no measurable effect** of the t2 recovery demos.
- **Post hoc vs R53**: on the same scenes Cloud's R53 (44/48) is ahead of R42 by 5 and of E2t2 by 7 scenes. Neither is significant (p = 0.18, 0.09), and R53 was selected on these scenes.
- **Retries (post hoc)**: no model re-tried the green bridge after an empty first close. Later closes follow the schedule of the next blocks and are not near green, and no episode in any of the 4 × 48 lifted green after a first-close miss. R64 FT5K had no first-close green miss in 48 episodes, so whether its re-grasp training produces retries is not tested by this evaluation.
- **Rerun variance (post hoc)**: on matched starts, two seed-42 runs of the same weights differ on 2/84 starts (2.4%, 0.7–8.3%; R64 0/40, R42 2/44). Each run also draws 4–8 different starts in its later rounds, which moves the 48-episode score by 1–2 even without any outcome change.

## Limitations
- **One evaluation per group, one training seed per model.** Each 48-episode score is a single draw. The rerun analysis estimates run-to-run variation from only 2 models × 2 runs, and between-seed variation is not estimated at all.
- **Hardware**: our four groups ran on an RTX 4090. The VM script README (`e2/verify_final/README.md`) said L40S until it was corrected to RTX 4090 on 2026-12-21, after the logs were checked. Cloud's R64 runs used an RTX 6000 Ada, 12/19's E2d an L40S, and Cloud's R42 and R53 runs did not record a GPU. Rerun differences therefore include GPU, driver and rollout-script differences. Different-hardware results are compared only descriptively.
- **Offset estimates**: wrist-video estimates have an error of about 7–8 mm (dx biased by +7.0 mm on average, not corrected). They assume the hand points straight down with yaw 103.6° and are valid only for dz < 60 mm. Pinch, lift and truncated closes are not estimated (the method needs fully shut fingers). The "what the wrist sees" labels use simple colour thresholds; they were checked by eye on the contact sheet of all 67 frames but are not calibrated.
- **"Not in view" is not a distance**: it means green was outside the wrist camera's field of view, so no offset could be estimated. It does not give a lower bound in mm.
- **Small samples**: 20 retry episodes (2 for R64), 12 first-close estimates. Everything in the post hoc sections is descriptive, with no significance claims (McNemar p-values for the R53 pairings are reported for reference only).
- **Post hoc**: the retry, rerun and vs-R53 analyses were defined after seeing the results. Only V1's verdicts and V2's decision were preregistered.
- **R53 in the post hoc pairing** is Cloud's run, and Cloud chose that checkpoint on these 48 scenes.
- **Starts are matched on logged block positions and lighting only**; unlogged state such as block yaw is not compared.

## Related
- [`../../e2/verify_final/`](../../e2/verify_final/): VM script, tools, preregistration (not modified here).
- [`../2026-12-19_failure-data-gap/`](../2026-12-19_failure-data-gap/): R42's two runs (44 pairs) used in the rerun comparison.
- [`../2026-12-21_new-data-verify/`](../2026-12-21_new-data-verify/): R42 miss offsets with the same estimator; R59/R64 re-grasp data.
- [`../2026-12-18_gripper-behavior/`](../2026-12-18_gripper-behavior/): closes follow the demo schedule under temporal ensembling.
- [`../../e2t2/`](../../e2t2/), [`../../e3/`](../../e3/): E2t2 training and the t2 recovery demos.
- Index: [`../README.md`](../README.md)
