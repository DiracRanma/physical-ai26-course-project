# 10 · Failure episodes vs training data: where is the data gap

## Purpose
Are the failed episodes of R42 (two runs) and R53 at starts and states the training data does not cover? Should the next data be "more positions" or demos of "what to do after a missed grasp"?

## Date, status
- Date: 2026-12-19
- Status: done (awaiting human review)
- The interpretation rules were written before reading any evaluation result: [`PREREGISTRATION.md`](PREREGISTRATION.md) (English translation of the Chinese original; the header gives the original's sha256).

## Inputs
All downloaded from the HF organisation `physical-ai26-toy-blocks` to `datasets/physical-ai26-toy-blocks/` (git-ignored). **No videos or model weights were downloaded.**

| short name | source | result | process data? |
| --- | --- | --- | --- |
| R42-Ella | dataset `toy-blocks-ella-eval`: `E2d-cloud-decoder2-50k-TE001-48.jsonl` + `E2d-cloud-decoder2-50k-TE001-48-diag/` | 39/48, seed 42 | yes: per-episode `block-positions.json` (block positions every 0.25 s), `gripper/` gripper csv (estimated from wrist video), videos |
| R42-Cloud | dataset `toy-blocks-r42-reproduction-evidence`: `01-public48/50K-seed42.jsonl` | 40/48, seed 42 | no: only per-episode result, start and lighting |
| R53 | model `toy-blocks-act-decoder1-lighting86-expert3-50k-temporal001-20261219`: `evaluation-48.jsonl`, `evaluation-summary.json` | 44/48, seeds 532901–532912 (4 episodes per seed) | no: only per-episode result, start and lighting |

- Training data (the same set as [`../2026-12-19_store-verify/`](../2026-12-19_store-verify/)):
  - merged-62, lighting-supplement-24: green-bridge position in the first frame, lighting, and gripper opening from `observation.state` for each episode
  - the three R40 correction segments: state from `expert.npz`
- The "went into the box" judgement of `e2/stage_breakdown.py` was not used (known to be unreliable; its own `stage_breakdown.md` says "stage results disagree with rollout status: 23 episodes").

## How to reproduce
```bash
# scipy is pulled in only for Mann-Whitney; it is not a project dependency
uv run --with scipy python scripts/analysis/failure_data_gap.py --out results/2026-12-19_failure-data-gap
```

## Outputs
| file | description |
| --- | --- |
| `PREREGISTRATION.md` | interpretation rules written in advance (2026-12-19 16:28, before reading the evaluation results); English translation of the Chinese original, rules unchanged |
| `episodes.csv` | one row for each of the 48 R42-Ella episodes: result, green-bridge dx/dy, lighting cell, distance to nearest demo, earliest failed step, first-close opening, video path. The 96 rows of R42-Cloud and R53 and the pairing columns are not included: they are per-episode records of Cloud's runs (private HF dataset `physical-ai26-toy-blocks/toy-blocks-r42-reproduction-evidence`, revision `bda366043ccdc3245e8be7735b5bed744d7547ed`, `01-public48/50K-seed42.jsonl`; private HF model `physical-ai26-toy-blocks/toy-blocks-act-decoder1-lighting86-expert3-50k-temporal001-20261219`, revision `18426f0421351532cba880f543688e80952da5dc`, `evaluation-48.jsonl`) |
| `analysis.json` | aggregates only: pairing counts, tests, training-data lighting cells, state gap. The per-episode list is not included (the R42-Ella rows are in `episodes.csv`) |

Definitions:
- **Lighting cell**: `I<i>T<j>`, i = intensity bin (0: 2500–4333, 1: 4333–6167, 2: 6167–8000), j = colour-temperature bin (0: 3000–4167, 1: 4167–5333, 2: 5333–6500 K), as in `my_specs/image_augmentation.ttl`.
- **dx/dy**: green-bridge start relative to (3.45, 0.82) m, in mm.
- **Earliest failed step**: only "was it lifted" is checked (block > 2 cm above its start), in demo order green → blue → red; the first block not lifted. If all three were lifted at some point, later placement is not judged (`all three lifted (later placement not judged)`).
- **First-close opening**: `settled_w_m` of the first close in `gripper/gripper_events.csv` (estimated from the wrist video; `outcome` listed alongside).

## 1. Pairing the two R42 runs
Episodes were paired by the xyz starts of all three blocks (tolerance 0.1 mm) plus lighting intensity and colour temperature (tolerance 1), **not by episode index**.

- **44 pairs**, one-to-one, with coordinate and lighting differences all 0.0 (identical); neither run repeats a start internally.
- **4 unpaired in each run**: episodes 44–47 of both runs (the last batch of 4 environments) are different scenes. The nearest Cloud start to each of these 4 Ella starts is still 15.4–16.9 mm away, with different lighting, so they were not force-paired and are listed separately.
  - Ella only: 44 succeeded, 45 succeeded, **46 failed**, 47 succeeded
  - Cloud only: 4 episodes, all succeeded
- All 44 pairs happen to have the same episode index, but the pairing was decided by coordinates, not by index.

| category (`analysis.json`) | starts | starts (episode index, same in both runs) |
| --- | ---: | --- |
| both failed (`both_failed`) | 7 | 1, 12, 20, 23, 29, 30, 37 |
| mixed, one succeeded and one failed (`mixed`) | 2 | 7 (Ella succeeded, Cloud failed), 11 (Ella failed, Cloud succeeded) |
| both succeeded (`both_succeeded`) | 35 | 0, 2–6, 8–10, 13–19, 21, 22, 24–28, 31–36, 38–43 |

The two mixed starts are **not attributed to chance**. The logs record only xyz and lighting, not block orientation or other initial state; the two were separate runs (checkpoint paths `checkpoints/E2d-cloud-decoder2-50k-TE001` and `/home/glows/toy-act-d03-20261218/r42-public48-te/050000/policy`), and whether the run environments were identical was not recorded. Any of these could cause the difference; it cannot be separated here.

## 2. Failure list
R42-Cloud and R53 have no process data, so "earliest failed step" and "first-close opening" exist only for R42-Ella. Only R42-Ella has videos (`front.mp4`, `wrist.mp4`). Only the R42-Ella failures are listed. The per-episode rows of R42-Cloud (8 failures: the 7 starts that failed in both runs and mixed start 7) and of R53 (4 failures) are not included, because they are records of Cloud's runs; their counts are in the tables of sections 1 and 3.

| run | episode | pair category | earliest failed step | green dx/dy (mm) | lighting cell | first-close opening | nearest demo (mm) | video path |
| --- | --- | --- | --- | --- | --- | --- | ---: | --- |
| R42-Ella | 1 | both failed | green not lifted (none of the three lifted; 2 empty closes, both reopened) | +14.2/−5.6 | I0T1 | 0.0 mm (empty) | 6.0 | `eval-videos/E2d-cloud-decoder2-50k-TE001-48-diag/episode-02/` |
| R42-Ella | 11 | mixed | blue not lifted (green lifted; then 3 empty closes) | −17.8/+1.3 | I2T0 | 30.0 mm (lifted green) | 2.5 | `eval-videos/E2d-cloud-decoder2-50k-TE001-48-diag/episode-12/` |
| R42-Ella | 12 | both failed | green not lifted (moved on to blue) | +13.7/−5.9 | I2T0 | 0.0 mm (empty) | 5.6 | `eval-videos/E2d-cloud-decoder2-50k-TE001-48-diag/episode-13/` |
| R42-Ella | 20 | both failed | green not lifted (moved on to blue) | −29.8/−7.4 | I2T1 | 0.0 mm (empty) | 2.6 | `eval-videos/E2d-cloud-decoder2-50k-TE001-48-diag/episode-21/` |
| R42-Ella | 23 | both failed | green not lifted (moved on to blue, red) | −16.8/−22.3 | I0T2 | 0.0 mm (empty) | 3.9 | `eval-videos/E2d-cloud-decoder2-50k-TE001-48-diag/episode-24/` |
| R42-Ella | 29 | both failed | green not lifted (moved on to blue, red) | +19.4/−14.8 | I2T0 | 0.0 mm (empty) | 4.9 | `eval-videos/E2d-cloud-decoder2-50k-TE001-48-diag/episode-30/` |
| R42-Ella | 30 | both failed | green not lifted (moved on to blue) | −26.5/−9.8 | I1T1 | 0.0 mm (empty) | 3.5 | `eval-videos/E2d-cloud-decoder2-50k-TE001-48-diag/episode-31/` |
| R42-Ella | 37 | both failed | green not lifted (moved on to blue) | −29.0/−23.7 | I0T2 | 0.0 mm (empty) | 3.8 | `eval-videos/E2d-cloud-decoder2-50k-TE001-48-diag/episode-38/` |
| R42-Ella | 46 | one run only (unpaired) | green not lifted (moved on to blue, red) | +18.3/−17.1 | I0T1 | 0.0 mm (empty) | 3.4 | `eval-videos/E2d-cloud-decoder2-50k-TE001-48-diag/episode-47/` |

The 9 R42-Ella failures:
- In 8, the first close was empty (opening estimated from video: 0.0 mm) and the green bridge was never lifted.
- All 8 **reopened** after the first empty close (1–4 empty closes per episode; only start 20's last empty close was still shut at the end of the episode), but none re-grasped the green bridge. 7 went on to pick blue (3 of them also red); 1 (start 1) lifted none of the three.
- The remaining 1 (start 11) lifted green but not blue.

## 3. Coverage: how far is each start from the nearest demo
- Distance: from each evaluation start's green bridge (x, y) to the green bridge (x, y) in the first frame of the nearest training demo (mm). Training data = merged-62 + lighting-24, 86 episodes; the R40 segments start mid-run and have no start, so they are not included.
- Lighting cells: every cell has at least 3 training episodes (I1T2 has 62, each of the other 8 cells has 3, all from lighting-24), so every evaluation start's lighting cell has demos.
- Test: Mann-Whitney U, one-sided (failures farther), per the preregistered rule.

| scope (`analysis.json`) | failed n | succeeded n | failed median distance | succeeded median distance | max (failed/succeeded) | one-sided p | two-sided p |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| R42-Ella | 9 | 39 | 3.8 | 3.8 | 6.0/6.3 | 0.39 | 0.77 |
| R42-Cloud | 8 | 40 | 4.3 | 3.9 | 6.0/6.3 | 0.15 | 0.31 |
| R53 | 4 | 44 | 1.6 | 4.2 | 4.5/6.2 | 0.98 | 0.048 |
| **combined, 144 episodes (primary)** (`combined (144 episodes)`) | 21 | 123 | 3.8 | 4.1 | 6.0/6.3 | **0.52** | 0.95 |
| one per start | 14 | 86 | 3.7 | 4.1 | 6.0/6.3 | 0.75 | 0.52 |

"One per start" (`one per start (a paired R42 start counts as failed if either run failed)`): each paired R42 start counts once and counts as failed if either run failed; unpaired R42 starts and R53 starts count once each.

- **Very few samples:** only 4–9 failures per run; in the 144 combined episodes, the two R42 runs share 44 starts, which are not independent.
- Every evaluation start is ≤ 6.3 mm from the nearest demo. Within the evaluation range merged-62 is already a grid with about 1 cm spacing, so this test can only show whether there are demos nearby, nothing finer.
- R53's two-sided p = 0.048 points the other way (failures **closer**): with only 4 failures and one of several tests, it is not interpreted.

## 4. State gap: "missed grasp, then reopen and retry" segments
Definition: a frame with finger opening (sum of the two finger joints in `observation.state`) < 5 mm, followed by reopening to > 30 mm.

| training data | episodes/segments | episodes with such a segment | segments | frames with opening < 5 mm | minimum opening |
| --- | ---: | ---: | ---: | ---: | ---: |
| merged-62 | 62 | 0 | 0 | 0 | 28.9 mm |
| lighting-24 | 24 | 0 | 0 | 0 | 28.4 mm |
| R40 three correction segments | 3 | 0 | 0 | 0 | 32.1 mm |

**Not a single frame** in the training data has a finger opening below 28 mm, let alone a "miss, reopen, retry" segment. By contrast, all 8 R42-Ella "green not lifted" failures had an empty first close (about 0 mm). This state never appears in the training data.

## 5. Interpretation (per `PREREGISTRATION.md`)
- Combined test: the failures' median distance of 3.8 mm is **not larger** than the successes' 4.1 mm; one-sided p = 0.52 ≥ 0.05. Neither R42 run reaches the threshold on its own either (p = 0.39, 0.15).
- → **The first rule (A) applies:** the gap is not in position coverage but in "behaviour after a missed grasp", which supports recovery demos.
- Per the preregistered side conditions:
  - Section 4 confirms the training data has no miss-and-retry segments (0 in all three), so "supports recovery demos" may be stated.
  - There are only 21 failures (not fully independent), and distances are only distinguishable within 0–6.3 mm. So the wording is "**a position-coverage gap is not supported, but cannot be ruled out**", not "proven not to be position".

## Post-hoc descriptive observations (outside the preregistered rules; no conclusions drawn)
- **Green-bridge position:** failures concentrate at |dx| > 10 mm.
  - R42-Ella: |dx| ≤ 10 mm 15/15 succeeded, |dx| > 10 mm 24/33. R42-Cloud 15/16 vs 25/32; R53 20/22 vs 24/26.
  - Neither R42 run failed at dy > +10 mm (11/11, 12/12).
  - There **are** demos near these positions: the median number of demos within 10 mm is 3.5–4 for failed starts and 4–5 for successful ones.
  - So this looks more like "these positions are harder to align, and after a misalignment the policy cannot recover" than "there are no demos".
- **Lighting:** the cell with the most training data, I1T2 (62 episodes), 13/13 succeeded; other cells 110/131. Only 13 episodes; no conclusion.

## Conclusion
- On the 44 shared R42 starts: 7 failed in both runs, 2 are mixed, 35 succeeded in both.
- For the starts that failed in both runs, in the Ella run (which has process data) **every one** had an empty first close and the green bridge was not lifted. The gripper then reopened, but the policy did not re-align on the green bridge; it moved on to the next block.
- Failed starts are not farther from the nearest demo than successful ones (all starts ≤ 6.3 mm), and the training data has no post-miss retry segments at all. Per the preregistered rules: **the gap is in "behaviour after a missed grasp", which supports recovery demos** (e.g. the t2 data). A position-coverage gap is not supported, but with so few samples it cannot be ruled out; the post-hoc observation that |dx| > 10 mm positions fail more often can guide the choice of starts for recovery demos.

## Limitations
- **Few samples:** only 4–9 failures per run; the two R42 runs share 44 starts, so the combined test is not on independent samples.
- **Only R42-Ella has process data:** the earliest failed step and gripper opening are unknown for R42-Cloud and R53. "Failure = missed grasp" comes only from the Ella run (9 failures).
- **Gripper opening is an estimate:** Ella's opening is estimated from wrist video (`gripper_video_ella.py`), not read from the joints; 0.0 mm means the video judged the fingers fully closed.
- **"Was it lifted" is coarse:** only whether the block is 2 cm higher, sampled every 0.25 s; failures during carrying or placing after a lift are not judged.
- **Distance uses only the green bridge (x, y):** blue/red positions and block orientation are not considered (the logs do not record orientation). The nearest-demo distance is limited by merged-62's grid spacing of about 1 cm.
- **R53's starts differ from R42's** (seeds 532901–532912 vs seed 42), so R53 is not paired with R42.
- **No videos were downloaded;** the video paths only point to locations on HF and were not viewed one by one.
- **Post-hoc observations** (dx, lighting) were computed after seeing the results and are descriptive only.

## Related
- [`../2026-12-19_store-verify/`](../2026-12-19_store-verify/): store.py verification of the same training data (16/16 t2 recovery demos contain "close → open → re-grasp").
- [`../2026-12-18_gripper-behavior/`](../2026-12-18_gripper-behavior/): the gripper opens and closes by time/phase and runs the routine empty after a miss.
- [`../2026-12-16_failure-taxonomy/`](../2026-12-16_failure-taxonomy/): most failures are at the first alignment.
- [`../../e3/`](../../e3/): design of the T2 recovery demos.
- Index: [`../README.md`](../README.md)
