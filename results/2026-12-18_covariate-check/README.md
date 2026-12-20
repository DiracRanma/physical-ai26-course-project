# 08 · Covariate check: how much of the E1–E1d differences comes from where the green bridge started?

## Purpose
Reviewer comment: the E1–E1d runs saw different block positions (not a paired comparison), and green-bridge y matters a lot, so the overall success rates may reflect each run's position mix. This experiment checks: (1) the position and lighting mix and the stratified success rate of each run; (2) position-standardised success rates; (3) the effects of temporal ensembling and checkpoint while controlling for position; (4) whether the low-row effect depends on the cut point; (5) the actual y grid points of the training data within each row; (6) whether the lighting-covered episodes happen to fall in the hard rows; (7) the direction in which the green bridge is pushed in failed grasps, to tell whether the gripper aims at "a fixed world point" or "a fixed offset relative to the block", and to check the 12/13 record's original wording "one block width to the left" (now changed everywhere to "front-view left, i.e. world +x").

## Date, status
- Date: 2026-12-18
- Status: done (Claude Code draft, not yet human-reviewed)

## Inputs
- Rollout logs: `outputs/rollout/ella-eval/{E1-A10k-48, E1b-A10k-TE-48, E1c-A10k-TE-lightID-48, E1d-A50k-TE-48}.jsonl` (HF `mimimaomao11/toy-blocks-ella-eval`)
- 8 recorded episodes: `outputs/ella-videos-E1b/videos-E1b/episode-01–08/` (`block-positions.json` every 0.25 s in box coordinates; `front-NNNs.jpg`)
- Close events: `results/2026-12-18_gripper-behavior/ella_events.csv` (the `results/gripper-behavior/` named in the task description was renamed to this folder during the reorganisation)
- Training data: `datasets/glows/toy-blocks-merged-62-20261212` (first-frame `object_position.green_block`)
- Front camera: `packages/simulator/src/simulator/tasks/toy_blocks_collection/toy_blocks_collection_env_cfg.py` (pos (3.3, 2.55, 1.1), rot (0, 0, −0.58292, −0.81253), opengl)

## How to reproduce
```bash
# items 1-6 and shared scenes: statsmodels is not in the project env; uv builds a throwaway env, .venv is untouched
uv run --no-project --with statsmodels --with pandas --with scipy --with pyarrow python -I \
    scripts/analysis/covariate_check.py --out results/2026-12-18_covariate-check
# item 7: push direction (numpy only)
.venv/bin/python scripts/analysis/covariate_push.py --out results/2026-12-18_covariate-check
```
Versions: statsmodels 0.15.0, scipy 1.17.1, pandas 3.0.2. The standardisation bootstrap uses the fixed seed 20261218.

## Outputs
| File | Description |
| --- | --- |
| `summary.txt` | Full text output of items 1–6 and the shared-scene pairing |
| `per_episode.csv` | 192 episodes: success, dx/dy of the three blocks, green row, lighting, whether in a training lighting cell, round number |
| `rows_by_run.csv` | Item 1: episodes, successes and Wilson 95% CI per run × row |
| `success_by_round.csv` | Item 1: successes per round of 4 episodes |
| `standardised_rates.csv` | Item 2: raw and standardised success rates (3 sets of weights), bootstrap CI |
| `logistic.csv` | Item 3: ML and Firth coefficients, OR, CI, p |
| `cut_sensitivity.csv` | Item 4: cut points −15 / −10 / −5 mm |
| `merged62_green.csv`, `merged62_green_y_grid.csv` | not included: item 5, green bridge position of every training episode and the episodes per y grid point (private HF dataset `physical-ai26-toy-blocks/toy-blocks-merged-62-20261212`, revision `9970de4e9eed710acc01ddbaf9dea2a2edb55379`); the grid counts are in section 5 below |
| `light_covered_episodes.csv` | Item 6: episodes whose lighting is in a training-covered cell |
| `shared_scenes.csv` | Extra: scenes with exactly the same positions in two runs, and the paired results |
| `push_events.csv`, `push_summary.txt` | Item 7: time, vector, start and end position of each push; front-camera axes |

## Results (numbers from `summary.txt`, `push_summary.txt`)

Row definition: green bridge y offset from 0.82 m; low −30 to −10, mid −10 to +10, high +10 to +30 mm; boundary values go to the lower row (same as `factor_success.py`; rollout positions are continuous, so in practice none falls exactly on a boundary).

### 1. Per-run stratification
Successes (Wilson 95% CI):

| Run | Total | Low row | Mid row | High row | Share of episodes low / mid / high |
| --- | --- | --- | --- | --- | --- |
| E1 (A10K, 30 steps) | 1/48 (2%, 0–11) | **1/17** (6%, 1–27) | 0/13 (0%, 0–23) | 0/18 (0%, 0–18) | 35 / 27 / 38% |
| E1b (A10K, TE) | 9/48 (19%, 10–32) | 6/13 (46%, 23–71) | 3/22 (14%, 5–33) | 0/13 (0%, 0–23) | 27 / 46 / 27% |
| E1c (A10K, TE, lighting restricted) | 10/48 (21%, 12–34) | 10/19 (53%, 32–73) | 0/12 (0%, 0–24) | 0/17 (0%, 0–18) | 40 / 25 / 35% |
| E1d (A50K, TE) | 14/48 (29%, 18–43) | 8/13 (62%, 36–82) | 3/19 (16%, 6–38) | 3/16 (19%, 7–43) | 27 / 40 / 33% |

- E1 stratified: almost 0 in all three rows, and its only success is in the low row; there is no "46% in the low row" as in E1b.
- Blue and red positions: in all four runs the mean dx and dy are within ±6 mm, the standard deviation is 14–18 mm and the range is close to ±30 mm; no run leans clearly to one side (per-run numbers in `summary.txt`).
- Lighting: E1, E1b and E1d have **exactly the same lighting episode by episode** (48/48 episodes identical; lighting is set by the episode index and is not synchronised with the positions), intensity 2562–7980, 3014–6473 K, 6/48 in a training-covered cell. E1c has 4511–5496, 5302–5895 K, 46/48 in covered cells.
- Successes per round (4 episodes): E1 `1 0 0 0 0 0 0 0 0 0 0 0`; E1b `0 1 1 2 1 0 0 0 2 0 1 1`; E1c `1 1 0 1 1 1 1 1 1 0 1 1`; E1d `3 2 1 2 0 0 2 0 0 0 1 3`. There is no consistent trend between the first and second halves (rounds 1–6 vs 7–12: E1b 5 vs 4, E1c 5 vs 5, E1d 8 vs 6).
- **The first round of all four runs has exactly the same scenes** (seed 42), and they diverge only afterwards; between any two runs some scenes recur at different indices (see "Extra").

### 2. Direct standardisation
Each run's three row success rates are applied to the same set of row shares. The CI is a stratified bootstrap over run × row, 10,000 draws; a row with 0/n contributes no variance, so the CI is too narrow.

| Run | Raw | Standardised (four runs pooled shares 0.32/0.34/0.33) | Standardised (E1b+E1d shares 0.27/0.43/0.30) | Standardised (1/3 each) |
| --- | --- | --- | --- | --- |
| E1 | 2.1% | 1.9% (0.0–5.7) | 1.6% | 2.0% |
| E1b | 18.8% | 19.6% (9.7–29.5) | 18.3% | 19.9% |
| E1c | 20.8% | **17.0%** (10.2–23.8) | 14.3% | 17.5% |
| E1d | 29.2% | 31.5% (19.8–43.8) | 29.1% | 32.0% |

After standardisation E1, E1b and E1d barely change (≤ 2.3 percentage points); E1c drops from 20.8% to 17.0% because it drew the most low-row episodes (40%). The order E1 < E1c ≈ E1b < E1d is unchanged.

### 3. Logistic regression
`success ~ low + TE + A50K`, E1 + E1b + E1d, n = 144, 24 successes (8 events per parameter):

| Term | ML: OR (95% Wald CI) | Wald p | LR p | Firth: OR (95% CI) | Firth penalised LR p |
| --- | --- | --- | --- | --- | --- |
| low row | 8.78 (3.08–25.05) | < 10⁻⁴ | < 10⁻⁴ | 8.02 (2.89–22.28) | < 10⁻⁴ |
| temporal ensembling TE | 16.56 (1.88–145.7) | 0.011 | 0.0011 | 11.32 (1.76–72.83) | 0.0020 |
| A50K | 2.06 (0.70–6.02) | 0.19 | 0.18 | 1.97 (0.69–5.66) | 0.19 |

- E1c separately: E1b + E1c, `success ~ low + lightID`: low row OR 21.6 (5.4–85.4), p < 10⁻⁴; lightID OR 0.72 (0.21–2.43), p = 0.60 (Firth 0.74, p = 0.61).
- E1c alone: low row 10/19 vs elsewhere 0/29 (Fisher p = 1.4×10⁻⁵). There is no success at all outside the low row, so ordinary ML has no finite solution (complete separation); only Fisher and Firth are reported (OR 65, CI 3.3–1287).
- **Sample-size limits:**
  - Incomplete design: there is no "A50K without temporal ensembling" run, so the TE effect comes only from E1 vs E1b and the A50K effect only from E1b vs E1d; neither can be separated from an interaction.
  - The TE estimate rests mainly on E1's single success, so the CI is very wide (1.9–146×).
  - 8 events per parameter is below the usual 10, so Firth was added as a check; both methods agree.
  - The non-significant A50K OR of 2.06 does not mean there is no effect: this sample has too little power to detect an OR of 2.

### 4. Cut-point sensitivity
Low row = green dy ≤ cut point (lower edge −30), low row vs the rest, two-sided Fisher:

| Run | Cut −15 mm | Cut −10 mm | Cut −5 mm |
| --- | --- | --- | --- |
| E1b | 5/11 vs 4/37, p = 0.020 | 6/13 vs 3/35, p = 0.0073 | 6/16 vs 3/32, p = 0.044 |
| E1d | 7/11 vs 7/37, p = 0.0079 | 8/13 vs 6/35, p = 0.0048 | 8/18 vs 6/30, p = 0.10 |
| E1b + E1d | 12/22 vs 11/74, p = 0.00036 | 14/26 vs 9/70, p = 8×10⁻⁵ | 14/34 vs 9/62, p = 0.0055 |
| E1c | 8/16 vs 2/32, p = 0.0010 | 10/19 vs 0/29, p = 1.4×10⁻⁵ | 10/22 vs 0/26, p = 9.9×10⁻⁵ |
| E1 (reference) | 1/14 vs 0/34, p = 0.29 | 1/17 vs 0/31, p = 0.35 | 1/21 vs 0/27, p = 0.44 |

The effect does not depend on the −10 mm cut: pooled and E1c are significant at all three cut points. The only exception is E1d alone at −5 mm, p = 0.10. The closer the cut moves to 0, the lower the low-row success rate (pooled 55% → 54% → 41%), which means success falls continuously with y rather than dropping off a cliff at −10 mm.

### 5. merged-62 y grid points
| Green dy (mm) | Episodes | Boundary to lower row | Strict rule |
| --- | --- | --- | --- |
| −30.0 | 7 | low | low |
| −26.8, −23.5 | 1, 1 | low | low |
| −20.0 | 7 | low | low |
| −14.8 | 1 | low | low |
| −10.0 | 9 | low | boundary |
| 0.0 | 11 | mid | mid |
| +10.0 | 8 | mid | boundary |
| +11.4 | 1 | high | high |
| +20.0 | 7 | high | high |
| +20.8, +25.2 | 1, 1 | high | high |
| +30.0 | 7 | high | high |

- Under the strict rule the 17 high-row episodes are **not crowded near the midline**: only 1 is at +11.4; of the rest, 7 are at +20, 7 at +30 and 2 at +20.8 / +25.2.
- The high row is almost a mirror image of the low row (−30 ×7, −20 ×7, −26.8, −23.5, −14.8).
- Each 7-episode grid line (±20, ±30) is spread evenly over the 7 points dx −30 to +30.
- So "the low and high rows have the same amount of data but a 5× difference in success" also holds at the grid-point level.
- All 11 mid-row episodes are at dy = 0; another 17 lie on the ±10 boundaries.

### 6. Lighting-covered episodes
Lighting is identical episode by episode, so in E1, E1b and E1d the covered episodes are always episodes 2, 8, 16, 27, 36 and 47, but with different block positions.

| Run | Green dy of the 6 episodes (row) | low / mid / high | Low-row success: covered vs not covered |
| --- | --- | --- | --- |
| E1b | −28 (low), +16 (high), −19 (low), +7 (mid), +22 (high), +24 (high) | 2 / 1 / 3 | 0/2 vs 6/11 |
| E1d | −28 (low, success), −20 (low), −6 (mid), +6 (mid), −6 (mid), +24 (high) | 2 / 3 / 1 | 1/2 vs 7/11 |
| E1 (reference) | −28 (low), +22 (high), +14 (high), −19 (low), −7 (mid), +20 (high) | 2 / 1 / 3 | 0/2 vs 1/15 |

- The covered episodes do not all happen to fall in the hard rows: E1b and E1d each have 2/6 in the favourable low row, similar to the overall share (27%).
- But 3 of E1b's 6 episodes are in the high row (50%, vs 27% overall), so E1b's "0/6 inside coverage" is partly explained by position.
- Within the low row: covered 1/4, not covered 13/22 (E1b + E1d). The sample is too small to conclude, but there is no sign that covered episodes do better.

### Extra: shared scenes (paired)
Scenes with exactly the same positions, comparing the two runs' results. Discordant pairs use the exact McNemar test:

| Comparison | Shared scenes | Successes | only the first / only the second succeeded | McNemar p |
| --- | --- | --- | --- | --- |
| E1 vs E1b | 8 | 1 vs 2 | 1 / 2 | 1.0 |
| E1b vs E1d | 25 | 3 vs **12** | 1 / 10 | **0.012** |
| E1b vs E1c | 21 | 4 vs 5 | 2 / 3 | 1.0 |
| E1 vs E1d | 16 | 1 vs 3 | 0 / 2 | 0.5 |

- On the same 25 positions, A50K does better than A10K (10 vs 1 discordant, p = 0.012).
- This pairing should be read conservatively:
  - Only 8 of the 25 are at the same index and so have the same lighting; the other 17 have different lighting (but item 3 shows lighting has no effect).
  - Which scenes are shared depends on the success or failure of earlier episodes. I presume successful episodes end early and change the later random draws, but this was not verified. So these 25 scenes are not a random sample.

### 7. Push direction (8 recorded episodes, A10k-te, TE horizon 1)
- The scenes of these 8 recordings are the same as episodes 0–7 of E1 / E1c (green bridge positions within ≤ 0.2 mm), but they were recorded separately. They match E1b only for episodes 0–3.
- Box frame to world: world_x = 3.0 − box_y, world_y = 0.8 + box_x. After conversion, episode-01's start matches E1b episode 0.

| Episode | Result | Green start dx, dy (mm) | Row | First push (time, vector, length, angle) | Nearby close |
| --- | --- | --- | --- | --- | --- |
| ep01 | failed | +6.8, −29.4 | low | 5.0–6.0 s, (+32.8, +42.7), 54 mm, 52° | 5.5 s empty close |
| ep02 | failed | +14.2, −5.6 | mid | 4.75–5.25 s, (+21.3, +32.6), 39 mm, 57° | 5.0 s empty close |
| ep04 | failed | +0.8, −17.6 | low | 5.0–6.0 s, (+2.5, +5.5), 6 mm, 66° | 5.5 s empty close |
| ep05 | failed | −14.0, −25.3 | low | 4.5–5.25 s, (+30.8, +41.8), 52 mm, 54° (again at 25 s: (+18.7, +28.7), 57°) | 5.0 s empty close |
| ep06 | failed | −22.9, −14.4 | low | 4.0–4.5 s, (+34.7, +44.1), 56 mm, 52° | 4.5 s empty close |
| ep08 | failed | −7.2, +17.4 | high | 2.0–2.75 s, (−31.1, +13.0), 34 mm, 157° | 2.5 s empty close (too early) |
| ep03 | succeeded | +19.8, −27.9 | low | before the lift 4.75–5.75 s, (+15.3, +8.0), 17 mm | 5.5 s lift |
| ep07 | succeeded | −7.5, +16.8 | high | — | 4.5 s lift |

- **4 clear failure pushes, almost always in the same direction.** ep01, 02, 05 and 06 all point at 52–57°, i.e. +x, +y; lengths 39–56 mm. The vectors' standard deviation is only (6.0, 5.2) mm, while the starts of these 4 episodes have a standard deviation of (17.5, 11.2) mm, with start dy from −29 to −6. ep05's second push is also 57°.
- **Comparing the two hypotheses:**
  - "Fixed world point" predicts: the end points cluster (slope of end on start about 0), and the push vector changes with the start (slope about −1).
  - Measured: slope of end on start x +0.75, y +0.68; slope of push vector on start x −0.25, y −0.33.
  - **This fits "a fixed offset relative to the block" better**, with partial following in y. That agrees in direction with the TCP y slope of 0.46–0.64 measured by vision-check.
  - Including ep08: the end-point slope in y drops to +0.36, because ep08 closes early at 2.5 s before the arm reaches the block.
- **Image evidence (by eye, front-004s and 005s of ep01 / 02 / 05 / 06):** the left finger lands to the left of the green bridge (+x) and the right finger on the bridge's right rear edge. On closing, the right finger pushes the bridge out to the front left, i.e. +x, +y. In terms of the gripper centre relative to the block this is about (+x, −y), the same signs as vision-check's Cloud TCP offset (+12 to +36, −6 to −24 mm).
- **Failed low-row episodes:** of the 5 low-row episodes in the 8 recordings only 1 succeeded (ep03). Of the 4 low-row failures, 3 are the fixed-direction pushes above and ep04 pushes only 6 mm. So in these 8 recordings the low row is not better. The sample is too small to contradict the 48-episode results, but it does not support them either.
- **The direction of "to the left" (original record "one block width to the left"):**
  - Front camera (opengl) axes: image right = world −x, image up = (0, −0.32, +0.95), viewing direction = (0, −0.95, −0.32).
  - So **"left" in the front view is world +x, not −y**. World ±y is mainly depth in the front view: −y is farther from the camera and appears slightly higher in the image.
  - This agrees with vision-check: the A10K / A20K TCP is offset by 36 / 29 mm in +x and A50K by 12 mm, matching the "left offset" in the front view.
  - In the same data the −y offset (−17 / −24 mm) is almost invisible in the front view; failure-taxonomy's limitations also say "front view only, so front-back offsets cannot be seen".
  - Source of the record: what I found in the project is `results/2026-12-16_failure-taxonomy/summary.md`, with evaluation evidence from Cloud's 12-12 / 13 evaluation. If "the 12/13 record" refers to another document, it needs checking (TBD). The actual block width was not verified; the unified wording "front-view left, i.e. world +x" no longer mentions width.

## Conclusion
1. **The position mix is not the main cause of the differences in overall success.** After standardisation E1 / E1b / E1d move by only ≤ 2.3 percentage points and the order is unchanged. Only E1c is overestimated by about 4 percentage points (20.8% → 17.0%) because it drew more low-row episodes.
2. **Temporal ensembling stays significant after controlling for the low row**: OR about 11–17, p ≤ 0.002. But it rests on E1's single success, so the CI is very wide. A10K→A50K has an OR of about 2, not significant unadjusted or adjusted; on the 25 shared scenes A50K is clearly better (12 vs 3, p = 0.012), which is suggestive evidence that should be read conservatively.
3. **E1c's restricted lighting still does not help after controlling for position**: OR 0.72, p = 0.60.
4. **The low-row effect is robust to the cut point**, and success falls continuously with y; the training data's high and low rows are also symmetric at the grid-point level. So "data density is not the main cause" holds.
5. **The lighting-covered episodes are not concentrated in the hard rows**, but 3 of E1b's 6 are in the high row, so "0/6 inside coverage" is partly explained by position.
6. **Failure pushes fit "a fixed offset relative to the block"** with only partial following in y, rather than "aiming at a fixed world point". This disagrees with EVAL_SUMMARY's original conclusion (c) "does not adjust the grasp point to the position; succeeds only when the block happens to sit near its habitual grasp point", which has been rewritten as: the model adjusts its grasp position from the images, but in y it only follows by about 0.5–0.7, the grasp point is shifted towards −y overall (about 17–24 mm on average), and there is a constant +x offset; the weak following in y and the −y shift cancel out in the low row, so success falls steadily with y (see "Report rewrites" below).
7. **"Left" in the front view is world +x, not −y.** All reports now use the wording "front-view left, i.e. world +x".

## Limitations
- 48 episodes per run, single seed. Standardisation treats the success rate within each row as known, and a row with 0/n makes the CI too narrow.
- Logistic regression: incomplete design (no A50K without TE), only 1 success in E1, 8 events per parameter. Confirmed with Firth, but it is still a small sample.
- The shared scenes "drift" out of the success or failure of earlier episodes and are not a random pairing; 17/25 have different lighting.
- The push analysis has only 8 recordings and 4 clear pushes. There are no joint or TCP logs; the gripper position is inferred from block displacement and two front-view frames. The recordings share only 4 scenes with the 48-episode E1b.
- In the same scene, with the same checkpoint and temporal ensembling, recording ep03 (scene index 2) succeeded while E1b episode 2 failed. This may be simulation nondeterminism or a lighting difference; the cause was not investigated. It also means that single-episode paired comparisons are noisy in themselves.
- Many tests, no multiple-comparison correction; only results that recur across runs or agree with other evidence are used.

## Report rewrites (applied)
The following rewrites were applied to the reports on 2026-12-18 after the user confirmed them. H3 (the mechanism in conclusion (c)) and "to the left" use the same wording in every file; as confirmed by the user, H3 adds "the grasp point is shifted towards −y overall", because a constant +x offset does not change with y and cannot explain why only the low row succeeds. (The reports were bilingual at the time; the quotes below are English renderings, and the line numbers refer to the files as they were then.)

| Location | Original sentence (summary) | Wording applied |
| --- | --- | --- |
| `EVAL_SUMMARY_20261217.md` lines 92–93, conclusion (a) | "A10K goes from 1/48 to 9/48, p=0.015 … A10K→A50K (19%→29%, p=0.34) is not significant at present." | "A10K goes from 1/48 to 9/48 (p=0.015). Adjusting for whether the green bridge is in the low row, temporal ensembling has OR 16.6 (95% CI 1.9–146, LR p=0.001), but it rests on E1's single success, so the CI is wide. A10K→A50K has OR 2.1 (0.7–6.0, p=0.18) after adjusting for position, still not significant; on the 25 scenes shared by the two runs A50K scores 12/25 and A10K 3/25 (McNemar p=0.012), in the same direction, but the shared scenes are not a random pairing, so this is only suggestive." |
| Same file lines 96–97, conclusion (b) | "… E1c drew more favourable positions … stratified by position, lighting still shows no benefit …" | Kept, with the addition: "Standardised for position, E1c is 17.0% and E1b 19.6%; in a logistic regression adjusting for the low row, limiting the lighting has OR 0.72 (0.21–2.43, p=0.60)." |
| Same file lines 100–101, conclusion (c) | "Presumably the model does not adjust its grasp point to the block position it sees, and succeeds only when the block happens to sit near its habitual grasp point." | "Presumably the model adjusts its grasp position from the images, but in y it only follows by about 0.5–0.7, the grasp point is shifted towards −y overall (about 17–24 mm on average), and there is a constant +x offset; the weak following in y and the −y shift cancel out in the low row, so success falls steadily with y. Evidence: in failed runs the green bridge is pushed in an almost fixed direction (52–57° in 4 runs, start dy −29 to −6 mm), which fits 'the gripper aims at the block plus a fixed offset' rather than a fixed world point; y follows only partly (slope about 0.7 from the recordings; 0.46–0.64 in vision-check). This is still an inference; the push analysis covers only 4 runs." (English version updated to match) |
| Same file line 103, data density | "The low and high rows hold the same amount of data (17 vs 17) …" | Kept, with the addition: "The grid points are symmetric too: of the 17 high-row episodes only 1 is at +11.4 mm, the rest at +20 (7), +30 (7), +20.8 and +25.2; the low row has −30 (7), −20 (7), −26.8, −23.5 and −14.8. The high row is not crowded near the midline." and: "The low-row effect is robust to the cut: with the upper edge at −15 or −5 mm, pooled E1b+E1d still gives p ≤ 0.006." |
| Same file lines 49–50, lighting coverage | "Covered runs did not do better (E1b 0/6 vs 9/42; E1d 1/6 vs 13/42)." | Added: "In E1b, 3 of these 6 runs fall in the high row, where success is lowest, so part of E1b's 0/6 is explained by position; within the favourable low row, covered runs succeed 1/4 and uncovered runs 13/22 (E1b+E1d); the sample is too small, but there is no sign that covered runs do better." |
| Same file lines 118–119, limitation "single seed" | "Block start positions still differ between runs … lighting is identical … so between-run comparisons are not paired by position." | "The first round (4 episodes) is identical in all four runs and then diverges; some scenes recur at other indices (E1b–E1d 25, E1b–E1c 21, E1–E1d 16, E1–E1b 8). Lighting in E1 / E1b / E1d is identical episode by episode (it follows the index, not the position drift). Standardising for position changes each run's success rate by ≤ 2.3 percentage points (E1c −3.8), so the position mix is not the main source of the between-run differences (see `results/2026-12-18_covariate-check/`)." |
| Same file lines 124–125, limitation "correlation, not causation" | "Conclusion (c)'s 'the model does not adjust the grasp point from vision' is an inference …" | "The mechanism in conclusion (c) is an inference: the push directions in the recordings support 'a fixed offset relative to the block' over 'a fixed world point', but they come from only 4 runs and there is no TCP log; it needs E2 or an evaluation with joint logs to confirm." |
| `results/2026-12-16_failure-taxonomy/summary.md` line 45 | "to the left of the green bridge (in the front view, about one block width off)" | "front-view left of the green bridge, i.e. world +x", with the note: left in the front view = world +x (the camera looks along −y); vision-check measured a TCP offset of +x 12–36 mm and −y 6–24 mm, and the −y part cannot be seen in the front view. |
| `results/2026-12-16_failure-taxonomy/README.md` line 32, notes of one A10K episode in `failure_taxonomy.csv` (not included) | "(about one block width off in the front view)" | "(left in the front view, i.e. world +x)"; the other CSV columns unchanged |
| `results/2026-12-17_eval-E1-E1d/README.md` conclusion (c) | "Presumably the model does not adjust its grasp point from the images" | "Presumably the model adjusts its grasp position from the images, but in y it only follows by about 0.5–0.7, the grasp point is shifted towards −y overall (about 17–24 mm on average), and there is a constant +x offset; the weak following in y and the −y shift cancel out in the low row, so success falls steadily with y (see 08 covariate-check)" |
| `EVAL_SUMMARY_20261217.md` limitations, `results/2026-12-17_eval-E1-E1d/README.md` limitations | (new) | "The same checkpoint, scene and setup can still give different results (one case between the recording and E1b), so paired evaluations are also random" |
| `results/README.md` index | no row 08 | Added: `08 | 2026-12-18 | 2026-12-18_covariate-check/ | How much of the E1–E1d differences comes from the position mix? | after standardisation changes ≤ 2.3 percentage points (E1c −3.8); after controlling for position TE stays significant, A50K does not; failure pushes fit a relative offset | done (draft)`; added 08 to the date notes; added 08 and H3 above to the "Diagnose" part of the storyline. |

## Related
- [`../2026-12-17_eval-E1-E1d/`](../2026-12-17_eval-E1-E1d/): the original analysis being checked and `EVAL_SUMMARY_20261217.md`.
- [`../2026-12-16_vision-check/`](../2026-12-16_vision-check/): slope and offset of TCP on the green bridge (Cloud, no TE).
- [`../2026-12-16_failure-taxonomy/`](../2026-12-16_failure-taxonomy/): the source of the original "one block width to the left" (now "front-view left, i.e. world +x").
- [`../2026-12-18_gripper-behavior/`](../2026-12-18_gripper-behavior/): close events of the recordings (`ella_events.csv`).
- [`../../e2/`](../../e2/): more mid-row and high-row demos; this experiment supports adding data in y, but the mechanism is partial following, not no following at all.
- Scripts: [`../../scripts/analysis/covariate_check.py`](../../scripts/analysis/covariate_check.py), [`../../scripts/analysis/covariate_push.py`](../../scripts/analysis/covariate_push.py)
- Index: [`../README.md`](../README.md) (row 08 added)
