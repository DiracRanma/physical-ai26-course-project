# YAW-FG amendment 2, as changed by amendment 3: paired mirrored-green evaluation (YAW25_HARD), R68 vs R64-FT5K

Rules: `e2/yaw-firstgrasp-prereg/AMENDMENT-2.md`, with `AMENDMENT-3.md` (R68 replaces R67 as the primary; no other model) (labels from `PREREGISTRATION.md`). Not the official leaderboard; not pooled with other runs.

## Starts and mirror checks

- starts R64-FT5K | R68: 48 common scenes identical; excluded: none; unpaired: only R64-FT5K 0, only R68 0
- mirror R64-FT5K: 24 of 24 groups have matching +/- scenes; left out of the sign comparison: none
- mirror R68: 24 of 24 groups have matching +/- scenes; left out of the sign comparison: none

## Runs (every episode)

| run | successes | Wilson 95% | green + | green − | green sustained lift | blue | red | first close on green | green first-grasp stable lift | traces |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R64-FT5K | 22/48 | 32.6%–59.7% | 3/24 | 19/24 | 28/48 | 26/48 | 23/48 | 48/48 | 23/48 | 48/48 |
| R68 | 18/48 | 25.2%–51.6% | 3/24 | 15/24 | 25/48 | 21/48 | 19/48 | 48/48 | 21/48 | 48/48 |

## Primary: R68 vs R64-FT5K, three blocks in the box (paired by scene)

- Paired scenes: **48** (instruction mismatches set aside: 0); unpaired new rows: none; unpaired control rows: none

| | R64-FT5K succeeded | R64-FT5K failed |
| --- | ---: | ---: |
| R68 succeeded | 14 | b = 4 |
| R68 failed | c = 8 | 22 |

- On the pairs: R68 18/48, R64-FT5K 22/48; b − c = -4; exact McNemar p = 0.388

**Decision: directionally worse (not significant)** (exact McNemar p < 0.05: improved / worse; |b - c| >= 3 with p >= 0.05: directionally better / worse (not significant); otherwise no measurable effect; at least 40 pairs)

| subset | pairs | both | b (only new) | c (only control) | neither | exact McNemar p | label (descriptive) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| green +15…+25 | 24 | 2 | 1 | 1 | 20 | 1.000 | no measurable effect |
| green −25…−15 | 24 | 12 | 3 | 7 | 2 | 0.344 | directionally worse (not significant) |
- Negative angles: c − b = 4 on 24 pairs (a drop of 3 or more: flagged; fewer than 40 pairs, descriptive).

### Green first-grasp stable lift, R68 vs R64-FT5K (paired)

| subset | pairs | both | b (only new) | c (only control) | neither | exact McNemar p | label |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| all | 48 | 19 | 2 | 4 | 23 | 0.688 | no measurable effect |
| green + | 24 | 3 | 1 | 1 | 19 | 1.000 | no measurable effect |
| green − | 24 | 16 | 1 | 3 | 4 | 0.625 | no measurable effect |
- Overlap with R68's training data: run locally (private data) and pass --overlap R68=<file>.

## Gripper yaw vs green yaw at the first close (slope: 1 = turns with the bridge, 0 = does not turn)

| run | episodes (first close on green) | slope | 95% CI (bootstrap over groups) | slope, green + only | slope, green − only |
| --- | ---: | ---: | --- | ---: | ---: |
| R64-FT5K | 48 | 0.248 | 0.192 – 0.316 | 0.172 | -1.340 |
| R68 | 48 | 0.296 | 0.235 – 0.370 | 0.184 | -1.449 |
- Slope difference R68 − R64-FT5K: 0.049 (95% CI 0.036 – 0.063, paired bootstrap over groups) — secondary
- The per-sign slopes use green yaws from only one 10-degree range each; they are descriptive and imprecise.

## The first close command: hand minus the expert's wrist reference for the green bridge

Env frame (world axes, origin at the env origin): x, y horizontal, z up; the robot base faces +y (+y is away from the robot, +x to its right). Reference: `e2/yaw25_hard/wrist_reference.py`. Δyaw is folded into (−90°, 90°] (the bridge is 180°-symmetric). Medians, with the interquartile range in brackets. Rows: only episodes whose first close command is nearest the green bridge.

| run | green | episode | n | ΔX mm | ΔY mm | ΔZ mm | Δyaw deg | \|Δxy\| mm | green pushed before the close | green first-grasp stable lift |
| --- | --- | --- | ---: | --- | --- | --- | --- | --- | ---: | ---: |
| R64-FT5K | + | success | 3 | 0.3 [-1.0, 1.5] | 0.7 [-2.3, 1.7] | -9.9 [-10.5, -9.1] | -18.5 [-18.5, -17.2] | 3.6 [3.2, 4.5] | 3/3 | 3/3 |
| R64-FT5K | + | failure | 21 | 4.2 [2.1, 5.1] | -6.8 [-8.9, -4.3] | -9.6 [-10.2, -9.0] | -14.4 [-16.7, -10.1] | 7.9 [6.9, 10.3] | 18/21 | 1/21 |
| R64-FT5K | − | success | 19 | 1.7 [0.1, 3.8] | 3.7 [-1.1, 6.3] | -8.3 [-9.1, -8.1] | 15.6 [8.1, 19.8] | 6.8 [5.3, 8.9] | 4/19 | 16/19 |
| R64-FT5K | − | failure | 5 | 6.8 [2.6, 8.9] | 0.9 [0.7, 4.6] | -8.7 [-8.7, -8.6] | 16.0 [15.4, 24.4] | 8.9 [6.9, 9.4] | 1/5 | 3/5 |
| R68 | + | success | 3 | -0.4 [-0.7, -0.0] | -5.5 [-5.6, 0.1] | -9.1 [-9.9, -8.5] | -16.3 [-17.6, -15.6] | 5.8 [5.7, 5.8] | 2/3 | 3/3 |
| R68 | + | failure | 21 | 4.1 [2.9, 6.2] | -6.7 [-9.5, -3.9] | -10.3 [-10.5, -9.4] | -14.5 [-17.1, -10.6] | 8.8 [8.0, 11.2] | 17/21 | 1/21 |
| R68 | − | success | 15 | 0.4 [-2.1, 3.3] | 4.7 [2.2, 6.5] | -8.4 [-8.9, -8.1] | 15.2 [5.5, 20.9] | 7.1 [5.2, 8.3] | 2/15 | 14/15 |
| R68 | − | failure | 9 | 5.8 [2.4, 8.4] | -2.8 [-8.0, 3.7] | -9.0 [-9.0, -8.5] | 12.4 [11.2, 16.9] | 8.8 [7.3, 11.4] | 5/9 | 3/9 |

- R64-FT5K: first close command not nearest green in 0 episodes
- R68: first close command not nearest green in 0 episodes

## Green + vs green − within each model (paired by group; groups with matching +/- scenes only; descriptive)

| run | groups | both succeed | only + | only − | neither | exact McNemar p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R64-FT5K | 24 | 1 | 2 | 18 | 3 | 0.000 |
| R68 | 24 | 2 | 1 | 13 | 8 | 0.002 |

## Figures

- `figures/slope.png`
- `figures/first_close_dxdy.png`
