# YAW-FG amendment 1: paired +/-25-degree yaw evaluation

Rules: `e2/yaw-firstgrasp-prereg/AMENDMENT-1.md` (labels from `PREREGISTRATION.md`).

Starts are checked per pair of models; each comparison excludes only the scenes where its own two models' starts differ, and pairs only scenes both models ran.

- R64-FT5K | R65: 48 common scenes identical; excluded (starts differ): none; unpaired: only R64-FT5K 0, only R65 0
- R64-FT5K | R66: 48 common scenes identical; excluded (starts differ): none; unpaired: only R64-FT5K 0, only R66 0
- R65 | R66: 48 common scenes identical; excluded (starts differ): none; unpaired: only R65 0, only R66 0

## Runs (every episode of each run)

| run | successes | Wilson 95% | green sustained lift | blue | red | diagnostics |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| R64-FT5K | 39/48 | 68.1%–89.8% | 42/48 | 42/48 | 39/48 | 48/48 |
| R65 | 36/48 | 61.2%–85.1% | 38/48 | 37/48 | 36/48 | 48/48 |
| R66 | 40/48 | 70.4%–91.3% | 43/48 | 40/48 | 41/48 | 48/48 |

## Primary: R65 vs R64-FT5K, three blocks in the box (paired by scene)

- Paired scenes: **48** (instruction mismatches set aside: 0); unpaired new rows: none; unpaired control rows: none

| | R64-FT5K succeeded | R64-FT5K failed |
| --- | ---: | ---: |
| R65 succeeded | 35 | b = 1 |
| R65 failed | c = 4 | 8 |

- On the pairs: R65 36/48, R64-FT5K 39/48; b − c = -3; exact McNemar p = 0.375

**Decision: directionally worse (not significant)** (exact McNemar p < 0.05: improved / worse; |b - c| >= 3 with p >= 0.05: directionally better / worse (not significant); otherwise no measurable effect; at least 40 pairs)
- Overlap file for R65: training demos ['ds8']
- Sensitivity, without training-demo near duplicates (none): 48 pairs, b = 1, c = 4, p = 0.375, directionally worse (not significant) (descriptive)
- Sensitivity, without training-demo green near duplicates ['yaw25-532920-4']: 47 pairs, b = 1, c = 4, p = 0.375, directionally worse (not significant) (descriptive)

### Descriptive: sustained lift per colour, R65 vs R64-FT5K (same pairs)

| colour | both | only new | only control | neither | exact McNemar p (descriptive) |
| --- | ---: | ---: | ---: | ---: | ---: |
| green | 38 | 0 | 4 | 6 | 0.125 |
| blue | 37 | 0 | 5 | 6 | 0.062 |
| red | 35 | 1 | 4 | 8 | 0.375 |

## Secondary: R66 vs R64-FT5K, three blocks in the box (paired by scene)

- Paired scenes: **48** (instruction mismatches set aside: 0); unpaired new rows: none; unpaired control rows: none

| | R64-FT5K succeeded | R64-FT5K failed |
| --- | ---: | ---: |
| R66 succeeded | 37 | b = 3 |
| R66 failed | c = 2 | 6 |

- On the pairs: R66 40/48, R64-FT5K 39/48; b − c = 1; exact McNemar p = 1.000

**Decision: no measurable effect** (exact McNemar p < 0.05: improved / worse; |b - c| >= 3 with p >= 0.05: directionally better / worse (not significant); otherwise no measurable effect; at least 40 pairs)
- Overlap file for R66: training demos ['ds12', 'ds8']
- Sensitivity, without training-demo near duplicates (none): 48 pairs, b = 3, c = 2, p = 1.000, no measurable effect (descriptive)
- Sensitivity, without training-demo green near duplicates ['yaw25-532915-3', 'yaw25-532917-1', 'yaw25-532919-2', 'yaw25-532919-3', 'yaw25-532920-4']: 43 pairs, b = 3, c = 2, p = 1.000, no measurable effect (descriptive)

### Descriptive: sustained lift per colour, R66 vs R64-FT5K (same pairs)

| colour | both | only new | only control | neither | exact McNemar p (descriptive) |
| --- | ---: | ---: | ---: | ---: | ---: |
| green | 41 | 2 | 1 | 4 | 1.000 |
| blue | 39 | 1 | 3 | 5 | 0.625 |
| red | 38 | 3 | 1 | 6 | 0.625 |

## Descriptive: R66 vs R65

- Paired scenes: **48** (instruction mismatches set aside: 0); unpaired new rows: none; unpaired control rows: none

| | R65 succeeded | R65 failed |
| --- | ---: | ---: |
| R66 succeeded | 35 | b = 5 |
| R66 failed | c = 1 | 7 |

- On the pairs: R66 40/48, R65 36/48; b − c = 4; exact McNemar p = 0.219

## Descriptive: success by green bridge yaw (measured at the start; every episode of each run)

| green yaw (deg) | R64-FT5K | R65 | R66 |
| --- | ---: | ---: | ---: |
| [-25, -15) | 10/13 | 7/13 | 10/13 |
| [-15, -5) | 11/11 | 11/11 | 11/11 |
| [-5, 5) | 7/7 | 7/7 | 7/7 |
| [5, 15) | 9/9 | 8/9 | 9/9 |
| [15, 25) | 2/8 | 3/8 | 3/8 |
