# YAW-FG amendment 3: NORMAL_PAIRED, R68 vs R64-FT5K on the official task

Rules: `e2/yaw-firstgrasp-prereg/AMENDMENT-3.md` (labels from `PREREGISTRATION.md`). The official evaluation file and reset, new seeds; not the official leaderboard; not pooled with other runs.

## Starts

- R64-FT5K | R68: 48 common scenes identical; excluded: none; unpaired: only R64-FT5K 0, only R68 0

## Runs (every episode)

| run | three in the box | Wilson 95% | sustained lift green / blue / red | first close lifts a block | first close, stable lift | brief empty close then a new close (episodes) | first close empty | traces |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| R64-FT5K | 46/48 | 86.0%–98.8% | 47 / 46 / 46 | 47/48 | 47/48 | 0/48 | 1/48 | 48/48 |
| R68 | 44/48 | 80.4%–96.7% | 47 / 45 / 46 | 47/48 | 47/48 | 0/48 | 1/48 | 48/48 |

## Primary: R68 vs R64-FT5K, three blocks in the box (paired by scene)

- Paired scenes: **48** (instruction mismatches set aside: 0); unpaired new rows: none; unpaired control rows: none

| | R64-FT5K succeeded | R64-FT5K failed |
| --- | ---: | ---: |
| R68 succeeded | 44 | b = 0 |
| R68 failed | c = 2 | 2 |

- On the pairs: R68 44/48, R64-FT5K 46/48; b − c = -2; exact McNemar p = 0.500

**Decision: no measurable effect** (exact McNemar p < 0.05: improved / worse; |b - c| >= 3 with p >= 0.05: directionally better / worse (not significant); otherwise no measurable effect; at least 40 pairs)
- Ceiling note: the control failed on only 2 of the 48 pairs; 'improved' (p < 0.05) needs at least 6 pairs where only the new run succeeds; 'directionally better' needs at least 3.

## Submission rule (written before the run)

- NORMAL_PAIRED: R68 is submitted unless its decision against R64-FT5K is 'worse' or 'directionally worse (not significant)'. Any other outcome, including 'no decision' (fewer than 40 valid pairs), submits R68.
- Decision: **no measurable effect** → submit: **R68**

## From the trace (descriptive; same pairs)

| per episode | pairs | both | only R68 | only R64-FT5K | neither | exact McNemar p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| first close lifts a block and holds it (stable lift) | 48 | 47 | 0 | 0 | 1 | 1.000 |
| a brief empty close followed by a new close | 48 | 0 | 0 | 0 | 48 | 1.000 |
| the first close is empty, then a new close | 48 | 0 | 0 | 1 | 47 | 1.000 |

First close outcomes (close events from the finger width and block heights, `gripper_common.close_events`):

- R64-FT5K: empty 1, lift:green 47
- R68: empty 1, lift:green 47

Definitions:
- Close events: `gripper_common.close_events` on the whole trace (every 3 control steps plus every gripper command change): lift (a block rises ≥ 20 mm), pinch, empty (fingers shut below 12 mm, nothing lifted); a close in the last second is truncated and left out.
- First close, stable lift: the first close event lifts a block and `analyze_yaw_firstgrasp._stable_after` holds (baseline: the block's height at 1.0 s).
- Brief empty close then a new close: an empty close that reopens within 1.0 s and is followed by another close.
- TCP (in `closes.csv`): panda_hand origin + 0.1034 m along the hand z axis, env frame; TCP yaw = hand x axis + 90° about world z; block yaw relative to its default orientation. Values at the first close command.
