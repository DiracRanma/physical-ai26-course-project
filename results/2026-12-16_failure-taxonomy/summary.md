> draft by Claude Code from contact sheets, not yet human-reviewed

# Failure taxonomy summary: A model, D01–D06

Checkpoints: A10K (D-010000), A20K (D-020000), A50K (D-050000). 6 dev scenes each, 18 rollouts. Coded per `CODEBOOK.md`; row-level details in `failure_taxonomy.csv` (not included in the repository).

## first_fail_stage

| first_fail_stage | A10K | A20K | A50K | total |
| --- | --- | --- | --- | --- |
| success | 0 | 0 | 0 | 0 |
| approach / align | 6 | 6 | 5 | 17 |
| close | 0 | 0 | 0 | 0 |
| lift | 0 | 0 | 0 | 0 |
| transport | 0 | 0 | 0 | 0 |
| place / release | 0 | 0 | 1 | 1 |
| **total** | 6 | 6 | 6 | 18 |

## failure_type

| failure_type | A10K | A20K | A50K | total |
| --- | --- | --- | --- | --- |
| `no_close` | 0 | 0 | 0 | 0 |
| `misaligned_close` | 4 | 6 | 0 | 10 |
| `knocked_over` | 1 | 0 | 0 | 1 |
| `slip` | 0 | 0 | 0 | 0 |
| `drop_in_transit` | 0 | 0 | 0 | 0 |
| `no_release` | 0 | 0 | 1 | 1 |
| `outside_box` | 0 | 0 | 0 | 0 |
| `hesitation_timeout` | 0 | 0 | 5 | 5 |
| `other` | 1 | 0 | 0 | 1 |
| **total** | 6 | 6 | 6 | 18 |

## confidence

| confidence | A10K | A20K | A50K | total |
| --- | --- | --- | --- | --- |
| high | 0 | 0 | 0 | 0 |
| medium | 5 | 2 | 6 | 13 |
| low | 1 | 4 | 0 | 5 |

## What the videos show

- **No rollout succeeded.** 16 of 18 never lifted the green bridge (`green_max_rise_m` = 0 in evidence.json). The other two (one A10K, one A50K) put green in the box and fail later.
- **The common failure is the same at every checkpoint:** the gripper descends **front-view left of the green bridge, i.e. world +x** instead of over it. The front camera looks along −y, so front-view left = world +x; vision-check measured a TCP offset of +x 12–36 mm and −y 6–24 mm, and the −y part cannot be seen in the front view.
- **What happens next differs by checkpoint:**
  - A10K: closes beside the bridge and then barely moves until 60 s.
  - A20K: reaches the spot about 0–3 s later and stays there, with fingers visibly opening and closing in place.
  - A50K: repeatedly lifts empty and comes back down beside the bridge (3–4 cycles), coded `hesitation_timeout`.
- **The two partial runs fail differently:**
  - The A10K one: green and blue go in the box, then the arm never descends toward red (`other`).
  - The A50K one: green in the box, blue held above the box from ~27 s and never released (`no_release`).

## Coding rules used for this draft

- **green touched vs untouched:** taken from a per-second green-pixel mask on front.mp4. `touched` means the block's pixel position moved ≥3 px or its outline size changed and stayed changed. A shift of ≤2 px is `untouched`.
- **Stage 1 vs 2:** stage 1 (approach / align) whenever the closed or closing fingers are visibly beside the block rather than around it.
- **`misaligned_close` vs `hesitation_timeout`:**
  - `misaligned_close`: closes beside the block with little motion afterwards.
  - `hesitation_timeout`: repeated up/down or open/close cycles near the block until 60 s.
  - Rows where the fingers open and close in place but the arm stays still could be either; those are marked `low`.
- **fail_time_s:** approximate video second, read from 3 s contact sheets and 1 s close-ups, so ±1–2 s.

## Limits

- **One camera:** only the front camera was used, so front/back offsets of the gripper relative to a block cannot be seen. "Left of the block" is a front-view statement.
- **Finger state is hard to read:** at 640×480 it is often ambiguous whether the fingers are open or closed.
- **Not reviewed yet:** all rows are `reviewed = no`.
