# 03 · Failure taxonomy (Cloud's D-scene rollouts)

## Purpose
In Cloud's evaluation videos, at which stage and how does the policy fail, and does it differ between checkpoints?

## Date, status
- Date: 2026-12-16 (from file modification times 17:44–17:49)
- Status: done, but a **draft**: every row has `reviewed = no`; no row has been human-reviewed yet

## Inputs
- HF `physical-ai26-toy-blocks/toy-blocks-eval-evidence-20261212-13` → local `evidence/outputs/course/20261212-act120/eval-results/`
- Checkpoints: A10K (`D-010000`), A20K (`D-020000`), A50K (`D-050000`), 6 D scenes each (D01–D06), 18 episodes in total
- Per episode: `front.mp4` and `evidence.json` (green bridge maximum rise `green_max_rise_m`)

## How to reproduce
No script: `failure_taxonomy.csv` (not included, see Outputs) was coded by hand from thumbnail grids of the 18 `front.mp4` videos (`contact_sheets/`) and the videos themselves, following `CODEBOOK.md` (Claude Code draft). The command that made the thumbnail grids was not kept → **TBD**. The grids are not included: they are frames of Cloud's evaluation videos (private HF dataset `physical-ai26-toy-blocks/toy-blocks-eval-evidence-20261212-13`, revision `3c9d53bf2e964e112d380f2910d7b440a9ef49b4`).

## Outputs
| File | Description |
| --- | --- |
| `CODEBOOK.md` | Coding rules: result per block, first failure stage (1–5), failure type |
| `failure_taxonomy.csv` | not included: 18 rows, one per episode of Cloud's rollouts (private HF dataset `physical-ai26-toy-blocks/toy-blocks-eval-evidence-20261212-13`, revision `3c9d53bf2e964e112d380f2910d7b440a9ef49b4`): result per block, first failing block and stage, failure type, failure time, notes, confidence. The counts are in `summary.md` |
| `summary.md` | Category counts, video observations, coding rules, limitations |
| `contact_sheets/D-0x0000_D0y.jpg` | not included: 18 thumbnail grids of Cloud's `front.mp4` (private HF dataset `toy-blocks-eval-evidence-20261212-13`, revision `3c9d53bf`) |

## Results (from `summary.md`)
- 18 episodes, **0 successes**; in 17 episodes the first failure is at the "align" stage, in 1 at "place".
- 16/18 never lift the green bridge; one A10K and one A50K episode put the green bridge in the box and only fail afterwards.
- Common failure: the gripper comes down to the **left** of the green bridge (left in the front view, i.e. world +x).
- What happens next differs by checkpoint: A10K closes beside the block and then barely moves; A20K stays in place; A50K lifts empty 3–4 times (`hesitation_timeout` 5/6).
- Failure types: `misaligned_close` 10, `hesitation_timeout` 5, `knocked_over` 1, `no_release` 1, `other` 1. Confidence: medium 13, low 5, high 0.

## Conclusion
Almost every failure starts at the first alignment (closing beside the green bridge), not at lifting, transport or placing.

## Limitations
- Front view only, so front-back offsets cannot be seen.
- The 640×480 frames often do not show whether the fingers are open or closed (later filled in by gripper-behavior using trace.npz and wrist videos).
- Not human-reviewed; failure times ±1–2 s.

## Related
- [`../2026-12-16_vision-check/`](../2026-12-16_vision-check/): the same rollouts, measuring the TCP–green offset at closing.
- [`../2026-12-18_gripper-behavior/`](../2026-12-18_gripper-behavior/): gripper open/close timelines of the same rollouts; `gripper_summary.py` reads this folder's `failure_taxonomy.csv` (not included) to decide success.
- Index: [`../README.md`](../README.md)
