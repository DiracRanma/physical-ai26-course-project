# VERIFY_FINAL: results

Judgment rules were fixed before the evaluations: `VERIFY_FINAL/PREREGISTRATION.md`. Every group used one action per step and temporal ensembling 0.01 (`EVAL_POLICY_CONFIG` lines in `verify_final.log`). Each group was evaluated once.

## V1: official seed 42 (48 episodes, as 2d)

| Model | Seed 42 | Reported | Difference | Reported on | Verdict |
| --- | ---: | ---: | ---: | --- | --- |
| R53 (`V1-R53-50k-seed42-48`) | 45/48 | 44/48 | +1 | Cloud's 48 fixed scenes (seeds 532901-532912), also used to choose the 50K checkpoint | consistent (within 3 episodes) |
| R64 (`V1-R64-ft5k-seed42-48`) | 46/48 | 45/48 | +1 | seed 26021948 (toy-blocks-r64-firstgrasp-regrasp-kd-data-20261220, eval/public48-ft5k) | consistent (within 3 episodes) |

V1 runs of different models share only their first round of starts, so they are not paired comparisons.

## V2: Cloud's 48 fixed scenes (seeds 532901–532912 × 4 slots, one fresh process per seed)

- Starts check: 48/48 V2-R42 starts match Cloud's R53 `evaluation-48.jsonl` (blocks ≤ 0.1 mm, light ≤ 1.0).
- Paired scenes (R42 vs E2t2, same scene and same logged starts): **48/48**
- Successes: R42 39/48, E2t2 37/48

### Primary metric (McNemar)

| | E2t2 succeeded | E2t2 failed |
| --- | ---: | ---: |
| R42 succeeded | 31 | c = 8 |
| R42 failed | b = 6 | 3 |

- Only E2t2 succeeded (b): **6** batch-01-1, batch-05-4, batch-07-1, batch-09-4, batch-11-2, batch-12-1
- Only R42 succeeded (c): **8** batch-02-2, batch-04-2, batch-09-3, batch-10-2, batch-10-3, batch-11-4, batch-12-3, batch-12-4
- Exact two-sided McNemar p = 0.791 (reported; the decision uses the counts)

### Secondary metrics

- E2t2 succeeded in **6** of the 9 paired scenes where R42 failed.
- Recovery episodes in V2-E2t2 (first close empty, green bridge lifted afterwards): **0**: none
- Recovery episodes in V2-R42 (first close empty, green bridge lifted afterwards): **0** (context only): none

### Decision: **no measurable effect (|b - c| <= 2)**

Rule: supports if b − c ≥ 4 and at least 1 recovery episode in V2-E2t2; no measurable effect if |b − c| ≤ 2; otherwise inconclusive.

## V2-R53 (conditional anchor)

Skipped: all 48 V2-R42 starts match Cloud's R53 `evaluation-48.jsonl`, so the fixed-scene procedure reproduces Cloud's scenes.

## Limitations

- One evaluation per group, one training seed per model.
- Starts are matched on logged block positions and lighting only; unlogged state, such as block yaw, is not.
- Cloud chose R53's checkpoint on the 48 V2 scenes; R42 and E2t2 were not selected on them.

## Files (`physical-ai26-toy-blocks/toy-blocks-ella-eval`)

- V1-R53: `VERIFY_FINAL/V1-R53-50k-seed42-48.jsonl`, `VERIFY_FINAL/V1-R53-50k-seed42-48.log`, `VERIFY_FINAL/V1-R53-50k-seed42-48-diag/` (block positions, gripper CSV, lift-only stage table), videos `eval-videos/V1-R53-50k-seed42-48-diag/`
- V1-R64: `VERIFY_FINAL/V1-R64-ft5k-seed42-48.jsonl`, `VERIFY_FINAL/V1-R64-ft5k-seed42-48.log`, `VERIFY_FINAL/V1-R64-ft5k-seed42-48-diag/` (block positions, gripper CSV, lift-only stage table), videos `eval-videos/V1-R64-ft5k-seed42-48-diag/`
- V2-R42: `VERIFY_FINAL/V2-R42-50k-fixed48.jsonl`, `VERIFY_FINAL/V2-R42-50k-fixed48.log`, `VERIFY_FINAL/V2-R42-50k-fixed48-diag/` (block positions, gripper CSV, lift-only stage table), videos `eval-videos/V2-R42-50k-fixed48-diag/`
- V2-E2t2: `VERIFY_FINAL/V2-E2t2-50k-fixed48.jsonl`, `VERIFY_FINAL/V2-E2t2-50k-fixed48.log`, `VERIFY_FINAL/V2-E2t2-50k-fixed48-diag/` (block positions, gripper CSV, lift-only stage table), videos `eval-videos/V2-E2t2-50k-fixed48-diag/`
- Machine-readable results: `VERIFY_FINAL/verify_final_result.json`; log: `verify_final.log`
