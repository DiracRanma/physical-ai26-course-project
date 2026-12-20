# 04 · Vision check: does the grasp position follow the green bridge?

## Purpose
At the first gripper close, is the TCP over the green bridge, and does the grasp point move when the bridge moves between scenes? (Does the model use the images to locate the block?)

## Date, status
- Date: 2026-12-16 (from the file modification time 17:56)
- Status: done (draft; `summary.md` notes that it has not been human-reviewed)

## Inputs
- Demos (FK validation): `datasets/glows/toy-blocks-merged-62-20261212`
- Rollouts: HF `physical-ai26-toy-blocks/toy-blocks-eval-evidence-20261212-13` → `evidence/outputs/course/20261212-act120/eval-results/D-0{1,2,5}0000/D01–D06/` (`trace.npz`, `start.json`); A10K / A20K / A50K
- Robot base pose: `packages/simulator/src/simulator/tasks/toy_blocks_collection/toy_blocks_collection_env_cfg.py`

## How to reproduce
```bash
python scripts/analysis/vision_check.py \
    --dataset datasets/glows/toy-blocks-merged-62-20261212 \
    --evidence evidence/outputs/course/20261212-act120/eval-results \
    --out results/2026-12-16_vision-check
```

## Outputs
| File | Description |
| --- | --- |
| `summary.md` | Method, FK validation, regression results, offset table, limitations |
| `demo_offsets.csv` | not included: TCP − green bridge offset at the first close of each of the 62 demos (FK validation; private HF dataset `physical-ai26-toy-blocks/toy-blocks-merged-62-20261212`, revision `9970de4e9eed710acc01ddbaf9dea2a2edb55379`); means and standard deviations are in `summary.md` |
| `rollout_offsets.csv` | not included: TCP and green bridge start position at the first close of each of Cloud's 18 episodes (private HF dataset `physical-ai26-toy-blocks/toy-blocks-eval-evidence-20261212-13`, revision `3c9d53bf2e964e112d380f2910d7b440a9ef49b4`); slopes, means and standard deviations are in `summary.md` |
| `tcp_vs_green.png` | not included: green bridge position (dot) and TCP at closing (×) of each of Cloud's 18 episodes (private HF dataset `physical-ai26-toy-blocks/toy-blocks-eval-evidence-20261212-13`, revision `3c9d53bf2e964e112d380f2910d7b440a9ef49b4`); slopes and offsets are in `summary.md` |

## Results (from `summary.md`)
- FK validation: the demos' \|dxy\| = 7.8 ± 0.7 mm (max 9.3 mm), within the threshold.
- Regression slope of TCP on green bridge position (≈1 means it follows the block, ≈0 means it ignores the block):

| checkpoint | slope x (R²) | slope y (R²) | \|dxy\| offset mean ± std |
| --- | --- | --- | --- |
| A10K | 0.33 (0.27) | 0.46 (0.65) | 41.6 ± 13.6 mm |
| A20K | 0.79 (0.90) | 0.51 (0.52) | 37.9 ± 10.5 mm |
| A50K | 0.89 (0.96) | 0.64 (0.77) | 15.0 ± 7.2 mm |

## Conclusion
The grasp point only partly follows the green bridge (slope in y 0.46–0.64); A10K/A20K are off by about 4 cm on average. Longer training reduces the offset (A50K 1.5 cm), but it is still not aligned the way the demos are.

## Limitations
- Only 6 scenes per checkpoint, and the green bridge position varies by only a few centimetres.
- Only the first close is used; the time of the close command is not the time the fingers touch the block.
- FK uses textbook Panda DH parameters plus a fixed 0.1034 m offset.
- These rollouts do not use temporal ensembling, unlike E1b–E1d.

## Related
- [`../2026-12-16_failure-taxonomy/`](../2026-12-16_failure-taxonomy/): video classification of the same rollouts.
- [`../2026-12-17_eval-E1-E1d/`](../2026-12-17_eval-E1-E1d/): EVAL_SUMMARY cites this result as supporting evidence.
- [`../2026-12-18_gripper-behavior/`](../2026-12-18_gripper-behavior/): reuses this folder's FK (`vision_check.py`).
- Index: [`../README.md`](../README.md)
