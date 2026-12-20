# 01 · Coverage verification: merged-62 vs P1 rollouts

> The other files in this folder are tracked by git; this README was added afterwards.

## Purpose
Does the training data `toy-blocks-merged-62-20261212` (62 demos) cover the block positions and lighting met at evaluation, and does success differ inside vs outside coverage?

## Date, status
- Date: 2026-12-16 (commit `b87be77`)
- Status: done

## Inputs
- Dataset: `datasets/glows/toy-blocks-merged-62-20261212` (the HF dataset of the same name) → store `stores/toy-blocks-merged-62-20261212`
- Specs: `my_specs/object_pose.ttl` (evaluation range ±3 cm, 3×3 grid, ≥3 demos per cell), `my_specs/image_augmentation.ttl` (lighting 3×3)
- Rollout logs (HF `physical-ai26-toy-blocks/toy-blocks-eval-evidence-20261212-13`, local `evidence/outputs/course/20261212-act120/eval-results/`):
  - `P1-12/rollout.jsonl` → `results-A10k.*` (mapping inferred from the 2/12 success count and naming)
  - `P1-A20k-12/rollout.jsonl` → `results-A20k.*`
  - `P1-A50k-12/rollout.jsonl` → `results-A50k.*`
- 12 episodes per run, seed 42, `eval/toy_blocks_collection_eval.py`

## How to reproduce
```bash
uv run python scripts/store.py verify --store stores/toy-blocks-merged-62-20261212 \
    --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl
for r in "P1-12 A10k" "P1-A20k-12 A20k" "P1-A50k-12 A50k"; do set -- $r
  uv run python scripts/store.py compare --store stores/toy-blocks-merged-62-20261212 \
      --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl \
      --rollout-log evidence/outputs/course/20261212-act120/eval-results/$1/rollout.jsonl \
      --format text --json results/verification-62/results-$2.json > results/verification-62/results-$2.txt
done
# figures are written to the store's figures/ (compare figures in figures/compare/) and copied here
```

## Outputs
| File | Description |
| --- | --- |
| `results-A10k.txt` / `.json` | A10k compare report (text / full JSON) |
| `results-A20k.txt` / `.json` | A20k compare report |
| `results-A50k.txt` / `.json` | A50k compare report |
| `object_pose__{green,blue,red}_block.png` | Heat maps of the training data's block-position coverage on the evaluation-range 3×3 grid |
| `image_augmentation__rect_light.png` | Heat map of the training data's lighting coverage (intensity × colour temperature) |
| `compare/A10k/`, `compare/A20k/`, `compare/A50k/` | Each checkpoint's rollouts drawn over the coverage heat maps (3 position figures, 1 lighting figure) |

The E1–E1d compare results used to be here as well (untracked); they have moved to [`../2026-12-17_eval-E1-E1d/compare/`](../2026-12-17_eval-E1-E1d/compare/).

## Results (from `results-*.txt`)
| checkpoint | successes | block-position coverage | lighting coverage | successes inside lighting coverage | successes outside |
| --- | --- | --- | --- | --- | --- |
| A10k | 2/12 | 12/12 (100%) | 2/12 (17%) | 1/2 | 1/10 |
| A20k | 1/12 | 12/12 (100%) | 2/12 (17%) | 0/2 | 1/10 |
| A50k | 2/12 | 12/12 (100%) | 2/12 (17%) | 0/2 | 2/10 |

## Conclusion
- Block positions: the training data covers every evaluation episode ("the dataset covers every rollout run").
- Lighting: only 2/12 episodes fall in lighting cells the training data covers ("does NOT cover every rollout run"). Episodes inside coverage do not succeed more often.

## Limitations
- Only 12 episodes per run and only 2 inside coverage, so comparing success rates has no statistical weight.
- Coverage only checks whether a cell has ≥3 demos; it does not mean the model learned that cell well.
- The P1-12 ↔ A10k mapping is inferred (the rollout header's checkpoint field only says `./eval-results/P1-12/policy`).

## Related
- [`../2026-12-17_eval-E1-E1d/`](../2026-12-17_eval-E1-E1d/): the same compare applied to the 48-episode E1–E1d, with E1c testing lighting directly.
- [`../2026-12-16_demo-quality-62/`](../2026-12-16_demo-quality-62/): demo quality of the same merged-62.
- Index: [`../README.md`](../README.md)
