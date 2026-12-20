# 05 · Evaluation E1–E1d: temporal ensembling, lighting, checkpoint

## Purpose
Over 48-episode evaluations: (1) does temporal ensembling raise the success rate? (2) Is limited lighting coverage the main cause of failure? (3) Does A10K → A50K help? (4) How does success depend on the blocks' start positions and the lighting?

## Date, status
- Date: 2026-12-17 (the date in the summary's file name; the compare and factor-analysis files were written on 12-18 00:45–00:47)
- Status: done

## Inputs
- Rollout logs: HF `mimimaomao11/toy-blocks-ella-eval` (`E1-A10k-48.jsonl`, `E1b-A10k-TE-48.jsonl`, `E1c-A10k-TE-lightID-48.jsonl`, `E1d-A50k-TE-48.jsonl`) → local `outputs/rollout/ella-eval/`
- Checkpoints: `checkpoints/A10k` (E1), `checkpoints/A10k-te` (E1b, E1c), `checkpoints/A50k-te` (E1d); 48 episodes per run, seed 42
- Store / specs: `stores/toy-blocks-merged-62-20261212`, `my_specs/object_pose.ttl`, `my_specs/image_augmentation.ttl`
- Training data: `datasets/glows/toy-blocks-merged-62-20261212`

## How to reproduce
```bash
D=results/2026-12-17_eval-E1-E1d
# 1) success rates, Wilson CI, Fisher, position strata (prints only)
uv run python scripts/analysis/eval_summary_stats.py \
    --logs outputs/rollout/ella-eval --dataset datasets/glows/toy-blocks-merged-62-20261212
# 2) coverage compare (once per run; store.py writes the figures to stores/.../figures/compare/, then they are copied to $D/compare/<run>/)
for run in E1-A10k-48 E1b-A10k-TE-48 E1c-A10k-TE-lightID-48 E1d-A50k-TE-48; do
  uv run python scripts/store.py compare --store stores/toy-blocks-merged-62-20261212 \
      --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl \
      --rollout-log outputs/rollout/ella-eval/$run.jsonl \
      --format text --json $D/compare/compare-$run.json > $D/compare/compare-$run.txt
done
# 3) factor analysis
uv run python scripts/analysis/factor_success.py outputs/rollout/ella-eval/E1b-A10k-TE-48.jsonl \
    outputs/rollout/ella-eval/E1d-A50k-TE-48.jsonl --out $D/factor-analysis
uv run python scripts/analysis/factor_success.py outputs/rollout/ella-eval/E1c-A10k-TE-lightID-48.jsonl \
    --out $D/factor-analysis-E1c
```
Steps 1 and 3 were re-run on 2026-12-18 after the folders were reorganised; the outputs are byte-identical to before the move.

## Outputs
| File | Description |
| --- | --- |
| `EVAL_SUMMARY_20261217.md` | Summary report: setup and success rates, compare, factor analysis, conclusions, limitations |
| `compare/compare-<run>.txt` / `.json` | The compare report of each of the 4 runs (text / full JSON) |
| `compare/<run>/*.png` | The 4 runs' rollouts drawn over the training-data coverage heat maps (3 block-position figures, 1 lighting figure) |
| `factor-analysis/summary.txt`, `per_episode.csv` | Factor analysis of E1b + E1d (success rate per 3×3 cell, Fisher tests) and per-episode factors |
| `factor-analysis-E1c/summary.txt`, `per_episode.csv` | Factor analysis of E1c on its own |

## Results (from `EVAL_SUMMARY_20261217.md`)
| Run | Setup | Successes | Wilson 95% CI |
| --- | --- | --- | --- |
| E1 | A10k, 30-step action chunks | 1/48 (2.1%) | 0.4–10.9% |
| E1b | A10k, temporal ensembling | 9/48 (18.8%) | 10.2–31.9% |
| E1c | A10k, temporal ensembling + lighting restricted to the training range | 10/48 (20.8%) | 11.7–34.3% |
| E1d | A50k, temporal ensembling | 14/48 (29.2%) | 18.2–43.2% |

- E1 vs E1b: p = 0.015 (the only significant one); E1b vs E1c: p = 1.00; E1b vs E1d: p = 0.34.
- Coverage: block positions are covered in 48/48; lighting is covered in only 6/48 (46/48 for E1c), and episodes inside coverage do not succeed more often (E1b 0/6 vs 9/42).
- With green dy −30 to −10 mm the success rate is 46–62%, elsewhere 0–17%: E1b p=0.0073, E1d p=0.0048, E1c p=1.4×10⁻⁵, significant in each run separately.

## Conclusion
(a) Temporal ensembling is the main improvement; (b) limited lighting coverage is not the main cause (tested directly by E1c); (c) successes concentrate at green dy −30 to −10 mm. Presumably the model adjusts its grasp position from the images, but in y it only follows by about 0.5–0.7, the grasp point is shifted towards −y overall (about 17–24 mm on average), and there is a constant +x offset; the weak following in y and the −y shift cancel out in the low row, so the success rate falls steadily with y (see 08 covariate-check) → proposed E2 (more demos with green in the middle / high rows).

## Limitations
- 48 episodes per run, so the CI is about ±10 percentage points wide; single seed, and the block positions differ between runs, so this is not a paired comparison.
- The factor analysis runs many tests; only effects that recur in each run separately are used.
- E1c uses `toy_blocks_eval_lightID.py`, not the official evaluation file.
- Conclusion (c) is a hypothesis and needs E2 to test it.
- The same checkpoint, scene and setup can still give different results (one case between the recording and E1b), so paired evaluations are also random.

## Related
- [`../verification-62/`](../verification-62/): the same compare applied to P1's 12-episode evaluations.
- [`../2026-12-16_vision-check/`](../2026-12-16_vision-check/): supporting evidence for conclusion (c).
- [`../2026-12-18_gripper-behavior/`](../2026-12-18_gripper-behavior/): gripper behaviour in E1b.
- [`../2026-12-18_covariate-check/`](../2026-12-18_covariate-check/): position standardisation, logistic regression, push direction; adds to conclusions (a)–(c).
- [`../../e2/`](../../e2/): the E2 demo collection and E1e evaluation designed from these conclusions.
- Index: [`../README.md`](../README.md)
