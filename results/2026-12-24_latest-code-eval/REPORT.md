# LATEST_CODE_EVAL: R68 and R64 with the course's latest code (60e3e6e)

Official `scripts/rollout.py` and `eval/toy_blocks_collection_eval.py` of HCIS-Lab/physical-ai26-course-project at 60e3e6e, unchanged; seed 42, 50 episodes, 4 environments, 60 s, n_action_steps 1, temporal_ensemble_coeff 0.01. See `README.md` for the setup, the results known before this run, and why these episodes cannot be paired with old-code seed-42 episodes.

## Results (every episode)

| model | three blocks in the box | rate | Wilson 95% |
| --- | ---: | ---: | --- |
| R68 | 43/50 | 86.0% | 73.8%–93.0% |
| R64 | 44/50 | 88.0% | 76.2%–94.4% |

## Starts

- R68 | R64: 50/50 episodes start identically (block positions <= 0.1 mm, lighting <= 1.0, same instruction); excluded from the pairing: none

## Paired: R68 vs R64 (identical starts only)

| | R64 succeeded | R64 failed |
| --- | ---: | ---: |
| R68 succeeded | 42 | b = 1 |
| R68 failed | c = 2 | 5 |

- Pairs: **50**; R68 43/50 (73.8%–93.0%), R64 44/50 (76.2%–94.4%); b − c = -1; **exact McNemar p = 1.000** (two-sided, on the discordant pairs)

## Not comparable episode by episode with the old code

- 0 of the 50 new seed-42 starts equal one of the 48 starts of the old-code seed-42 run of R68 (nearest block difference: min 10.481 mm, median 16.645 mm). The scenes differ, as expected from 60e3e6e's new seed-to-scene mapping.

## Damping (checked in every run)

- R68: 26 PhysX readings, 9 joints x [4] envs, damping 10..10 -> OK (`R68/damping.json`)
- R64: 26 PhysX readings, 9 joints x [4] envs, damping 10..10 -> OK (`R64/damping.json`)

## Files

- `R68/`, `R64/`: `rollout.jsonl` (the official per-episode log; checkpoint path replaced by a label), `console.log` (local paths removed), `result.json`, `damping.json`, `probe.json`, `config.json` (as evaluated)
- `R68/screenshots/`: front and wrist frames of successful episodes (grasp, transport, three in the box), `screenshots.json`
- `starts.json`, `paired.json`, `episodes.csv`, `old_vs_new_starts.json`
