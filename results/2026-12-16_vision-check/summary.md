# Vision check: does the ACT grasp position follow the green bridge?

Draft by Claude Code; not yet human-reviewed.

Question: when the ACT policy (A model, checkpoints A10K / A20K / A50K) first commands the gripper to close, does the gripper (TCP) sit where the green bridge started, and does it move when the bridge moves between scenes?

## Method

- Green bridge start XY: `start.json` → `object_position.green_block`.
- Close moment: first control step where the gripper command is negative (rollouts: `trace.npz` `commands[:, 7]`, 60 Hz; demos: `action[7]`).
- TCP: Franka Panda forward kinematics (Craig modified DH), flange + 0.1034 m along z, on the measured joint angles (rollouts: `trace.npz` `joint_pos[:, :7]`; demos: `observation.state[:7]`).
- Robot base in the scene: pos = (3.3, 0.35, 0.28), rot (w, x, y, z) = (0.707, 0.0, 0.0, 0.707), read from `packages/simulator/src/simulator/tasks/toy_blocks_collection/toy_blocks_collection_env_cfg.py`.
- Offset = TCP XY − green XY. Standard deviations are sample std (ddof = 1).

## 1. Validation on the scripted demonstrations

62 demos, TCP at the first close vs `object_position.green_block` at that same frame:

| | mean (mm) | std (mm) |
| --- | --- | --- |
| dx | -0.8 | 0.7 |
| dy | -7.7 | 0.7 |
| \|dxy\| | 7.8 | 0.7 |
| dz (TCP − block centre) | -1.5 | 0.7 |

Max \|dxy\| over the 62 demos: 9.3 mm. Gate: mean and std of dx, dy each below 10 mm → passed, so the FK and frame transform are used below.

## 2. Rollouts: does TCP follow the bridge?

Regression of TCP position on green bridge start position, per checkpoint (6 scenes each). Slope ≈ 1: the grasp follows the block. Slope ≈ 0: the policy closes at the same place regardless of the block.

| checkpoint | slope x | R² x | slope y | R² y | green std x / y (mm) | TCP std x / y (mm) |
| --- | --- | --- | --- | --- | --- | --- |
| A10K | 0.33 | 0.27 | 0.46 | 0.65 | 16.1 / 18.6 | 10.4 / 10.7 |
| A20K | 0.79 | 0.90 | 0.51 | 0.52 | 16.1 / 18.6 | 13.4 / 13.3 |
| A50K | 0.89 | 0.96 | 0.64 | 0.77 | 16.1 / 18.6 | 14.6 / 13.5 |

## 3. Offsets (TCP − green start)

| group | n | dx mean ± std (mm) | dy mean ± std (mm) | \|dxy\| mean ± std (mm) |
| --- | --- | --- | --- | --- |
| A10K | 6 | 36.3 ± 13.9 | -17.0 ± 11.9 | 41.6 ± 13.6 |
| A20K | 6 | 28.5 ± 5.4 | -23.5 ± 12.9 | 37.9 ± 10.5 |
| A50K | 6 | 12.2 ± 3.5 | -6.1 ± 9.3 | 15.0 ± 7.2 |
| demos (control) | 62 | -0.8 ± 0.7 | -7.7 ± 0.7 | 7.8 ± 0.7 |

Per-rollout and per-demo values (`rollout_offsets.csv`, `demo_offsets.csv`) are not included in the repository (per-episode data of private datasets); neither is the figure `tcp_vs_green.png`, which plots the same per-episode values.

## Limitations

- Only 6 scenes per checkpoint, so each slope and R² rests on 6 points; one odd scene can move them a lot.
- The green start positions span only a few centimetres across the 6 scenes (see the green std column), which limits how precisely a slope can be estimated.
- The close *command* time is not the moment the fingers touch anything. The arm can still be moving at that step, and the policy's command is continuous (about ±1.4), so the first negative step is a threshold choice.
- The TCP comes from textbook Panda DH parameters plus a fixed 0.1034 m flange-to-fingertip offset. It is an approximation of the simulated robot, checked only through the demo offsets above.
- `trace.npz` `block_xyz` is in a different frame from `start.json` (x differs by ±7.5 m, alternating by scene); it is not used here.
- Only the first close is analysed. Later re-grasps (e.g. the A50K retries) are not.
- `start.json` z (450 mm) is the spawn height before the block drops onto the table (settled height in the demos: 394.3 mm). So the rollout `dz_mm` column is relative to the spawn height, not the settled block. Only XY is used in the analysis.
