# Toy Blocks: independent 360° yaw stress test

This test is **not an official leaderboard evaluation**. It does not edit
`eval/toy_blocks_collection_eval.py`, alter the policy inputs (front RGB,
wrist RGB, joint state), or change the three-object simultaneous-in-box success
criterion. The stress task inherits official lighting, observations, timing,
and termination; it replaces only the three-object reset's yaw behavior.

After the official XY reset, the test proposes a separate world-Z yaw in
`[-180°, 180°)` for each object. It keeps authored roll/pitch, the official
8 cm minimum center separation, and at least 2 mm of conservative projected
edge clearance between the three USD collision footprints. It tries at most
128 yaw proposals at a start and at most 8 position draws. An invalid start
exhausting both budgets stops evaluation instead of being counted as a policy
failure. The *proposals* are uniform; the *accepted* yaw distribution is
conditioned on clearance.

## Running

Use the project's standard Isaac Sim, Isaac Lab, LeRobot, and simulator
installation. Run commands from the repository root with the Python executable
used for the course rollout.

```bash
python scripts/rollout_all_yaw360.py --help
python scripts/rollout_all_yaw360.py --device=cuda --enable_cameras --headless \
  --seed=42 --policy_type=lerobot-act --policy_checkpoint_path=/path/to/pretrained_model \
  --policy_action_horizon=1 --num_envs=2 --eval_rounds=12 --episode_length_s=60 --step_hz=60
```

The example seed is not a held-out scene manifest. Configure the intended ACT
temporal-ensemble option in the provided checkpoint; the wrapper does not set
it. The wrapper runs with a temporary private checkpoint copy so compatibility
edits do not modify the source. The generated local JSONL in `outputs/rollout/`
includes the evaluator hashes, measured quaternions/world yaw, initial positions,
lighting and outcome. Keep generated logs separate from the source branch.

For the **official** evaluation, select `scripts/rollout.py` with
`--task=eval/toy_blocks_collection_eval.py` instead. Do not combine official
and stress outputs as one score.

## Comparing realizations

```bash
python scripts/compare_toy_blocks_conditions.py run-a.jsonl run-b.jsonl
```

The helper compares the evaluator hash, number of parallel slots, episode
duration, and official/stress flag. It reports aggregate exact realized start
matches (position, light, and any recorded orientation), duplicate conditions,
and directional wins on matched conditions with the same instruction.
An identical seed alone does not establish identical real starts. The branch
does not distribute datasets, weights, realized evaluation starts, or results.

CPU-only geometry check:

```bash
python -m unittest discover -s tests -p test_toy_blocks_yaw360.py
```
