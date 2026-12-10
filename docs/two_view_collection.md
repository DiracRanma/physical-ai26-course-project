# Two-view Toy Blocks experiment (2026-12-10)

This research branch preserves the tested collection helpers. It does not change the public evaluator and is not the learned ACT policy.

- The scripted teacher estimates green-bridge XY from its overhead outer contour and yaw from both overhead and front silhouettes. It uses a fixed XY grasp offset in the world frame for the tested cases. The blue/red controller uses its original overhead path.
- A demonstration is exported only if all three pieces remain in the box at the end. The existing front and wrist observations, state, and action are recorded by the LeRobot v3 recorder. Neither the overhead camera nor simulator pose truth is an ACT observation.
- Source datasets under datasets/glows/: toy-blocks-aligned-seed4203 (6 episodes), toy-blocks-two-view-batch1-20261210 (5), and toy-blocks-two-view-batch2-20261210 (2). The pilot is excluded. The merged output has 13 episodes and 32,575 frames.

## Reproduce

Run on Linux with CUDA in the course simulator environment. Use a new GREEN_RESULT artifact directory and new dataset root for each run. The batch scripts use predetermined scene lists and a GlowsAI 90-minute VM uptime gate.

```bash
source scripts/sim_env.sh
export GREEN_RESULT="$PWD/outputs/course/repro-batch1"
python -u scripts/datagen/collect_three_block_batch1.py \
  --task HCIS-ToyBlocksCollection-SingleArm-v0 --device cuda --num_envs 1 \
  --headless --enable_cameras --seed 42 --num_demos 5 --record --use_lerobot_recorder \
  --lerobot_dataset_repo_id glows/toy-blocks-two-view-batch1-20261210
```

For batch 2, use collect_three_block_batch2.py and the second dataset ID. The recorded run accepted two additional scenes before the time gate. Do not rerun against existing output directories.

The merge helper expects the three source roots above and creates datasets/glows/toy-blocks-merged-13-20261210 without replacing an existing dataset. It verifies episode indices and decodes samples on both sides of each dataset boundary.

```bash
python scripts/datagen/merge_verified_13.py outputs/course/merged13-verification.json

lerobot-train \
  --dataset.repo_id=glows/toy-blocks-merged-13-20261210 \
  --dataset.root=datasets/glows/toy-blocks-merged-13-20261210 \
  --dataset.video_backend=pyav --policy.type=act --policy.device=cuda \
  --policy.chunk_size=100 --policy.n_action_steps=100 --policy.push_to_hub=false \
  --job_name=toy-blocks-act-merged13-20261210 \
  --output_dir=outputs/train/toy-blocks-act-merged13-20261210 \
  --steps=2000 --save_freq=1000 --log_freq=25 --batch_size=16 --num_workers=4 \
  --seed=42 --wandb.enable=false
```

The training run uses LeRobot 0.4.4 with PyAV and CUDA, with Isaac Sim closed. Datasets, images, logs, credentials and checkpoint weights are not committed.

## Start-aligned full-task ACT experiment

Use the same 13 complete episodes, camera inputs, actions, and training arguments
as above. Replace the lerobot-train entry point with
python scripts/datagen/train_start_aligned_act.py and use a new job name and output
directory. Set ALIGN_MANIFEST to a new writable JSON path. This run starts from
new ACT weights; it does not resume the previous policy.

The wrapper keeps all three object cycles and skips the first 53 stationary
sampling anchors in each of the seven newer episodes. It verifies this from the
recorded arm targets before starting. There are 32,204 legal anchors, compared
with 32,575 source frames. Original action sequences, video timestamps,
normalization statistics, and future-action episode boundary padding are kept.
The original dataset stays unchanged, and the resulting checkpoint uses the
ordinary ACT input/output interface.

## Experimental fixed-order expert controller (not the default submitted checkpoint)

Use the saved stage index from build_staged_demo_index.py. Run train_toy_blocks_stage_act.py
once for each of green_block, blue_block, and red_block with the same ACT options
as above, separate job/output directories, and TOY_BLOCK_STAGE,
TOY_BLOCK_STAGE_INDEX and TOY_BLOCK_STAGE_REPORT set. The index anchors are
sliced per object, and all future action queries pad at that object's segment
boundary instead of borrowing another object's actions.

The StageRouter keeps one target in green/blue/red order. The integration must
supply validated pose, hold and box observations from front/wrist RGB and measured
joint state, reset expert action queues on reacquisition, and hold when visual
evidence is missing. The controller logic has unit tests; its camera evidence
adapter and full multi-expert rollout still require Isaac tests. This is not
a result from, or drop-in replacement for, the default ACT evaluator.

### Running the experimental fixed-order controller and smoothed-v2 training

The integration entry point is scripts/rollout_staged_toy_blocks.py. It expects
PHYAI_STAGE_EXPERTS to name a JSON file mapping green_block, blue_block, red_block
to three distinct ACT checkpoint paths and their stage reports. Supply the usual
rollout arguments, the public evaluation file, and one simulation environment.
The normal CLI checkpoint argument is required by the parser; the three experts
come from the manifest. It uses front RGB, wrist RGB and measured joints, without
changing the official scoring function. The staged rollout still needs end-to-end
validation; archived checks use real images and recorded finger state, not an
official policy rollout.

The RGB observer uses an image-plane pose for acquisition only. A precise
pre-close wrist alignment gate requires calibrated world-frame position and
jaw-axis estimates. Do not pass the image-plane proxy into the geometry
validator. The optional PHYAI_STAGE_MAX_STEP_RAD seven-joint array applies the
per-step joint target limiter; binary gripper commands are not averaged.

For the new training, substitute train_smooth_toy_blocks_stage_act.py for the
original stage trainer. The three stage datasets keep the same observations and
do not modify the source LeRobot dataset. Within each stage arm target deltas are
limited, starting at measured joint pose. The trainer asserts that every binary
gripper action and the joint targets around grasp closure are unchanged. The
anchors from 100 frames before closure through the first 12 closure frames are
sampled twice as often; future actions never cross an object segment boundary.
Use each object's own output directory and 2,000 steps; save every 1,000 steps.
