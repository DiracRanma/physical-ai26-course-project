# Two-view Toy Blocks experiment (2026-12-10)

**Status: experimental.** This branch includes the scripted collection tools and the learned ACT training and rollout code. It does not change the official evaluation or nominate a final checkpoint.

## 12/10 changes

| Area | Main files | What changed |
| --- | --- | --- |
| Collection and grasp calibration | `scripts/datagen/green_center.py`, `green_two_view.py`, `collect_vision_blocks.py`, and the Toy Blocks state machine/environment config | Estimate green-bridge XY from the overhead outer contour; combine overhead and front silhouettes for yaw. Keep the small XY grasp offset in world coordinates rather than rotating it with the block. This is the scripted teacher only. |
| Demonstrations | `scripts/datagen/collect_three_block_{pilot,batch1,batch2}.py`, `verify_two_view_batch.py`, `merge_verified_13.py` | Collect complete three-block cycles in different XY/yaw conditions. Merge six previous and seven new successful demonstrations. Keep the pilot out of training and validate episode/video boundaries. |
| ACT training | `scripts/datagen/train_start_aligned_act.py`, `build_staged_demo_index.py`, `train_toy_blocks_stage_act.py`, `train_smooth_toy_blocks_stage_act.py` | Align initial idle periods for the full-task run. For the staged run, index 39 object segments, prevent action windows from crossing segments, and limit abrupt arm target changes while preserving grasp-window targets and binary gripper labels. |
| Fixed-order evaluation and recording | `scripts/rollout_staged_toy_blocks.py`, `toy_blocks_stage_router.py`, `toy_blocks_rgb_evidence.py`, `rollout_four_recorded.py`, `rollout_recorded_joint_trace.py` | Route green bridge → blue cylinder → red triangle; retry the current block until placement is confirmed, and allow it to retreat before switching. Use front/wrist RGB and measured joints at inference. Record both views and, in the diagnostic rollout, target and measured joints. No simulator object truth or overhead input is given to ACT. |

## Verified results and open issues

- Scripted collection: 7 successful new training episodes in 8 attempts, plus one successful pilot excluded from training. The merged set has 13 episodes and 32,575 frames at 60 Hz.
- Course public configuration: merged full-task ACT **0/4**; start-aligned full-task ACT **0/1**; staged smooth V2 ACT **0/1** (2,000 updates per role). These small runs are not a leaderboard result. The green bridge stayed the target in the staged run, but was not lifted; the controller did not advance to blue or red.
- The first driven commands were smoother, but the waiting-for-camera hold still showed a 15.17° joint-2 target jump at the beginning of the staged trial. The precise world-frame pre-close position/yaw guard is not wired into rollout. First verify the reset hold and measure gripper alignment before closure; these results do not establish why the grasp failed.
- The six failed public rollouts have two views each. Videos, datasets and weights are stored separately in the team’s Hugging Face repositories, not in Git. Only code, tests, and reproducibility notes belong in this branch.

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
evidence is missing. The controller and RGB logic have unit tests. The experimental integration also ran in Isaac on one public scenario (0/1); it is not a drop-in replacement for the default ACT evaluator.

### Running the experimental fixed-order controller and smoothed-v2 training

The integration entry point is scripts/rollout_staged_toy_blocks.py. It expects
PHYAI_STAGE_EXPERTS to name a JSON file mapping green_block, blue_block, red_block
to three distinct ACT checkpoint paths and their stage reports. Supply the usual
rollout arguments, the public evaluation file, and one simulation environment.
The normal CLI checkpoint argument is required by the parser; the three experts
come from the manifest. It uses front RGB, wrist RGB and measured joints, without
changing the official scoring function. The staged rollout was exercised end-to-end on one public scenario, not validated for general success. Archived replay checks still use recorded images and finger state, not live policy rollouts.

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

### Reproduce the staged public trial

Rebuild the index from the merged LeRobot dataset. The manifest for rollout must supply both the checkpoint directory and matching `stage_report` for each of `green_block`, `blue_block`, and `red_block`; each report is the file written by the corresponding training run (`TOY_BLOCK_STAGE_REPORT`). The Hugging Face artifact index lists checkpoint folders only and is not itself a rollout manifest. Use writable output paths that do not already contain an evaluation.

```bash
source scripts/sim_env.sh
mkdir -p outputs/course
python scripts/datagen/build_staged_demo_index.py \
  datasets/glows/toy-blocks-merged-13-20261210 \
  outputs/course/staged-demonstrations.json

# After providing all three trained checkpoint/report pairs in the manifest:
export PHYAI_STAGE_EXPERTS=outputs/course/staged-experts-smooth-v2.json
export PHYAI_STAGE_MAX_STEP_RAD='[0.018,0.025,0.018,0.035,0.020,0.060,0.030]'
python -u scripts/rollout_staged_toy_blocks.py \
  --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act \
  --policy_checkpoint_path=outputs/train/toy-blocks-stage-green-smooth-v2-13-20261210/checkpoints/002000/pretrained_model \
  --device=cuda --headless --enable_cameras --seed=20261211 \
  --num_envs=1 --eval_rounds=1 \
  --toy_blocks_diagnostics_dir=outputs/course/repro-stage-smooth-v2
```

To run the two lightweight test modules locally, use Python with NumPy installed:

```bash
python -m unittest discover -s tests -p 'test_toy_blocks*.py'
```
