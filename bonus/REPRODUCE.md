# Advanced extension: BoundedYawAxis

This is the supplementary implementation for the bounded-yaw Toy Blocks experiment. The original task, controller interface, and success criterion are unchanged: all three blocks must enter the box within 60 seconds. The Advanced evaluation independently perturbs each block's world-Z yaw by −25° to +25°, preserves the native tilt, and checks reset geometry in a separate evaluator. This companion adds an RDF/SHACL axis to the course pose vocabulary; it does not modify the course `store.py`.

## Public inputs and code
- [Bounded-yaw evaluator (pinned)](https://github.com/DiracRanma/physical-ai26-course-project/tree/49ffa9043edbd220b551433689c37fd7d1ee2e86), including `scripts/rollout_yaw25.py`.
- [R68 pinned snapshot](https://huggingface.co/physical-ai26-toy-blocks/toy-blocks-act-r68-preclose-dagger10-kd2-ft5k-20261223/tree/aee57de81a3253c4c5ec6c326a7ab09e7de193b6), including training evidence, evaluation logs and final checkpoint.
- [R64 pinned starting checkpoint](https://huggingface.co/physical-ai26-toy-blocks/toy-blocks-act-r64-r59-firstgrasp-regrasp-kd-ft5k-20261220/tree/0ab906632f4df4480b58d298067578d0a479ef5c).
- [R67 four-arm sampling plan and metadata](https://huggingface.co/physical-ai26-toy-blocks/toy-blocks-act-r68-preclose-dagger10-kd2-ft5k-20261223/tree/aee57de81a3253c4c5ec6c326a7ab09e7de193b6/preclose-dagger4).
- [Merged 62 demonstrations](https://huggingface.co/datasets/physical-ai26-toy-blocks/toy-blocks-merged-62-20261212) and [24 lighting demonstrations](https://huggingface.co/datasets/physical-ai26-toy-blocks/toy-blocks-lighting-supplement-24-20261217).

No model weights, images, raw traces or datasets are stored in this GitHub directory.

## Offline verification (no GPU)
Clone the main repository and download the pinned R68 snapshot. Set absolute paths `REPO` (main checkout) and `MODEL` (R68 snapshot). Run from a writable directory (the verifier regenerates `audit.ttl`, `findings.ttl` here):
```bash
python -m venv .yaw-audit-venv
source .yaw-audit-venv/bin/activate
python -m pip install -r "$REPO/bonus/requirements.txt"
python "$REPO/bonus/verify_yaw.py" "$REPO" "$MODEL/training"
```
Use ordinary Python without `-O` (assertions are part of the audit). Manifest SHA-256 checks and cross-checks against per-clip results precede graph construction. The ten distinct SHACL focus nodes represent accepted expert-only clips; yaw bound, first-close/takeover ordering, no policy close sent, accepted flag, frame count, color and peak lift are validated. Expected result: 10 nodes, 2,311 expert frames; green 3 negative/5 positive; red 1 negative/1 positive; blue 0; four of six color/sign cells. Three deliberately corrupted graphs (yaw outside bound, policy close sent, close preceding takeover) must fail. The exact output from an archived-input run is provided in [verification.txt](verification.txt). This clip audit is distinct from the original full-episode dataset validation and does not establish that the trained model generalizes.

## Closed-loop evaluation
Use a **separate checkout** of the pinned bounded-yaw branch, following its simulator setup. Set `EVAL_REPO` to that checkout and `CHECKPOINT` to a policy directory containing its configuration and safetensors weights (R64 or R68). Run with simulator Python:
```bash
cd "$EVAL_REPO"
python scripts/rollout_yaw25.py \
  --device=cuda --enable_cameras --headless --seed=42 \
  --policy_type=lerobot-act --policy_checkpoint_path="$CHECKPOINT" \
  --policy_action_horizon=1 --num_envs=4 --eval_rounds=48 \
  --episode_length_s=60 --step_hz=60
```
Run separately for each checkpoint, saving each result directory, and repeat with seed 458077053 for the new-seed protocol. A nominal seed alone does not imply matched initial states. Check realized starts and conditions before treating a comparison as paired. The archived fixed ±25° results on 48 matched cases (R64 36/48, R68 39/48) are in the R68 snapshot under `evaluation/yaw25-48/`; inspect `rollout.jsonl`, `r64-reference.jsonl` and `replay-scenes.json`. A fresh stochastic run is not a claim to regenerate these exact archived starts. On the separate new-seed ±25° experiment, R64 32/48 and R68 33/48 had only eight matched starts. Neither comparison establishes significant angle generalization improvement.

## Optional GPU retraining source (not clean-room retested)
`train_preclose10.py` is the archived R68 training implementation. It uses the frozen R64 starting checkpoint and teacher, 86 normal episodes and ten pre-close expert clips, with 12 normal and four expert samples per 16, selective KD weight 2, and 5,000 steps. Prepare a **fresh** working directory; never write to the archive. Keep `model/` (R64 policy files) and `preclose-dagger4/` (R67 plan and metadata) adjacent to a fresh `training/` copy from the R68 snapshot. In `training/`, symlink `clips` to `expert-clips`; use the archived training implementation or copy the one here. Place the two complete LeRobot datasets at sibling `angle40/sources/normal62` and `angle40/sources/lighting24`. Preserve metadata, original row order and SHA256SUMS; verify each with `shasum -a 256 -c SHA256SUMS` from its dataset root. Only after both pass create an empty `SOURCES_READY` marker in `angle40/sources`. Use the course CUDA environment with LeRobot 0.4.4, PyAV and its pinned dependencies. From the fresh training directory:
```bash
python train_preclose10.py convert
python train_preclose10.py smoke
python train_preclose10.py train
```
Stop on any error. The converter verifies trace/video alignment, expert-only labels and final 20 ticks of lift. The trainer checks the teacher hash and sampling plan. These required inputs are now public. The GPU workflow has not been independently retested in a clean environment, and bitwise-identical weights are not guaranteed.
