#!/usr/bin/env bash
REPO=mimimaomao11/toy-blocks-ella-eval
cd ~/physical-ai26-course-project
LOG=~/auto_eval.log
exec > >(tee -a "$LOG") 2>&1
up() { hf upload "$REPO" "$1" "$2" --repo-type dataset --private >/dev/null 2>&1 || echo "upload failed: $1"; }
fail() { echo "FAILED: $1"; date; up "$LOG" auto_eval.log; exit 1; }
echo "== waiting for make install-sim =="; date
while pgrep -f install_sim_host.sh >/dev/null; do sleep 30; done
source scripts/sim_env.sh || fail "sim_env"
python -c "import isaacsim, lerobot, torch; assert torch.cuda.is_available(); print('env OK')" || fail "import check"
up "$LOG" auto_eval.log
hf download physical-ai26-toy-blocks/toy-blocks-act-checkpoints-20261212-13 config.json model.safetensors policy_preprocessor.json policy_postprocessor.json policy_preprocessor_step_3_normalizer_processor.safetensors policy_postprocessor_step_0_unnormalizer_processor.safetensors --local-dir checkpoints/A10k || fail "download A10k"
run() {
  echo "== $3 start =="; date
  python -u scripts/rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act --policy_checkpoint_path="$1" --policy_action_horizon="$2" --device=cuda --enable_cameras --headless --num_envs=4 --eval_rounds=48 --seed=42 --episode_length_s=60 || fail "$3 rollout"
  f=$(ls -t outputs/rollout/*.jsonl | head -1); mv "$f" "outputs/rollout/$3.jsonl"
  up "outputs/rollout/$3.jsonl" "$3.jsonl"; up "$LOG" auto_eval.log
  echo "== $3 done =="; date
}
run checkpoints/A10k 30 E1-A10k-48
cp -r checkpoints/A10k checkpoints/A10k-te
python -c "import json;p='checkpoints/A10k-te/config.json';c=json.load(open(p));c['temporal_ensemble_coeff']=0.01;c['n_action_steps']=1;json.dump(c,open(p,'w'),indent=2)"
run checkpoints/A10k-te 1 E1b-A10k-TE-48
echo ALL_DONE; date; up "$LOG" auto_eval.log
