#!/usr/bin/env bash
# VERIFY_FINAL on one GlowsAI L40S VM (Isaac Sim 5.1 image, user glows), in one go. Five 48-episode evaluations:
#   V1-R53   R53 50K,   official seed 42 (as 2d)           V1-R64   R64 FT5K, official seed 42
#   V2-R42   R42 50K,   Cloud's 48 fixed scenes            V2-E2t2  E2t2 50K, Cloud's 48 fixed scenes
#   V2-R53   R53 50K,   fixed scenes; only if V2-R42's starts do not all match Cloud's R53 evaluation-48.jsonl
# Every evaluation: one action per step (n_action_steps 1, --policy_action_horizon 1), temporal ensembling 0.01,
# 4 envs, 60 s, official eval file (main's version), --toy_blocks_diagnostics_dir. Fixed scenes = seeds
# 532901-532912, one fresh rollout process per seed with --num_envs 4 --eval_rounds 4 (one round).
#
#   bash ~/run_verify_final.sh                       real run, inside tmux; asks for the HF token (read -s)
#   DRY_RUN=1 bash e2/verify_final/run_verify_final.sh   local: Isaac Sim and uploads are printed, not run; models are
#                                                    downloaded, checked and loaded; post-processing and analysis
#                                                    run on earlier results (E2d, E2t2, Cloud's R53 record) as self-tests
#
# Steps:  1 user, GPU busy check, log   2 conda check   3 uv, HF token + preflight, clone / reuse Cloud's branch, .venv-sim
#         4 scripts from HF (sha256), eval file + rollout checks, Cloud's references (pinned), preregistration upload
#         5 four models (pinned revisions, sha256), config 1 / 0.01, EVAL_POLICY_CONFIG load check
#         6 V1-R53   7 V1-R64   8 V2-R42 (+ starts check against Cloud)   9 V2-E2t2   10 V2-R53 (conditional)
#        11 eval-videos/VIDEOS_UPLOADED_VERIFY_FINAL, preregistered analysis -> VERIFY_FINAL/REPORT.md -> ALL_DONE
# Each group: preregistration check, EVAL_POLICY_CONFIG (stop on mismatch), rollout(s), EVAL_POLICY_CONFIG_USED check,
#   uploads (JSONL, console log, block positions, gripper CSV, lift-only stage table), videos -> eval-videos/<name>-diag/,
#   then EVAL_DONE:<name>.
# Log: /home/glows/verify_final.log, uploaded to physical-ai26-toy-blocks/toy-blocks-ella-eval/verify_final.log after
#      every step and group. Markers: STEP_DONE:<n>, EVAL_DONE:<name>, ALL_DONE; on failure FAILED:<n> <reason>.
# Resume: run the same command again. Finished groups are skipped, finished seeds of a fixed-scene group are kept.

DRY_RUN="${DRY_RUN:-0}"
set -o pipefail

# ---------------------------------------------------------------------------------------------- settings
ORG=physical-ai26-toy-blocks
HF_EVAL_REPO=$ORG/toy-blocks-ella-eval
HF_DIR=e2/verify_final                  # this script, the tools and the preregistration on HF
RES=VERIFY_FINAL                        # results on HF
REPO_URL=https://github.com/DiracRanma/physical-ai26-course-project.git
CLOUD_BRANCH=experiment/toy-blocks-two-view-20261210
ROLLOUT=scripts/rollout_four_recorded.py
EVAL_SHA256=e14a0997c2c786ecbf1511824ad2f3ed17d164f7793d1e38441e28088ddb0813
TE_COEFF=0.01
SEEDS=(532901 532902 532903 532904 532905 532906 532907 532908 532909 532910 532911 532912)
# sha256 of the files fetched from HF (this script's own sha256 is checked by the command that starts it)
TOOLS_SHA256=40f711b45222220d76d63e99c58df6eca02b27783e20dadb2c720e3c157cb06d
PREREG_SHA256=e7f73dd3a20fbc10eb35b4ea6e05fdbf656e0ee8e1ee3a84539b693a00c63515
declare -A SCRIPT_SHA=([e2/gripper_wrist.py]=61ffa539a08459eda14733b719e5a719706063b20498991a8cc0b597c6ccc16f
                       [e2/gripper_common.py]=21f86cb17bcb6878ae96b7f83fad7ad0e9c1492590ce55027355094bf216ada7)
# models: repo, pinned revision, decoder layers
CK_FILES=(config.json model.safetensors policy_preprocessor.json policy_preprocessor_step_3_normalizer_processor.safetensors
          policy_postprocessor.json policy_postprocessor_step_0_unnormalizer_processor.safetensors)
declare -A M_REPO=([R53]=$ORG/toy-blocks-act-decoder1-lighting86-expert3-50k-temporal001-20261219
                   [R64]=$ORG/toy-blocks-act-r64-r59-firstgrasp-regrasp-kd-ft5k-20261220
                   [R42]=$ORG/toy-blocks-act-decoder2-lighting86-expert3-50k-temporal001-20261218
                   [E2t2]=$ORG/toy-blocks-act-decoder2-r42data-t2recovery16-50k-20261219)
declare -A M_REV=([R53]=18426f0421351532cba880f543688e80952da5dc [R64]=e89fc313bc87b6adc239668cb7e29969c54186c4
                  [R42]=1b8f411e2e040fe5b1cd5a9bb1c70ca28315553e [E2t2]=b2505af15075e4367965d0b31e1f29df8c4debad)
declare -A M_LAYERS=([R53]=1 [R64]=1 [R42]=2 [E2t2]=2)
declare -A M_EXTRA=([R53]="" [R64]="--meta-weight checkpoint-meta.json" [R42]="" [E2t2]="--sha256sums SHA256SUMS")
declare -A M_EXTRA_FILES=([R53]="evaluation-48.jsonl evaluation-summary.json" [R64]="checkpoint-meta.json" [R42]="" [E2t2]="SHA256SUMS")
# Cloud's fixed-scene record (pinned)
SWEEP_REPO=$ORG/toy-blocks-r53-decoder1-training-step-sweep-48-20261220
SWEEP_REV=2510a7c4b37c78f459873d5cf55db4babdbf1e7a
# evaluation groups
N_V1_R53=V1-R53-50k-seed42-48
N_V1_R64=V1-R64-ft5k-seed42-48
N_V2_R42=V2-R42-50k-fixed48
N_V2_E2T2=V2-E2t2-50k-fixed48
N_V2_R53=V2-R53-50k-fixed48
V1_TIMEOUT=10800                         # one 48-episode process (earlier runs: 48-61 min)
SEED_TIMEOUT=1800                        # one 4-episode process (expected about 8 min)

dry() { [ "$DRY_RUN" = 1 ]; }
if dry; then
    REPO_DIR="$(git -C "$(dirname "$(readlink -f "$0")")" rev-parse --show-toplevel)"
    LOG="${VF_LOG:-$HOME/verify_final_dryrun.log}"
    ROOT="${VF_DRY_ROOT:-$HOME/verify-final-dryrun}"      # kept between dry runs (model downloads)
    CLOUD_REF="origin/$CLOUD_BRANCH"
    OUTD="$ROOT/outputs"
else
    REPO_DIR=/home/glows/physical-ai26-course-project
    LOG=/home/glows/verify_final.log
    ROOT=/home/glows/verify_final
    CLOUD_REF=HEAD
    OUTD="$REPO_DIR/outputs/verify_final"
fi
CKD="$ROOT/checkpoints"; dry || CKD="$REPO_DIR/checkpoints"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/verify_final.XXXXXX")"
DONE_DIR="$ROOT/done"
STEP=0
T_START=$(date +%s)

# ---------------------------------------------------------------------------------------------- helpers
say() { echo "[$(date -u +%H:%M:%S) +$(( ($(date +%s) - T_START) / 60 ))m] $*"; }
# Helper environments are isolated from .venv-sim (lesson of E2t2 step 6: `uv run --with` layered on an active
# .venv-sim reused its pyparsing 3.0.9): no VIRTUAL_ENV / PYTHONPATH / PYTHONHOME, .venv-sim/bin off PATH, --isolated.
iso() { local p; p="$(tr ':' '\n' <<<"$PATH" | grep -vxF "${VIRTUAL_ENV:-/nonexistent}/bin" | paste -sd: -)"
        env -u VIRTUAL_ENV -u PYTHONPATH -u PYTHONHOME PATH="$p" "$@"; }
hf() { iso uvx --quiet --from huggingface_hub hf "$@"; }
hfpy() { iso uv run --quiet --no-project --isolated --python 3.11 --with huggingface_hub python -I - "$@"; }
cvpy() { iso uv run --quiet --no-project --isolated --python 3.11 --with opencv-python-headless --with pandas --with numpy python -I "$@"; }
hub_tools() { (cd "$WORK" && iso uv run --quiet --no-project --isolated --python 3.11 --with huggingface_hub python -I "$TOOLS" "$@"); }
lr_tools() { (cd "$WORK" && "$PY" -I "$TOOLS" "$@"); }       # needs LeRobot: .venv-sim (VM) / .venv (local)
st_tools() { (cd "$WORK" && python3 -I "$TOOLS" "$@"); }     # standard library only
upload_log() {
    dry && return 0
    [ -n "${HF_TOKEN:-}" ] || { say "log upload skipped: no HF token yet"; return 0; }
    sleep 2
    if hf upload "$HF_EVAL_REPO" "$LOG" verify_final.log --repo-type dataset --commit-message "verify_final log: $1" \
          >/dev/null 2>"$WORK/upload.err"; then say "log uploaded ($1)"; else say "WARN: log upload failed: $(tail -1 "$WORK/upload.err")"; fi
}
fail() { echo "FAILED:$STEP $1"; say "total $(( ($(date +%s) - T_START) / 60 )) min"; upload_log "FAILED:$STEP"; exit 1; }
step_done() { echo "STEP_DONE:$STEP"; upload_log "STEP_DONE:$STEP"; }
begin() { STEP=$1; echo; say "===== STEP $1: $2"; }
have() { if dry; then git -C "$REPO_DIR" cat-file -e "$CLOUD_REF:$1" 2>/dev/null; else [ -e "$REPO_DIR/$1" ]; fi; }
show() { if dry; then git -C "$REPO_DIR" show "$CLOUD_REF:$1"; else cat "$REPO_DIR/$1"; fi; }
gpu_busy() {
    local b=""
    if command -v nvidia-smi >/dev/null; then
        b+="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | grep -v '^\s*$')"
    fi
    b+="$(pgrep -af 'rollout|isaac|kit/python|omni\.kit|lerobot_train' 2>/dev/null | grep -v -E "^($$|$BASHPID) " | grep -v pgrep)"
    printf '%s' "$b"
}
wait_gpu_free() {   # Isaac Sim may take a moment to release the GPU after a rollout exits
    local i
    for i in $(seq 1 36); do [ -z "$(gpu_busy)" ] && return 0; sleep 5; done
    gpu_busy; fail "GPU still busy 3 min after the last rollout (listed above; nothing was killed)"
}

# ---------------------------------------------------------------------------------------------- step 1
STEP=1
if ! dry && [ "$(whoami)" != glows ]; then echo "FAILED:1 whoami=$(whoami): run this only on the GlowsAI VM (user glows)"; exit 1; fi
exec > >(tee -a "$LOG") 2>&1
begin 1 "user, GPU busy check, log"
say "DRY_RUN=$DRY_RUN user=$(whoami) host=$(hostname) log=$LOG repo=$REPO_DIR root=$ROOT work=$WORK"
BUSY="$(gpu_busy)"
if [ -n "$BUSY" ]; then
    echo "$BUSY"; echo "GPU_BUSY: the processes above are running. Nothing was killed."
    if dry; then say "DRY_RUN: would stop here (continuing)"; else fail "GPU busy (see list above)"; fi
else
    say "GPU free"
fi
step_done

# ---------------------------------------------------------------------------------------------- step 2
begin 2 "conda check"
PYC="$(command -v python || true)"
say "python=${PYC:-<none>} CONDA_PREFIX=${CONDA_PREFIX:-<none>}"
if ! dry && { [ -n "${CONDA_PREFIX:-}" ] || [[ "$(readlink -f "$PYC" 2>/dev/null)" == /home/glows/projects/IsaacLab* ]]; }; then
    echo "ERROR: conda / the image's Isaac Lab python is active. Run:  conda deactivate; conda deactivate  and rerun."
    fail "conda active"
fi
step_done

# ---------------------------------------------------------------------------------------------- step 3
begin 3 "uv, HF token and preflight, Cloud's branch, .venv-sim"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
    dry && fail "uv not installed locally"
    say "installing uv"; curl -LsSf https://astral.sh/uv/install.sh | sh || fail "uv install"
fi
say "uv: $(uv --version)"
command -v nvidia-smi >/dev/null && say "GPU: $(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | head -1)"
FREE_GB=$(df -BG "$HOME" | awk 'NR==2 {gsub("G","",$4); print $4}')
say "disk: ${FREE_GB} GB free (needs about 15: four models 0.9, videos of five groups, caches)"
dry || [ "$FREE_GB" -ge 15 ] || fail "less than 15 GB free on $HOME"
if dry; then
    say "DRY_RUN: HF reads use the locally logged-in token; nothing is uploaded"
else
    if [ -z "${HF_TOKEN:-}" ]; then
        read -r -s -p "HF token (write access to $ORG, not shown): " HF_TOKEN </dev/tty; echo
        [ -n "${HF_TOKEN:-}" ] || fail "no HF token"
    fi
    export HF_TOKEN
    say "HF token: set (${#HF_TOKEN} characters, not printed)"
fi
hfpy "$HF_EVAL_REPO" "$HF_DIR" "$DRY_RUN" "$SWEEP_REPO" "$SWEEP_REV" "${M_REPO[R53]}" "${M_REV[R53]}" "${M_REPO[R64]}" "${M_REV[R64]}" \
     "${M_REPO[R42]}" "${M_REV[R42]}" "${M_REPO[E2t2]}" "${M_REV[E2t2]}" <<'EOF'
import sys
from huggingface_hub import HfApi
eval_repo, hf_dir, dry, sweep, sweep_rev, *models = sys.argv[1:]
api = HfApi()
who = api.whoami()
role = (who.get("auth") or {}).get("accessToken", {}).get("role")
print(f"  token user={who['name']} role={role}")
if dry != "1" and role not in ("write", "fineGrained"):
    sys.exit(f"token role {role}: uploads need a write token")
files = set(api.list_repo_files(eval_repo, repo_type="dataset"))
need = [f"{hf_dir}/{f}" for f in ("run_verify_final.sh", "verify_final_tools.py", "PREREGISTRATION.md")] + ["e2/gripper_wrist.py", "e2/gripper_common.py"]
miss = [f for f in need if f not in files]
print(f"  read {eval_repo}: {len(files)} files; missing scripts: {miss}")
print(f"  VERIFY_FINAL/PREREGISTRATION.md on HF: {'yes' if 'VERIFY_FINAL/PREREGISTRATION.md' in files else 'not yet'}")
api.dataset_info(sweep, revision=sweep_rev); print(f"  read {sweep} @ {sweep_rev[:8]}")
for repo, rev in zip(models[::2], models[1::2]):
    api.model_info(repo, revision=rev); print(f"  read {repo} @ {rev[:8]}")
sys.exit(2 if miss else 0)
EOF
rc=$?
VF_LOCAL=0
case $rc in
    0) ;;
    2) if dry; then VF_LOCAL=1; say "DRY_RUN: $HF_DIR/ not on HF yet; using the local copies"; else fail "scripts missing on HF $HF_EVAL_REPO/$HF_DIR/"; fi ;;
    *) fail "HF preflight" ;;
esac

env_ready() {
    [ -x "$REPO_DIR/.venv-sim/bin/python" ] || { echo "no $REPO_DIR/.venv-sim/bin/python"; return 1; }
    (cd "$REPO_DIR" && source scripts/sim_env.sh >/dev/null 2>&1 \
        && python -c 'import pathlib, isaaclab, leisaac, lerobot, av, simulator; print(pathlib.Path(simulator.__file__).resolve())') \
        > "$WORK/env_ready.txt" 2>&1 || { echo "import check failed: $(tail -1 "$WORK/env_ready.txt")"; return 1; }
    grep -q "^$REPO_DIR/packages/simulator/" "$WORK/env_ready.txt" || { echo "simulator imported from $(tail -1 "$WORK/env_ready.txt")"; return 1; }
}
if dry; then
    git -C "$REPO_DIR" fetch --quiet origin || fail "git fetch"
    say "local $CLOUD_REF = $(git -C "$REPO_DIR" rev-parse --short "$CLOUD_REF")"
    echo "[DRY_RUN] on the VM: reuse or git clone $REPO_URL /home/glows/physical-ai26-course-project, git checkout $CLOUD_BRANCH,"
    echo "[DRY_RUN]            skip make install-sim if .venv-sim imports isaaclab, leisaac, lerobot, av, simulator (this checkout)"
    PY="$REPO_DIR/.venv/bin/python"     # local LeRobot 0.4.4 (same version as .venv-sim on Cloud's branch)
else
    if [ -d "$REPO_DIR/.git" ]; then git -C "$REPO_DIR" fetch --quiet origin || fail "git fetch"
    else git clone "$REPO_URL" "$REPO_DIR" || fail "git clone"; fi
    git -C "$REPO_DIR" checkout "$CLOUD_BRANCH" || fail "git checkout $CLOUD_BRANCH"
    say "checkout: $(git -C "$REPO_DIR" log --oneline -1)"
    if WHY="$(env_ready)"; then say "environment ready: make install-sim skipped"
    else
        say "environment not ready ($WHY): running make install-sim"
        (cd "$REPO_DIR" && make install-sim) || fail "make install-sim"
        WHY="$(env_ready)" || fail "environment still not ready: $WHY"
    fi
    cd "$REPO_DIR" || fail "cd $REPO_DIR"
    # shellcheck disable=SC1091
    source scripts/sim_env.sh || fail "source scripts/sim_env.sh"
    [ "$(command -v python)" = "$REPO_DIR/.venv-sim/bin/python" ] || fail "python is $(command -v python), not .venv-sim"
    PY="$REPO_DIR/.venv-sim/bin/python"
fi
"$PY" -I -c 'import importlib.metadata as m, sys; print("  LeRobot python:", sys.executable, "lerobot", m.version("lerobot"), "torch", m.version("torch"))' \
    || fail "LeRobot python"
[ "$("$PY" -I -c 'import importlib.metadata as m; print(m.version("lerobot"))')" = 0.4.4 ] || fail "lerobot is not 0.4.4"
for f in "$ROLLOUT" eval/toy_blocks_collection_eval.py scripts/sim_env.sh; do have "$f" || fail "missing on Cloud's branch: $f"; done
step_done

# ---------------------------------------------------------------------------------------------- step 4
begin 4 "scripts from HF, eval file and rollout checks, Cloud's references, preregistration upload"
mkdir -p "$ROOT" "$DONE_DIR" "$OUTD" "$CKD" || fail "mkdir"
DL="$WORK/dl"; mkdir -p "$DL/$HF_DIR" "$DL/e2"
VF_FILES=("$HF_DIR/verify_final_tools.py" "$HF_DIR/PREREGISTRATION.md" e2/gripper_wrist.py e2/gripper_common.py)
if [ "$VF_LOCAL" = 1 ]; then
    for f in "${VF_FILES[@]}"; do cp "$REPO_DIR/$f" "$DL/$f" || fail "copy $f"; done
else
    hf download "$HF_EVAL_REPO" "${VF_FILES[@]}" --repo-type dataset --local-dir "$DL" >/dev/null || fail "hf download of scripts"
fi
TOOLS="$ROOT/verify_final_tools.py"; PREREG="$ROOT/PREREGISTRATION.md"
cp "$DL/$HF_DIR/verify_final_tools.py" "$TOOLS" && cp "$DL/$HF_DIR/PREREGISTRATION.md" "$PREREG" || fail "copy tools"
EVAL_TOOLS="$ROOT/evaltools"; mkdir -p "$EVAL_TOOLS/e2" && cp "$DL"/e2/gripper_*.py "$EVAL_TOOLS/e2/" || fail "copy gripper scripts"
check_sha() {   # file expected label
    local h; h="$(sha256sum "$1" | cut -d' ' -f1)"
    say "  ${h:0:12}  $3"
    if [[ "$2" == __* ]]; then dry && { say "  DRY_RUN: $3 sha256 not pinned yet (filled in at upload)"; return 0; }; fail "$3: sha256 not pinned"; fi
    [ "$h" = "$2" ] || fail "$3: sha256 $h, expected $2"
}
check_sha "$TOOLS" "$TOOLS_SHA256" "$HF_DIR/verify_final_tools.py"
check_sha "$PREREG" "$PREREG_SHA256" "$HF_DIR/PREREGISTRATION.md"
for f in e2/gripper_wrist.py e2/gripper_common.py; do check_sha "$EVAL_TOOLS/$f" "${SCRIPT_SHA[$f]}" "$f"; done
python3 -I -m py_compile "$TOOLS" || fail "syntax error in verify_final_tools.py"
grep -q 'def run_diag' "$EVAL_TOOLS/e2/gripper_wrist.py" || fail "gripper_wrist.py has no --diag mode"
# official eval file: main's version (a separate copy if this branch differs; the official file is not edited)
if ! dry; then git -C "$REPO_DIR" fetch --quiet origin main || fail "git fetch origin main"; fi
EVAL_FILE=eval/toy_blocks_collection_eval.py
main_blob="$(git -C "$REPO_DIR" rev-parse "origin/main:$EVAL_FILE")"
if dry; then here_blob="$(git -C "$REPO_DIR" rev-parse "$CLOUD_REF:$EVAL_FILE")"; else here_blob="$(git -C "$REPO_DIR" hash-object "$EVAL_FILE")"; fi
if [ "$main_blob" != "$here_blob" ]; then
    alt="${EVAL_FILE%.py}_main.py"; say "$EVAL_FILE differs from main: using main's version as $alt (official file not edited)"
    if dry; then echo "[DRY_RUN] would run: git show origin/main:$EVAL_FILE > $alt"
    else git -C "$REPO_DIR" show "origin/main:$EVAL_FILE" > "$REPO_DIR/$alt" || fail "git show"; fi
    EVAL_FILE="$alt"
else say "$EVAL_FILE: same as main (${main_blob:0:12})"; fi
ROLLOUT_SRC="$(show "$ROLLOUT")"
for flag in --task --policy_type --policy_checkpoint_path --policy_action_horizon --seed --num_envs --eval_rounds --episode_length_s --toy_blocks_diagnostics_dir; do
    grep -q -- "\"$flag\"" <<<"$ROLLOUT_SRC" || fail "$ROLLOUT has no $flag"
done
grep -q 'policy_class.from_pretrained(pretrained_name_or_path, local_files_only=True)' <<<"$ROLLOUT_SRC" || fail "$ROLLOUT does not load with from_pretrained(<dir>)"
grep -q 'make_pre_post_processors' <<<"$ROLLOUT_SRC" || fail "$ROLLOUT does not load the checkpoint's processors"
if grep -n -i 'decoder' <<<"$ROLLOUT_SRC"; then fail "$ROLLOUT mentions decoder settings"; fi
grep -q 'block-positions.json' <<<"$ROLLOUT_SRC" || fail "$ROLLOUT does not write block-positions.json"
grep -q 'env_cfg.seed = args_cli.seed' <<<"$ROLLOUT_SRC" || fail "$ROLLOUT does not seed the environment from --seed"
say "$ROLLOUT: decoder depth from the checkpoint, processors from the checkpoint, --seed seeds the environment"
# Cloud's record of the 48 fixed scenes (pinned): R53 evaluation-48.jsonl (starts, lighting, outcome) and by-scene.csv
REF="$ROOT/cloud-ref"; mkdir -p "$REF"
hfpy "$SWEEP_REPO" "$SWEEP_REV" "${M_REPO[R53]}" "${M_REV[R53]}" "$REF" <<'EOF' || fail "Cloud's fixed-scene record"
import csv, json, sys
from huggingface_hub import hf_hub_download
sweep, srev, r53, rrev, out = sys.argv[1:]
bs = hf_hub_download(sweep, "by-scene.csv", repo_type="dataset", revision=srev, local_dir=out)
ev = hf_hub_download(r53, "evaluation-48.jsonl", revision=rrev, local_dir=out)
rows = list(csv.DictReader(open(bs))); recs = [json.loads(l) for l in open(ev)]
seeds = sorted({r["seed"] for r in recs})
ok = (len(rows) == 48 == len(recs) and seeds == list(range(532901, 532913))
      and all(sorted(r["episode"] for r in recs if r["seed"] == s) == [0, 1, 2, 3] for s in seeds))
agree = sum((r["status"] == "succeeded") == (row["50K"] == "1") for row in rows for r in recs
            if r["seed"] == int(row["seed"]) and r["episode"] == int(row["slot"]))
print(f"  Cloud: {len(recs)} scenes, seeds {seeds[0]}-{seeds[-1]} x 4 slots, R53 50K {sum(r['status'] == 'succeeded' for r in recs)}/48; "
      f"by-scene.csv 50K column agrees on {agree}/48")
sys.exit(0 if ok and agree == 48 else 1)
EOF
CLOUD_R53="$REF/evaluation-48.jsonl"; BY_SCENE="$REF/by-scene.csv"
if dry; then hub_tools prereg --file "$PREREG" --tmp "$WORK/prereg" --dry || fail "preregistration"
else hub_tools prereg --file "$PREREG" --tmp "$WORK/prereg" || fail "preregistration upload"; fi
step_done

# ---------------------------------------------------------------------------------------------- step 5
begin 5 "four models (pinned, sha256), config n_action_steps 1 / TE $TE_COEFF, load check"
declare -A CKNAME=([R53]=VF-R53-50k-TE001 [R64]=VF-R64-ft5k-TE001 [R42]=VF-R42-50k-TE001 [E2t2]=VF-E2t2-50k-TE001)
for m in R53 R64 R42 E2t2; do
    src="$ROOT/models/$m"; dest="$CKD/${CKNAME[$m]}"
    # shellcheck disable=SC2086
    hub_tools fetch-model --repo "${M_REPO[$m]}" --rev "${M_REV[$m]}" --out "$src" --files "${CK_FILES[@]}" ${M_EXTRA_FILES[$m]} \
        ${M_EXTRA[$m]} || fail "$m: download or checksum"
    rm -rf "$dest" && mkdir -p "$dest" && for f in "${CK_FILES[@]}"; do cp "$src/$f" "$dest/" || fail "copy $m $f"; done
    st_tools set-config --dir "$dest" --layers "${M_LAYERS[$m]}" --te "$TE_COEFF" || fail "$m: config"
    lr_tools policy-check --name "$m (load check)" --dir "$dest" --layers "${M_LAYERS[$m]}" --te "$TE_COEFF" || fail "$m: EVAL_POLICY_CONFIG"
done
step_done

# ---------------------------------------------------------------------------------------------- evaluation helpers
rollout_once() {   # ckname seed rounds diag_rel clog timeout jsonl_dest -> 0 if a per-episode JSONL was written
    local ck=$1 seed=$2 rounds=$3 diag_rel=$4 clog=$5 tmo=$6 dest=$7 rc src
    local cmd=(python "$ROLLOUT" --task "$EVAL_FILE" --policy_type lerobot-act --policy_checkpoint_path "checkpoints/$ck"
               --policy_action_horizon 1 --seed "$seed" --num_envs 4 --eval_rounds "$rounds" --episode_length_s 60
               --toy_blocks_diagnostics_dir "$diag_rel" --headless --enable_cameras --device cuda)
    if dry; then printf '[DRY_RUN] would run (cwd %s): timeout -k 30 %s' "$REPO_DIR" "$tmo"; printf ' %q' "${cmd[@]}"; echo " 2>&1 | tee $clog"; return 0; fi
    wait_gpu_free
    say "running: ${cmd[*]}"
    (cd "$REPO_DIR" && timeout -k 30 "$tmo" "${cmd[@]}") 2>&1 | tee "$clog"
    rc=${PIPESTATUS[0]}; say "rollout exit code $rc (seed $seed)"
    src="$(grep -o 'per-episode log written to [^;]*' "$clog" | tail -1 | sed 's/per-episode log written to //')"
    [ -n "$src" ] && [ -f "$REPO_DIR/$src" ] || { say "no per-episode JSONL in $clog"; return 1; }
    cp "$REPO_DIR/$src" "$dest"
    grep 'Final success rate' "$clog" | tail -1
}

prereg_check() {
    if dry; then hub_tools prereg --file "$PREREG" --tmp "$WORK/prereg-$1" --dry || fail "preregistration"
    else hub_tools prereg --file "$PREREG" --tmp "$WORK/prereg-$1" --check-only || fail "$RES/PREREGISTRATION.md on HF is missing or differs: not evaluating"; fi
}

post_process() {   # name jsonl clog diag -> uploads, videos, EVAL_DONE:<name>
    local name=$1 jsonl=$2 clog=$3 diag=$4 npos
    npos="$(find "$diag" -name block-positions.json | wc -l)"; say "$name: $npos block-positions.json (expected 48)"
    [ "$npos" -gt 0 ] || fail "$name: no block-positions.json"
    [ "$npos" = 48 ] || say "WARN: $name has $npos block-positions.json, not 48"
    mkdir -p "$diag/gripper"
    if dry; then
        echo "[DRY_RUN] would run: gripper_wrist.py --diag $diag --label $name --out $diag/gripper   (wrist videos are not available locally)"
    else
        (cd "$EVAL_TOOLS" && cvpy e2/gripper_wrist.py --diag "$diag" --label "$name" --out "$diag/gripper") || say "ANALYSIS_WARN gripper_wrist.py failed for $name"
    fi
    st_tools lift --name "$name" --diag "$diag" --csv "$diag/lift_stages.csv" --md "$diag/lift_stages.md" || fail "$name: lift-only stage table"
    if dry; then
        echo "[DRY_RUN] would upload $name.jsonl, $name.log, $name-diag/{episode-*/block-positions.json, gripper/*.csv, lift_stages.*} -> $HF_EVAL_REPO/$RES/"
        echo "[DRY_RUN] would upload $diag/episode-*/{*.mp4,*.jpg,*.json} -> $HF_EVAL_REPO/eval-videos/$name-diag/ and check the list"
        echo "EVAL_DONE:$name (DRY_RUN)"; return 0
    fi
    hf upload "$HF_EVAL_REPO" "$jsonl" "$RES/$name.jsonl" --repo-type dataset --commit-message "$name rollout log" >/dev/null || fail "upload $name.jsonl"
    hf upload "$HF_EVAL_REPO" "$clog" "$RES/$name.log" --repo-type dataset --commit-message "$name console log" >/dev/null || fail "upload $name.log"
    hfpy "$HF_EVAL_REPO" "$diag" "$RES/$name-diag" "$name" <<'EOF' || fail "upload of $name-diag"
import sys
from pathlib import Path
from huggingface_hub import HfApi
repo, d, dest, name = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4]
pats = ["episode-*/block-positions.json", "gripper/*.csv", "lift_stages.csv", "lift_stages.md"]
api = HfApi()
api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=d, path_in_repo=dest, allow_patterns=pats,
                  commit_message=f"{name}: block positions, gripper CSV, lift-only stage table")
local = {f"{dest}/{p.relative_to(d).as_posix()}" for pat in pats for p in d.glob(pat)}
remote = {f for f in api.list_repo_files(repo, repo_type="dataset") if f.startswith(dest + "/")}
print(f"  {dest}: {len(local)} files, missing on HF: {sorted(local - remote)[:5]}")
sys.exit(1 if local - remote else 0)
EOF
    hfpy "$HF_EVAL_REPO" "$diag" "eval-videos/$name-diag" "$name" <<'EOF' || fail "video upload of $name"
import sys, time
from pathlib import Path
from huggingface_hub import HfApi
repo, d, dest, name = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4]
pats = ["episode-*/*.mp4", "episode-*/*.jpg", "episode-*/*.json"]
local = sorted({p.relative_to(d).as_posix() for pat in pats for p in d.glob(pat)})
print(f"  {len(local)} files, {sum((d / f).stat().st_size for f in local) / 1e9:.2f} GB", flush=True)
api = HfApi()
for attempt in range(1, 4):
    try:
        api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=d, path_in_repo=dest, allow_patterns=pats,
                          commit_message=f"{name}: diagnostics videos, images, json"); break
    except Exception as e:
        print(f"  attempt {attempt} failed: {e}", flush=True)
        if attempt == 3: raise
        time.sleep(30)
remote = {f[len(dest) + 1:] for f in api.list_repo_files(repo, repo_type="dataset") if f.startswith(dest + "/")}
missing = sorted(set(local) - remote)
print(f"  on HF: {len(remote)} files, missing {len(missing)} {missing[:5]}")
sys.exit(1 if missing or not local else 0)
EOF
    date -u +%FT%TZ > "$DONE_DIR/$name"
    echo "EVAL_DONE:$name"; upload_log "EVAL_DONE:$name"
}

run_v1() {   # name model
    local name=$1 m=$2 ck=${CKNAME[$2]} jsonl clog diag_rel diag
    prereg_check "$name"
    lr_tools policy-check --name "$name" --dir "$CKD/$ck" --layers "${M_LAYERS[$m]}" --te "$TE_COEFF" || fail "$name: EVAL_POLICY_CONFIG"
    if [ -f "$DONE_DIR/$name" ]; then say "$name already finished and uploaded ($(cat "$DONE_DIR/$name")): skipped"; echo "EVAL_DONE:$name"; return 0; fi
    jsonl="$OUTD/$name.jsonl"; clog="$OUTD/$name.log"
    diag_rel="outputs/verify_final/$name-diag"; diag="$REPO_DIR/$diag_rel"
    if dry; then
        rollout_once "$ck" 42 48 "$diag_rel" "$REPO_DIR/$diag_rel.log" "$V1_TIMEOUT" "$jsonl"
        # self-test of the post-processing on the existing E2d result (seed 42, 48 episodes, same diag layout)
        local st="$REPO_DIR/datasets/$ORG/toy-blocks-ella-eval"
        say "DRY_RUN self-test: E2d result stands in for $name"
        cp "$st/E2d-cloud-decoder2-50k-TE001-48.jsonl" "$jsonl" && cp "$st/E2d-cloud-decoder2-50k-TE001-48.log" "$clog" || fail "self-test inputs"
        diag="$OUTD/$name-diag"; rm -rf "$diag"; cp -r "$st/E2d-cloud-decoder2-50k-TE001-48-diag" "$diag" || fail "self-test diag"
        st_tools used-config --name "$name" --config "$CKD/$ck/config.json" --te "$TE_COEFF" --logs "$clog" || fail "$name: EVAL_POLICY_CONFIG_USED"
    else
        if [ -f "$jsonl" ] && st_tools check-jsonl "$jsonl" --eval-sha256 "$EVAL_SHA256" --seed 42 >/dev/null; then
            say "$jsonl already complete, rollout skipped"
        else
            [ -e "$diag" ] && mv "$diag" "$diag.prev-$(date +%H%M%S)" && say "TECHNICAL_RERUN $name: earlier incomplete $diag_rel moved aside"
            rollout_once "$ck" 42 48 "$diag_rel" "$clog" "$V1_TIMEOUT" "$jsonl" || fail "$name: rollout wrote no per-episode JSONL (see $clog)"
        fi
        st_tools used-config --name "$name" --config "$CKD/$ck/config.json" --te "$TE_COEFF" --logs "$clog" || fail "$name: EVAL_POLICY_CONFIG_USED"
    fi
    st_tools check-jsonl "$jsonl" --eval-sha256 "$EVAL_SHA256" --seed 42 || fail "$name.jsonl incomplete, another seed or another eval file"
    post_process "$name" "$jsonl" "$clog" "$diag"
}

seed_ok() {   # part dir seed
    [ -f "$1/rollout.jsonl" ] && st_tools check-jsonl "$1/rollout.jsonl" --eval-sha256 "$EVAL_SHA256" --episodes 4 --seed "$2" >/dev/null \
        && [ "$(find "$1/diag" -name block-positions.json 2>/dev/null | wc -l)" = 4 ]
}

run_v2() {   # name model [selftest-jsonl selftest-diag]
    local name=$1 m=$2 ck=${CKNAME[$2]} parts parts_rel jsonl clog diag s p try logs=()
    prereg_check "$name"
    lr_tools policy-check --name "$name" --dir "$CKD/$ck" --layers "${M_LAYERS[$m]}" --te "$TE_COEFF" || fail "$name: EVAL_POLICY_CONFIG"
    if [ -f "$DONE_DIR/$name" ]; then say "$name already finished and uploaded ($(cat "$DONE_DIR/$name")): skipped"; echo "EVAL_DONE:$name"; return 0; fi
    parts="$OUTD/$name-parts"; parts_rel="outputs/verify_final/$name-parts"
    jsonl="$OUTD/$name.jsonl"; clog="$OUTD/$name.log"; diag="$OUTD/$name-diag"
    mkdir -p "$parts"
    if dry; then
        for s in "${SEEDS[@]}"; do
            [ "$s" = "${SEEDS[0]}" ] || [ "$s" = "${SEEDS[-1]}" ] || continue
            rollout_once "$ck" "$s" 4 "$parts_rel/seed-$s/diag" "$parts_rel/seed-$s/console.log" "$SEED_TIMEOUT" "$parts_rel/seed-$s/rollout.jsonl"
            [ "$s" = "${SEEDS[0]}" ] && echo "[DRY_RUN]   ... the same for seeds ${SEEDS[1]}-${SEEDS[10]} ..."
        done
        say "DRY_RUN self-test: $(basename "$3") split into 12 x 4 episodes stands in for the 12 seed runs of $name"
        st_tools selftest-parts --jsonl "$3" --diag "$4" --parts "$parts" || fail "self-test parts"
        for s in "${SEEDS[@]}"; do cp "$5" "$parts/seed-$s/console.log"; done
    else
        for s in "${SEEDS[@]}"; do
            p="$parts/seed-$s"
            if seed_ok "$p" "$s"; then say "$name seed $s: already complete"; continue; fi
            for try in 1 2; do
                if [ -e "$p" ]; then mv "$p" "$p.prev-$(date +%H%M%S)"; say "TECHNICAL_RERUN $name seed $s: incomplete output moved aside"; fi
                mkdir -p "$p"
                rollout_once "$ck" "$s" 4 "$parts_rel/seed-$s/diag" "$p/console.log" "$SEED_TIMEOUT" "$p/rollout.jsonl" && seed_ok "$p" "$s" && break
                [ "$try" = 2 ] && fail "$name seed $s: no complete 4-episode result after a technical rerun (see $p/console.log)"
                say "TECHNICAL_RERUN $name seed $s: first attempt incomplete; retrying once"
            done
        done
    fi
    for s in "${SEEDS[@]}"; do logs+=("$parts/seed-$s/console.log"); done
    st_tools used-config --name "$name" --config "$CKD/$ck/config.json" --te "$TE_COEFF" --logs "${logs[@]}" || fail "$name: EVAL_POLICY_CONFIG_USED"
    st_tools merge-v2 --name "$name" --parts "$parts" --jsonl-out "$jsonl" --diag-out "$diag" || fail "$name: merge of the 12 seed runs"
    dry && [ -d "$4/gripper" ] && cp -r "$4/gripper" "$diag/gripper"     # self-test: the earlier run's gripper CSV
    st_tools check-jsonl "$jsonl" --eval-sha256 "$EVAL_SHA256" || fail "$name.jsonl incomplete or another eval file"
    for s in "${SEEDS[@]}"; do echo "===== $name seed $s ($parts_rel/seed-$s/console.log)"; cat "$parts/seed-$s/console.log"; done > "$clog"
    post_process "$name" "$jsonl" "$clog" "$diag"
}

# DRY_RUN self-test inputs: the E2d (R42) and E2t2 seed-42 results with their diagnostics (block positions, gripper CSV)
if dry; then
    ST="$REPO_DIR/datasets/$ORG/toy-blocks-ella-eval"; STE="$ROOT/selftest"
    hfpy "$HF_EVAL_REPO" "$STE" <<'EOF' || fail "self-test inputs"
import sys
from huggingface_hub import snapshot_download
repo, out = sys.argv[1:]
r = "E2t2-r42data-t2recovery16-50k-TE001-48"
snapshot_download(repo, repo_type="dataset", local_dir=out, allow_patterns=[f"{r}.jsonl", f"{r}.log", f"{r}-diag/episode-*/block-positions.json", f"{r}-diag/gripper/*.csv"])
EOF
fi

# ---------------------------------------------------------------------------------------------- steps 6-7: V1
begin 6 "$N_V1_R53: R53 50K, official seed 42, 48 episodes"
run_v1 "$N_V1_R53" R53
step_done
begin 7 "$N_V1_R64: R64 FT5K, official seed 42, 48 episodes"
run_v1 "$N_V1_R64" R64
step_done

# ---------------------------------------------------------------------------------------------- steps 8-10: V2
begin 8 "$N_V2_R42: R42 50K, Cloud's 48 fixed scenes (12 seeds x 4 slots), then starts check against Cloud"
if dry; then run_v2 "$N_V2_R42" R42 "$ST/E2d-cloud-decoder2-50k-TE001-48.jsonl" "$ST/E2d-cloud-decoder2-50k-TE001-48-diag" "$ST/E2d-cloud-decoder2-50k-TE001-48.log"
else run_v2 "$N_V2_R42" R42; fi
st_tools starts-check --ours "$OUTD/$N_V2_R42.jsonl" --cloud "$CLOUD_R53" --out "$OUTD/starts_check.json"
SC_RC=$?
case $SC_RC in
    0) RUN_V2_R53=0; say "all 48 V2-R42 starts match Cloud's record: V2-R53 will be skipped" ;;
    3) RUN_V2_R53=1; say "not all V2-R42 starts match Cloud's record: V2-R53 will be run as the anchor" ;;
    *) fail "starts check" ;;
esac
if dry; then
    say "DRY_RUN self-test of the other branch: Cloud's record against itself (expected 48/48, V2-R53 skipped)"
    st_tools starts-check --ours "$CLOUD_R53" --cloud "$CLOUD_R53" --out "$WORK/starts_selftest.json" || fail "starts-check self-test"
else
    hf upload "$HF_EVAL_REPO" "$OUTD/starts_check.json" "$RES/starts_check.json" --repo-type dataset --commit-message "V2-R42 starts vs Cloud's record" >/dev/null \
        || fail "upload starts_check.json"
fi
step_done

begin 9 "$N_V2_E2T2: E2t2 50K, Cloud's 48 fixed scenes"
if dry; then R=E2t2-r42data-t2recovery16-50k-TE001-48; run_v2 "$N_V2_E2T2" E2t2 "$STE/$R.jsonl" "$STE/$R-diag" "$STE/$R.log"
else run_v2 "$N_V2_E2T2" E2t2; fi
step_done

begin 10 "$N_V2_R53 (conditional): R53 50K on the fixed scenes, compared with Cloud's by-scene.csv"
V2R53_ARGS=()
if [ "$RUN_V2_R53" = 1 ]; then
    if dry; then
        say "DRY_RUN: the self-test starts do not match Cloud's (E2d stands in for V2-R42), so the anchor path is exercised"
        echo "[DRY_RUN] would run the 12 seed processes for $N_V2_R53 as in step 8"
        V2R53_ARGS=(--v2-r53 "$CLOUD_R53")      # self-test: Cloud's own record stands in (expected 48/48 same outcome)
        echo "EVAL_DONE:$N_V2_R53 (DRY_RUN)"
    else
        run_v2 "$N_V2_R53" R53
        V2R53_ARGS=(--v2-r53 "$OUTD/$N_V2_R53.jsonl")
    fi
else
    say "V2-R53 skipped: all 48 V2-R42 starts match Cloud's R53 evaluation-48.jsonl"
fi
step_done

# ---------------------------------------------------------------------------------------------- step 11
begin 11 "eval-videos/VIDEOS_UPLOADED_VERIFY_FINAL, preregistered analysis -> $RES/REPORT.md"
EVAL_GROUPS=("$N_V1_R53" "$N_V1_R64" "$N_V2_R42" "$N_V2_E2T2"); [ "$RUN_V2_R53" = 1 ] && EVAL_GROUPS+=("$N_V2_R53")
if dry; then
    echo "[DRY_RUN] would upload eval-videos/VIDEOS_UPLOADED_VERIFY_FINAL (groups: ${EVAL_GROUPS[*]})"
else
    for g in "${EVAL_GROUPS[@]}"; do [ -f "$DONE_DIR/$g" ] || fail "$g has not finished its uploads"; done
    { echo "VERIFY_FINAL diagnostics videos uploaded $(date -u +%FT%TZ)"; for g in "${EVAL_GROUPS[@]}"; do echo "eval-videos/$g-diag/"; done; } > "$WORK/VIDEOS_UPLOADED_VERIFY_FINAL"
    hf upload "$HF_EVAL_REPO" "$WORK/VIDEOS_UPLOADED_VERIFY_FINAL" eval-videos/VIDEOS_UPLOADED_VERIFY_FINAL --repo-type dataset \
        --commit-message "VERIFY_FINAL videos uploaded" >/dev/null || fail "upload of VIDEOS_UPLOADED_VERIFY_FINAL"
fi
prereg_check analysis
NAMES=("V1-R53=$N_V1_R53" "V1-R64=$N_V1_R64" "V2-R42=$N_V2_R42" "V2-E2t2=$N_V2_E2T2"); [ "$RUN_V2_R53" = 1 ] && NAMES+=("V2-R53=$N_V2_R53")
ANA="$OUTD/analysis"
st_tools analyze --v1-r53 "$OUTD/$N_V1_R53.jsonl" --v1-r64 "$OUTD/$N_V1_R64.jsonl" --v2-r42 "$OUTD/$N_V2_R42.jsonl" \
    --v2-e2t2 "$OUTD/$N_V2_E2T2.jsonl" --r42-diag "$OUTD/$N_V2_R42-diag" --e2t2-diag "$OUTD/$N_V2_E2T2-diag" \
    --starts-check "$OUTD/starts_check.json" --cloud-r53 "$CLOUD_R53" --by-scene "$BY_SCENE" "${V2R53_ARGS[@]}" \
    --names "${NAMES[@]}" --out "$ANA" || fail "analysis"
if dry; then echo "[DRY_RUN] would upload $ANA/REPORT.md, verify_final_result.json -> $HF_EVAL_REPO/$RES/"
else hf upload "$HF_EVAL_REPO" "$ANA" "$RES" --repo-type dataset --commit-message "VERIFY_FINAL: preregistered analysis" >/dev/null || fail "upload analysis"; fi
step_done
echo ALL_DONE
say "total $(( ($(date +%s) - T_START) / 60 )) min"
upload_log ALL_DONE
