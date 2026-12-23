#!/usr/bin/env bash
# YAW-FG amendment 3 on one GlowsAI RTX 4090 VM (Isaac Sim 5.1 image, user glows), in one go: R68 vs R64-FT5K.
#   Stage 1 NORMAL_PAIRED: the official task (eval/toy_blocks_collection_eval.py, official reset), seeds 532931-532942 x 4
#     slots = 48 scenes per model; R64-FT5K and R68 alternating seed by seed. Primary: three blocks in the box, paired
#     exact McNemar (at least 40 pairs). Submission rule (written before the run): R68 is submitted unless its decision
#     is "worse" or "directionally worse (not significant)".
#   Stage 2 YAW25_HARD: amendment 2's mirrored-green scenes (seeds 532925-532930 x 4 slots x green +/-), R64-FT5K and R68.
#   Both models are required: a failure stops the run. R67, DG10 and R65 are not run; R69 is not tested.
# Every evaluation: one fresh rollout process per seed (and sign) and model, --num_envs 4 --eval_rounds 4, one action per
# step (n_action_steps 1, --policy_action_horizon 1), temporal ensembling 0.01, 60 s, 60 Hz, --toy_blocks_diagnostics_dir
# (block positions every 0.25 s, front/wrist JPEG frames) and the same read-only trace for both models in both stages
# (every 3 control steps plus every gripper command change: hand pose, 9 joints, fingers, gripper command, blocks' poses).
#
# Code: Cloud's branch experiment/bounded-yaw25-20261222 at the pinned commit 49ffa904 (runner, official eval file,
#   geometry), plus four files from HF copied into the checkout (sha256 pinned):
#   e2/yaw25_hard/: eval/toy_blocks_yaw25_hard_eval.py, eval/toy_blocks_yaw25_hard_geometry.py, scripts/rollout_yaw25_hard.py
#   e2/r68_paired/: scripts/rollout_normal_paired.py (the official task with the same trace)
#
#   bash ~/run_r68_paired.sh                          real run; with HF_TOKEN exported it needs no terminal:
#                                                     setsid nohup bash ~/run_r68_paired.sh >~/r68_paired.out 2>&1 </dev/null &
#   DRY_RUN=1 bash e2/r68_paired/run_r68_paired.sh    local: Isaac Sim and uploads are printed, not run; the models are
#                                                     downloaded, checked and loaded; the self-tests run; then synthetic seed
#                                                     runs (marked synthetic) go through every later step, analysis included
#
# Steps:  1 user, lock, GPU busy check, log   2 conda check   3 uv, HF token + preflight, pinned branch, .venv-sim
#         4 scripts from HF (sha256), preregistration + amendments 2 and 3 on HF (check only), pinned eval files, the four
#           new files into the checkout, self-tests (geometry, wrist reference, both launchers with the trace, close analysis)
#         5 models (pinned revisions, full weight sha256), config 1 / 0.01, EVAL_POLICY_CONFIG load check
#         6 checks before evaluating (config, amendments). The trace on/off check is not repeated (amendment 3 §4).
#         7 NORMAL_PAIRED: seeds x models; after each seed its results go to NORMAL_PAIRED/parts/ (SEED_DONE); per model
#           EVAL_POLICY_CONFIG_USED, merge, lift, uploads (EVAL_DONE); starts check; analysis -> NORMAL_PAIRED/REPORT.md,
#           SUBMISSION_DECISION in the log, NORMAL_PAIRED/DONE (STAGE_DONE:normal)
#         8 YAW25_HARD: seeds x signs x models, same pattern -> YAW25_HARD/ (STAGE_DONE:hard)
#         9 the completion marker YAW25_HARD/ALL_DONE on HF
# Not on the VM: the overlap of the scenes with each model's training data (private datasets), locally afterwards.
# Log: $HOME/r68_paired.log, uploaded to physical-ai26-toy-blocks/toy-blocks-ella-eval/r68_paired.log after every step,
#      seed and group. Markers: STEP_DONE:<n>, SEED_DONE:<stage>:<seed>, EVAL_DONE:<name>, STAGE_DONE:<stage>,
#      SUBMISSION_DECISION, ALL_DONE; on failure FAILED:<n> <reason>.
# Resume: run the same command again. Finished seeds and groups are kept.

DRY_RUN="${DRY_RUN:-0}"
set -o pipefail
umask 022

# ---------------------------------------------------------------------------------------------- settings
ORG=physical-ai26-toy-blocks
HF_EVAL_REPO=$ORG/toy-blocks-ella-eval
H_DIR=e2/yaw25_hard                     # amendment 2 files on HF (unchanged)
R_DIR=e2/r68_paired                     # this script and its new files on HF
PRE_DIR=e2/yaw-firstgrasp-prereg        # preregistration, amendments, analysis script on HF
RES_N=NORMAL_PAIRED                     # results on HF
RES_H=YAW25_HARD
REPO_URL=https://github.com/DiracRanma/physical-ai26-course-project.git
Y25_BRANCH=experiment/bounded-yaw25-20261222
Y25_COMMIT=49ffa9043edbd220b551433689c37fd7d1ee2e86
EVAL_SHA256=e14a0997c2c786ecbf1511824ad2f3ed17d164f7793d1e38441e28088ddb0813      # official eval (inherited)
declare -A PINNED=([eval/toy_blocks_collection_eval.py]=$EVAL_SHA256
                   [eval/toy_blocks_yaw25_geometry.py]=509b3e6f8d2877af6e68c00ab7293a1ceccf9b463f937e7dfe94a87e7ea0ea47
                   [eval/toy_blocks_yaw_geometry.py]=3ff6eba2c5ae99771d11701e14fa0f459aa2e8d7e316e9ede1d5257bd0df53e1
                   [scripts/rollout_yaw25_runner.py]=5af0445db3f58fb17ab572e5f356866f8bf2f45d6f3c6e9a9b002f38459915eb)
# the four new files: place in the checkout -> sha256 (and their HF folder)
HARD_EVAL_SHA256=8ce5702057ec6a11a2e9b3b75eb3f6a73ab83b37e24056c8bd9a75dc7fff1035
HARD_GEOM_SHA256=c54fda6c44ef5745061f41ec304c6c329ad0efd214d83b908b43adde9ae28386
HARD_LAUNCHER_SHA256=d51e2e232450085245418bcc679c6740b900105043bd224f0a6bd8cae7fbab0e
NORMAL_LAUNCHER_SHA256=38e89d82219184e511ec9477de8d86188dd809e5417e84fcd659108ac4d6e6d6
declare -A NEWF=([eval/toy_blocks_yaw25_hard_eval.py]=$HARD_EVAL_SHA256 [eval/toy_blocks_yaw25_hard_geometry.py]=$HARD_GEOM_SHA256
                 [scripts/rollout_yaw25_hard.py]=$HARD_LAUNCHER_SHA256 [scripts/rollout_normal_paired.py]=$NORMAL_LAUNCHER_SHA256)
declare -A NEWF_DIR=([eval/toy_blocks_yaw25_hard_eval.py]=$H_DIR [eval/toy_blocks_yaw25_hard_geometry.py]=$H_DIR
                     [scripts/rollout_yaw25_hard.py]=$H_DIR [scripts/rollout_normal_paired.py]=$R_DIR)
TE_COEFF=0.01
N_SEEDS=(532931 532932 532933 532934 532935 532936 532937 532938 532939 532940 532941 532942)
H_SEEDS=(532925 532926 532927 532928 532929 532930)
TRACE_EVERY=3
# sha256 of the files fetched from HF (this script's own sha256 is checked by the command that starts it)
VF_TOOLS_SHA256=40f711b45222220d76d63e99c58df6eca02b27783e20dadb2c720e3c157cb06d    # e2/verify_final, unchanged
Y25_TOOLS_SHA256=06b843f8767e92eafc17fe6e7ec9ace2f66f9329079809015edd987147dbd294    # e2/yaw25_eval, unchanged
GC_SHA256=21f86cb17bcb6878ae96b7f83fad7ad0e9c1492590ce55027355094bf216ada7           # e2/gripper_common.py, unchanged
HARD_TOOLS_SHA256=00212d83e8593ccecaf380c39bc13e2bd55b63d65cdedeb26f947b0b6037ca98   # e2/yaw25_hard, unchanged
WREF_SHA256=a1ed1220386ce55a8c306eb3db3d47b20dcd39a5c5b0d1f26733e5aafb61304c         # e2/yaw25_hard, unchanged
R_TOOLS_SHA256=e07fec35285cadf32a25a96ec13902ff0f64c86016acffe068dce2afb9c78202                                                    # e2/r68_paired/r68_tools.py
PREREG_SHA256=211c5c311aff55b2c83de021c9bf9a9546e4b53df48a7e2ad46ed90c15012d49      # on HF since 2026-12-21
AMEND2_SHA256=503908d67ae2d7bb45f445b9cdc2a6adccd10a6b405f2f3724e640f262f33246      # AMENDMENT-2.md, on HF
AMEND3_SHA256=2af4e1edd3e85603c1e73c0dd1186841aaaf34768e845a597c2d4413151906bc                                                     # AMENDMENT-3.md
ANALYZE_SHA256=09762038f6bb3c3ef721e679417381ef5e12b501bc51ab923726d2e9c981c837
# models: HF repo, pinned revision, full weight sha256
CK_FILES=(config.json model.safetensors policy_preprocessor.json policy_preprocessor_step_3_normalizer_processor.safetensors
          policy_postprocessor.json policy_postprocessor_step_0_unnormalizer_processor.safetensors)
declare -A M_REPO=([R64-FT5K]=$ORG/toy-blocks-act-r64-r59-firstgrasp-regrasp-kd-ft5k-20261220
                   [R68]=$ORG/toy-blocks-act-r68-preclose-dagger10-kd2-ft5k-20261223)
declare -A M_REV=([R64-FT5K]=e89fc313bc87b6adc239668cb7e29969c54186c4
                  [R68]=76fcf8fff9c2341b44456f7afb4fec72d4e6ac38)      # 31c7800a later adds evaluation files only
declare -A M_WEIGHT=([R64-FT5K]=58130242ffed352b3878de13608534fb1e01c1d959ff2730a0e91ff2ae8e075e
                     [R68]=9afa5aac3820e9d364383ea8d58903ef4e3f4986ea8b75a0a0385fca9be7cf36)
MODELS=(R64-FT5K R68)                    # both required; this order within every seed
read -r -a STAGES <<<"${STAGES:-normal hard}"
pinned() { [ -n "${M_REPO[$1]}" ] && [[ "${M_REV[$1]}" =~ ^[0-9a-f]{40}$ ]] && [[ "${M_WEIGHT[$1]}" =~ ^[0-9a-f]{64}$ ]]; }
SEED_TIMEOUT=1800                        # one 4-episode process (YAW25_EVAL: 3.5-13 min)
ckname() { echo "R68P-$1-TE001"; }
STAGE=normal
grp() { if [ "$STAGE" = normal ]; then echo "NP-$1-48"; else echo "Y25H-$1-hard-48"; fi; }
res() { if [ "$STAGE" = normal ]; then echo "$RES_N"; else echo "$RES_H"; fi; }
seeds() { if [ "$STAGE" = normal ]; then echo "${N_SEEDS[*]}"; else echo "${H_SEEDS[*]}"; fi; }
signs() { if [ "$STAGE" = normal ]; then echo 0; else echo "1 -1"; fi; }
sfx() { case "$1" in 0) printf "" ;; 1) printf "%s" -p ;; *) printf "%s" -n ;; esac; }

dry() { [ "$DRY_RUN" = 1 ]; }
if dry; then
    REPO_DIR="$(git -C "$(dirname "$(readlink -f "$0")")" rev-parse --show-toplevel)"
    LOG="${R68_LOG:-$HOME/r68_paired_dryrun.log}"
    ROOT="${R68_DRY_ROOT:-$HOME/r68-paired-dryrun}"
    OUTD="$ROOT/outputs"
else
    REPO_DIR="$HOME/physical-ai26-course-project"
    LOG="$HOME/r68_paired.log"
    ROOT="$HOME/r68_paired"
    OUTD="$REPO_DIR/outputs/r68_paired"
fi
CKD="$ROOT/checkpoints"; dry || CKD="$REPO_DIR/checkpoints"
WORK="$(mktemp -d -t r68_paired.XXXXXX)"
DONE_DIR="$ROOT/done"
STEP=0
T_START=$(date +%s)
partpath() { echo "$OUTD/$(grp "$1")-parts/seed-$2$(sfx "$3")"; }                  # model seed sign
partrel() { echo "outputs/r68_paired/$(grp "$1")-parts/seed-$2$(sfx "$3")"; }      # relative to the checkout (real run)

# ---------------------------------------------------------------------------------------------- helpers
say() { echo "[$(date -u +%H:%M:%S) +$(( ($(date +%s) - T_START) / 60 ))m] $*"; }
# Helper environments are isolated from .venv-sim (no VIRTUAL_ENV / PYTHONPATH / PYTHONHOME, .venv-sim/bin off PATH).
iso() { local p; p="$(tr ':' '\n' <<<"$PATH" | grep -vxF "${VIRTUAL_ENV:-/nonexistent}/bin" | paste -sd: -)"
        env -u VIRTUAL_ENV -u PYTHONPATH -u PYTHONHOME PATH="$p" "$@"; }
hf() { iso uvx --quiet --from huggingface_hub hf "$@"; }
hfpy() { iso uv run --quiet --no-project --isolated --python 3.11 --with huggingface_hub python -I - "$@"; }
vf_hub() { (cd "$WORK" && iso uv run --quiet --no-project --isolated --python 3.11 --with huggingface_hub python -I "$VF_TOOLS" "$@"); }
vf_lr() { (cd "$WORK" && "$PY" -I "$VF_TOOLS" "$@"); }        # needs LeRobot: .venv-sim (VM) / .venv (local)
vf_st() { (cd "$WORK" && python3 -I "$VF_TOOLS" "$@"); }      # standard library only
r_st() { (cd "$WORK" && python3 -I "$R_TOOLS" "$@"); }        # standard library only
r_lr() { (cd "$WORK" && "$PY" -I "$R_TOOLS" "$@"); }          # numpy, torch (self-tests)
r_hub() { (cd "$WORK" && iso uv run --quiet --no-project --isolated --python 3.11 --with huggingface_hub python -I "$R_TOOLS" "$@"); }
r_np() { (cd "$WORK" && iso uv run --quiet --no-project --isolated --python 3.11 --with numpy python -I "$R_TOOLS" "$@"); }
r_pd() { (cd "$WORK" && iso uv run --quiet --no-project --isolated --python 3.11 --with pandas --with numpy --with matplotlib python -I "$R_TOOLS" "$@"); }
upload_log() {
    dry && return 0
    [ -n "${HF_TOKEN:-}" ] || { say "log upload skipped: no HF token yet"; return 0; }
    sleep 2
    if hf upload "$HF_EVAL_REPO" "$LOG" r68_paired.log --repo-type dataset --commit-message "r68_paired log: $1" \
          >/dev/null 2>"$WORK/upload.err"; then say "log uploaded ($1)"; else say "WARN: log upload failed: $(tail -1 "$WORK/upload.err")"; fi
}
fail() { echo "FAILED:$STEP $1"; say "total $(( ($(date +%s) - T_START) / 60 )) min"; upload_log "FAILED:$STEP"; exit 1; }
step_done() { echo "STEP_DONE:$STEP"; upload_log "STEP_DONE:$STEP"; }
begin() { STEP=$1; echo; say "===== STEP $1: $2"; }
check_sha() {   # file expected label
    local h; h="$(sha256sum "$1" | cut -d' ' -f1)"
    say "  ${h:0:12}  $3"
    if [[ "$2" == __* ]]; then dry && { say "  DRY_RUN: $3 sha256 not pinned yet (filled in at upload)"; return 0; }; fail "$3: sha256 not pinned"; fi
    [ "$h" = "$2" ] || fail "$3: sha256 $h, expected $2"
}
up() {   # local remote message: a single upload, or printed in DRY_RUN
    if dry; then echo "[DRY_RUN] would upload $2"; return 0; fi
    hf upload "$HF_EVAL_REPO" "$1" "$2" --repo-type dataset --commit-message "$3" >/dev/null
}
gpu_busy() {
    local b=""
    if command -v nvidia-smi >/dev/null; then
        b+="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | grep -v '^\s*$')"
    fi
    b+="$(pgrep -af 'rollout|isaac|kit/python|omni\.kit|lerobot_train' 2>/dev/null | grep -v -E "^($$|$BASHPID) " | grep -v pgrep)"
    printf '%s' "$b"
}
wait_gpu_free() {
    local i
    for i in $(seq 1 36); do [ -z "$(gpu_busy)" ] && return 0; sleep 5; done
    gpu_busy; fail "GPU still busy 3 min after the last rollout (listed above; nothing was killed)"
}

# ---------------------------------------------------------------------------------------------- step 1
STEP=1
if ! dry && [ "$(whoami)" != glows ]; then echo "FAILED:1 whoami=$(whoami): run this only on the GlowsAI VM (user glows)"; exit 1; fi
for s in "${STAGES[@]}"; do [[ "$s" == normal || "$s" == hard ]] || { echo "FAILED:1 STAGES may hold normal and hard only (got ${STAGES[*]})"; exit 1; }; done
mkdir -p "$ROOT" || { echo "FAILED:1 mkdir $ROOT"; exit 1; }
exec 9>"$ROOT/.lock"
flock -n 9 || { echo "FAILED:1 another run_r68_paired.sh is already running (lock $ROOT/.lock)"; exit 1; }
exec > >(tee -a "$LOG") 2>&1
begin 1 "user, lock, GPU busy check, log"
say "DRY_RUN=$DRY_RUN user=$(whoami) host=$(hostname) models=${MODELS[*]} stages=${STAGES[*]} log=$LOG repo=$REPO_DIR root=$ROOT"
BUSY="$(gpu_busy)"
if [ -n "$BUSY" ]; then
    echo "$BUSY"; echo "GPU_BUSY: the processes above are running. Nothing was killed."
    if dry; then say "DRY_RUN: would stop here (continuing)"; else fail "GPU busy (see list above)"; fi
else
    say "GPU free"
fi
for m in "${MODELS[@]}"; do
    pinned "$m" || fail "$m is required but not pinned"
    say "model $m: ${M_REPO[$m]} @ ${M_REV[$m]:0:8}, weight ${M_WEIGHT[$m]:0:12}"
done
step_done

# ---------------------------------------------------------------------------------------------- step 2
begin 2 "conda check"
PYC="$(command -v python || true)"
say "python=${PYC:-<none>} CONDA_PREFIX=${CONDA_PREFIX:-<none>}"
if ! dry && { [ -n "${CONDA_PREFIX:-}" ] || [[ "$(readlink -f "$PYC" 2>/dev/null)" == "$HOME"/projects/IsaacLab* ]]; }; then
    echo "ERROR: conda / the image's Isaac Lab python is active. Run:  conda deactivate; conda deactivate  and rerun."
    fail "conda active"
fi
step_done

# ---------------------------------------------------------------------------------------------- step 3
begin 3 "uv, HF token and preflight, pinned branch $Y25_BRANCH @ ${Y25_COMMIT:0:8}, .venv-sim"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
    dry && fail "uv not installed locally"
    say "installing uv"; curl -LsSf https://astral.sh/uv/install.sh | sh || fail "uv install"
fi
say "uv: $(uv --version)"
command -v nvidia-smi >/dev/null && say "GPU: $(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | head -1)"
FREE_GB=$(df -BG "$HOME" | awk 'NR==2 {gsub("G","",$4); print $4}')
say "disk: ${FREE_GB} GB free (needs about 10: models 0.2 GB each, JPEG frames, traces, caches)"
dry || [ "$FREE_GB" -ge 10 ] || fail "less than 10 GB free on HOME"
if dry; then
    say "DRY_RUN: HF reads use the locally logged-in token; nothing is uploaded"
else
    if [ -z "${HF_TOKEN:-}" ]; then
        [ -r /dev/tty ] || fail "no HF_TOKEN and no terminal: export HF_TOKEN first"
        read -r -s -p "HF token (write access to $ORG, not shown): " HF_TOKEN </dev/tty; echo
        [ -n "${HF_TOKEN:-}" ] || fail "no HF token"
    fi
    export HF_TOKEN
    say "HF token: set (${#HF_TOKEN} characters, not printed)"
fi
MARGS=(); for m in "${MODELS[@]}"; do MARGS+=("${M_REPO[$m]}" "${M_REV[$m]}"); done
hfpy "$HF_EVAL_REPO" "$H_DIR" "$R_DIR" "$PRE_DIR" "$DRY_RUN" "${MARGS[@]}" <<'EOF'
import sys
from huggingface_hub import HfApi
eval_repo, h_dir, r_dir, pre_dir, dry, *models = sys.argv[1:]
api = HfApi()
who = api.whoami()
role = (who.get("auth") or {}).get("accessToken", {}).get("role")
print(f"  token user={who['name']} role={role}")
if dry != "1" and role not in ("write", "fineGrained"):
    sys.exit(f"token role {role}: uploads need a write token")
files = set(api.list_repo_files(eval_repo, repo_type="dataset"))
need = [f"{h_dir}/{f}" for f in ("yaw25_hard_tools.py", "wrist_reference.py", "toy_blocks_yaw25_hard_eval.py",
                                 "toy_blocks_yaw25_hard_geometry.py", "rollout_yaw25_hard.py")] + \
       [f"{r_dir}/{f}" for f in ("run_r68_paired.sh", "r68_tools.py", "rollout_normal_paired.py")] + \
       [f"{pre_dir}/{f}" for f in ("PREREGISTRATION.md", "AMENDMENT-2.md", "AMENDMENT-3.md", "analyze_yaw_firstgrasp.py")] + \
       ["e2/verify_final/verify_final_tools.py", "e2/yaw25_eval/yaw25_tools.py", "e2/gripper_common.py"]
miss = [f for f in need if f not in files]
print(f"  read {eval_repo}: {len(files)} files; missing scripts: {miss}")
for d in ("NORMAL_PAIRED/", "YAW25_HARD/"):
    print(f"  {d} on HF: {len([f for f in files if f.startswith(d)])} files")
for repo, rev in zip(models[::2], models[1::2]):
    api.model_info(repo, revision=rev); print(f"  read {repo} @ {rev[:8]}")
sys.exit(2 if miss else 0)
EOF
rc=$?
Y_LOCAL=0
case $rc in
    0) ;;
    2) if dry; then Y_LOCAL=1; say "DRY_RUN: not all scripts on HF yet; using the local copies"; else fail "scripts or amendments missing on HF $HF_EVAL_REPO"; fi ;;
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
    git -C "$REPO_DIR" cat-file -e "$Y25_COMMIT^{commit}" 2>/dev/null || git -C "$REPO_DIR" fetch --quiet origin "$Y25_BRANCH" || fail "git fetch"
    git -C "$REPO_DIR" cat-file -e "$Y25_COMMIT^{commit}" || fail "pinned commit ${Y25_COMMIT:0:12} not available"
    say "pinned commit ${Y25_COMMIT:0:7} available locally (read with git show; the working tree is not touched)"
    echo "[DRY_RUN] on the VM: reuse or git clone $REPO_URL ~/physical-ai26-course-project, git checkout --detach $Y25_COMMIT,"
    echo "[DRY_RUN]            skip make install-sim if .venv-sim imports isaaclab, leisaac, lerobot, av, simulator (this checkout)"
    PY="$REPO_DIR/.venv/bin/python"
else
    if [ -d "$REPO_DIR/.git" ]; then git -C "$REPO_DIR" fetch --quiet origin "$Y25_BRANCH" || fail "git fetch"
    else git clone "$REPO_URL" "$REPO_DIR" && git -C "$REPO_DIR" fetch --quiet origin "$Y25_BRANCH" || fail "git clone"; fi
    [ -z "$(git -C "$REPO_DIR" status --porcelain --untracked-files=no)" ] || fail "the checkout has local changes to tracked files"
    git -C "$REPO_DIR" checkout --detach "$Y25_COMMIT" || fail "git checkout $Y25_COMMIT"
    say "checkout: $(git -C "$REPO_DIR" log --oneline -1) (branch head $(git -C "$REPO_DIR" rev-parse --short "origin/$Y25_BRANCH"))"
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
"$PY" -I -c 'import importlib.metadata as m; print("  LeRobot python: lerobot", m.version("lerobot"), "torch", m.version("torch"))' \
    || fail "LeRobot python"
[ "$("$PY" -I -c 'import importlib.metadata as m; print(m.version("lerobot"))')" = 0.4.4 ] || fail "lerobot is not 0.4.4"
step_done

# ---------------------------------------------------------------------------------------------- step 4
begin 4 "scripts from HF, preregistration + amendments 2 and 3 on HF, pinned eval files, new files, self-tests"
mkdir -p "$ROOT/prereg" "$DONE_DIR" "$OUTD" "$CKD" || fail "mkdir"
DL="$WORK/dl"; mkdir -p "$DL"
FETCH=("$H_DIR/yaw25_hard_tools.py" "$H_DIR/wrist_reference.py" "$H_DIR/toy_blocks_yaw25_hard_eval.py" "$H_DIR/toy_blocks_yaw25_hard_geometry.py"
       "$H_DIR/rollout_yaw25_hard.py" "$R_DIR/r68_tools.py" "$R_DIR/rollout_normal_paired.py"
       e2/yaw25_eval/yaw25_tools.py e2/gripper_common.py e2/verify_final/verify_final_tools.py
       "$PRE_DIR/PREREGISTRATION.md" "$PRE_DIR/AMENDMENT-2.md" "$PRE_DIR/AMENDMENT-3.md" "$PRE_DIR/analyze_yaw_firstgrasp.py")
if [ "$Y_LOCAL" = 1 ]; then
    for f in "${FETCH[@]}"; do mkdir -p "$DL/$(dirname "$f")" && cp "$REPO_DIR/$f" "$DL/$f" || fail "copy $f"; done
else
    hf download "$HF_EVAL_REPO" "${FETCH[@]}" --repo-type dataset --local-dir "$DL" >/dev/null || fail "hf download of scripts"
fi
R_TOOLS="$ROOT/r68_tools.py"; VF_TOOLS="$ROOT/verify_final_tools.py"
PREREG="$ROOT/prereg/PREREGISTRATION.md"; AMEND2="$ROOT/prereg/AMENDMENT-2.md"; AMEND3="$ROOT/prereg/AMENDMENT-3.md"
# The analysis script finds gripper_common.py in its parent directory: prereg/ -> $ROOT.
ANALYZE="$ROOT/prereg/analyze_yaw_firstgrasp.py"
cp "$DL/$R_DIR/r68_tools.py" "$R_TOOLS" && cp "$DL/$H_DIR/yaw25_hard_tools.py" "$DL/$H_DIR/wrist_reference.py" "$ROOT/" \
    && cp "$DL/e2/yaw25_eval/yaw25_tools.py" "$ROOT/" && cp "$DL/e2/gripper_common.py" "$ROOT/" \
    && cp "$DL/e2/verify_final/verify_final_tools.py" "$VF_TOOLS" && cp "$DL/$PRE_DIR/PREREGISTRATION.md" "$PREREG" \
    && cp "$DL/$PRE_DIR/AMENDMENT-2.md" "$AMEND2" && cp "$DL/$PRE_DIR/AMENDMENT-3.md" "$AMEND3" \
    && cp "$DL/$PRE_DIR/analyze_yaw_firstgrasp.py" "$ANALYZE" || fail "copy tools"
check_sha "$R_TOOLS" "$R_TOOLS_SHA256" "$R_DIR/r68_tools.py"
check_sha "$ROOT/yaw25_hard_tools.py" "$HARD_TOOLS_SHA256" "$H_DIR/yaw25_hard_tools.py"
check_sha "$ROOT/wrist_reference.py" "$WREF_SHA256" "$H_DIR/wrist_reference.py"
check_sha "$ROOT/yaw25_tools.py" "$Y25_TOOLS_SHA256" "e2/yaw25_eval/yaw25_tools.py"
check_sha "$ROOT/gripper_common.py" "$GC_SHA256" "e2/gripper_common.py"
check_sha "$VF_TOOLS" "$VF_TOOLS_SHA256" "e2/verify_final/verify_final_tools.py"
check_sha "$PREREG" "$PREREG_SHA256" "$PRE_DIR/PREREGISTRATION.md"
check_sha "$AMEND2" "$AMEND2_SHA256" "$PRE_DIR/AMENDMENT-2.md"
check_sha "$AMEND3" "$AMEND3_SHA256" "$PRE_DIR/AMENDMENT-3.md"
check_sha "$ANALYZE" "$ANALYZE_SHA256" "$PRE_DIR/analyze_yaw_firstgrasp.py"
python3 -I -m py_compile "$R_TOOLS" "$ROOT/yaw25_hard_tools.py" "$ROOT/yaw25_tools.py" "$VF_TOOLS" || fail "syntax error in the tools"
(cd "$ROOT/prereg" && python3 -I -c 'import sys; sys.path.insert(0, ".."); import gripper_common') || fail "gripper_common.py not importable next to prereg/"
prereg_check() {   # tag: the preregistration and amendments 2 and 3 must be on HF, byte-identical (never uploaded from here)
    if dry && [ "$Y_LOCAL" = 1 ]; then say "DRY_RUN: preregistration check skipped (amendment 3 not on HF yet)"; return 0; fi
    r_hub prereg-check --repo "$HF_EVAL_REPO" --tmp "$WORK/prereg-$1" \
        --files "$PRE_DIR/PREREGISTRATION.md=$PREREG" "$PRE_DIR/AMENDMENT-2.md=$AMEND2" "$PRE_DIR/AMENDMENT-3.md=$AMEND3" \
        || fail "preregistration or an amendment missing on HF or changed: not evaluating"
}
prereg_check setup
PIN="$WORK/pin"; mkdir -p "$PIN/eval" "$PIN/scripts"
for f in "${!PINNED[@]}"; do
    if dry; then git -C "$REPO_DIR" show "$Y25_COMMIT:$f" > "$PIN/$f" || fail "git show $f"; else cp "$REPO_DIR/$f" "$PIN/$f" || fail "missing $f"; fi
    check_sha "$PIN/$f" "${PINNED[$f]}" "$f @ ${Y25_COMMIT:0:8}"
done
for f in "${!NEWF[@]}"; do
    src="$DL/${NEWF_DIR[$f]}/$(basename "$f")"
    cp "$src" "$PIN/$f" || fail "copy $f"
    check_sha "$PIN/$f" "${NEWF[$f]}" "${NEWF_DIR[$f]}/$(basename "$f") -> $f"
    if dry; then echo "[DRY_RUN] would copy ${NEWF_DIR[$f]}/$(basename "$f") to the checkout as $f"
    else
        if [ -e "$REPO_DIR/$f" ] && ! cmp -s "$PIN/$f" "$REPO_DIR/$f"; then say "  replacing an older $f in the checkout"; fi
        git -C "$REPO_DIR" ls-files --error-unmatch "$f" >/dev/null 2>&1 && fail "$f is tracked at ${Y25_COMMIT:0:8}: not overwriting"
        cp "$PIN/$f" "$REPO_DIR/$f" || fail "copy $f into the checkout"
    fi
done
for flag in --task --policy_type --policy_checkpoint_path --policy_action_horizon --seed --num_envs --eval_rounds --episode_length_s --toy_blocks_diagnostics_dir --step_hz; do
    grep -q -- "\"$flag\"" "$PIN/scripts/rollout_yaw25_runner.py" || fail "rollout_yaw25_runner.py has no $flag"
done
grep -q 'block-positions.json' "$PIN/scripts/rollout_yaw25_runner.py" || fail "the runner does not write block-positions.json"
grep -q 'env_cfg.seed = args_cli.seed' "$PIN/scripts/rollout_yaw25_runner.py" || fail "the runner does not seed the environment from --seed"
grep -q 'diagnostics = ToyBlocksDiagnostics(' "$PIN/scripts/rollout_yaw25_runner.py" && grep -q 'policy = LeRobotSyncPolicy(' "$PIN/scripts/rollout_yaw25_runner.py" \
    || fail "the runner no longer creates ToyBlocksDiagnostics / LeRobotSyncPolicy by name (the trace hooks need that)"
r_lr selftest --launcher "$PIN/scripts/rollout_yaw25_hard.py" --geometry "$PIN/eval/toy_blocks_yaw_geometry.py" "$PIN/eval/toy_blocks_yaw25_geometry.py" \
    "$PIN/eval/toy_blocks_yaw25_hard_geometry.py" --geometry-dir "$PIN/eval" --hard-eval "$PIN/eval/toy_blocks_yaw25_hard_eval.py" || fail "self-test (YAW25_HARD)"
r_lr selftest-normal --launcher "$PIN/scripts/rollout_normal_paired.py" --hard-launcher "$PIN/scripts/rollout_yaw25_hard.py" \
    --geometry "$PIN/eval/toy_blocks_yaw_geometry.py" "$PIN/eval/toy_blocks_yaw25_geometry.py" || fail "self-test (NORMAL_PAIRED)"
r_pd selftest-closes || fail "self-test (close analysis)"
GT="$WORK/geomtest"; mkdir -p "$GT/eval" "$GT/scripts/diagnostics"
cp "$PIN"/eval/toy_blocks_yaw_geometry.py "$PIN"/eval/toy_blocks_yaw25_geometry.py "$GT/eval/" || fail "geometry test"
git -C "$REPO_DIR" show "$Y25_COMMIT:scripts/diagnostics/test_yaw25_geometry.py" > "$GT/scripts/diagnostics/test_yaw25_geometry.py" || fail "geometry test"
(cd "$GT/scripts/diagnostics" && python3 -I test_yaw25_geometry.py 2>&1 | tail -1) || fail "branch geometry test"
HARD_EVAL_FILE_SHA="$(sha256sum "$PIN/eval/toy_blocks_yaw25_hard_eval.py" | cut -d' ' -f1)"
HARD_GEOM_FILE_SHA="$(sha256sum "$PIN/eval/toy_blocks_yaw25_hard_geometry.py" | cut -d' ' -f1)"
step_done

# ---------------------------------------------------------------------------------------------- step 5
begin 5 "models (pinned, sha256), config n_action_steps 1 / TE $TE_COEFF, load check"
load_model() {   # model -> 0, or 1 with WHY set
    local m=$1 src="$ROOT/models/$1" dest h f
    dest="$CKD/$(ckname "$m")"
    vf_hub fetch-model --repo "${M_REPO[$m]}" --rev "${M_REV[$m]}" --out "$src" --files "${CK_FILES[@]}" || { WHY="download or checksum"; return 1; }
    h="$(sha256sum "$src/model.safetensors" | cut -d' ' -f1)"
    [ "$h" = "${M_WEIGHT[$m]}" ] || { WHY="model.safetensors sha256 $h, expected ${M_WEIGHT[$m]}"; return 1; }
    say "  $m: model.safetensors sha256 ${h:0:16} = pinned"
    rm -rf "$dest" && mkdir -p "$dest" || { WHY="mkdir $dest"; return 1; }
    for f in "${CK_FILES[@]}"; do cp "$src/$f" "$dest/" || { WHY="copy $f"; return 1; }; done
    vf_st set-config --dir "$dest" --layers 1 --te "$TE_COEFF" || { WHY="config"; return 1; }
    vf_lr policy-check --name "$m (load check)" --dir "$dest" --layers 1 --te "$TE_COEFF" || { WHY="EVAL_POLICY_CONFIG"; return 1; }
}
for m in "${MODELS[@]}"; do load_model "$m" || fail "$m: $WHY"; done
step_done

# ---------------------------------------------------------------------------------------------- evaluation helpers
rollout_once() {   # model seed sign -> 0 if a per-episode JSONL was written to part/rollout.jsonl
    local m=$1 seed=$2 sign=$3 rel ck rc src clog cmd
    rel="$(partrel "$m" "$seed" "$sign")"; clog="$REPO_DIR/$rel/console.log"; ck="$(ckname "$m")"
    if [ "$STAGE" = normal ]; then cmd=(python scripts/rollout_normal_paired.py --trace_every "$TRACE_EVERY")
    else cmd=(python scripts/rollout_yaw25_hard.py --green_sign "$sign" --trace_every "$TRACE_EVERY"); fi
    cmd+=(--policy_type lerobot-act --policy_checkpoint_path "checkpoints/$ck" --policy_action_horizon 1 --seed "$seed"
          --num_envs 4 --eval_rounds 4 --episode_length_s 60 --step_hz 60 --toy_blocks_diagnostics_dir "$rel/diag"
          --headless --enable_cameras --device cuda)
    if dry; then printf '[DRY_RUN] would run (cwd repo): timeout -k 30 %s' "$SEED_TIMEOUT"; printf ' %q' "${cmd[@]}"; echo " 2>&1 | tee $rel/console.log"; return 0; fi
    wait_gpu_free
    mkdir -p "$REPO_DIR/$rel"
    { r_st show-config --name "$m seed $seed sign $sign" --dir "$CKD/$ck" --model-sha256 "${M_WEIGHT[$m]}"; } 2>&1 | tee "$clog" || return 3
    say "running: ${cmd[*]}"
    (cd "$REPO_DIR" && timeout -k 30 "$SEED_TIMEOUT" "${cmd[@]}") 2>&1 | tee -a "$clog"
    rc=${PIPESTATUS[0]}; say "rollout exit code $rc ($STAGE, $m, seed $seed$( [ "$sign" = 0 ] || echo ", green sign $sign"))"
    src="$(grep -o 'per-episode log written to [^;]*' "$clog" | tail -1 | sed 's/per-episode log written to //')"
    [ -n "$src" ] && [ -f "$REPO_DIR/$src" ] || { say "no per-episode JSONL in $clog"; return 1; }
    cp "$REPO_DIR/$src" "$REPO_DIR/$rel/rollout.jsonl"
    grep 'Final success rate' "$clog" | tail -1
}
part_ok() {   # part seed sign
    [ -f "$1/rollout.jsonl" ] || return 1
    if [ "$STAGE" = normal ]; then
        r_st check-normal "$1/rollout.jsonl" --seed "$2" --trace-every "$TRACE_EVERY" --eval-sha256 "$EVAL_SHA256" >/dev/null || return 1
    else
        r_st check-run "$1/rollout.jsonl" --seed "$2" --sign "$3" --trace-every "$TRACE_EVERY" --eval-sha256 "$HARD_EVAL_FILE_SHA" \
            --official-sha256 "$EVAL_SHA256" --geometry-sha256 "$HARD_GEOM_FILE_SHA" >/dev/null || return 1
    fi
    [ "$(find "$1/diag" -name block-positions.json 2>/dev/null | wc -l)" = 4 ] && [ "$(find "$1/diag" -name trace-3step.npz 2>/dev/null | wc -l)" = 4 ]
}
run_seed() {   # model seed sign: one process, one technical rerun if incomplete
               # 0 complete, 1 incomplete after the rerun, 2 no valid start, 3 config or weights changed, 4 green out of range
    local m=$1 s=$2 sg=$3 p try rc
    p="$(partpath "$m" "$s" "$sg")"
    if dry; then
        rollout_once "$m" "$s" "$sg"
        part_ok "$p" "$s" "$sg" || { say "DRY_RUN: synthetic part $m seed $s sign $sg failed its check"; return 1; }
        return 0
    fi
    if part_ok "$p" "$s" "$sg"; then say "$(grp "$m") seed $s$(sfx "$sg"): already complete"; return 0; fi
    for try in 1 2; do
        if [ -e "$p" ]; then mv "$p" "$p.prev-$(date +%H%M%S)"; say "TECHNICAL_RERUN $(grp "$m") seed $s$(sfx "$sg"): incomplete output moved aside"; fi
        rollout_once "$m" "$s" "$sg"; rc=$?
        [ "$rc" = 3 ] && { say "$m seed $s: config or weights changed before the rollout"; return 3; }
        if grep -q 'Reset green yaw' "$p/console.log" 2>/dev/null; then say "GREEN_OUT_OF_RANGE $m seed $s sign $sg"; return 4; fi
        [ "$rc" = 0 ] && part_ok "$p" "$s" "$sg" && return 0
        if grep -q 'No collision-free yaw found' "$p/console.log" 2>/dev/null; then
            say "INVALID_START $m seed $s sign $sg: the reset found no valid start (not a policy failure)"; return 2
        fi
        [ "$try" = 2 ] && { say "$m seed $s$(sfx "$sg"): no complete 4-episode result after a technical rerun"; return 1; }
        say "TECHNICAL_RERUN $m seed $s$(sfx "$sg"): first attempt incomplete; retrying once"
    done
}
upload_diag() {   # diag remote_diag remote_frames name
    hfpy "$HF_EVAL_REPO" "$1" "$2" "$3" "$4" <<'EOF'
import sys, time
from pathlib import Path
from huggingface_hub import HfApi
repo, d, dest, vdest, name = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
api = HfApi()
for pats, to, msg in ((["episode-*/block-positions.json", "episode-*/trace-3step.npz", "lift.json", "closes.json"], dest, "block positions, traces, lift table"),
                      (["episode-*/*.jpg"], vdest, "diagnostics frames")):
    for attempt in range(1, 4):
        try:
            api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=d, path_in_repo=to, allow_patterns=pats,
                              commit_message=f"{name}: {msg}"); break
        except Exception as e:
            print(f"  attempt {attempt} failed: {e}", flush=True)
            if attempt == 3: raise
            time.sleep(30)
    local = {p.relative_to(d).as_posix() for pat in pats for p in d.glob(pat)}
    remote = {f[len(to) + 1:] for f in api.list_repo_files(repo, repo_type="dataset") if f.startswith(to + "/")}
    print(f"  {to}: {len(local)} files, missing on HF: {sorted(local - remote)[:5]}")
    if local - remote or not local:
        sys.exit(1)
EOF
}
finish_group() {   # model -> used-config, merge, lift (and closes), uploads, EVAL_DONE
    local m=$1 name parts jsonl clog diag s sg logs=() SS SG R
    name="$(grp "$m")"; parts="$OUTD/$name-parts"; jsonl="$OUTD/$name.jsonl"; clog="$OUTD/$name.log"; diag="$OUTD/$name-diag"; R="$(res)"
    SS=("${VALID[@]}"); read -r -a SG <<<"$(signs)"
    for s in "${SS[@]}"; do for sg in "${SG[@]}"; do logs+=("$(partpath "$m" "$s" "$sg")/console.log"); done; done
    if dry; then say "DRY_RUN: $name is synthetic: EVAL_POLICY_CONFIG_USED not checked"
    else vf_st used-config --name "$name" --config "$CKD/$(ckname "$m")/config.json" --te "$TE_COEFF" --logs "${logs[@]}" || fail "$name: EVAL_POLICY_CONFIG_USED"; fi
    if [ "$STAGE" = normal ]; then
        r_st merge-normal --name "$name" --parts "$parts" --seeds "${SS[@]}" --checkpoint-label "checkpoints/$(ckname "$m")" \
            --model-sha256 "${M_WEIGHT[$m]}" --jsonl-out "$jsonl" --diag-out "$diag" || fail "$name: merge"
    else
        r_st merge --name "$name" --parts "$parts" --seeds "${SS[@]}" --checkpoint-label "checkpoints/$(ckname "$m")" \
            --model-sha256 "${M_WEIGHT[$m]}" --jsonl-out "$jsonl" --diag-out "$diag" || fail "$name: merge"
    fi
    for s in "${SS[@]}"; do for sg in "${SG[@]}"; do echo "===== $name seed $s$(sfx "$sg")"; cat "$(partpath "$m" "$s" "$sg")/console.log"; done; done > "$clog"
    r_st lift --name "$name" --jsonl "$jsonl" --diag "$diag" --out "$diag/lift.json" || fail "$name: lift"
    if [ "$STAGE" = normal ]; then
        r_pd closes --name "$name" --jsonl "$jsonl" --diag "$diag" --prereg-script "$ANALYZE" --out "$diag/closes.json" || fail "$name: closes"
    fi
    if dry; then echo "[DRY_RUN] $name: would upload $name.jsonl, $name.log, $name-diag/ (block positions, traces, lift / closes) -> $R/, frames -> eval-videos/"
        date -u +%FT%TZ > "$DONE_DIR/$name"; echo "EVAL_DONE:$name"; return 0; fi
    up "$jsonl" "$R/$name.jsonl" "$name rollout log" || fail "upload $name.jsonl"
    up "$clog" "$R/$name.log" "$name console log" || fail "upload $name.log"
    upload_diag "$diag" "$R/$name-diag" "eval-videos/$name-diag" "$name" || fail "upload of $name-diag"
    date -u +%FT%TZ > "$DONE_DIR/$name"
    echo "EVAL_DONE:$name"; upload_log "EVAL_DONE:$name"
}
upload_seed() {   # seed: after both models ran the seed (both signs), their results go to <RES>/parts/ on HF
                  # (JSONL with the checkpoint path replaced, console log, block positions, traces); a failed upload is a warning
    local s=$1 m name p st sg ck key SG R; R="$(res)"; read -r -a SG <<<"$(signs)"
    st="$WORK/stage-$STAGE-$s"; rm -rf "$st"
    for m in "${MODELS[@]}"; do
        name="$(grp "$m")"; ck="checkpoints/$(ckname "$m")"
        for sg in "${SG[@]}"; do
            part_ok "$(partpath "$m" "$s" "$sg")" "$s" "$sg" || continue
            p="$(partpath "$m" "$s" "$sg")"
            mkdir -p "$st/$name/seed-$s$(sfx "$sg")" || return 0
            r_st sanitize --jsonl "$p/rollout.jsonl" --out "$st/$name/seed-$s$(sfx "$sg")/rollout.jsonl" --checkpoint-label "$ck" \
                --model-sha256 "${M_WEIGHT[$m]}" >/dev/null || { say "WARN: sanitize $name seed $s$(sfx "$sg")"; continue; }
            cp "$p/console.log" "$st/$name/seed-$s$(sfx "$sg")/" && (cd "$p" && find diag \( -name block-positions.json -o -name trace-3step.npz \) -exec cp --parents {} "$st/$name/seed-$s$(sfx "$sg")/" \;)
        done
    done
    if dry; then echo "[DRY_RUN] seed $s: would upload ${MODELS[*]} (rollout.jsonl with the checkpoint path replaced, console.log, block positions, traces) -> $R/parts/<group>/seed-$s<sign>/"; return 0; fi
    if [ -f "$DONE_DIR/uploaded-$STAGE-seed-$s" ]; then say "$STAGE seed $s: already uploaded"; return 0; fi
    if hfpy "$HF_EVAL_REPO" "$st" "$R/parts" "$R seed $s" <<'EOF'; then
import sys, time
from huggingface_hub import HfApi
repo, d, dest, msg = sys.argv[1:]
for attempt in range(1, 4):
    try:
        HfApi().upload_folder(repo_id=repo, repo_type="dataset", folder_path=d, path_in_repo=dest, commit_message=msg); break
    except Exception as e:
        print(f"  attempt {attempt} failed: {e}", flush=True)
        if attempt == 3: raise
        time.sleep(30)
EOF
        date -u +%FT%TZ > "$DONE_DIR/uploaded-$STAGE-seed-$s"; say "$STAGE seed $s uploaded -> $R/parts/"
    else
        say "WARN: $STAGE seed $s upload failed (kept locally; the group upload includes it)"
    fi
}
synth_parts() {   # DRY_RUN: synthetic seed runs for both models, with the real layout and file checks
    if [ "$STAGE" = normal ]; then r_np synth-normal --parts-root "$OUTD" --models "${MODELS[@]}" --seeds "${N_SEEDS[@]}" --eval-sha256 "$EVAL_SHA256" || fail "synthetic runs"
    else r_np synth --parts-root "$OUTD" --models "${MODELS[@]}" --seeds "${H_SEEDS[@]}" --eval-sha256 "$HARD_EVAL_FILE_SHA" \
        --official-sha256 "$EVAL_SHA256" --geometry-sha256 "$HARD_GEOM_FILE_SHA" || fail "synthetic runs"; fi
}
analysis() {   # the stage's starts (and mirror) checks, the analysis, its upload
    local m name RUNS=() AN_RUNS=() ANA R; R="$(res)"
    for m in "${MODELS[@]}"; do
        name="$(grp "$m")"
        RUNS+=("$m=$OUTD/$name.jsonl"); AN_RUNS+=("$m=$OUTD/$name.jsonl:$OUTD/$name-diag")
    done
    ANA="$OUTD/analysis-$STAGE"; rm -rf "$ANA"; mkdir -p "$ANA"
    r_st starts --runs "${RUNS[@]}" --out "$ANA/starts.json" || fail "starts check"
    prereg_check "analysis-$STAGE"
    if [ "$STAGE" = normal ]; then
        r_pd analyze-normal --prereg-script "$ANALYZE" --runs "${AN_RUNS[@]}" --starts "$ANA/starts.json" --out "$ANA" \
            > "$WORK/analysis-$STAGE.out" || { tail -30 "$WORK/analysis-$STAGE.out"; fail "analysis"; }
        sed -n '/^## Runs/,/^## From the trace/p' "$WORK/analysis-$STAGE.out" | head -40
        grep '^SUBMISSION_DECISION' "$WORK/analysis-$STAGE.out" || fail "no submission decision"
    else
        r_st mirror --runs "${RUNS[@]}" --out "$ANA/mirror.json" || fail "mirror check"
        cp "$ANA/starts.json" "$ANA/mirror.json" "$WORK/" || fail "copy checks"
        r_pd analyze-hard --prereg-script "$ANALYZE" --runs "${AN_RUNS[@]}" --starts "$WORK/starts.json" --mirror "$WORK/mirror.json" --out "$ANA" \
            > "$WORK/analysis-$STAGE.out" || { tail -30 "$WORK/analysis-$STAGE.out"; fail "analysis"; }
        cp "$WORK/starts.json" "$WORK/mirror.json" "$ANA/"
        sed -n '1,/^## Gripper yaw/p' "$WORK/analysis-$STAGE.out" | head -60
    fi
    if dry; then echo "[DRY_RUN] would upload $ANA -> $R/ ($(cd "$ANA" && find . -type f | sed 's#^\./##' | sort | paste -sd, -))"
    else hf upload "$HF_EVAL_REPO" "$ANA" "$R" --repo-type dataset --commit-message "$R: analysis" >/dev/null || fail "upload analysis"; fi
}
run_stage() {   # normal | hard
    STAGE=$1
    local R s sg m rc SS SG; R="$(res)"; read -r -a SS <<<"$(seeds)"; read -r -a SG <<<"$(signs)"
    if [ -f "$DONE_DIR/stage-$STAGE" ]; then say "stage $STAGE finished earlier: $(cat "$DONE_DIR/stage-$STAGE")"; echo "STAGE_DONE:$STAGE"; return 0; fi
    if dry; then synth_parts; fi
    for s in "${SS[@]}"; do
        [ -f "$DONE_DIR/invalid-$STAGE-seed-$s" ] && { say "$STAGE seed $s: dropped earlier (no valid start)"; continue; }
        for sg in "${SG[@]}"; do
            for m in "${MODELS[@]}"; do
                [ -f "$DONE_DIR/$(grp "$m")" ] && continue
                if dry && [ "$s" != "${SS[0]}" ]; then part_ok "$(partpath "$m" "$s" "$sg")" "$s" "$sg" || fail "DRY_RUN: synthetic part check"; continue; fi
                run_seed "$m" "$s" "$sg"; rc=$?
                case "$rc" in
                    0) ;;
                    2) for o in "${MODELS[@]}"; do
                           [ "$o" = "$m" ] && continue
                           part_ok "$(partpath "$o" "$s" "$sg")" "$s" "$sg" && fail "$STAGE seed $s: no valid start for $m but a complete run for $o (starts not deterministic)"
                       done
                       date -u +%FT%TZ > "$DONE_DIR/invalid-$STAGE-seed-$s"; echo "INVALID_SEED:$STAGE:$s"; break 2 ;;
                    3) fail "$m: config or weights changed before seed $s" ;;
                    4) fail "green yaw outside 15-25 degrees or with the wrong sign: $m seed $s sign $sg (amendment 2: stop)" ;;
                    *) fail "$(grp "$m") seed $s$(sfx "$sg"): no complete 4-episode result after a technical rerun" ;;
                esac
            done
        done
        [ -f "$DONE_DIR/invalid-$STAGE-seed-$s" ] && continue
        if ! dry || [ "$s" = "${SS[0]}" ]; then upload_seed "$s"; echo "SEED_DONE:$STAGE:$s"; upload_log "SEED_DONE:$STAGE:$s"; fi
        dry && [ "$s" = "${SS[0]}" ] && echo "[DRY_RUN]   ... the same for seeds ${SS[1]}-${SS[-1]} (synthetic parts checked) ..."
    done
    VALID=(); for s in "${SS[@]}"; do [ -f "$DONE_DIR/invalid-$STAGE-seed-$s" ] || VALID+=("$s"); done
    say "$STAGE: ${#VALID[@]} of ${#SS[@]} seeds valid"
    [ "${#VALID[@]}" -ge 1 ] || fail "$STAGE: no valid seed"
    [ "${#VALID[@]}" = "${#SS[@]}" ] || say "$STAGE: seeds without a valid start are left out for both models (amendment 2 rule)"
    for m in "${MODELS[@]}"; do
        if [ -f "$DONE_DIR/$(grp "$m")" ] && ! dry; then say "$(grp "$m") already finished and uploaded: skipped"; echo "EVAL_DONE:$(grp "$m")"; continue; fi
        finish_group "$m"
    done
    analysis
    if [ "$STAGE" = normal ]; then
        { echo "NORMAL_PAIRED complete $(date -u +%FT%TZ)"; grep '^SUBMISSION_DECISION' "$WORK/analysis-$STAGE.out"
          for m in "${MODELS[@]}"; do echo "$m: $R/$(grp "$m").jsonl (weight ${M_WEIGHT[$m]:0:12})"; done
          echo "report: $R/REPORT.md, $R/normal_paired_result.json, $R/closes.csv"; } > "$OUTD/DONE-normal"
        up "$OUTD/DONE-normal" "$R/DONE" "NORMAL_PAIRED: DONE" || fail "upload NORMAL_PAIRED/DONE"
    fi
    date -u +%FT%TZ > "$DONE_DIR/stage-$STAGE"
    echo "STAGE_DONE:$STAGE"; upload_log "STAGE_DONE:$STAGE"
}

# ---------------------------------------------------------------------------------------------- step 6
begin 6 "checks before evaluating"
prereg_check eval
for m in "${MODELS[@]}"; do vf_lr policy-check --name "$m" --dir "$CKD/$(ckname "$m")" --layers 1 --te "$TE_COEFF" || fail "$m: EVAL_POLICY_CONFIG"; done
say "trace on/off check: not repeated. YAW25_HARD/tracecheck.json (amendment 2 run): the same outcomes and starts with and"
say "  without the trace; block trajectories differ, but also between two runs without it (run-to-run variation; amendment 3 §4)."
say "  Both models run with the same trace in both stages."
step_done

# ---------------------------------------------------------------------------------------------- steps 7, 8
n=7
for st in normal hard; do
    if [[ " ${STAGES[*]} " == *" $st "* ]]; then
        begin "$n" "$( [ "$st" = normal ] && echo "NORMAL_PAIRED: official task, seeds ${N_SEEDS[0]}-${N_SEEDS[-1]}, ${MODELS[*]}" \
                                         || echo "YAW25_HARD: seeds ${H_SEEDS[0]}-${H_SEEDS[-1]}, green +1 / -1, ${MODELS[*]}")"
        run_stage "$st"
        step_done
    else
        say "stage $st: not in STAGES (${STAGES[*]})"
    fi
    n=$((n + 1))
done

# ---------------------------------------------------------------------------------------------- step 9
begin 9 "completion marker"
if [[ " ${STAGES[*]} " != *" hard "* ]]; then say "YAW25_HARD not in STAGES: no ALL_DONE"; say "total $(( ($(date +%s) - T_START) / 60 )) min"; exit 0; fi
{
    echo "R68 vs R64-FT5K (amendment 3) complete $(date -u +%FT%TZ)"
    echo "commit $Y25_COMMIT; eval ${HARD_EVAL_FILE_SHA:0:12}, geometry ${HARD_GEOM_FILE_SHA:0:12}"
    for m in "${MODELS[@]}"; do echo "$m: ${M_REPO[$m]} @ ${M_REV[$m]:0:8}, weight ${M_WEIGHT[$m]:0:12}"; done
    cat "$OUTD/DONE-normal" 2>/dev/null || echo "NORMAL_PAIRED: see $RES_N/DONE"
    echo "YAW25_HARD report: $RES_H/REPORT.md, $RES_H/yaw25_hard_result.json, $RES_H/firstclose.csv, $RES_H/figures/"
} > "$OUTD/ALL_DONE"
cat "$OUTD/ALL_DONE"
up "$OUTD/ALL_DONE" "$RES_H/ALL_DONE" "YAW25_HARD: ALL_DONE" || fail "upload ALL_DONE"
echo ALL_DONE
say "total $(( ($(date +%s) - T_START) / 60 )) min"
say "next, locally (not on the VM): overlap of the scenes with each model's training data"
upload_log ALL_DONE
