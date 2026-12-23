#!/usr/bin/env bash
# YAW25_HARD (YAW-FG amendment 2) on one GlowsAI RTX 4090 VM (Isaac Sim 5.1 image, user glows), in one go.
#   Paired mirrored-green evaluation: seeds 532925-532930 x 4 slots = 24 groups; each group runs twice, with the green
#   bridge at +|g| and at -|g| (|g| ~ U(15, 25) degrees), the same positions, lighting and blue / red yaws (+/-25): 48
#   scenes per model. One fresh rollout process per seed, sign and model, --num_envs 4 --eval_rounds 4.
#   Phases (each ends with its groups uploaded, the starts and mirror checks and REPORT.md updated on HF):
#     1  R64-FT5K (control) and R67 (primary), alternating seed by seed (seed 1 +: R64, R67; seed 1 -: R64, R67; ...)
#     2  DG10 (the 10-segment correction model, secondary)
#     3  R65 (descriptive, if there is time: stopping the VM during phase 3 loses only R65)
#   R64-FT5K and R67 are required: a failure stops the run. DG10 and R65 are secondary. A model whose revision or
#   weight sha256 is blank in the table below is never run (NOT_PINNED; required models: the run stops).
# Every evaluation: one action per step (n_action_steps 1, --policy_action_horizon 1), temporal ensembling 0.01,
# 4 envs, 60 s, 60 Hz, --toy_blocks_diagnostics_dir (block positions every 0.25 s, front/wrist JPEG frames) and the
# read-only trace every 3 control steps (trace-3step.npz per episode: hand pose, 7 joints, fingers, gripper command,
# the three blocks' poses).
#
# Code: Cloud's branch experiment/bounded-yaw25-20261222 at the pinned commit 49ffa904 (runner, official eval file,
#   geometry), plus three files from HF e2/yaw25_hard/ copied into the checkout (sha256 pinned):
#   eval/toy_blocks_yaw25_hard_eval.py, eval/toy_blocks_yaw25_hard_geometry.py, scripts/rollout_yaw25_hard.py
#
#   bash ~/run_yaw25_hard.sh                          real run; with HF_TOKEN exported it needs no terminal:
#                                                     setsid nohup bash ~/run_yaw25_hard.sh >~/yaw25_hard.out 2>&1 </dev/null &
#   DRY_RUN=1 bash e2/yaw25_hard/run_yaw25_hard.sh    local: Isaac Sim and uploads are printed, not run; pinned models are
#                                                     downloaded, checked and loaded; the self-tests run; then synthetic seed
#                                                     runs (marked synthetic) go through every later step, analysis included
#
# Steps:  1 user, lock, GPU busy check, log   2 conda check   3 uv, HF token + preflight, pinned branch, .venv-sim
#         4 scripts from HF (sha256), preregistration + amendment 2 on HF (check only), pinned eval files, the three
#           new files into the checkout, self-tests (geometry, wrist reference, launcher with the trace)
#         5 models (pinned revisions, full weight sha256), config 1 / 0.01, EVAL_POLICY_CONFIG load check
#         6 trace check: R64-FT5K seed 532925 green +1 once without the trace; its real run (with the trace) must give
#           the same outcomes, starts and block trajectories, else the run stops (TRACE_CHECK_DIFFERENT)
#         7 phases 1-3: seeds x signs x models; after each seed its results go to YAW25_HARD/parts/ (SEED_DONE);
#           per model EVAL_POLICY_CONFIG_USED, merge, lift, uploads (EVAL_DONE); starts and mirror checks; analysis
#           -> YAW25_HARD/REPORT.md (PHASE_DONE:<n>)
#         8 the completion marker YAW25_HARD/ALL_DONE on HF
# Not on the VM: the overlap of the 48 scenes with each model's training data (private datasets): run
#   yaw25_tools.py overlap locally after the run (sensitivity analysis only).
# Log: $HOME/yaw25_hard.log, uploaded to physical-ai26-toy-blocks/toy-blocks-ella-eval/yaw25_hard.log after every step,
#      seed and group. Markers: STEP_DONE:<n>, SEED_DONE:<seed>, EVAL_DONE:<name>, PHASE_DONE:<n>, ALL_DONE;
#      on failure FAILED:<n> <reason>.
# Resume: run the same command again. Finished groups and seeds are kept; the trace check is not repeated once passed.

DRY_RUN="${DRY_RUN:-0}"
set -o pipefail

# ---------------------------------------------------------------------------------------------- settings
ORG=physical-ai26-toy-blocks
HF_EVAL_REPO=$ORG/toy-blocks-ella-eval
HF_DIR=e2/yaw25_hard                    # this script and its new files on HF
PRE_DIR=e2/yaw-firstgrasp-prereg        # preregistration, amendment 2, analysis script on HF
RES=YAW25_HARD                          # results on HF
REPO_URL=https://github.com/DiracRanma/physical-ai26-course-project.git
Y25_BRANCH=experiment/bounded-yaw25-20261222
Y25_COMMIT=49ffa9043edbd220b551433689c37fd7d1ee2e86
LAUNCHER=scripts/rollout_yaw25_hard.py
EVAL_SHA256=e14a0997c2c786ecbf1511824ad2f3ed17d164f7793d1e38441e28088ddb0813      # official eval (inherited)
declare -A PINNED=([eval/toy_blocks_collection_eval.py]=$EVAL_SHA256
                   [eval/toy_blocks_yaw25_geometry.py]=509b3e6f8d2877af6e68c00ab7293a1ceccf9b463f937e7dfe94a87e7ea0ea47
                   [eval/toy_blocks_yaw_geometry.py]=3ff6eba2c5ae99771d11701e14fa0f459aa2e8d7e316e9ede1d5257bd0df53e1
                   [scripts/rollout_yaw25_runner.py]=5af0445db3f58fb17ab572e5f356866f8bf2f45d6f3c6e9a9b002f38459915eb)
# the three new files: HF path -> place in the checkout, sha256 (pinned at upload)
HARD_EVAL_SHA256=8ce5702057ec6a11a2e9b3b75eb3f6a73ab83b37e24056c8bd9a75dc7fff1035
HARD_GEOM_SHA256=c54fda6c44ef5745061f41ec304c6c329ad0efd214d83b908b43adde9ae28386
HARD_LAUNCHER_SHA256=d51e2e232450085245418bcc679c6740b900105043bd224f0a6bd8cae7fbab0e
declare -A NEWF=([eval/toy_blocks_yaw25_hard_eval.py]=$HARD_EVAL_SHA256 [eval/toy_blocks_yaw25_hard_geometry.py]=$HARD_GEOM_SHA256
                 [scripts/rollout_yaw25_hard.py]=$HARD_LAUNCHER_SHA256)
TE_COEFF=0.01
SEEDS=(532925 532926 532927 532928 532929 532930)
SIGNS=(1 -1)
TRACE_EVERY=3
# sha256 of the files fetched from HF (this script's own sha256 is checked by the command that starts it)
VF_TOOLS_SHA256=40f711b45222220d76d63e99c58df6eca02b27783e20dadb2c720e3c157cb06d    # e2/verify_final, unchanged
Y25_TOOLS_SHA256=06b843f8767e92eafc17fe6e7ec9ace2f66f9329079809015edd987147dbd294    # e2/yaw25_eval (YAW25_EVAL), unchanged
GC_SHA256=21f86cb17bcb6878ae96b7f83fad7ad0e9c1492590ce55027355094bf216ada7           # e2/gripper_common.py, unchanged
HARD_TOOLS_SHA256=00212d83e8593ccecaf380c39bc13e2bd55b63d65cdedeb26f947b0b6037ca98
WREF_SHA256=a1ed1220386ce55a8c306eb3db3d47b20dcd39a5c5b0d1f26733e5aafb61304c
PREREG_SHA256=211c5c311aff55b2c83de021c9bf9a9546e4b53df48a7e2ad46ed90c15012d49      # on HF since 2026-12-21
AMEND_SHA256=503908d67ae2d7bb45f445b9cdc2a6adccd10a6b405f2f3724e640f262f33246                                                      # AMENDMENT-2.md
ANALYZE_SHA256=09762038f6bb3c3ef721e679417381ef5e12b501bc51ab923726d2e9c981c837
# models: label, HF repo, pinned revision, full weight sha256 (blank: not run)
CK_FILES=(config.json model.safetensors policy_preprocessor.json policy_preprocessor_step_3_normalizer_processor.safetensors
          policy_postprocessor.json policy_postprocessor_step_0_unnormalizer_processor.safetensors)
declare -A M_REPO=([R64-FT5K]=$ORG/toy-blocks-act-r64-r59-firstgrasp-regrasp-kd-ft5k-20261220
                   [R67]=$ORG/toy-blocks-act-r67-preclose-dagger-kd2-ft5k-20261223   # Cloud: R67, step 5,000
                   [DG10]=""                                   # Cloud: the 10-segment correction model, step 5,000 (in preparation)
                   [R65]=$ORG/toy-blocks-act-r65-yaw25-kd2-ft5k-20261222)
declare -A M_REV=([R64-FT5K]=e89fc313bc87b6adc239668cb7e29969c54186c4 [R67]=c30f98615a065457c3a91fffd340d8c83a2ae387 [DG10]=""
                  [R65]=2b3183a26175dfb7ae5e99cb0ac6dcc055457699)
declare -A M_WEIGHT=([R64-FT5K]=58130242ffed352b3878de13608534fb1e01c1d959ff2730a0e91ff2ae8e075e [R67]=165ba9824da6a38ac49be329f837953da68a5e445d0cb93f875d4e6f420fc61b [DG10]=""
                     [R65]=3103c632ee599ccabe3d43955f3053ed3c2e29bf8ce89313e0cecb8eb39b3abc)
REQUIRED=(R64-FT5K R67)                 # the primary comparison; every other model is secondary and never stops the run
PHASES=("R64-FT5K R67" "DG10" "R65")
read -r -a REQ_MODELS <<<"${MODELS:-R64-FT5K R67 DG10 R65}"
for m in "${REQ_MODELS[@]}"; do [ -n "${M_REV[$m]+x}" ] || { echo "FAILED:0 model $m has no row in the model table"; exit 1; }; done
is_req() { [[ " ${REQUIRED[*]} " == *" $1 "* ]]; }
for r in "${REQUIRED[@]}"; do [[ " ${REQ_MODELS[*]} " == *" $r "* ]] || { echo "FAILED:0 MODELS must include $r"; exit 1; }; done
pinned() { [ -n "${M_REPO[$1]}" ] && [[ "${M_REV[$1]}" =~ ^[0-9a-f]{40}$ ]] && [[ "${M_WEIGHT[$1]}" =~ ^[0-9a-f]{64}$ ]]; }
ACTIVE=()                                # models still in the run
SKIPPED=()
SYNTH=()                                 # DRY_RUN only: unpinned models replaced by synthetic runs to test the pipeline
ckname() { echo "Y25H-$1-TE001"; }
grp() { echo "Y25H-$1-hard-48"; }
tag() { [ "$1" = 1 ] && echo p || echo n; }
SEED_TIMEOUT=1800                        # one 4-episode process (YAW25_EVAL: 3.5-13 min)

dry() { [ "$DRY_RUN" = 1 ]; }
if dry; then
    REPO_DIR="$(git -C "$(dirname "$(readlink -f "$0")")" rev-parse --show-toplevel)"
    LOG="${Y25H_LOG:-$HOME/yaw25_hard_dryrun.log}"
    ROOT="${Y25H_DRY_ROOT:-$HOME/yaw25-hard-dryrun}"
    OUTD="$ROOT/outputs"
else
    REPO_DIR="$HOME/physical-ai26-course-project"
    LOG="$HOME/yaw25_hard.log"
    ROOT="$HOME/yaw25_hard"
    OUTD="$REPO_DIR/outputs/yaw25_hard"
fi
CKD="$ROOT/checkpoints"; dry || CKD="$REPO_DIR/checkpoints"
WORK="$(mktemp -d -t yaw25_hard.XXXXXX)"
DONE_DIR="$ROOT/done"
STEP=0
T_START=$(date +%s)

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
h_st() { (cd "$WORK" && python3 -I "$H_TOOLS" "$@"); }        # standard library only
h_lr() { (cd "$WORK" && "$PY" -I "$H_TOOLS" "$@"); }          # numpy, torch (self-tests)
h_hub() { (cd "$WORK" && iso uv run --quiet --no-project --isolated --python 3.11 --with huggingface_hub python -I "$H_TOOLS" "$@"); }
h_np() { (cd "$WORK" && iso uv run --quiet --no-project --isolated --python 3.11 --with numpy python -I "$H_TOOLS" "$@"); }
h_pd() { (cd "$WORK" && iso uv run --quiet --no-project --isolated --python 3.11 --with pandas --with numpy --with matplotlib python -I "$H_TOOLS" "$@"); }
upload_log() {
    dry && return 0
    [ -n "${HF_TOKEN:-}" ] || { say "log upload skipped: no HF token yet"; return 0; }
    sleep 2
    if hf upload "$HF_EVAL_REPO" "$LOG" yaw25_hard.log --repo-type dataset --commit-message "yaw25_hard log: $1" \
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
is_active() { [[ " ${ACTIVE[*]} " == *" $1 "* ]]; }
is_synth() { [[ " ${SYNTH[*]} " == *" $1 "* ]]; }
skip_model() {   # model reason: a secondary model leaves the run; the primary comparison is not affected
    local x n=()
    for x in "${ACTIVE[@]}"; do [ "$x" = "$1" ] || n+=("$x"); done
    ACTIVE=("${n[@]}"); SKIPPED+=("$1: $2")
    echo "SECONDARY_SKIPPED:$1 $2"; say "$1 is secondary: left out from here on (the primary comparison is not affected)"
    upload_log "SECONDARY_SKIPPED:$1"
}
mfail() { is_req "$1" && fail "$1: $2"; skip_model "$1" "$2"; }
wait_gpu_free() {
    local i
    for i in $(seq 1 36); do [ -z "$(gpu_busy)" ] && return 0; sleep 5; done
    gpu_busy; fail "GPU still busy 3 min after the last rollout (listed above; nothing was killed)"
}

# ---------------------------------------------------------------------------------------------- step 1
STEP=1
if ! dry && [ "$(whoami)" != glows ]; then echo "FAILED:1 whoami=$(whoami): run this only on the GlowsAI VM (user glows)"; exit 1; fi
mkdir -p "$ROOT" || { echo "FAILED:1 mkdir $ROOT"; exit 1; }
exec 9>"$ROOT/.lock"
flock -n 9 || { echo "FAILED:1 another run_yaw25_hard.sh is already running (lock $ROOT/.lock)"; exit 1; }
exec > >(tee -a "$LOG") 2>&1
begin 1 "user, lock, GPU busy check, log"
say "DRY_RUN=$DRY_RUN user=$(whoami) host=$(hostname) MODELS=${REQ_MODELS[*]} log=$LOG repo=$REPO_DIR root=$ROOT"
BUSY="$(gpu_busy)"
if [ -n "$BUSY" ]; then
    echo "$BUSY"; echo "GPU_BUSY: the processes above are running. Nothing was killed."
    if dry; then say "DRY_RUN: would stop here (continuing)"; else fail "GPU busy (see list above)"; fi
else
    say "GPU free"
fi
# The model table: blank revision or sha256 = not run.
for m in "${REQ_MODELS[@]}"; do
    if pinned "$m"; then say "model $m: ${M_REPO[$m]} @ ${M_REV[$m]:0:8}, weight ${M_WEIGHT[$m]:0:12}"; continue; fi
    echo "NOT_PINNED:$m repository, revision or weight sha256 blank in the model table"
    if dry; then SYNTH+=("$m"); say "DRY_RUN: $m is replaced by synthetic runs (pipeline test only)"
    elif is_req "$m"; then fail "$m is required but not pinned: fill in M_REPO, M_REV and M_WEIGHT, re-upload, rerun"
    else SKIPPED+=("$m: not pinned"); say "$m: not pinned, not run (secondary)"; fi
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
        read -r -s -p "HF token (write access to $ORG, not shown): " HF_TOKEN </dev/tty; echo
        [ -n "${HF_TOKEN:-}" ] || fail "no HF token"
    fi
    export HF_TOKEN
    say "HF token: set (${#HF_TOKEN} characters, not printed)"
fi
MARGS=(); for m in "${REQ_MODELS[@]}"; do pinned "$m" && MARGS+=("${M_REPO[$m]}" "${M_REV[$m]}" "$(is_req "$m" && echo required || echo secondary)"); done
hfpy "$HF_EVAL_REPO" "$HF_DIR" "$PRE_DIR" "$DRY_RUN" "${MARGS[@]}" <<'EOF'
import sys
from huggingface_hub import HfApi
eval_repo, hf_dir, pre_dir, dry, *models = sys.argv[1:]
api = HfApi()
who = api.whoami()
role = (who.get("auth") or {}).get("accessToken", {}).get("role")
print(f"  token user={who['name']} role={role}")
if dry != "1" and role not in ("write", "fineGrained"):
    sys.exit(f"token role {role}: uploads need a write token")
files = set(api.list_repo_files(eval_repo, repo_type="dataset"))
need = [f"{hf_dir}/{f}" for f in ("run_yaw25_hard.sh", "yaw25_hard_tools.py", "wrist_reference.py", "toy_blocks_yaw25_hard_eval.py",
                                  "toy_blocks_yaw25_hard_geometry.py", "rollout_yaw25_hard.py")] + \
       [f"{pre_dir}/{f}" for f in ("PREREGISTRATION.md", "AMENDMENT-2.md", "analyze_yaw_firstgrasp.py")] + \
       ["e2/verify_final/verify_final_tools.py", "e2/yaw25_eval/yaw25_tools.py", "e2/gripper_common.py"]
miss = [f for f in need if f not in files]
print(f"  read {eval_repo}: {len(files)} files; missing scripts: {miss}")
done = sorted(f for f in files if f.startswith("YAW25_HARD/"))
print(f"  YAW25_HARD/ on HF: {len(done)} files")
for repo, rev, role in zip(models[::3], models[1::3], models[2::3]):
    try:
        api.model_info(repo, revision=rev); print(f"  read {repo} @ {rev[:8]} ({role})")
    except Exception as e:
        if role == "required":
            raise
        print(f"  WARN: {repo} @ {rev[:8]} ({role}) not readable: {type(e).__name__}; step 5 will leave it out")
sys.exit(2 if miss else 0)
EOF
rc=$?
Y_LOCAL=0
case $rc in
    0) ;;
    2) if dry; then Y_LOCAL=1; say "DRY_RUN: not all scripts on HF yet; using the local copies"; else fail "scripts or amendment missing on HF $HF_EVAL_REPO"; fi ;;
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
begin 4 "scripts from HF, preregistration + amendment 2 on HF, pinned eval files, new files, self-tests"
mkdir -p "$ROOT/prereg" "$DONE_DIR" "$OUTD" "$CKD" || fail "mkdir"
DL="$WORK/dl"; mkdir -p "$DL"
FETCH=("$HF_DIR/yaw25_hard_tools.py" "$HF_DIR/wrist_reference.py" "$HF_DIR/toy_blocks_yaw25_hard_eval.py" "$HF_DIR/toy_blocks_yaw25_hard_geometry.py"
       "$HF_DIR/rollout_yaw25_hard.py" e2/yaw25_eval/yaw25_tools.py e2/gripper_common.py e2/verify_final/verify_final_tools.py
       "$PRE_DIR/PREREGISTRATION.md" "$PRE_DIR/AMENDMENT-2.md" "$PRE_DIR/analyze_yaw_firstgrasp.py")
if [ "$Y_LOCAL" = 1 ]; then
    for f in "${FETCH[@]}"; do mkdir -p "$DL/$(dirname "$f")" && cp "$REPO_DIR/$f" "$DL/$f" || fail "copy $f"; done
else
    hf download "$HF_EVAL_REPO" "${FETCH[@]}" --repo-type dataset --local-dir "$DL" >/dev/null || fail "hf download of scripts"
fi
H_TOOLS="$ROOT/yaw25_hard_tools.py"; VF_TOOLS="$ROOT/verify_final_tools.py"
PREREG="$ROOT/prereg/PREREGISTRATION.md"; AMEND="$ROOT/prereg/AMENDMENT-2.md"
# The analysis script finds gripper_common.py in its parent directory: prereg/ -> $ROOT (the YAW25_EVAL step 8 fix).
ANALYZE="$ROOT/prereg/analyze_yaw_firstgrasp.py"
cp "$DL/$HF_DIR/yaw25_hard_tools.py" "$H_TOOLS" && cp "$DL/$HF_DIR/wrist_reference.py" "$ROOT/" \
    && cp "$DL/e2/yaw25_eval/yaw25_tools.py" "$ROOT/" && cp "$DL/e2/gripper_common.py" "$ROOT/" \
    && cp "$DL/e2/verify_final/verify_final_tools.py" "$VF_TOOLS" && cp "$DL/$PRE_DIR/PREREGISTRATION.md" "$PREREG" \
    && cp "$DL/$PRE_DIR/AMENDMENT-2.md" "$AMEND" && cp "$DL/$PRE_DIR/analyze_yaw_firstgrasp.py" "$ANALYZE" || fail "copy tools"
check_sha "$H_TOOLS" "$HARD_TOOLS_SHA256" "$HF_DIR/yaw25_hard_tools.py"
check_sha "$ROOT/wrist_reference.py" "$WREF_SHA256" "$HF_DIR/wrist_reference.py"
check_sha "$ROOT/yaw25_tools.py" "$Y25_TOOLS_SHA256" "e2/yaw25_eval/yaw25_tools.py"
check_sha "$ROOT/gripper_common.py" "$GC_SHA256" "e2/gripper_common.py"
check_sha "$VF_TOOLS" "$VF_TOOLS_SHA256" "e2/verify_final/verify_final_tools.py"
check_sha "$PREREG" "$PREREG_SHA256" "$PRE_DIR/PREREGISTRATION.md"
check_sha "$AMEND" "$AMEND_SHA256" "$PRE_DIR/AMENDMENT-2.md"
check_sha "$ANALYZE" "$ANALYZE_SHA256" "$PRE_DIR/analyze_yaw_firstgrasp.py"
python3 -I -m py_compile "$H_TOOLS" "$ROOT/yaw25_tools.py" "$VF_TOOLS" || fail "syntax error in the tools"
(cd "$ROOT/prereg" && python3 -I -c 'import sys; sys.path.insert(0, ".."); import gripper_common') || fail "gripper_common.py not importable next to prereg/"
prereg_check() {   # tag: the preregistration and amendment 2 must be on HF, byte-identical (never uploaded from here)
    if dry && [ "$Y_LOCAL" = 1 ]; then say "DRY_RUN: preregistration check skipped (amendment 2 not on HF yet)"; return 0; fi
    h_hub prereg-check --repo "$HF_EVAL_REPO" --tmp "$WORK/prereg-$1" \
        --files "$PRE_DIR/PREREGISTRATION.md=$PREREG" "$PRE_DIR/AMENDMENT-2.md=$AMEND" || fail "preregistration or amendment 2 missing on HF or changed: not evaluating"
}
prereg_check setup
PIN="$WORK/pin"; mkdir -p "$PIN/eval" "$PIN/scripts"
for f in "${!PINNED[@]}"; do
    if dry; then git -C "$REPO_DIR" show "$Y25_COMMIT:$f" > "$PIN/$f" || fail "git show $f"; else cp "$REPO_DIR/$f" "$PIN/$f" || fail "missing $f"; fi
    check_sha "$PIN/$f" "${PINNED[$f]}" "$f @ ${Y25_COMMIT:0:8}"
done
for f in "${!NEWF[@]}"; do
    cp "$DL/$HF_DIR/$(basename "$f")" "$PIN/$f" || fail "copy $f"
    check_sha "$PIN/$f" "${NEWF[$f]}" "$HF_DIR/$(basename "$f") -> $f"
    if dry; then echo "[DRY_RUN] would copy $HF_DIR/$(basename "$f") to the checkout as $f"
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
h_lr selftest --launcher "$PIN/$LAUNCHER" --geometry "$PIN/eval/toy_blocks_yaw_geometry.py" "$PIN/eval/toy_blocks_yaw25_geometry.py" \
    "$PIN/eval/toy_blocks_yaw25_hard_geometry.py" --geometry-dir "$PIN/eval" --hard-eval "$PIN/eval/toy_blocks_yaw25_hard_eval.py" || fail "self-test"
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
for m in "${REQ_MODELS[@]}"; do
    if is_synth "$m"; then ACTIVE+=("$m"); say "  $m: DRY_RUN synthetic (not downloaded)"; continue; fi
    pinned "$m" || continue
    ACTIVE+=("$m")
    load_model "$m" || mfail "$m" "$WHY"
done
say "models in the run: ${ACTIVE[*]}"
step_done

# ---------------------------------------------------------------------------------------------- evaluation helpers
rollout_once() {   # model seed sign part_dir_rel [trace_every] -> 0 if a per-episode JSONL was written to part/rollout.jsonl
    local m=$1 seed=$2 sign=$3 rel=$4 te=${5:-$TRACE_EVERY} ck rc src clog="$REPO_DIR/$4/console.log" cmd
    ck="$(ckname "$m")"
    cmd=(python "$LAUNCHER" --green_sign "$sign" --trace_every "$te" --policy_type lerobot-act --policy_checkpoint_path "checkpoints/$ck"
         --policy_action_horizon 1 --seed "$seed" --num_envs 4 --eval_rounds 4 --episode_length_s 60 --step_hz 60
         --toy_blocks_diagnostics_dir "$rel/diag" --headless --enable_cameras --device cuda)
    if dry; then printf '[DRY_RUN] would run (cwd repo): timeout -k 30 %s' "$SEED_TIMEOUT"; printf ' %q' "${cmd[@]}"; echo " 2>&1 | tee $rel/console.log"; return 0; fi
    wait_gpu_free
    mkdir -p "$REPO_DIR/$rel"
    { h_st show-config --name "$m seed $seed sign $sign" --dir "$CKD/$ck" --model-sha256 "${M_WEIGHT[$m]}"; } 2>&1 | tee "$clog" || return 3
    say "running: ${cmd[*]}"
    (cd "$REPO_DIR" && timeout -k 30 "$SEED_TIMEOUT" "${cmd[@]}") 2>&1 | tee -a "$clog"
    rc=${PIPESTATUS[0]}; say "rollout exit code $rc ($m, seed $seed, green sign $sign)"
    src="$(grep -o 'per-episode log written to [^;]*' "$clog" | tail -1 | sed 's/per-episode log written to //')"
    [ -n "$src" ] && [ -f "$REPO_DIR/$src" ] || { say "no per-episode JSONL in $clog"; return 1; }
    cp "$REPO_DIR/$src" "$REPO_DIR/$rel/rollout.jsonl"
    grep 'Final success rate' "$clog" | tail -1
}
part_ok() {   # part seed sign trace_every
    [ -f "$1/rollout.jsonl" ] && h_st check-run "$1/rollout.jsonl" --seed "$2" --sign "$3" --trace-every "$4" --eval-sha256 "$HARD_EVAL_FILE_SHA" \
        --official-sha256 "$EVAL_SHA256" --geometry-sha256 "$HARD_GEOM_FILE_SHA" >/dev/null \
        && [ "$(find "$1/diag" -name block-positions.json 2>/dev/null | wc -l)" = 4 ] \
        && { [ "$4" = 0 ] || [ "$(find "$1/diag" -name trace-3step.npz 2>/dev/null | wc -l)" = 4 ]; }
}
partdir() { echo "outputs/yaw25_hard/$(grp "$1")-parts/seed-$2-$(tag "$3")"; }
run_seed() {   # model seed sign: one process, one technical rerun if incomplete
               # 0 complete, 1 incomplete after the rerun, 2 no valid start, 3 config or weights changed, 4 green out of range
    local m=$1 s=$2 sg=$3 rel p try rc
    rel="$(partdir "$m" "$s" "$sg")"; p="$REPO_DIR/$rel"
    if dry; then
        rollout_once "$m" "$s" "$sg" "$rel"
        part_ok "$OUTD/$(grp "$m")-parts/seed-$s-$(tag "$sg")" "$s" "$sg" "$TRACE_EVERY" || { say "DRY_RUN: synthetic part $m seed $s sign $sg failed check-run"; return 1; }
        return 0
    fi
    if part_ok "$p" "$s" "$sg" "$TRACE_EVERY"; then say "$(grp "$m") seed $s sign $sg: already complete"; return 0; fi
    for try in 1 2; do
        if [ -e "$p" ]; then mv "$p" "$p.prev-$(date +%H%M%S)"; say "TECHNICAL_RERUN $(grp "$m") seed $s sign $sg: incomplete output moved aside"; fi
        rollout_once "$m" "$s" "$sg" "$rel"; rc=$?
        [ "$rc" = 3 ] && { say "$m seed $s: config or weights changed before the rollout"; return 3; }
        if grep -q 'Reset green yaw' "$p/console.log" 2>/dev/null; then say "GREEN_OUT_OF_RANGE $m seed $s sign $sg (see $rel/console.log)"; return 4; fi
        [ "$rc" = 0 ] && part_ok "$p" "$s" "$sg" "$TRACE_EVERY" && return 0
        if grep -q 'No collision-free yaw found' "$p/console.log" 2>/dev/null; then
            say "INVALID_START $m seed $s sign $sg: the reset found no valid start (not a policy failure)"; return 2
        fi
        [ "$try" = 2 ] && { say "$m seed $s sign $sg: no complete 4-episode result after a technical rerun (see $rel/console.log)"; return 1; }
        say "TECHNICAL_RERUN $m seed $s sign $sg: first attempt incomplete; retrying once"
    done
}
finish_group() {   # model seeds... -> used-config, merge, lift, uploads, EVAL_DONE; 1 if a secondary model failed
    local m=$1 name parts jsonl clog diag s sg logs=(); shift
    name="$(grp "$m")"; parts="$OUTD/$name-parts"; jsonl="$OUTD/$name.jsonl"; clog="$OUTD/$name.log"; diag="$OUTD/$name-diag"
    for s in "$@"; do for sg in "${SIGNS[@]}"; do logs+=("$parts/seed-$s-$(tag "$sg")/console.log"); done; done
    if is_synth "$m"; then say "DRY_RUN: $name is synthetic: EVAL_POLICY_CONFIG_USED not checked"
    else vf_st used-config --name "$name" --config "$CKD/$(ckname "$m")/config.json" --te "$TE_COEFF" --logs "${logs[@]}" || { mfail "$m" "$name: EVAL_POLICY_CONFIG_USED"; return 1; }; fi
    h_st merge --name "$name" --parts "$parts" --seeds "$@" --checkpoint-label "checkpoints/$(ckname "$m")" \
        --model-sha256 "${M_WEIGHT[$m]:-synthetic}" --jsonl-out "$jsonl" --diag-out "$diag" || { mfail "$m" "$name: merge"; return 1; }
    for s in "$@"; do for sg in "${SIGNS[@]}"; do echo "===== $name seed $s green sign $sg"; cat "$parts/seed-$s-$(tag "$sg")/console.log"; done; done > "$clog"
    h_st lift --name "$name" --jsonl "$jsonl" --diag "$diag" --out "$diag/lift.json" || { mfail "$m" "$name: lift"; return 1; }
    if dry; then echo "[DRY_RUN] $name: would upload $name.jsonl, $name.log, $name-diag/ (block positions, traces, lift.json) -> $RES/, frames -> eval-videos/"
        date -u +%FT%TZ > "$DONE_DIR/$name"; echo "EVAL_DONE:$name"; return 0; fi
    up "$jsonl" "$RES/$name.jsonl" "$name rollout log" || { mfail "$m" "upload $name.jsonl"; return 1; }
    up "$clog" "$RES/$name.log" "$name console log" || { mfail "$m" "upload $name.log"; return 1; }
    hfpy "$HF_EVAL_REPO" "$diag" "$RES/$name-diag" "eval-videos/$name-diag" "$name" <<'EOF' || { mfail "$m" "upload of $name-diag"; return 1; }
import sys, time
from pathlib import Path
from huggingface_hub import HfApi
repo, d, dest, vdest, name = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
api = HfApi()
for pats, to, msg in ((["episode-*/block-positions.json", "episode-*/trace-3step.npz", "lift.json"], dest, "block positions, traces, lift table"),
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
    date -u +%FT%TZ > "$DONE_DIR/$name"
    echo "EVAL_DONE:$name"; upload_log "EVAL_DONE:$name"
}
upload_seed() {   # seed models...: after the models ran both signs of the seed, their results go to $RES/parts/ on HF
                  # (JSONL with the checkpoint path replaced, console log, block positions, traces); a failed upload is a warning
    local s=$1 m name p st sg ck done_list=() key; shift
    st="$WORK/stage-$s"; rm -rf "$st"
    for m in "$@"; do
        is_active "$m" || continue
        name="$(grp "$m")"; ck="checkpoints/$(ckname "$m")"
        local all=1
        for sg in "${SIGNS[@]}"; do
            p="$OUTD/$name-parts/seed-$s-$(tag "$sg")"
            part_ok "$p" "$s" "$sg" "$TRACE_EVERY" || { all=0; continue; }
            mkdir -p "$st/$name/seed-$s-$(tag "$sg")" || return 0
            h_st sanitize --jsonl "$p/rollout.jsonl" --out "$st/$name/seed-$s-$(tag "$sg")/rollout.jsonl" --checkpoint-label "$ck" \
                --model-sha256 "${M_WEIGHT[$m]:-synthetic}" >/dev/null || { say "WARN: sanitize $name seed $s sign $sg"; all=0; continue; }
            cp "$p/console.log" "$st/$name/seed-$s-$(tag "$sg")/" && (cd "$p" && find diag \( -name block-positions.json -o -name trace-3step.npz \) -exec cp --parents {} "$st/$name/seed-$s-$(tag "$sg")/" \;)
        done
        [ "$all" = 1 ] && done_list+=("$m")
    done
    key="${done_list[*]}"
    if dry; then echo "[DRY_RUN] seed $s: would upload $key (rollout.jsonl with the checkpoint path replaced, console.log, block positions, traces) -> $RES/parts/<group>/seed-$s-<p|n>/"; return 0; fi
    if [ -f "$DONE_DIR/uploaded-seed-$s" ] && grep -qxF "$key" "$DONE_DIR/uploaded-seed-$s"; then say "seed $s: already uploaded ($key)"; return 0; fi
    [ "${#done_list[@]}" -ge 1 ] || return 0
    if hfpy "$HF_EVAL_REPO" "$st" "$RES/parts" "seed $s: $key" <<'EOF'; then
import sys, time
from huggingface_hub import HfApi
repo, d, dest, msg = sys.argv[1:]
for attempt in range(1, 4):
    try:
        HfApi().upload_folder(repo_id=repo, repo_type="dataset", folder_path=d, path_in_repo=dest,
                              commit_message=f"YAW25_HARD {msg}"); break
    except Exception as e:
        print(f"  attempt {attempt} failed: {e}", flush=True)
        if attempt == 3: raise
        time.sleep(30)
EOF
        echo "$key" >> "$DONE_DIR/uploaded-seed-$s"; say "seed $s uploaded: $key -> $RES/parts/"
    else
        say "WARN: seed $s upload failed (kept locally; the group upload includes it)"
    fi
}
synth_parts() {   # DRY_RUN: synthetic seed runs for the given models, with the real layout and file checks
    h_np synth --parts-root "$OUTD" --models "$@" --seeds "${SEEDS[@]}" --eval-sha256 "$HARD_EVAL_FILE_SHA" \
        --official-sha256 "$EVAL_SHA256" --geometry-sha256 "$HARD_GEOM_FILE_SHA" || fail "synthetic runs"
}
analysis() {   # phase: starts + mirror over every finished model, then the amendment 2 analysis and its upload
    local ph=$1 m name RUNS=() AN_RUNS=()
    for m in "${REQ_MODELS[@]}"; do
        name="$(grp "$m")"
        [ -f "$DONE_DIR/$name" ] && [ -f "$OUTD/$name.jsonl" ] || continue
        RUNS+=("$m=$OUTD/$name.jsonl"); AN_RUNS+=("$m=$OUTD/$name.jsonl:$OUTD/$name-diag")
    done
    say "analysis after phase $ph: ${RUNS[*]%%=*}"
    h_st starts --runs "${RUNS[@]}" --out "$OUTD/starts.json" || fail "starts check"
    h_st mirror --runs "${RUNS[@]}" --out "$OUTD/mirror.json" || fail "mirror check"
    prereg_check "analysis-$ph"
    ANA="$OUTD/analysis"; rm -rf "$ANA"
    h_pd analyze --prereg-script "$ANALYZE" --runs "${AN_RUNS[@]}" --starts "$OUTD/starts.json" --mirror "$OUTD/mirror.json" --out "$ANA" \
        > "$WORK/analysis-$ph.out" || { tail -30 "$WORK/analysis-$ph.out"; fail "analysis"; }
    sed -n '1,/^## Gripper yaw/p' "$WORK/analysis-$ph.out" | head -60
    cp "$OUTD/starts.json" "$OUTD/mirror.json" "$ANA/"
    if dry; then echo "[DRY_RUN] would upload $ANA -> $RES/ (REPORT.md, yaw25_hard_result.json, firstclose.csv, starts.json, mirror.json, figures/)"
    else hf upload "$HF_EVAL_REPO" "$ANA" "$RES" --repo-type dataset --commit-message "YAW25_HARD: analysis after phase $ph" >/dev/null || fail "upload analysis"; fi
    date -u +%FT%TZ > "$DONE_DIR/phase-$ph"
    echo "PHASE_DONE:$ph"; upload_log "PHASE_DONE:$ph"
}

# ---------------------------------------------------------------------------------------------- step 6
begin 6 "trace check: R64-FT5K seed ${SEEDS[0]} green +1, without and with the trace"
prereg_check eval
for m in "${ACTIVE[@]}"; do is_synth "$m" || vf_lr policy-check --name "$(grp "$m")" --dir "$CKD/$(ckname "$m")" --layers 1 --te "$TE_COEFF" || mfail "$m" "EVAL_POLICY_CONFIG"; done
TC_OFF="outputs/yaw25_hard/tracecheck/seed-${SEEDS[0]}-p-trace-off"
TC_ON="$(partdir R64-FT5K "${SEEDS[0]}" 1)"
TCJ="$OUTD/tracecheck.json"
if [ -f "$DONE_DIR/tracecheck-passed" ]; then say "trace check passed earlier: $(cat "$DONE_DIR/tracecheck-passed")"
elif dry; then
    rollout_once R64-FT5K "${SEEDS[0]}" 1 "$TC_OFF" 0
    echo "[DRY_RUN] then the real run of R64-FT5K seed ${SEEDS[0]} green +1 (with the trace), then:"
    echo "[DRY_RUN]   yaw25_hard_tools.py trace-check --off $TC_OFF --on $TC_ON (same outcomes, starts, block trajectories <= 0.1 mm)"
    echo "[DRY_RUN]   if different: a second run without the trace, trace-check off vs off-2 (is it run-to-run variation?), upload, stop"
    say "DRY_RUN: testing trace-check on synthetic runs (a copy without traces must pass; a 1 mm change must fail)"
    synth_parts R64-FT5K
    SON="$OUTD/$(grp R64-FT5K)-parts/seed-${SEEDS[0]}-p"; SOFF="$WORK/tc-off"; rm -rf "$SOFF"; cp -r "$SON" "$SOFF"
    find "$SOFF" -name trace-3step.npz -delete
    h_st trace-check --off "$SOFF" --on "$SON" --out "$WORK/tc.json" || fail "DRY_RUN: trace-check on identical runs"
    python3 -I - "$SOFF/diag/episode-02/block-positions.json" <<'EOF2'
import json, sys
p = sys.argv[1]; d = json.load(open(p)); d["samples"][10]["box_frame_m"]["green_block"][0] += 0.001; json.dump(d, open(p, "w"))
EOF2
    if h_st trace-check --off "$SOFF" --on "$SON" --out "$WORK/tc.json" --append; then fail "DRY_RUN: trace-check missed a 1 mm difference"; fi
    say "DRY_RUN: trace-check passes identical runs and catches a 1 mm difference"
else
    for try in 1 2; do
        rm -rf "${REPO_DIR:?}/$TC_OFF"
        rollout_once R64-FT5K "${SEEDS[0]}" 1 "$TC_OFF" 0 && part_ok "$REPO_DIR/$TC_OFF" "${SEEDS[0]}" 1 0 && break
        [ "$try" = 2 ] && fail "trace check: the run without the trace did not complete"
    done
    run_seed R64-FT5K "${SEEDS[0]}" 1 || fail "trace check: the run with the trace did not complete"
    if h_st trace-check --off "$REPO_DIR/$TC_OFF" --on "$REPO_DIR/$TC_ON" --off-label "trace off" --on-label "trace on" --out "$TCJ"; then
        echo "TRACE_CHECK_IDENTICAL"; date -u +%FT%TZ > "$DONE_DIR/tracecheck-passed"
        up "$TCJ" "$RES/tracecheck.json" "trace check: identical" || say "WARN: tracecheck.json upload failed"
    else
        echo "TRACE_CHECK_DIFFERENT: running once more without the trace, to see whether two runs without it also differ"
        rollout_once R64-FT5K "${SEEDS[0]}" 1 "$TC_OFF-2" 0
        h_st trace-check --off "$REPO_DIR/$TC_OFF" --on "$REPO_DIR/$TC_OFF-2" --off-label "trace off" --on-label "trace off, run 2" --out "$TCJ" --append
        up "$TCJ" "$RES/tracecheck.json" "trace check: different" || true
        fail "TRACE_CHECK_DIFFERENT: with and without the trace differ (tracecheck.json on HF); not evaluating"
    fi
fi
step_done

# ---------------------------------------------------------------------------------------------- step 7
begin 7 "phases: ${PHASES[*]} (seeds ${SEEDS[0]}-${SEEDS[-1]}, signs +1 -1)"
ph=0
for phase in "${PHASES[@]}"; do
    ph=$((ph + 1))
    read -r -a PM <<<"$phase"
    RUN_PM=(); for m in "${PM[@]}"; do is_active "$m" && RUN_PM+=("$m"); done
    if [ "${#RUN_PM[@]}" = 0 ]; then say "phase $ph ($phase): no model to run"; continue; fi
    say "----- phase $ph: ${RUN_PM[*]}"
    if dry; then synth_parts "${RUN_PM[@]}"; fi
    for s in "${SEEDS[@]}"; do
        [ -f "$DONE_DIR/invalid-seed-$s" ] && { say "seed $s: dropped earlier (no valid start)"; continue; }
        for sg in "${SIGNS[@]}"; do
            for m in "${RUN_PM[@]}"; do
                is_active "$m" || continue
                [ -f "$DONE_DIR/$(grp "$m")" ] && continue
                [ -f "$DONE_DIR/missing-$m-seed-$s" ] && continue
                if dry && [ "$s" != "${SEEDS[0]}" ]; then
                    part_ok "$OUTD/$(grp "$m")-parts/seed-$s-$(tag "$sg")" "$s" "$sg" "$TRACE_EVERY" || fail "DRY_RUN: synthetic part check"
                    continue
                fi
                run_seed "$m" "$s" "$sg"; rc=$?
                case "$rc" in
                    0) ;;
                    2) if is_req "$m"; then
                           for o in "${REQUIRED[@]}"; do
                               [ "$o" = "$m" ] && continue
                               part_ok "$REPO_DIR/$(partdir "$o" "$s" "$sg")" "$s" "$sg" "$TRACE_EVERY" && fail "seed $s: no valid start for $m but a complete run for $o (starts not deterministic)"
                           done
                           date -u +%FT%TZ > "$DONE_DIR/invalid-seed-$s"; echo "INVALID_SEED:$s"; break 2
                       fi
                       date -u +%FT%TZ > "$DONE_DIR/missing-$m-seed-$s"; echo "SECONDARY_SEED_MISSING:$m $s no valid start" ;;
                    3) mfail "$m" "config or weights changed before seed $s" ;;
                    4) fail "green yaw outside 15-25 degrees or with the wrong sign: $m seed $s sign $sg (amendment 2: stop)" ;;
                    *) is_req "$m" && fail "$(grp "$m") seed $s sign $sg: no complete 4-episode result after a technical rerun"
                       date -u +%FT%TZ > "$DONE_DIR/missing-$m-seed-$s"; echo "SECONDARY_SEED_MISSING:$m $s incomplete after a technical rerun" ;;
                esac
            done
        done
        [ -f "$DONE_DIR/invalid-seed-$s" ] && continue
        if ! dry || [ "$s" = "${SEEDS[0]}" ]; then upload_seed "$s" "${RUN_PM[@]}"; echo "SEED_DONE:$s"; upload_log "SEED_DONE:$s"; fi
        dry && [ "$s" = "${SEEDS[0]}" ] && echo "[DRY_RUN]   ... the same for seeds ${SEEDS[1]}-${SEEDS[-1]} (synthetic parts checked with check-run) ..."
    done
    VALID=(); for s in "${SEEDS[@]}"; do [ -f "$DONE_DIR/invalid-seed-$s" ] || VALID+=("$s"); done
    say "${#VALID[@]} of ${#SEEDS[@]} seeds valid; $(( 8 * ${#VALID[@]} )) scenes"
    [ "${#VALID[@]}" -ge 1 ] || fail "no valid seed"
    for m in "${RUN_PM[@]}"; do
        if [ -f "$DONE_DIR/$(grp "$m")" ]; then say "$(grp "$m") already finished and uploaded: skipped"; echo "EVAL_DONE:$(grp "$m")"; continue; fi
        is_active "$m" || continue
        MS=(); for s in "${VALID[@]}"; do [ -f "$DONE_DIR/missing-$m-seed-$s" ] || MS+=("$s"); done
        if [ "${#MS[@]}" = 0 ]; then mfail "$m" "no complete seed"; continue; fi
        [ "${#MS[@]}" = "${#VALID[@]}" ] || say "$(grp "$m"): ${#MS[@]} of ${#VALID[@]} valid seeds (secondary)"
        finish_group "$m" "${MS[@]}" || true
    done
    analysis "$ph"
done
step_done

# ---------------------------------------------------------------------------------------------- step 8
begin 8 "completion marker"
{
    echo "YAW25_HARD complete $(date -u +%FT%TZ)"
    echo "commit $Y25_COMMIT; new files: eval ${HARD_EVAL_FILE_SHA:0:12}, geometry ${HARD_GEOM_FILE_SHA:0:12}; valid seeds: ${VALID[*]}"
    for m in "${REQ_MODELS[@]}"; do
        n=0; for s in "${VALID[@]}"; do [ -f "$DONE_DIR/missing-$m-seed-$s" ] || n=$((n + 1)); done
        if [ -f "$DONE_DIR/$(grp "$m")" ]; then echo "$m: $(( 8 * n )) scenes, $RES/$(grp "$m").jsonl$(is_synth "$m" && echo ' (DRY_RUN synthetic)')"; else echo "$m: not run"; fi
    done
    for x in "${SKIPPED[@]}"; do echo "skipped: $x"; done
    echo "trace check: $(cat "$DONE_DIR/tracecheck-passed" 2>/dev/null || echo 'DRY_RUN: not run') ($RES/tracecheck.json)"
    echo "report: $RES/REPORT.md, $RES/yaw25_hard_result.json, $RES/firstclose.csv, $RES/figures/"
} > "$OUTD/ALL_DONE"
cat "$OUTD/ALL_DONE"
up "$OUTD/ALL_DONE" "$RES/ALL_DONE" "YAW25_HARD: ALL_DONE" || fail "upload ALL_DONE"
echo ALL_DONE
say "total $(( ($(date +%s) - T_START) / 60 )) min"
say "next, locally (not on the VM): yaw25_tools.py overlap of the 48 scenes with each model's training data"
upload_log ALL_DONE
