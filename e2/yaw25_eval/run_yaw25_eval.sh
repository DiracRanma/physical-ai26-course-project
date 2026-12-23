#!/usr/bin/env bash
# YAW25_EVAL (YAW-FG amendment 1) on one GlowsAI RTX 4090 VM (Isaac Sim 5.1 image, user glows), in one go.
#   Paired +/-25-degree yaw evaluation: R64-FT5K (control), R65 (primary) and R66 (secondary) on the same 48 scenes,
#   seeds 532913-532924, one fresh rollout process per seed and model, --num_envs 4 --eval_rounds 4 (one round of 4
#   slots), seed-major order (seed 1: R64-FT5K, R65, R66; seed 2: ...), so an interruption leaves complete pairs.
#   R64-FT5K and R65 are required: any failure of theirs stops the run. R66 is secondary: if it cannot be downloaded
#   or loaded, or a seed of it fails after its technical rerun, that is logged (SECONDARY_SKIPPED / SECONDARY_SEED_MISSING)
#   and the run goes on; the primary comparison does not depend on it.
# Every evaluation: one action per step (n_action_steps 1, --policy_action_horizon 1), temporal ensembling 0.01,
# 4 envs, 60 s, 60 Hz, --toy_blocks_diagnostics_dir (block positions every 0.25 s, front/wrist JPEG frames; this
# runner records no video).
#
# Code: Cloud's branch experiment/bounded-yaw25-20261222 at the pinned commit 49ffa904, used as is:
#   scripts/rollout_yaw25.py (launcher) -> scripts/rollout_yaw25_runner.py (has --toy_blocks_diagnostics_dir)
#   eval/toy_blocks_yaw25_eval.py (sha256 44e85b8d...), the official eval file it inherits (e14a0997...)
# The branch's package env config and expert state machine differ from Cloud's two-view branch; the eval files define
# their own scene and reset, so neither is used by this evaluation.
#
#   bash ~/run_yaw25_eval.sh                          real run; with HF_TOKEN exported it needs no terminal, so it can
#                                                     run in the background:
#                                                     setsid nohup bash ~/run_yaw25_eval.sh >~/yaw25_eval.out 2>&1 </dev/null &
#   DRY_RUN=1 bash e2/yaw25_eval/run_yaw25_eval.sh    local: Isaac Sim and uploads are printed, not run; models are
#                                                     downloaded, checked and loaded; the launcher is self-tested
#
# Steps:  1 user, lock, GPU busy check, log   2 conda check   3 uv, HF token + preflight, pinned branch, .venv-sim
#         4 scripts from HF (sha256), preregistration + amendment on HF (check only), pinned eval files, launcher
#           self-test, geometry test
#         5 models (pinned revisions, full weight sha256), config 1 / 0.01, EVAL_POLICY_CONFIG load check
#         6 48 scenes: 12 seeds x MODELS; after each seed its results go to YAW25_EVAL/parts/ on HF (SEED_DONE:<seed>);
#           then per model EVAL_POLICY_CONFIG_USED, merge, lift table, uploads (EVAL_DONE:<name>)
#         7 starts check, pairwise (positions, lighting, measured yaw)
#         8 amendment analysis -> YAW25_EVAL/REPORT.md, then the completion marker YAW25_EVAL/ALL_DONE on HF
# Not on the VM: the overlap of the 48 scenes with the training demos needs Cloud's private datasets; run
#   yaw25_tools.py overlap locally after the run (sensitivity analysis only).
# Log: $HOME/yaw25_eval.log, uploaded to physical-ai26-toy-blocks/toy-blocks-ella-eval/yaw25_eval.log after every step,
#      seed and group. Markers: STEP_DONE:<n>, SEED_DONE:<seed>, EVAL_DONE:<name>, ALL_DONE; on failure FAILED:<n> <reason>.
# Resume: run the same command again. Finished groups are skipped, finished seeds are kept.

DRY_RUN="${DRY_RUN:-0}"
set -o pipefail

# ---------------------------------------------------------------------------------------------- settings
ORG=physical-ai26-toy-blocks
HF_EVAL_REPO=$ORG/toy-blocks-ella-eval
HF_DIR=e2/yaw25_eval                    # this script and its tools on HF
PRE_DIR=e2/yaw-firstgrasp-prereg        # preregistration, amendment, analysis script on HF
RES=YAW25_EVAL                          # results on HF
REPO_URL=https://github.com/DiracRanma/physical-ai26-course-project.git
Y25_BRANCH=experiment/bounded-yaw25-20261222
Y25_COMMIT=49ffa9043edbd220b551433689c37fd7d1ee2e86
LAUNCHER=scripts/rollout_yaw25.py
EVAL_SHA256=e14a0997c2c786ecbf1511824ad2f3ed17d164f7793d1e38441e28088ddb0813      # official eval (inherited)
Y25_EVAL_SHA256=44e85b8d5c986b9cee8195e222b1bb5cd53be2bac4af1b897706843b67406838
declare -A PINNED=([eval/toy_blocks_yaw25_eval.py]=$Y25_EVAL_SHA256
                   [eval/toy_blocks_collection_eval.py]=$EVAL_SHA256
                   [eval/toy_blocks_yaw25_geometry.py]=509b3e6f8d2877af6e68c00ab7293a1ceccf9b463f937e7dfe94a87e7ea0ea47
                   [eval/toy_blocks_yaw_geometry.py]=3ff6eba2c5ae99771d11701e14fa0f459aa2e8d7e316e9ede1d5257bd0df53e1
                   [scripts/rollout_yaw25.py]=ab5af02e6290f0e0ed33cec674612ca636a4ffe83756357e6d2882851e39aeb5
                   [scripts/rollout_yaw25_runner.py]=5af0445db3f58fb17ab572e5f356866f8bf2f45d6f3c6e9a9b002f38459915eb)
TE_COEFF=0.01
SEEDS=(532913 532914 532915 532916 532917 532918 532919 532920 532921 532922 532923 532924)
# sha256 of the files fetched from HF (this script's own sha256 is checked by the command that starts it)
VF_TOOLS_SHA256=40f711b45222220d76d63e99c58df6eca02b27783e20dadb2c720e3c157cb06d    # e2/verify_final, unchanged
Y25_TOOLS_SHA256=06b843f8767e92eafc17fe6e7ec9ace2f66f9329079809015edd987147dbd294      # pinned at upload
PREREG_SHA256=211c5c311aff55b2c83de021c9bf9a9546e4b53df48a7e2ad46ed90c15012d49      # on HF since 2026-12-21
AMEND_SHA256=98cbbab0a34866b5b89d9f25ecef9cd31eb2f04ac6a4aae8c0cacace506c36a3          # pinned at upload
ANALYZE_SHA256=09762038f6bb3c3ef721e679417381ef5e12b501bc51ab923726d2e9c981c837
ANALYSIS_ORDER=(R64-FT5K R65 R66)        # every model with a finished group goes into the starts check and analysis
# models: label, HF repo, pinned revision, full weight sha256
CK_FILES=(config.json model.safetensors policy_preprocessor.json policy_preprocessor_step_3_normalizer_processor.safetensors
          policy_postprocessor.json policy_postprocessor_step_0_unnormalizer_processor.safetensors)
declare -A M_LABEL=([R64-FT5K]=R64-FT5K [R65]=R65 [R66]=R66)
declare -A M_REPO=([R64-FT5K]=$ORG/toy-blocks-act-r64-r59-firstgrasp-regrasp-kd-ft5k-20261220
                   [R65]=$ORG/toy-blocks-act-r65-yaw25-kd2-ft5k-20261222
                   [R66]=$ORG/toy-blocks-act-r66-yaw25-midrange12-kd2-ft5k-20261222)
declare -A M_REV=([R64-FT5K]=e89fc313bc87b6adc239668cb7e29969c54186c4 [R65]=2b3183a26175dfb7ae5e99cb0ac6dcc055457699
                  [R66]=f0d4125449460c79e64c54eedcdaaf2af25cd679)
declare -A M_WEIGHT=([R64-FT5K]=58130242ffed352b3878de13608534fb1e01c1d959ff2730a0e91ff2ae8e075e
                     [R65]=3103c632ee599ccabe3d43955f3053ed3c2e29bf8ce89313e0cecb8eb39b3abc
                     [R66]=54a0f1e8b934e15a69d10ec6572f355ac165bce059a3999ff1231344886e58c6)
REQUIRED=(R64-FT5K R65)                  # the primary comparison; every other model is secondary and never stops the run
read -r -a REQ_MODELS <<<"${MODELS:-R64-FT5K R65 R66}"
for m in "${REQ_MODELS[@]}"; do [ -n "${M_REPO[$m]:-}" ] || { echo "FAILED:0 model $m has no row in the model table"; exit 1; }; done
is_req() { [[ " ${REQUIRED[*]} " == *" $1 "* ]]; }
MODELS=("${REQUIRED[@]}")                # required models first, then the secondary ones in the given order
for r in "${REQUIRED[@]}"; do [[ " ${REQ_MODELS[*]} " == *" $r "* ]] || { echo "FAILED:0 MODELS must include $r"; exit 1; }; done
for m in "${REQ_MODELS[@]}"; do is_req "$m" || [[ " ${MODELS[*]} " == *" $m "* ]] || MODELS+=("$m"); done
ACTIVE=()                                # models still in the run (a secondary model leaves it when it fails)
SKIPPED=()
ckname() { echo "Y25-$1-TE001"; }
grp() { echo "Y25-$1-yaw25-48"; }
SEED_TIMEOUT=1800                        # one 4-episode process (VERIFY_FINAL fixed scenes: 3.5-7 min)

dry() { [ "$DRY_RUN" = 1 ]; }
if dry; then
    REPO_DIR="$(git -C "$(dirname "$(readlink -f "$0")")" rev-parse --show-toplevel)"
    LOG="${Y25_LOG:-$HOME/yaw25_eval_dryrun.log}"
    ROOT="${Y25_DRY_ROOT:-$HOME/yaw25-eval-dryrun}"       # kept between dry runs (model downloads)
    OUTD="$ROOT/outputs"
else
    REPO_DIR="$HOME/physical-ai26-course-project"
    LOG="$HOME/yaw25_eval.log"
    ROOT="$HOME/yaw25_eval"
    OUTD="$REPO_DIR/outputs/yaw25_eval"
fi
CKD="$ROOT/checkpoints"; dry || CKD="$REPO_DIR/checkpoints"
WORK="$(mktemp -d -t yaw25_eval.XXXXXX)"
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
y_st() { (cd "$WORK" && python3 -I "$Y_TOOLS" "$@"); }
y_hub() { (cd "$WORK" && iso uv run --quiet --no-project --isolated --python 3.11 --with huggingface_hub python -I "$Y_TOOLS" "$@"); }
y_pd() { (cd "$WORK" && iso uv run --quiet --no-project --isolated --python 3.11 --with pandas --with numpy python -I "$Y_TOOLS" "$@"); }
upload_log() {
    dry && return 0
    [ -n "${HF_TOKEN:-}" ] || { say "log upload skipped: no HF token yet"; return 0; }
    sleep 2
    if hf upload "$HF_EVAL_REPO" "$LOG" yaw25_eval.log --repo-type dataset --commit-message "yaw25_eval log: $1" \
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
gpu_busy() {
    local b=""
    if command -v nvidia-smi >/dev/null; then
        b+="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | grep -v '^\s*$')"
    fi
    b+="$(pgrep -af 'rollout|isaac|kit/python|omni\.kit|lerobot_train' 2>/dev/null | grep -v -E "^($$|$BASHPID) " | grep -v pgrep)"
    printf '%s' "$b"
}
is_active() { [[ " ${ACTIVE[*]} " == *" $1 "* ]]; }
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
flock -n 9 || { echo "FAILED:1 another run_yaw25_eval.sh is already running (lock $ROOT/.lock)"; exit 1; }
exec > >(tee -a "$LOG") 2>&1
begin 1 "user, lock, GPU busy check, log"
say "DRY_RUN=$DRY_RUN user=$(whoami) host=$(hostname) MODELS=${MODELS[*]} log=$LOG repo=$REPO_DIR root=$ROOT"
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
say "disk: ${FREE_GB} GB free (needs about 10: models 0.2 GB each, JPEG frames, caches)"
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
MARGS=(); for m in "${MODELS[@]}"; do MARGS+=("${M_REPO[$m]}" "${M_REV[$m]}" "$(is_req "$m" && echo required || echo secondary)"); done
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
need = [f"{hf_dir}/{f}" for f in ("run_yaw25_eval.sh", "yaw25_tools.py")] + \
       [f"{pre_dir}/{f}" for f in ("PREREGISTRATION.md", "AMENDMENT-1.md", "analyze_yaw_firstgrasp.py")] + \
       ["e2/verify_final/verify_final_tools.py"]
miss = [f for f in need if f not in files]
print(f"  read {eval_repo}: {len(files)} files; missing scripts: {miss}")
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
    git -C "$REPO_DIR" fetch --quiet origin "$Y25_BRANCH" || fail "git fetch"
    git -C "$REPO_DIR" cat-file -e "$Y25_COMMIT^{commit}" || fail "pinned commit ${Y25_COMMIT:0:12} not fetched"
    say "origin/$Y25_BRANCH = $(git -C "$REPO_DIR" rev-parse --short "origin/$Y25_BRANCH") (pinned ${Y25_COMMIT:0:7})"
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
begin 4 "scripts from HF, preregistration + amendment on HF, pinned eval files, launcher self-test"
mkdir -p "$ROOT" "$DONE_DIR" "$OUTD" "$CKD" || fail "mkdir"
DL="$WORK/dl"; mkdir -p "$DL"
FETCH=("$HF_DIR/yaw25_tools.py" "$PRE_DIR/PREREGISTRATION.md" "$PRE_DIR/AMENDMENT-1.md" "$PRE_DIR/analyze_yaw_firstgrasp.py"
       e2/verify_final/verify_final_tools.py)
if [ "$Y_LOCAL" = 1 ]; then
    for f in "${FETCH[@]}"; do mkdir -p "$DL/$(dirname "$f")" && cp "$REPO_DIR/$f" "$DL/$f" || fail "copy $f"; done
else
    hf download "$HF_EVAL_REPO" "${FETCH[@]}" --repo-type dataset --local-dir "$DL" >/dev/null || fail "hf download of scripts"
fi
Y_TOOLS="$ROOT/yaw25_tools.py"; VF_TOOLS="$ROOT/verify_final_tools.py"
PREREG="$ROOT/PREREGISTRATION.md"; AMEND="$ROOT/AMENDMENT-1.md"; ANALYZE="$ROOT/analyze_yaw_firstgrasp.py"
cp "$DL/$HF_DIR/yaw25_tools.py" "$Y_TOOLS" && cp "$DL/e2/verify_final/verify_final_tools.py" "$VF_TOOLS" \
    && cp "$DL/$PRE_DIR/PREREGISTRATION.md" "$PREREG" && cp "$DL/$PRE_DIR/AMENDMENT-1.md" "$AMEND" \
    && cp "$DL/$PRE_DIR/analyze_yaw_firstgrasp.py" "$ANALYZE" || fail "copy tools"
check_sha "$Y_TOOLS" "$Y25_TOOLS_SHA256" "$HF_DIR/yaw25_tools.py"
check_sha "$VF_TOOLS" "$VF_TOOLS_SHA256" "e2/verify_final/verify_final_tools.py"
check_sha "$PREREG" "$PREREG_SHA256" "$PRE_DIR/PREREGISTRATION.md"
check_sha "$AMEND" "$AMEND_SHA256" "$PRE_DIR/AMENDMENT-1.md"
check_sha "$ANALYZE" "$ANALYZE_SHA256" "$PRE_DIR/analyze_yaw_firstgrasp.py"
python3 -I -m py_compile "$Y_TOOLS" "$VF_TOOLS" || fail "syntax error in the tools"
prereg_check() {   # tag: the preregistration and the amendment must be on HF, byte-identical (never uploaded from here)
    if dry && [ "$Y_LOCAL" = 1 ]; then say "DRY_RUN: preregistration check skipped (amendment not on HF yet)"; return 0; fi
    y_hub prereg-check --repo "$HF_EVAL_REPO" --tmp "$WORK/prereg-$1" \
        --files "$PRE_DIR/PREREGISTRATION.md=$PREREG" "$PRE_DIR/AMENDMENT-1.md=$AMEND" || fail "preregistration or amendment missing on HF or changed: not evaluating"
}
prereg_check setup
PIN="$WORK/pin"; mkdir -p "$PIN/eval" "$PIN/scripts"
for f in "${!PINNED[@]}"; do
    if dry; then git -C "$REPO_DIR" show "$Y25_COMMIT:$f" > "$PIN/$f" || fail "git show $f"; else cp "$REPO_DIR/$f" "$PIN/$f" || fail "missing $f"; fi
    check_sha "$PIN/$f" "${PINNED[$f]}" "$f @ ${Y25_COMMIT:0:8}"
done
for flag in --task --policy_type --policy_checkpoint_path --policy_action_horizon --seed --num_envs --eval_rounds --episode_length_s --toy_blocks_diagnostics_dir --step_hz; do
    grep -q -- "\"$flag\"" "$PIN/scripts/rollout_yaw25_runner.py" || fail "rollout_yaw25_runner.py has no $flag"
done
grep -q 'block-positions.json' "$PIN/scripts/rollout_yaw25_runner.py" || fail "the runner does not write block-positions.json"
grep -q 'env_cfg.seed = args_cli.seed' "$PIN/scripts/rollout_yaw25_runner.py" || fail "the runner does not seed the environment from --seed"
y_st selftest-launcher --launcher "$PIN/$LAUNCHER" --geometry "$PIN/eval/toy_blocks_yaw_geometry.py" "$PIN/eval/toy_blocks_yaw25_geometry.py" \
    || fail "launcher self-test"
GT="$WORK/geomtest"; mkdir -p "$GT/eval" "$GT/scripts/diagnostics"
cp "$PIN"/eval/toy_blocks_yaw_geometry.py "$PIN"/eval/toy_blocks_yaw25_geometry.py "$GT/eval/" || fail "geometry test"
git -C "$REPO_DIR" show "$Y25_COMMIT:scripts/diagnostics/test_yaw25_geometry.py" > "$GT/scripts/diagnostics/test_yaw25_geometry.py" || fail "geometry test"
(cd "$GT/scripts/diagnostics" && python3 -I test_yaw25_geometry.py 2>&1 | tail -1) || fail "geometry test"
step_done

# ---------------------------------------------------------------------------------------------- step 5
begin 5 "models ${MODELS[*]} (pinned, sha256), config n_action_steps 1 / TE $TE_COEFF, load check"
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
    vf_lr policy-check --name "${M_LABEL[$m]} (load check)" --dir "$dest" --layers 1 --te "$TE_COEFF" || { WHY="EVAL_POLICY_CONFIG"; return 1; }
}
for m in "${MODELS[@]}"; do
    ACTIVE+=("$m")
    load_model "$m" || mfail "$m" "$WHY"
done
say "models in the run: ${ACTIVE[*]}"
step_done

# ---------------------------------------------------------------------------------------------- evaluation helpers
rollout_once() {   # model seed part_dir_rel -> 0 if a per-episode JSONL was written to part/rollout.jsonl
    local m=$1 seed=$2 rel=$3 ck rc src clog="$REPO_DIR/$3/console.log" cmd
    ck="$(ckname "$m")"
    cmd=(python "$LAUNCHER" --policy_type lerobot-act --policy_checkpoint_path "checkpoints/$ck" --policy_action_horizon 1
         --seed "$seed" --num_envs 4 --eval_rounds 4 --episode_length_s 60 --step_hz 60
         --toy_blocks_diagnostics_dir "$rel/diag" --headless --enable_cameras --device cuda)
    if dry; then printf '[DRY_RUN] would run (cwd repo): timeout -k 30 %s' "$SEED_TIMEOUT"; printf ' %q' "${cmd[@]}"; echo " 2>&1 | tee $rel/console.log"; return 0; fi
    wait_gpu_free
    mkdir -p "$REPO_DIR/$rel"
    { y_st show-config --name "${M_LABEL[$m]} seed $seed" --dir "$CKD/$ck" --model-sha256 "${M_WEIGHT[$m]}"; } 2>&1 | tee "$clog" || return 3
    say "running: ${cmd[*]}"
    (cd "$REPO_DIR" && timeout -k 30 "$SEED_TIMEOUT" "${cmd[@]}") 2>&1 | tee -a "$clog"
    rc=${PIPESTATUS[0]}; say "rollout exit code $rc (${M_LABEL[$m]}, seed $seed)"
    src="$(grep -o 'per-episode log written to [^;]*' "$clog" | tail -1 | sed 's/per-episode log written to //')"
    [ -n "$src" ] && [ -f "$REPO_DIR/$src" ] || { say "no per-episode JSONL in $clog"; return 1; }
    cp "$REPO_DIR/$src" "$REPO_DIR/$rel/rollout.jsonl"
    grep 'Final success rate' "$clog" | tail -1
}
seed_ok() {   # part seed
    [ -f "$1/rollout.jsonl" ] && y_st check-run "$1/rollout.jsonl" --seed "$2" --eval-sha256 "$Y25_EVAL_SHA256" --official-sha256 "$EVAL_SHA256" >/dev/null \
        && [ "$(find "$1/diag" -name block-positions.json 2>/dev/null | wc -l)" = 4 ]
}
run_seed() {   # model seed: one process, one technical rerun if incomplete
               # 0 complete, 1 incomplete after the rerun, 2 no valid start, 3 config or weights changed
    local m=$1 s=$2 name rel p try rc
    name="$(grp "$m")"; rel="outputs/yaw25_eval/$name-parts/seed-$s"; p="$REPO_DIR/$rel"
    if dry; then rollout_once "$m" "$s" "$rel"; return 0; fi
    if seed_ok "$p" "$s"; then say "$name seed $s: already complete"; return 0; fi
    for try in 1 2; do
        if [ -e "$p" ]; then mv "$p" "$p.prev-$(date +%H%M%S)"; say "TECHNICAL_RERUN $name seed $s: incomplete output moved aside"; fi
        rollout_once "$m" "$s" "$rel"; rc=$?
        [ "$rc" = 3 ] && { say "$name seed $s: config or weights changed before the rollout"; return 3; }
        [ "$rc" = 0 ] && seed_ok "$p" "$s" && return 0
        if grep -q 'No collision-free yaw found' "$p/console.log" 2>/dev/null; then
            say "INVALID_START $name seed $s: the reset found no valid start (not a policy failure)"; return 2
        fi
        [ "$try" = 2 ] && { say "$name seed $s: no complete 4-episode result after a technical rerun (see $rel/console.log)"; return 1; }
        say "TECHNICAL_RERUN $name seed $s: first attempt incomplete; retrying once"
    done
}
finish_group() {   # model seeds... -> used-config, merge, lift table, uploads, EVAL_DONE; 1 if a secondary model failed
    local m=$1 name parts jsonl clog diag s logs=(); shift
    name="$(grp "$m")"; parts="$OUTD/$name-parts"; jsonl="$OUTD/$name.jsonl"; clog="$OUTD/$name.log"; diag="$OUTD/$name-diag"
    if dry; then echo "[DRY_RUN] $name: would check EVAL_POLICY_CONFIG_USED in the $# console logs, merge, lift table, upload -> $RES/, eval-videos/"; return 0; fi
    for s in "$@"; do logs+=("$parts/seed-$s/console.log"); done
    vf_st used-config --name "$name" --config "$CKD/$(ckname "$m")/config.json" --te "$TE_COEFF" --logs "${logs[@]}" || { mfail "$m" "$name: EVAL_POLICY_CONFIG_USED"; return 1; }
    y_st merge --name "$name" --parts "$parts" --seeds "$@" --checkpoint-label "checkpoints/$(ckname "$m")" \
        --model-sha256 "${M_WEIGHT[$m]}" --jsonl-out "$jsonl" --diag-out "$diag" || { mfail "$m" "$name: merge"; return 1; }
    for s in "$@"; do echo "===== $name seed $s"; cat "$parts/seed-$s/console.log"; done > "$clog"
    y_st lift --name "$name" --jsonl "$jsonl" --diag "$diag" --out "$diag/lift.json" || { mfail "$m" "$name: lift table"; return 1; }
    hf upload "$HF_EVAL_REPO" "$jsonl" "$RES/$name.jsonl" --repo-type dataset --commit-message "$name rollout log" >/dev/null || { mfail "$m" "upload $name.jsonl"; return 1; }
    hf upload "$HF_EVAL_REPO" "$clog" "$RES/$name.log" --repo-type dataset --commit-message "$name console log" >/dev/null || { mfail "$m" "upload $name.log"; return 1; }
    hfpy "$HF_EVAL_REPO" "$diag" "$RES/$name-diag" "eval-videos/$name-diag" "$name" <<'EOF' || { mfail "$m" "upload of $name-diag"; return 1; }
import sys, time
from pathlib import Path
from huggingface_hub import HfApi
repo, d, dest, vdest, name = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
api = HfApi()
for pats, to, msg in ((["episode-*/block-positions.json", "lift.json"], dest, "block positions, lift table"),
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

upload_seed() {   # seed: after every model ran it, its results go to $RES/parts/ on HF (JSONL with the checkpoint path
                  # replaced, console log, block positions); a failed upload is a warning (the group upload has everything)
    local s=$1 m name p st done_list=() ck
    st="$WORK/stage-$s"; rm -rf "$st"
    for m in "${MODELS[@]}"; do
        name="$(grp "$m")"; p="$OUTD/$name-parts/seed-$s"; ck="checkpoints/$(ckname "$m")"
        if dry; then is_active "$m" && done_list+=("$m"); continue; fi
        seed_ok "$p" "$s" || continue
        mkdir -p "$st/$name/seed-$s" || return 0
        y_st sanitize --jsonl "$p/rollout.jsonl" --out "$st/$name/seed-$s/rollout.jsonl" --checkpoint-label "$ck" \
            --model-sha256 "${M_WEIGHT[$m]}" >/dev/null || { say "WARN: sanitize $name seed $s"; continue; }
        cp "$p/console.log" "$st/$name/seed-$s/" && (cd "$p" && find diag -name block-positions.json -exec cp --parents {} "$st/$name/seed-$s/" \;)
        done_list+=("$m")
    done
    if dry; then echo "[DRY_RUN] seed $s: would upload ${done_list[*]} (rollout.jsonl with the checkpoint path replaced, console.log, block positions) -> $RES/parts/<group>/seed-$s/"; return 0; fi
    if [ -f "$DONE_DIR/uploaded-seed-$s" ] && [ "$(cat "$DONE_DIR/uploaded-seed-$s")" = "${done_list[*]}" ]; then
        say "seed $s: already uploaded (${done_list[*]})"; return 0
    fi
    [ "${#done_list[@]}" -ge 1 ] || return 0
    if hfpy "$HF_EVAL_REPO" "$st" "$RES/parts" "seed $s: ${done_list[*]}" <<'EOF'; then
import sys, time
from huggingface_hub import HfApi
repo, d, dest, msg = sys.argv[1:]
for attempt in range(1, 4):
    try:
        HfApi().upload_folder(repo_id=repo, repo_type="dataset", folder_path=d, path_in_repo=dest,
                              commit_message=f"YAW25_EVAL {msg}"); break
    except Exception as e:
        print(f"  attempt {attempt} failed: {e}", flush=True)
        if attempt == 3: raise
        time.sleep(30)
EOF
        echo "${done_list[*]}" > "$DONE_DIR/uploaded-seed-$s"; say "seed $s uploaded: ${done_list[*]} -> $RES/parts/"
    else
        say "WARN: seed $s upload failed (kept locally; the group upload at the end includes it)"
    fi
}

# ---------------------------------------------------------------------------------------------- step 6
begin 6 "48 scenes: ${#SEEDS[@]} seeds x ${ACTIVE[*]} (${SEEDS[0]}-${SEEDS[-1]}, seed-major)"
prereg_check eval
for m in "${ACTIVE[@]}"; do vf_lr policy-check --name "$(grp "$m")" --dir "$CKD/$(ckname "$m")" --layers 1 --te "$TE_COEFF" || mfail "$m" "EVAL_POLICY_CONFIG"; done
# A seed whose reset finds no valid start for a required model is dropped for every model (AMENDMENT-1.md): the starts
# are drawn at the first reset, before the policy acts, so the same seed fails the same way for every model. The
# run stops if one required model has a valid start and the other has none. A secondary model's missing seed only
# removes that seed from its own comparisons.
seed_missing() { date -u +%FT%TZ > "$DONE_DIR/missing-$1-seed-$2"; echo "SECONDARY_SEED_MISSING:$1 $2 $3"; say "$1 seed $2: $3 (secondary; recorded, not rerun)"; }
for s in "${SEEDS[@]}"; do
    [ -f "$DONE_DIR/invalid-seed-$s" ] && { say "seed $s: dropped earlier (no valid start)"; continue; }
    for m in "${ACTIVE[@]}"; do
        is_active "$m" || continue
        [ -f "$DONE_DIR/$(grp "$m")" ] && continue
        [ -f "$DONE_DIR/missing-$m-seed-$s" ] && { say "$m seed $s: missing earlier (secondary)"; continue; }
        if dry && [ "$s" != "${SEEDS[0]}" ]; then continue; fi
        run_seed "$m" "$s"; rc=$?
        case "$rc" in
            0) ;;
            2) if is_req "$m"; then
                   for o in "${REQUIRED[@]}"; do
                       [ "$o" = "$m" ] && continue
                       seed_ok "$OUTD/$(grp "$o")-parts/seed-$s" "$s" && fail "seed $s: no valid start for $m but a complete run for $o (starts not deterministic)"
                   done
                   date -u +%FT%TZ > "$DONE_DIR/invalid-seed-$s"; echo "INVALID_SEED:$s"; break
               fi
               seed_missing "$m" "$s" "no valid start for this model only" ;;
            3) mfail "$m" "config or weights changed before seed $s" ;;
            *) is_req "$m" && fail "$(grp "$m") seed $s: no complete 4-episode result after a technical rerun"
               seed_missing "$m" "$s" "no complete result after a technical rerun" ;;
        esac
    done
    if [ ! -f "$DONE_DIR/invalid-seed-$s" ] && { ! dry || [ "$s" = "${SEEDS[0]}" ]; }; then
        upload_seed "$s"; echo "SEED_DONE:$s"; upload_log "SEED_DONE:$s"
    fi
    dry && [ "$s" = "${SEEDS[0]}" ] && echo "[DRY_RUN]   ... the same for seeds ${SEEDS[1]}-${SEEDS[-1]} ..."
done
VALID=(); for s in "${SEEDS[@]}"; do [ -f "$DONE_DIR/invalid-seed-$s" ] || VALID+=("$s"); done
say "${#VALID[@]} of ${#SEEDS[@]} seeds valid; $(( 4 * ${#VALID[@]} )) scenes"
[ "${#VALID[@]}" -ge 1 ] || fail "no valid seed"
for m in "${MODELS[@]}"; do
    if [ -f "$DONE_DIR/$(grp "$m")" ]; then say "$(grp "$m") already finished and uploaded: skipped"; echo "EVAL_DONE:$(grp "$m")"; continue; fi
    is_active "$m" || continue
    MS=(); for s in "${VALID[@]}"; do [ -f "$DONE_DIR/missing-$m-seed-$s" ] || MS+=("$s"); done
    if [ "${#MS[@]}" = 0 ]; then mfail "$m" "no complete seed"; continue; fi
    [ "${#MS[@]}" = "${#VALID[@]}" ] || say "$(grp "$m"): ${#MS[@]} of ${#VALID[@]} valid seeds (secondary)"
    finish_group "$m" "${MS[@]}" || true
done
step_done

# ---------------------------------------------------------------------------------------------- step 7
begin 7 "starts, pairwise (positions, lighting, measured yaw)"
RUNS=(); AN_RUNS=(); IN_ANALYSIS=()
for m in "${ANALYSIS_ORDER[@]}"; do
    [[ " ${MODELS[*]} " == *" $m "* ]] || continue
    name="$(grp "$m")"
    if dry; then is_active "$m" && RUNS+=("${M_LABEL[$m]}=<$name.jsonl>") && IN_ANALYSIS+=("$m"); continue; fi
    [ -f "$DONE_DIR/$name" ] && [ -f "$OUTD/$name.jsonl" ] || { is_req "$m" && fail "$name: no merged result"; say "$name: no merged result, not in the analysis"; continue; }
    RUNS+=("${M_LABEL[$m]}=$OUTD/$name.jsonl"); AN_RUNS+=("${M_LABEL[$m]}=$OUTD/$name.jsonl:$OUTD/$name-diag"); IN_ANALYSIS+=("$m")
done
if dry; then
    echo "[DRY_RUN] would run: yaw25_tools.py starts --runs ${RUNS[*]} --out starts.json (every pair of models), then upload"
else
    y_st starts --runs "${RUNS[@]}" --out "$OUTD/starts.json" || fail "starts check"
    hf upload "$HF_EVAL_REPO" "$OUTD/starts.json" "$RES/starts.json" --repo-type dataset --commit-message "starts, pairwise" >/dev/null \
        || fail "upload starts.json"
fi
step_done

# ---------------------------------------------------------------------------------------------- step 8
begin 8 "amendment analysis -> $RES/REPORT.md"
if dry; then
    echo "[DRY_RUN] would run: yaw25_tools.py analyze --prereg-script analyze_yaw_firstgrasp.py --runs <label>=<jsonl>:<diag> ... --starts starts.json --out analysis"
else
    prereg_check analysis
    ANA="$OUTD/analysis"
    y_pd analyze --prereg-script "$ANALYZE" --runs "${AN_RUNS[@]}" --starts "$OUTD/starts.json" --out "$ANA" || fail "analysis"
    hf upload "$HF_EVAL_REPO" "$ANA" "$RES" --repo-type dataset --commit-message "YAW25_EVAL: amendment analysis" >/dev/null || fail "upload analysis"
fi
step_done
{
    echo "YAW25_EVAL complete $(date -u +%FT%TZ)"
    echo "commit $Y25_COMMIT; valid seeds: ${VALID[*]}"
    for m in "${MODELS[@]}"; do
        n=0; for s in "${VALID[@]}"; do [ -f "$DONE_DIR/missing-$m-seed-$s" ] || n=$((n + 1)); done
        if [[ " ${IN_ANALYSIS[*]} " == *" $m "* ]]; then echo "$m: $(( 4 * n )) scenes, $RES/$(grp "$m").jsonl"; else echo "$m: not in the analysis"; fi
    done
    for x in "${SKIPPED[@]}"; do echo "secondary skipped: $x"; done
    echo "report: $RES/REPORT.md, $RES/yaw25_result.json"
} > "$OUTD/ALL_DONE"
cat "$OUTD/ALL_DONE"
if dry; then echo "[DRY_RUN] would upload $RES/ALL_DONE"
else hf upload "$HF_EVAL_REPO" "$OUTD/ALL_DONE" "$RES/ALL_DONE" --repo-type dataset --commit-message "YAW25_EVAL: ALL_DONE" >/dev/null || fail "upload ALL_DONE"; fi
echo ALL_DONE
say "total $(( ($(date +%s) - T_START) / 60 )) min"
say "next, locally (not on the VM): yaw25_tools.py overlap, --datasets ds8 for R65 and --datasets ds8 ds12 for R66"
upload_log ALL_DONE
