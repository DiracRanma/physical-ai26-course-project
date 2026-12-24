#!/usr/bin/env bash
# LATEST_CODE_EVAL on one GlowsAI RTX 4090 VM (user glows): R68, then R64, with the course's latest code.
#   Code: HCIS-Lab/physical-ai26-course-project detached at 60e3e6e (2026-12-14); scripts/rollout.py and
#   eval/toy_blocks_collection_eval.py unchanged (sha256 pinned). Launcher: latest_probe.py (read-only probe:
#   PhysX joint damping after every reset, policy settings, frames of the first 3 successful episodes).
#   Settings: official eval file, seed 42, 50 episodes, 4 envs, 60 s, 60 Hz, n_action_steps 1, temporal ensemble 0.01.
#   R68's results are uploaded as soon as it finishes (R68_DONE); then R64 (R64_DONE); then the starts check, the paired
#   exact McNemar on identical starts, Wilson 95% intervals (ALL_DONE:LATEST). Results: HF toy-blocks-ella-eval,
#   LATEST_CODE_EVAL/. Existing files on HF are not touched.
#
#   setsid nohup bash ~/run_latest_code_eval.sh >~/latest_code_eval.out 2>&1 </dev/null &     (HF_TOKEN exported)
#   DRY_RUN=1 bash e2/latest_code_eval/run_latest_code_eval.sh    local: the official clone and pinned files are checked,
#                       the models are downloaded, checked and loaded, the self-tests run; the two evaluations run on a
#                       stand-in rollout (no Isaac Sim; results marked synthetic) through every later step; nothing is
#                       uploaded (printed instead)
#
# Steps: 1 user, lock, GPU, log  2 conda  3 uv, disk, HF token + preflight, scripts from HF (sha256)
#        4 official checkout @ 60e3e6e, pinned files, .venv-sim (make install-sim only if needed)
#        5 self-tests, README.md -> LATEST_CODE_EVAL/   6 models (pinned revision, weight sha256, config, load check)
#        7 R68 (R68_DONE)   8 R64 (R64_DONE)   9 starts, paired analysis, ALL_DONE:LATEST
# Log: ~/latest_code_eval.log, uploaded (local paths removed) to LATEST_CODE_EVAL/run.log after every step.
# Markers: STEP_DONE:<n>, DAMPING_LIVE, DAMPING_CHECK, R68_DONE, R64_DONE, ALL_DONE:LATEST; on failure FAILED:<n> <reason>.
# Resume: run the same command again; a model whose results are on HF (done marker) is not run again.

DRY_RUN="${DRY_RUN:-0}"
set -o pipefail
umask 022

# ---------------------------------------------------------------------------------------------- settings
ORG=physical-ai26-toy-blocks
HF_EVAL_REPO=$ORG/toy-blocks-ella-eval
S_DIR=e2/latest_code_eval                  # scripts on HF (new folder)
RES=LATEST_CODE_EVAL                       # results on HF (new folder)
OFFICIAL_URL=https://github.com/HCIS-Lab/physical-ai26-course-project.git
OFFICIAL_COMMIT=60e3e6ec4c347115e1da25fcbc75410c79f1bafd
declare -A PINNED=([scripts/rollout.py]=0179bb5a0c15afca50319fa4117fd15bd1ef864ec13d9b418b9561abe7fcbe41
                   [eval/toy_blocks_collection_eval.py]=e14a0997c2c786ecbf1511824ad2f3ed17d164f7793d1e38441e28088ddb0813
                   [packages/simulator/src/simulator/utils/control.py]=14762d5d87ad4836907cff77569a6bdf0144bc7e9b20dcddef847b6044c8807b
                   [packages/simulator/src/simulator/tasks/template/single_arm_franka_cfg.py]=3e993719e44ddc829fad22c91885dfa8bc4296e32cf50379a6a24fbdc6a930c0)
EVAL_SHA256=${PINNED[eval/toy_blocks_collection_eval.py]}
TOOLS_SHA256=5adea4210b6ff4d1062bdd14c40c95cb4742b81f36482b579a8936982c5e5b9c
PROBE_SHA256=005c9c73cedb335a26580f74783a8fc594a4784cd2345f605d386ca3f006a7e4
README_SHA256=085342a259d7c857ed918cfa38bc81c7fa9acbc9c3b361dbf46ab7699504ba04
TE_COEFF=0.01
SEED=42; EPISODES=50; NUM_ENVS=4; EP_LEN=60; STEP_HZ=60
FRAMES=3; FRAME_EVERY=15                   # probe: frames of the first 3 successful episodes, every 0.25 s
RUN_TIMEOUT=7200                           # one 50-episode process (old code, 48 episodes: 31 min)
CK_FILES=(config.json model.safetensors policy_preprocessor.json policy_preprocessor_step_3_normalizer_processor.safetensors
          policy_postprocessor.json policy_postprocessor_step_0_unnormalizer_processor.safetensors)
declare -A M_REPO=([R68]=$ORG/toy-blocks-act-r68-preclose-dagger10-kd2-ft5k-20261223
                   [R64]=$ORG/toy-blocks-act-r64-r59-firstgrasp-regrasp-kd-ft5k-20261220)
declare -A M_REV=([R68]=76fcf8fff9c2341b44456f7afb4fec72d4e6ac38 [R64]=e89fc313bc87b6adc239668cb7e29969c54186c4)
declare -A M_WEIGHT=([R68]=9afa5aac3820e9d364383ea8d58903ef4e3f4986ea8b75a0a0385fca9be7cf36
                     [R64]=58130242ffed352b3878de13608534fb1e01c1d959ff2730a0e91ff2ae8e075e)
MODELS=(R68 R64)                           # this order; R68's results go up before R64 starts
# old-code seed-42 starts of R68 (descriptive check that the scenes differ); not needed for the results
OLD_REPO=${M_REPO[R68]}; OLD_REV=4fe2c57b74cdb7a88c84e4fadac48f5fa65330ed; OLD_FILE=evaluation/official48/rollout.jsonl
OLD_SHA256=8e1a4cf1e25c7eca4cd1972e1c7809752ac3c2e023914b2444c33a67691e5075
ckname() { echo "LATEST-$1-TE001"; }

dry() { [ "$DRY_RUN" = 1 ]; }
if dry; then
    SRC_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
    ROOT="${LATEST_DRY_ROOT:-$HOME/latest-code-eval-dryrun}"
    LOG="${LATEST_LOG:-$HOME/latest_code_eval_dryrun.log}"
    CHK="$ROOT/official"                   # the real clone (read only here)
    RUN_CWD="$ROOT/standin"                # the stand-in rollout runs here
else
    ROOT="$HOME/latest_code_eval"
    LOG="$HOME/latest_code_eval.log"
    CHK="$HOME/physical-ai26-official"
    RUN_CWD="$CHK"
fi
OUTD="$ROOT/out"; DONE_DIR="$ROOT/done"; CKD="$RUN_CWD/checkpoints"
WORK="$(mktemp -d -t latest_code_eval.XXXXXX)"
TOOLS="$ROOT/latest_tools.py"; PROBE="$ROOT/probe/latest_probe.py"; README="$ROOT/README.md"
STEP=0; T_START=$(date +%s); HAVE_TOOLS=0

# ---------------------------------------------------------------------------------------------- helpers
say() { echo "[$(date -u +%H:%M:%S) +$(( ($(date +%s) - T_START) / 60 ))m] $*"; }
iso() { local p; p="$(tr ':' '\n' <<<"$PATH" | grep -vxF "${VIRTUAL_ENV:-/nonexistent}/bin" | paste -sd: -)"
        env -u VIRTUAL_ENV -u PYTHONPATH -u PYTHONHOME PATH="$p" "$@"; }
hf() { iso uvx --quiet --from huggingface_hub hf "$@"; }
hfpy() { iso uv run --quiet --no-project --isolated --python 3.11 --with huggingface_hub python -I - "$@"; }
t_st() { (cd "$WORK" && python3 -I "$TOOLS" "$@"); }                    # standard library only
t_hub() { (cd "$WORK" && iso uv run --quiet --no-project --isolated --python 3.11 --with huggingface_hub python -I "$TOOLS" "$@"); }
t_lr() { (cd "$WORK" && "$PY" -I "$TOOLS" "$@"); }                       # LeRobot / torch: .venv-sim (VM), .venv (local)
clean() { t_st sanitize --in "$1" --out "$2" --repo-dir "$CHK" --root-dir "$ROOT" --work-dir "$WORK" --home "$HOME" "${@:3}"; }
upload_log() {
    dry && return 0
    [ -n "${HF_TOKEN:-}" ] && [ "$HAVE_TOOLS" = 1 ] || { say "log upload skipped (no token or tools yet)"; return 0; }
    sleep 1
    clean "$LOG" "$WORK/run.log" >/dev/null 2>"$WORK/clean.err" || { say "WARN: log not uploaded: $(tail -1 "$WORK/clean.err")"; return 0; }
    if hf upload "$HF_EVAL_REPO" "$WORK/run.log" "$RES/run.log" --repo-type dataset --commit-message "LATEST_CODE_EVAL log: $1" \
          >/dev/null 2>"$WORK/upload.err"; then say "log uploaded ($1)"; else say "WARN: log upload failed: $(tail -1 "$WORK/upload.err")"; fi
}
marker() {   # name text: a marker file in LATEST_CODE_EVAL/ (printed in DRY_RUN)
    printf '%s\n' "$2" > "$WORK/$1"
    if dry; then echo "[DRY_RUN] would upload marker $RES/$1: $2"; return 0; fi
    hf upload "$HF_EVAL_REPO" "$WORK/$1" "$RES/$1" --repo-type dataset --commit-message "LATEST_CODE_EVAL: $1" >/dev/null
}
fail() {
    echo "FAILED:$STEP $1"; say "total $(( ($(date +%s) - T_START) / 60 )) min"
    if ! dry && [ -n "${HF_TOKEN:-}" ] && [ "$HAVE_TOOLS" = 1 ]; then marker FAILED "FAILED:$STEP $1 ($(date -u +%FT%TZ))" || true; fi
    upload_log "FAILED:$STEP"; exit 1
}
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
    command -v nvidia-smi >/dev/null && b+="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | grep -v '^\s*$')"
    b+="$(pgrep -af 'rollout|isaac|kit/python|omni\.kit|lerobot_train' 2>/dev/null | grep -v -E "^($$|$BASHPID) " | grep -v pgrep)"
    printf '%s' "$b"
}
wait_gpu_free() {
    local i
    for i in $(seq 1 36); do [ -z "$(gpu_busy)" ] && return 0; sleep 5; done
    gpu_busy; fail "GPU still busy 3 min after the last rollout (listed above; nothing was killed)"
}
hf_put_dir() {   # local_dir remote_dir message: upload a folder, then compare every file on HF with the local copy
    hfpy "$HF_EVAL_REPO" "$1" "$2" "$3" <<'EOF'
import hashlib, sys, time
from pathlib import Path
from huggingface_hub import HfApi
repo, d, dest, msg = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4]
api = HfApi()
for attempt in range(1, 4):
    try:
        api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=d, path_in_repo=dest, commit_message=msg); break
    except Exception as e:
        print(f"  attempt {attempt} failed: {type(e).__name__}", flush=True)
        if attempt == 3: raise
        time.sleep(30)
local = {p.relative_to(d).as_posix(): p for p in d.rglob("*") if p.is_file()}
info = {p.path: p for p in api.get_paths_info(repo, [f"{dest}/{k}" for k in local], repo_type="dataset")}
bad = []
for k, p in local.items():
    r = info.get(f"{dest}/{k}")
    data = p.read_bytes()
    ok = r is not None and (r.lfs.sha256 == hashlib.sha256(data).hexdigest() if r.lfs else
                            r.blob_id == hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest())
    if not ok: bad.append(k)
print(f"  {dest}/: {len(local)} files uploaded; on HF and identical: {len(local) - len(bad)}; differ or missing: {bad[:5]}")
sys.exit(1 if bad or not local else 0)
EOF
}

# ---------------------------------------------------------------------------------------------- step 1
STEP=1
if ! dry && [ "$(whoami)" != glows ]; then echo "FAILED:1 run this only on the GlowsAI VM (user glows)"; exit 1; fi
mkdir -p "$ROOT" "$OUTD" "$DONE_DIR" || { echo "FAILED:1 mkdir"; exit 1; }
exec 9>"$ROOT/.lock"
flock -n 9 || { echo "FAILED:1 another run_latest_code_eval.sh is already running"; exit 1; }
exec > >(tee -a "$LOG") 2>&1
begin 1 "user, lock, GPU busy check, log"
say "DRY_RUN=$DRY_RUN models=${MODELS[*]} code=${OFFICIAL_COMMIT:0:7} seed=$SEED episodes=$EPISODES envs=$NUM_ENVS length=${EP_LEN}s TE=$TE_COEFF"
BUSY="$(gpu_busy)"
if [ -n "$BUSY" ]; then
    echo "$BUSY"; echo "GPU_BUSY: the processes above are running. Nothing was killed."
    if dry; then say "DRY_RUN: would stop here (continuing)"; else fail "GPU busy (see list above)"; fi
else
    say "GPU free"
fi
for m in "${MODELS[@]}"; do say "model $m: ${M_REPO[$m]} @ ${M_REV[$m]:0:8}, weight ${M_WEIGHT[$m]:0:12}"; done
step_done

# ---------------------------------------------------------------------------------------------- step 2
begin 2 "conda check"
PYC="$(command -v python || true)"
say "conda: $( [ -n "${CONDA_PREFIX:-}" ] && echo active || echo not active)"
if ! dry && { [ -n "${CONDA_PREFIX:-}" ] || [[ "$(readlink -f "$PYC" 2>/dev/null)" == "$HOME"/projects/IsaacLab* ]]; }; then
    echo "ERROR: conda / the image's Isaac Lab python is active. Run:  conda deactivate; conda deactivate  and rerun."
    fail "conda active"
fi
step_done

# ---------------------------------------------------------------------------------------------- step 3
begin 3 "uv, disk, HF token and preflight, scripts from HF"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
    dry && fail "uv not installed locally"
    say "installing uv"; curl -LsSf https://astral.sh/uv/install.sh | sh || fail "uv install"
fi
say "uv: $(uv --version)"
command -v nvidia-smi >/dev/null && say "GPU: $(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | head -1)"
FREE_GB=$(df -BG "$HOME" | awk 'NR==2 {gsub("G","",$4); print $4}')
NEED_GB=10; [ -x "$CHK/.venv-sim/bin/python" ] || NEED_GB=30
say "disk: ${FREE_GB} GB free (needs about $NEED_GB: $( [ $NEED_GB = 30 ] && echo 'a new .venv-sim, ' )models, frames, caches)"
dry || [ "$FREE_GB" -ge "$NEED_GB" ] || fail "less than $NEED_GB GB free on HOME"
if dry; then
    say "DRY_RUN: HF reads use the locally logged-in token; nothing is uploaded"
else
    if [ -z "${HF_TOKEN:-}" ]; then
        [ -r /dev/tty ] || fail "no HF_TOKEN and no terminal: export HF_TOKEN first"
        read -r -s -p "HF token (write access to $ORG, not shown): " HF_TOKEN </dev/tty; echo
        [ -n "${HF_TOKEN:-}" ] || fail "no HF token"
    fi
    export HF_TOKEN
    say "HF token: set (not printed)"
fi
MARGS=(); for m in "${MODELS[@]}"; do MARGS+=("${M_REPO[$m]}" "${M_REV[$m]}"); done
hfpy "$HF_EVAL_REPO" "$S_DIR" "$RES" "$DRY_RUN" "${MARGS[@]}" <<'EOF'
import sys
from huggingface_hub import HfApi
eval_repo, s_dir, res, dry, *models = sys.argv[1:]
api = HfApi()
who = api.whoami()
role = (who.get("auth") or {}).get("accessToken", {}).get("role")
print(f"  token role={role}")
if dry != "1" and role not in ("write", "fineGrained"):
    sys.exit(f"token role {role}: uploads need a write token")
files = set(api.list_repo_files(eval_repo, repo_type="dataset"))
need = [f"{s_dir}/{f}" for f in ("run_latest_code_eval.sh", "latest_tools.py", "latest_probe.py", "README.md")]
miss = [f for f in need if f not in files]
print(f"  read {eval_repo}: {len(files)} files; scripts missing: {miss}; {res}/ on HF: {len([f for f in files if f.startswith(res + '/')])} files")
for repo, rev in zip(models[::2], models[1::2]):
    api.model_info(repo, revision=rev); print(f"  read {repo} @ {rev[:8]}")
sys.exit(2 if miss else 0)
EOF
rc=$?
S_LOCAL=0
case $rc in
    0) ;;
    2) if dry; then S_LOCAL=1; say "DRY_RUN: scripts not on HF yet; using the local copies"; else fail "scripts missing on HF ($S_DIR)"; fi ;;
    *) fail "HF preflight" ;;
esac
mkdir -p "$ROOT/probe" "$WORK/dl" || fail "mkdir"
FETCH=("$S_DIR/latest_tools.py" "$S_DIR/latest_probe.py" "$S_DIR/README.md")
if [ "$S_LOCAL" = 1 ]; then
    for f in "${FETCH[@]}"; do mkdir -p "$WORK/dl/$S_DIR" && cp "$SRC_DIR/$(basename "$f")" "$WORK/dl/$f" || fail "copy $f"; done
else
    hf download "$HF_EVAL_REPO" "${FETCH[@]}" --repo-type dataset --local-dir "$WORK/dl" >/dev/null || fail "hf download of the scripts"
fi
cp "$WORK/dl/$S_DIR/latest_tools.py" "$TOOLS" && cp "$WORK/dl/$S_DIR/latest_probe.py" "$PROBE" && cp "$WORK/dl/$S_DIR/README.md" "$README" || fail "copy scripts"
check_sha "$TOOLS" "$TOOLS_SHA256" "$S_DIR/latest_tools.py"
check_sha "$PROBE" "$PROBE_SHA256" "$S_DIR/latest_probe.py"
check_sha "$README" "$README_SHA256" "$S_DIR/README.md"
python3 -I -m py_compile "$TOOLS" "$PROBE" || fail "syntax error in the scripts"
HAVE_TOOLS=1
step_done

# ---------------------------------------------------------------------------------------------- step 4
begin 4 "official checkout @ ${OFFICIAL_COMMIT:0:7}, pinned files, .venv-sim"
if [ -d "$CHK/.git" ]; then
    git -C "$CHK" cat-file -e "$OFFICIAL_COMMIT^{commit}" 2>/dev/null || git -C "$CHK" fetch --quiet origin || fail "git fetch"
else
    git clone --quiet "$OFFICIAL_URL" "$CHK" || fail "git clone of the official repository"
fi
[ "$(git -C "$CHK" remote get-url origin)" = "$OFFICIAL_URL" ] || fail "the checkout's origin is not $OFFICIAL_URL"
[ -z "$(git -C "$CHK" status --porcelain --untracked-files=no)" ] || fail "the official checkout has local changes to tracked files"
git -C "$CHK" -c advice.detachedHead=false checkout --quiet --detach "$OFFICIAL_COMMIT" || fail "git checkout $OFFICIAL_COMMIT"
[ "$(git -C "$CHK" rev-parse HEAD)" = "$OFFICIAL_COMMIT" ] || fail "HEAD is not $OFFICIAL_COMMIT"
say "checkout: $(git -C "$CHK" log --oneline -1 | cut -c1-90) (origin/main $(git -C "$CHK" rev-parse --short origin/main))"
for f in "${!PINNED[@]}"; do check_sha "$CHK/$f" "${PINNED[$f]}" "$f @ ${OFFICIAL_COMMIT:0:7}"; done
git -C "$CHK" diff --quiet HEAD -- scripts/rollout.py eval/toy_blocks_collection_eval.py || fail "rollout.py or the eval file differs from the commit"
grep -qx 'FRANKA_JOINT_DAMPING = 10.0' "$CHK/packages/simulator/src/simulator/utils/control.py" || fail "control.py does not set FRANKA_JOINT_DAMPING = 10.0"
grep -q 'set_franka_joint_damping(self.scene.robot, FRANKA_JOINT_DAMPING)' "$CHK/packages/simulator/src/simulator/tasks/template/single_arm_franka_cfg.py" \
    || fail "the task template does not apply FRANKA_JOINT_DAMPING"
env_ready() {
    [ -x "$CHK/.venv-sim/bin/python" ] || { echo "no .venv-sim in the official checkout"; return 1; }
    (cd "$CHK" && source scripts/sim_env.sh >/dev/null 2>&1 \
        && python -c 'import pathlib, isaaclab, leisaac, lerobot, av, PIL, simulator, simulator.utils.control as c; print(c.FRANKA_JOINT_DAMPING); print(pathlib.Path(simulator.__file__).resolve())') \
        > "$WORK/env_ready.txt" 2>&1 || { echo "import check failed: $(tail -1 "$WORK/env_ready.txt")"; return 1; }
    grep -q "^$CHK/packages/simulator/" "$WORK/env_ready.txt" || { echo "simulator is imported from another checkout"; return 1; }
    grep -qx '10.0' "$WORK/env_ready.txt" || { echo "FRANKA_JOINT_DAMPING imported as $(head -1 "$WORK/env_ready.txt")"; return 1; }
}
if dry; then
    echo "[DRY_RUN] on the VM: make install-sim in the official checkout unless .venv-sim there imports isaaclab, leisaac, lerobot,"
    echo "[DRY_RUN]            av, PIL and simulator from this checkout with FRANKA_JOINT_DAMPING 10.0; then source scripts/sim_env.sh"
    PY="$(git -C "$SRC_DIR" rev-parse --show-toplevel)/.venv/bin/python"
    [ -x "$PY" ] || fail "no local .venv python for the DRY_RUN load check"
else
    if WHY="$(env_ready)"; then say "environment ready: make install-sim skipped"
    else
        say "environment not ready ($WHY): running make install-sim (first time on this VM: about 15-25 min; output: <run>/install-sim.log)"
        (cd "$CHK" && make install-sim) > "$ROOT/install-sim.log" 2>&1 || { tail -30 "$ROOT/install-sim.log"; fail "make install-sim"; }
        grep -E '^== |^(isaacsim|isaaclab|leisaac|lerobot|simulator|torch|numpy) |torch CUDA' "$ROOT/install-sim.log" | head -20
        WHY="$(env_ready)" || fail "environment still not ready: $WHY"
        say "environment ready after make install-sim"
    fi
    cd "$CHK" || fail "cd checkout"
    # shellcheck disable=SC1091
    source scripts/sim_env.sh || fail "source scripts/sim_env.sh"
    [ "$(command -v python)" = "$CHK/.venv-sim/bin/python" ] || fail "python is not the checkout's .venv-sim"
    PY="$CHK/.venv-sim/bin/python"
fi
"$PY" -I -c 'import importlib.metadata as m; print("  LeRobot python: lerobot", m.version("lerobot"), "torch", m.version("torch"), "pillow", m.version("pillow"))' \
    || fail "LeRobot python"
[ "$("$PY" -I -c 'import importlib.metadata as m; print(m.version("lerobot"))')" = 0.4.4 ] || fail "lerobot is not 0.4.4"
step_done

# ---------------------------------------------------------------------------------------------- step 5
begin 5 "self-tests, README.md -> $RES/"
t_st selftest || fail "self-test (tools)"
t_lr selftest-probe --probe "$PROBE" --work "$WORK/selftest-probe" --python "$PY" || fail "self-test (probe on the stand-in rollout)"
if dry; then echo "[DRY_RUN] would upload README.md -> $RES/README.md"
elif ! [ -f "$DONE_DIR/readme" ]; then
    t_st scan "$README" || fail "README scan"
    hf upload "$HF_EVAL_REPO" "$README" "$RES/README.md" --repo-type dataset --commit-message "LATEST_CODE_EVAL: README (before the run)" >/dev/null \
        || fail "upload README.md"
    date -u +%FT%TZ > "$DONE_DIR/readme"; say "README.md uploaded to $RES/ (before any result)"
fi
step_done

# ---------------------------------------------------------------------------------------------- step 6
begin 6 "models (pinned revision, weight sha256), config n_action_steps 1 / TE $TE_COEFF, load check"
mkdir -p "$CKD" || fail "mkdir checkpoints"
for m in "${MODELS[@]}"; do
    src="$ROOT/models/$m"; dest="$CKD/$(ckname "$m")"
    t_hub fetch-model --repo "${M_REPO[$m]}" --rev "${M_REV[$m]}" --out "$src" --files "${CK_FILES[@]}" || fail "$m: download or Hub checksum"
    h="$(sha256sum "$src/model.safetensors" | cut -d' ' -f1)"
    [ "$h" = "${M_WEIGHT[$m]}" ] || fail "$m: model.safetensors sha256 $h, expected ${M_WEIGHT[$m]}"
    say "  $m: model.safetensors sha256 ${h:0:16} = pinned"
    rm -rf "$dest" && mkdir -p "$dest" || fail "mkdir $m checkpoint"
    for f in "${CK_FILES[@]}"; do cp "$src/$f" "$dest/" || fail "copy $f"; done
    t_st set-config --dir "$dest" --te "$TE_COEFF" || fail "$m: config"
    t_lr policy-check --name "$m" --dir "$dest" --te "$TE_COEFF" || fail "$m: EVAL_POLICY_CONFIG"
done
step_done

# ---------------------------------------------------------------------------------------------- evaluation
live_filter() {   # model: progress, policy and damping lines into the log; the first damping reading checked and logged
    local m=$1 first=1 line
    while IFS= read -r line; do
        case "$line" in
            "[latest-probe] DAMPING "*|"[latest-probe] DAMPING_MISMATCH"*|"[latest-probe] CONFIG "*|"[latest-probe] POLICY "*| \
            "[latest-probe] FRAMES "*|"[latest-probe] PROBE_FRAMES_ERROR"*|"[Evaluation]"*|"[SyncPolicy]"*|"[rollout] seed"*| \
            "[rollout] episode_length_s"*|"[rollout] per-episode log written"*|Traceback*|*Error:*)
                line="${line//"$CHK"/<repo>}"; echo "  | ${line//"$HOME"/<home>}"
                if [ "$first" = 1 ] && [[ "$line" == "[latest-probe] DAMPING "* ]]; then
                    first=0
                    printf '%s\n' "$line" > "$WORK/first-damping-$m.txt"
                    t_st damping --name "$m" --console "$WORK/first-damping-$m.txt" --first
                    upload_log "$m damping live"
                fi ;;
        esac
    done
}
rollout_once() {   # model attempt -> 0 if a per-episode JSONL was written and copied to <out>/<model>/rollout.jsonl
    local m=$1 d clog rc src cmd=()
    d="$OUTD/$m"; clog="$d/console.log"
    cmd=(python -u "$PROBE" --rollout scripts/rollout.py --probe_dir "$d/probe" --probe_frames "$FRAMES" --probe_every "$FRAME_EVERY"
         --require_damping 10 --task eval/toy_blocks_collection_eval.py --policy_type lerobot-act
         --policy_checkpoint_path "checkpoints/$(ckname "$m")" --policy_action_horizon 1 --seed "$SEED" --num_envs "$NUM_ENVS"
         --eval_rounds "$EPISODES" --episode_length_s "$EP_LEN" --step_hz "$STEP_HZ" --headless --enable_cameras --device cuda)
    mkdir -p "$d"
    if dry; then
        printf '[DRY_RUN] on the VM (cwd = official checkout): timeout -k 30 %s' "$RUN_TIMEOUT"; printf ' %q' "${cmd[@]}"; echo
        cmd[0]="$PY"; cmd[-1]=cpu
        say "DRY_RUN: running it on the stand-in rollout (no Isaac Sim; synthetic outcomes)"
        mkdir -p "$RUN_CWD/scripts/simulator/utils" && t_st fake-rollout --out "$RUN_CWD/scripts/rollout.py" >/dev/null || return 1
        : > "$RUN_CWD/scripts/simulator/__init__.py"; : > "$RUN_CWD/scripts/simulator/utils/__init__.py"
        echo "FRANKA_JOINT_DAMPING = 10.0" > "$RUN_CWD/scripts/simulator/utils/control.py"
        export FAKE_EVAL_SHA256="$EVAL_SHA256"
    else
        wait_gpu_free
        say "running (cwd = official checkout): ${cmd[*]//$ROOT/<run>}"
    fi
    say "$m: 50 episodes in one process; expected about 35 min (old code, 48 episodes: 31 min)"
    (cd "$RUN_CWD" && timeout -k 30 "$RUN_TIMEOUT" "${cmd[@]}") 2>&1 | tee "$clog" | live_filter "$m"
    rc=${PIPESTATUS[0]}
    say "rollout exit code $rc ($m)"
    [ "$rc" = 3 ] && grep -q 'DAMPING_MISMATCH' "$clog" && return 3
    src="$(grep -o 'per-episode log written to [^;]*' "$clog" | tail -1 | sed 's/per-episode log written to //')"
    [ -n "$src" ] && [ -f "$RUN_CWD/$src" ] || { say "no per-episode JSONL in the console log"; return 1; }
    cp "$RUN_CWD/$src" "$d/rollout.jsonl" || return 1
    grep 'Final success rate' "$clog" | tail -1
    [ "$(grep -c '"type": "episode"' "$d/rollout.jsonl")" = "$EPISODES" ] || { say "the JSONL has $(grep -c '"type": "episode"' "$d/rollout.jsonl") episodes"; return 1; }
}
finish_model() {   # model: checks, staging (sanitized), screenshots (R68), upload, marker
    local m=$1 d st up
    d="$OUTD/$m"; st="$WORK/stage-$m"; rm -rf "$st"; mkdir -p "$st"
    t_st check-run --name "$m" --jsonl "$d/rollout.jsonl" --console "$d/console.log" --eval-sha256 "$EVAL_SHA256" --out "$d/result.json" \
        --repo "${M_REPO[$m]}" --rev "${M_REV[$m]}" --weight-sha256 "${M_WEIGHT[$m]}" --seed "$SEED" --num-envs "$NUM_ENVS" \
        --episodes "$EPISODES" --episode-length-s "$EP_LEN" --te "$TE_COEFF" || fail "$m: run check"
    t_st damping --name "$m" --console "$d/console.log" --out "$d/damping.json" || fail "$m: joint damping is not 10 everywhere (see damping.json)"
    if [ "$m" = R68 ]; then
        t_st frames --name "$m" --probe-dir "$d/probe" --jsonl "$d/rollout.jsonl" --out "$d/screenshots"; rc=$?
        case $rc in 0) ;; 4) fail "$m: probe statuses differ from the official JSONL" ;;
                    *) say "WARN: $m screenshots incomplete (see screenshots.json); the evaluation result is not affected" ;; esac
    fi
    clean "$d/rollout.jsonl" "$st/rollout.jsonl" --checkpoint-label "checkpoints/$(ckname "$m") (${M_REPO[$m]}@${M_REV[$m]:0:8}, n_action_steps 1, TE $TE_COEFF)" \
        || fail "$m: sanitize rollout.jsonl"
    clean "$d/console.log" "$st/console.log" || fail "$m: sanitize console.log"
    clean "$d/probe/probe.json" "$st/probe.json" || fail "$m: sanitize probe.json"
    cp "$d/result.json" "$d/damping.json" "$st/" && cp "$CKD/$(ckname "$m")/config.json" "$st/config.json" || fail "$m: staging"
    if [ -d "$d/screenshots" ]; then mkdir -p "$st/screenshots" && cp "$d/screenshots/"* "$st/screenshots/" || fail "$m: staging screenshots"; fi
    t_st scan "$st" || fail "$m: a staged file holds a local path or token"
    if dry; then
        echo "[DRY_RUN] would upload $RES/$m/: $(cd "$st" && find . -type f | sed 's#^\./##' | sort | paste -sd' ' -)"
    else
        hf_put_dir "$st" "$RES/$m" "LATEST_CODE_EVAL: $m results" || fail "upload $RES/$m"
    fi
    up="$(t_st line --result "$d/result.json")" || fail "$m: result line"
    marker "${m}_DONE" "${m}_DONE $up; ${M_REPO[$m]}@${M_REV[$m]:0:8}; code ${OFFICIAL_COMMIT:0:7}; $(date -u +%FT%TZ)$(dry && echo ' SYNTHETIC')" \
        || fail "upload marker ${m}_DONE"
    date -u +%FT%TZ > "$DONE_DIR/$m"
    echo "${m}_DONE $up"; upload_log "${m}_DONE"
}
run_model() {   # model: one run, one technical rerun if the run is incomplete
    local m=$1 try rc
    if [ -f "$DONE_DIR/$m" ] && [ -f "$OUTD/$m/result.json" ] && ! dry; then
        say "$m finished and uploaded earlier ($(cat "$DONE_DIR/$m")): not run again"; echo "${m}_DONE (earlier)"; return 0
    fi
    for try in 1 2; do
        if [ -e "$OUTD/$m" ]; then mv "$OUTD/$m" "$OUTD/$m.prev-$(date +%H%M%S)"; [ "$try" = 2 ] && say "TECHNICAL_RERUN $m: incomplete output moved aside"; fi
        rollout_once "$m"; rc=$?
        [ "$rc" = 3 ] && fail "$m: PhysX joint damping is not 10 (DAMPING_MISMATCH; the run was stopped)"
        [ "$rc" = 0 ] && { finish_model "$m"; return 0; }
        [ "$try" = 2 ] && fail "$m: no complete 50-episode result after a technical rerun"
        say "TECHNICAL_RERUN $m: the first attempt did not finish (exit $rc); running it once more"
    done
}

# ---------------------------------------------------------------------------------------------- steps 7, 8
begin 7 "R68: official eval, seed $SEED, $EPISODES episodes, $NUM_ENVS envs, ${EP_LEN} s"
run_model R68
step_done
begin 8 "R64: the same settings"
run_model R64
step_done

# ---------------------------------------------------------------------------------------------- step 9
begin 9 "starts, paired analysis (exact McNemar, Wilson 95%), ALL_DONE"
ANA="$WORK/analysis"; rm -rf "$ANA"; mkdir -p "$ANA"
t_st starts --a "$OUTD/R68/rollout.jsonl" --b "$OUTD/R64/rollout.jsonl" --name-a R68 --name-b R64 --out "$ANA/starts.json" \
    || fail "starts check (no common start)"
OLDJ="$WORK/old/$OLD_FILE"
if t_hub fetch-model --repo "$OLD_REPO" --rev "$OLD_REV" --out "$WORK/old" --files "$OLD_FILE" >/dev/null 2>&1 \
        && [ "$(sha256sum "$OLDJ" | cut -d' ' -f1)" = "$OLD_SHA256" ]; then
    t_st old-starts --new "$OUTD/R68/rollout.jsonl" --old "$OLDJ" --new-label "R68 @ 60e3e6e, seed 42" \
        --old-label "R68 old code, seed 42 (R68 model repo $OLD_FILE @ ${OLD_REV:0:8})" --out "$ANA/old_vs_new_starts.json" \
        || say "WARN: old-vs-new starts comparison failed (descriptive only)"
else
    say "WARN: the old-code seed-42 JSONL could not be fetched or its sha256 differs; old-vs-new starts not compared (descriptive only)"
fi
mkdir -p "$WORK/damp"; cp "$OUTD/R68/damping.json" "$WORK/damp/R68-damping.json"; cp "$OUTD/R64/damping.json" "$WORK/damp/R64-damping.json"
t_st analyze --runs "R68=$OUTD/R68/rollout.jsonl" "R64=$OUTD/R64/rollout.jsonl" --new R68 --control R64 --starts "$ANA/starts.json" \
    --out-dir "$ANA" --damping-dir "$WORK/damp" --old-starts "$ANA/old_vs_new_starts.json" $(dry && echo --synthetic) || fail "analysis"
sed -n '/^## Results/,/^## Not comparable/p' "$ANA/REPORT.md" | grep -v '^## Not comparable'
t_st scan "$ANA" || fail "analysis files hold a local path or token"
if dry; then echo "[DRY_RUN] would upload $RES/: $(cd "$ANA" && find . -type f | sed 's#^\./##' | sort | paste -sd' ' -)"
else hf_put_dir "$ANA" "$RES" "LATEST_CODE_EVAL: starts and paired analysis" || fail "upload analysis"; fi
SUMMARY="$(t_st line --paired "$ANA/paired.json")" || fail "summary line"
marker ALL_DONE "ALL_DONE:LATEST $SUMMARY; code ${OFFICIAL_COMMIT:0:7}; $(date -u +%FT%TZ)$(dry && echo ' SYNTHETIC')" || fail "upload ALL_DONE"
if ! dry; then
    hfpy "$HF_EVAL_REPO" "$RES/FAILED" <<'EOF' || true
import sys
from huggingface_hub import HfApi
api = HfApi(); repo, f = sys.argv[1:]
if f in set(api.list_repo_files(repo, repo_type="dataset")):
    api.delete_file(f, repo_id=repo, repo_type="dataset", commit_message="LATEST_CODE_EVAL: remove the FAILED marker of an earlier attempt")
    print("  removed the FAILED marker of an earlier attempt")
EOF
fi
echo "ALL_DONE:LATEST $SUMMARY"
say "total $(( ($(date +%s) - T_START) / 60 )) min"
upload_log ALL_DONE
