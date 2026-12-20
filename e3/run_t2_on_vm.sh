#!/usr/bin/env bash
# T2 recovery demos (miss -> open -> re-grasp -> three blocks), end to end, on a GlowsAI L40S VM
# (image img-nlb95mqg, user glows). Copied from e2/run_t1_on_vm.sh (2026-12-18), same structure.
# Can run right after T1 on the same VM: an installed environment is detected and make install-sim skipped.
#
#   bash ~/run_t2_on_vm.sh               real run: inside tmux, after `conda deactivate`, with HF_TOKEN exported
#   DRY_RUN=1 bash e3/run_t2_on_vm.sh    commands that start Isaac Sim or `make install-sim` are printed, not run;
#                                        every other check (paths, file names, HF read/write) runs as usual
#
# Steps: 1 user check + log   2 conda check, nothing else collecting   3 uv, HF preflight, clone / reuse, install
#        if needed   4 T2 scripts from HF   5 trial (2 scenes)   6 main collection to 16 demos + check + upload
# Differences from run_t1_on_vm.sh:
#   - collector e3/collect_t2_recovery.py (unrecorded miss, recording starts with the gripper shut on nothing)
#   - dataset check e3/check_t2_dataset.py (frame 0 shut + "open" action, lighting grid, green +-30 mm)
#   - private HF dataset mimimaomao11/toy-blocks-t2-recovery; local ids glows/toy-blocks-t2-recovery-20261218-*
#   - log ~/t2_run.log, uploaded as t2_run.log; target 16 demos; scripts from HF toy-blocks-ella-eval/e3/
#   - environment variables are T2_*, so E2_* values exported for a T1 run in the same shell have no effect
#   - step 2 stops if another collector / rollout is still running (T1 not finished)
#   - step 3 skips make install-sim when .venv-sim imports isaaclab, simulator, leisaac and lerobot from this checkout
# Trial gate as in T1: stop if success < 50 % or mean attempt > 6 min. The collector itself fails (and does not
# save) an attempt whose miss did not shut the fingers on nothing, moved green >= 3 mm, or whose first recorded
# frame has finger opening >= 12 mm.
# Markers in the log: STEP_DONE:<n>  FAILED:<n> <reason>  ALL_DONE
#   Step 6 never stops the run: STEP6_CHECK_FAILED <reason> (data uploaded anyway) or STEP6_COLLECT_FAILED <reason>.
#   T2_TOTAL gives the demos collected; fewer than 16 only warns. T2_SUMMARY: attempts, failure reasons, cells.
# The log is uploaded to HF mimimaomao11/toy-blocks-ella-eval/t2_run.log after every step and on failure.
#
# Resume: run the same command again. A collection part whose log already has T2_STOP is reused, not run again.
#   T2_SKIP_TRIAL_GATE=1   continue after the step-5 stop
#   T2_TIME_LIMIT_MIN      per-collection-run time limit in minutes (default 150)
#   T2_DRY_SIMULATE        DRY_RUN only, for part1: check_fail | zero_success | collect_crash

DRY_RUN="${DRY_RUN:-0}"
set -o pipefail

# ---------------------------------------------------------------------------------------------- settings
REPO_URL=https://github.com/DiracRanma/physical-ai26-course-project.git
CLOUD_BRANCH=experiment/toy-blocks-two-view-20261210
CLOUD_EXPECTED=9dc6130                     # tip on 2026-12-18; a newer tip only warns
HF_EVAL_REPO=mimimaomao11/toy-blocks-ella-eval      # T2 scripts in (e3/), run log out
HF_T2_REPO=mimimaomao11/toy-blocks-t2-recovery      # private dataset for the T2 demos
T2_FILES=(e3/collect_t2_recovery.py e3/check_t2_dataset.py e3/preview_scenes.py e3/miss_offsets.csv)
COLLECTOR=collect_t2_recovery.py
SCENE_HASH=6cc77a37cbcd                    # sha256[:12] of SCENES + LIGHTS + MISSES (e3/preview_scenes.py)
N_SCENES=36
TARGET=16                                  # successful T2 demos wanted (trial + main)
TRIAL_MIN_RATE=0.5                         # step 5 stops below this success rate ...
TRIAL_MAX_MEAN_S=360                       # ... or above this mean attempt time (6 min)
export T2_TIME_LIMIT_MIN="${T2_TIME_LIMIT_MIN:-150}"

dry() { [ "$DRY_RUN" = 1 ]; }
if dry; then
    REPO_DIR="${T2_REPO_DIR:-$(git -C "$(dirname "$(readlink -f "$0")")" rev-parse --show-toplevel)}"
    LOG="${T2_RUN_LOG:-$HOME/t2_run_dryrun.log}"
    HF_LOG_PATH=t2_run_dryrun.log          # keeps a dry run from overwriting the real t2_run.log on HF
    CLOUD_REF="origin/$CLOUD_BRANCH"       # files are read from git, nothing is cloned or checked out
else
    REPO_DIR="${T2_REPO_DIR:-$HOME/physical-ai26-course-project}"
    LOG="$HOME/t2_run.log"
    HF_LOG_PATH=t2_run.log
    CLOUD_REF=HEAD
fi
WORK="$(mktemp -d "${TMPDIR:-/tmp}/t2run.XXXXXX")"
STEP=0
T_START=$(date +%s)

# ---------------------------------------------------------------------------------------------- helpers
say() { echo "[$(date -u +%H:%M:%S) +$(( ($(date +%s) - T_START) / 60 ))m] $*"; }
hf() { uvx --quiet --from huggingface_hub hf "$@"; }
hfpy() { uv run --quiet --no-project --with huggingface_hub python -I - "$@"; }   # Python script on stdin
pdpy() { uv run --quiet --no-project --with pandas --with pyarrow python -I "$@"; } # pandas + pyarrow, any venv

upload_log() {
    command -v uvx >/dev/null || { say "log upload skipped: uvx not installed yet"; return 0; }
    sleep 2   # let tee write the last lines
    if hf upload "$HF_EVAL_REPO" "$LOG" "$HF_LOG_PATH" --repo-type dataset \
          --commit-message "t2_run log: $1" >/dev/null 2>"$WORK/upload.err"; then
        say "log uploaded to $HF_EVAL_REPO/$HF_LOG_PATH ($1)"
    else
        say "WARN: log upload failed:"; tail -3 "$WORK/upload.err"
    fi
}
fail() { echo "FAILED:$STEP $*"; upload_log "FAILED:$STEP"; exit 1; }
step_done() { echo "STEP_DONE:$STEP"; upload_log "STEP_DONE:$STEP"; }
begin() { STEP=$1; echo; say "===== STEP $1: $2"; }

# Commands that start Isaac Sim or install it: printed in DRY_RUN, run otherwise.
heavy() {
    if dry; then printf '[DRY_RUN] would run:'; printf ' %q' "$@"; echo; return 0; fi
    "$@"
}

# Does a repository file exist on Cloud's branch? (DRY_RUN: in git; real run: in the checkout)
have() {
    if dry; then git -C "$REPO_DIR" cat-file -e "$CLOUD_REF:$1" 2>/dev/null; else [ -e "$REPO_DIR/$1" ]; fi
}
show() {   # print a repository file from Cloud's branch
    if dry; then git -C "$REPO_DIR" show "$CLOUD_REF:$1"; else cat "$REPO_DIR/$1"; fi
}
# Does a repository file on Cloud's branch contain a pattern? (here-string, not a pipe: with pipefail,
# `show | grep -q` can fail when grep exits first and show gets SIGPIPE)
contains() { grep -q -- "$2" <<<"$(show "$1")"; }

# Summary of a collection log: attempts successes mean_attempt_s next_scene_start
log_stats() {
    python3 -I - "$1" <<'EOF'
import json, sys
lines = open(sys.argv[1], errors="replace").read().splitlines()
get = lambda tag: [json.loads(l.split(" ", 1)[1]) for l in lines if l.startswith(tag + " ")]
stop, done = get("T2_STOP"), get("T2_ATTEMPT_DONE")
if not stop:
    sys.exit("no T2_STOP line")
s = stop[-1]
mean = sum(d["attempt_s"] for d in done) / len(done) if done else 0
print(s["attempts"], s["accepted"], round(mean), s["next_scene_start"])
EOF
}

# A simulated collection log for DRY_RUN, in the format the collector prints.
fake_collect_log() {   # file start num_demos max_attempts mode(ok|check_fail|zero_success|collect_crash) n_scenes
    python3 -I - "$@" <<'EOF'
import json, sys
path, start, num, cap, mode, n_scenes = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], int(sys.argv[6])
succeed = mode in ("ok", "check_fail")   # check_fail: collection succeeds, the dataset check fails
n = min(cap or 99, num, n_scenes - start) if succeed else min(cap or 99, n_scenes - start)
with open(path, "w") as f:
    f.write(f"[DRY_RUN] simulated collector output, mode={mode}, 330 s per attempt\n")
    f.write("T2_RECORDER " + json.dumps(dict(cls="LeRobotRecorderManager", skip_frames=5)) + "\n")
    f.write("T2_START " + json.dumps(dict(scenes=n_scenes, start=start, num_demos=num, max_attempts=cap,
            time_limit_min=150.0, startup_min=6.0, minutes_left=144.0)) + "\n")
    if mode == "collect_crash":
        f.write("Traceback (most recent call last):\n  ...\nRuntimeError: simulated crash before the first attempt\n")
        sys.exit(0)
    ok = 0
    for i in range(n):
        ok += succeed
        f.write("T2_ATTEMPT_DONE " + json.dumps(dict(attempt=f"scene-{start + i}", success=succeed, miss_ok=succeed,
                miss_dxyz_mm=[30.0, -15.0, -21.0], dz_reached=True, first_frame_w_mm=0.2 if succeed else None,
                recovery_success=succeed, fail=None if succeed else "simulated failure",
                elapsed_min=6.0 + 5.5 * (i + 1), attempt_s=330, mean_attempt_s=330, accepted=ok,
                num_demos=num, scenes_left=n_scenes - start - i - 1, est_attempts_left=0)) + "\n")
    f.write("T2_STOP " + json.dumps(dict(reason="simulated", attempts=n, accepted=ok,
            elapsed_min=6.0 + 5.5 * n, next_scene_start=start + n)) + "\n")
EOF
}

# DRY_RUN simulation mode for a part: T2_DRY_SIMULATE applies to part1 only.
sim_mode() { if dry && [ "$1" = part1 ]; then echo "${T2_DRY_SIMULATE:-ok}"; else echo ok; fi; }

# Successful attempts recorded in GREEN_RESULT/attempts.jsonl (used when a collector died without T2_STOP).
count_successes() {
    [ -f "$GREEN_RESULT/attempts.jsonl" ] || { echo 0; return; }
    python3 -I -c 'import json,sys; print(sum(bool(json.loads(l).get("success")) for l in open(sys.argv[1]) if l.strip()))' \
        "$GREEN_RESULT/attempts.jsonl"
}

# Run one collection part (or reuse it). Sets GREEN_RESULT, T2_REPO_ID, T2_LOG, DS for the part.
# Returns 1 with COLLECT_ERR set if the collector did not finish (no T2_STOP); the caller decides what to do.
collect_part() {   # part scene_start num_demos max_attempts
    local part=$1 start=$2 num=$3 cap=$4
    GREEN_RESULT="$REPO_DIR/outputs/course/t2-recovery-$part"
    T2_REPO_ID="glows/toy-blocks-t2-recovery-20261218-$part"
    T2_LOG="$REPO_DIR/outputs/course/t2-recovery-$part.log"
    DS="$REPO_DIR/datasets/$T2_REPO_ID"
    dry && T2_LOG="$WORK/t2-recovery-$part.log"
    if [ -f "$T2_LOG" ] && grep -q '^T2_STOP ' "$T2_LOG"; then
        say "part $part already finished, reusing $T2_LOG"; return 0
    fi
    if ! dry && [ -e "$GREEN_RESULT" ]; then
        COLLECT_ERR="$GREEN_RESULT exists but $T2_LOG has no T2_STOP (interrupted earlier run)"
        return 1
    fi
    say "collect part=$part T2_SCENE_START=$start num_demos=$num T2_MAX_ATTEMPTS=$cap time_limit=${T2_TIME_LIMIT_MIN}min"
    local cmd=(env "T2_SCENE_START=$start" "T2_MAX_ATTEMPTS=$cap" "GREEN_RESULT=$GREEN_RESULT"
               python -u "scripts/datagen/$COLLECTOR"
               --task HCIS-ToyBlocksCollection-SingleArm-v0 --device cuda --num_envs 1
               --headless --enable_cameras --seed 42 --num_demos "$num"
               --record --use_lerobot_recorder --lerobot_dataset_repo_id "$T2_REPO_ID")
    if dry; then
        heavy "${cmd[@]}"; echo "[DRY_RUN]   ... 2>&1 | tee $REPO_DIR/outputs/course/t2-recovery-$part.log"
        fake_collect_log "$T2_LOG" "$start" "$num" "$cap" "$(sim_mode "$part")" "$N_SCENES"
    else
        mkdir -p "$REPO_DIR/outputs/course"
        (cd "$REPO_DIR" && "${cmd[@]}") 2>&1 | tee "$T2_LOG"
        say "collector exit code ${PIPESTATUS[0]}"
    fi
    grep -q '^T2_STOP ' "$T2_LOG" || { COLLECT_ERR="collector for part $part ended without T2_STOP (see log above)"; return 1; }
}

# Verify a finished part, then upload dataset + logs to the private HF dataset.
# Returns 1 if a check failed (CHECK_REASON says which); the upload happens either way.
finish_part() {   # part successes required_light_cells
    local part=$1 ok=$2 cells=$3 checks=0
    CHECK_REASON=""
    if [ "$ok" -gt 0 ]; then
        local v=(python scripts/datagen/verify_two_view_batch.py "$DS" "$GREEN_RESULT/attempts.jsonl")
        local c=(python e3/check_t2_dataset.py "$DS" --attempts "$GREEN_RESULT/attempts.jsonl" --json "$GREEN_RESULT/t2_check.json"
                 --require-cells "$cells")
        if dry; then
            echo "[DRY_RUN] would run: ${v[*]} > $GREEN_RESULT/verify.json"
            echo "[DRY_RUN] would run: ${c[*]}"
            if [ "$(sim_mode "$part")" = check_fail ]; then
                checks=1; CHECK_REASON="T2_CHECK FAIL (simulated by T2_DRY_SIMULATE=check_fail)"; say "$CHECK_REASON"
            fi
        else
            (cd "$REPO_DIR" && "${v[@]}") | tee "$GREEN_RESULT/verify.json"
            grep -q '"verified": *true' "$GREEN_RESULT/verify.json" \
                || { checks=1; CHECK_REASON="verify_two_view_batch: not verified;"; say "VERIFY FAIL for $part"; }
            (cd "$REPO_DIR" && "${c[@]}") \
                || { checks=1; CHECK_REASON="$CHECK_REASON check_t2_dataset: FAIL (see $part-logs/t2_check.json)"; say "T2_CHECK FAIL for $part"; }
        fi
    else
        say "part $part has no successes: dataset checks skipped, uploading logs only"
    fi
    if dry; then
        echo "[DRY_RUN] would upload $DS -> $HF_T2_REPO/$part/ and $GREEN_RESULT -> $HF_T2_REPO/$part-logs/"
        return $checks
    fi
    cp "$T2_LOG" "$GREEN_RESULT/"
    hfpy "$HF_T2_REPO" "$part" "$DS" "$GREEN_RESULT" "$checks" <<'EOF' || fail "upload of part $part to $HF_T2_REPO failed"
import sys
from pathlib import Path
from huggingface_hub import HfApi
repo, part, ds, logs, checks = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5]
tag = "" if checks == "0" else " (CHECK FAIL)"
api = HfApi()
api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
pairs = [(logs, f"{part}-logs")] + ([(ds, part)] if ds.is_dir() else [])
for folder, dest in pairs:
    api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=folder, path_in_repo=dest,
                      commit_message=f"T2 {part}: {dest}{tag}")
remote = set(api.list_repo_files(repo, repo_type="dataset"))
missing = []
for folder, dest in pairs:
    local = {f"{dest}/{p.relative_to(folder).as_posix()}" for p in folder.rglob("*") if p.is_file()}
    miss = sorted(local - remote)
    print(f"  {dest}: {len(local)} files, missing on HF: {miss[:5]}")
    missing += miss
private = api.repo_info(repo, repo_type="dataset").private
print(f"  {repo} private={private}")
sys.exit(1 if missing or not private else 0)
EOF
    say "part $part uploaded to $HF_T2_REPO ($part/, $part-logs/)"
    return $checks
}

# Attempts, failure reasons, miss / recovery results and cells of all parts (from the attempt summaries).
t2_summary() {   # attempts.jsonl files
    python3 -I - "$@" <<'EOF'
import json, sys
from collections import Counter
rows = []
for path in sys.argv[1:]:
    try:
        rows += [json.loads(l) for l in open(path) if l.strip()]
    except OSError:
        pass
ok = [r for r in rows if r.get("success")]
reasons = Counter((r.get("failed_before_transport") or "not all blocks in the box").split(" (")[0][:70]
                  for r in rows if not r.get("success"))
miss_ok = sum(bool((r.get("miss") or {}).get("ok")) for r in rows)
reached = sum(bool((r.get("miss") or {}).get("dz_reached")) for r in rows)
rec = sum(bool(r.get("recovery_success")) for r in rows)
cells = Counter((r.get("lighting") or {}).get("cell") for r in ok)
rows_g = Counter(r["scene_id"].split("-")[2] for r in ok)
print(f"T2_SUMMARY attempts {len(rows)}, saved {len(ok)}, miss checks passed {miss_ok}, dz reached {reached}, "
      f"recovery (green re-grasped) {rec}")
print("T2_SUMMARY failures " + json.dumps(dict(reasons)))
print(f"T2_SUMMARY saved demos: lighting cells {sum(1 for c in cells if c)}/9 {json.dumps(dict(sorted((str(k), v) for k, v in cells.items())))}, "
      f"green rows {json.dumps(dict(rows_g))}")
EOF
}

# ---------------------------------------------------------------------------------------------- step 1
STEP=1
if ! dry && [ "$(whoami)" != glows ]; then
    echo "FAILED:1 whoami=$(whoami): run this only on the GlowsAI VM (user glows)"; exit 1
fi
exec > >(tee -a "$LOG") 2>&1
begin 1 "user check and log"
say "DRY_RUN=$DRY_RUN user=$(whoami) host=$(hostname) log=$LOG repo=$REPO_DIR work=$WORK"
dry && say "DRY_RUN: whoami check skipped"
step_done

# ---------------------------------------------------------------------------------------------- step 2
begin 2 "conda check, nothing else collecting"
PY="$(command -v python || true)"
PY_REAL="$(readlink -f "$PY" 2>/dev/null || true)"
say "python=${PY:-<none>} -> ${PY_REAL:-<none>}  CONDA_PREFIX=${CONDA_PREFIX:-<none>}"
if dry; then
    say "DRY_RUN: conda check skipped"
elif [ -n "${CONDA_PREFIX:-}" ] || [[ "$PY" == /home/glows/projects/IsaacLab* ]] || [[ "$PY_REAL" == /home/glows/projects/IsaacLab* ]]; then
    echo "ERROR: conda / the image's Isaac Lab python is active. It would shadow .venv-sim and Cloud's code."
    echo "       Run:  conda deactivate; conda deactivate   then start this script again."
    fail "conda active"
fi
# Chained after T1: T1's collector (or any rollout) must have finished; two Isaac Sim runs would share the GPU.
BUSY="$(pgrep -af 'scripts/datagen/collect_|scripts/rollout|run_t1_on_vm|run_all_on_vm' | grep -v -e pgrep -e run_t2_on_vm || true)"
if [ -n "$BUSY" ]; then
    echo "$BUSY"
    if dry; then say "DRY_RUN: other collector / rollout running locally (would stop the real run)"
    else fail "another collector / rollout is still running (T1 not finished?); wait for it, then rerun"; fi
else
    say "no other collector / rollout running"
fi
[ -f "$HOME/t1_run.log" ] && say "T1 log found: $(grep -E '^(ALL_DONE|FAILED:)' "$HOME/t1_run.log" | tail -1)"
step_done

# ---------------------------------------------------------------------------------------------- step 3
begin 3 "uv, HF preflight, clone or reuse, install if needed"
if ! command -v uv >/dev/null; then
    say "installing uv"
    curl -LsSf https://astral.sh/uv/install.sh | sh || fail "uv install"
    export PATH="$HOME/.local/bin:$PATH"
fi
say "uv: $(uv --version)"
command -v nvidia-smi >/dev/null && say "GPU: $(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | head -1)"
say "disk: $(df -h "$HOME" | awk 'NR==2 {print $4 " free on " $6}')"

say "HF preflight (token, read $HF_EVAL_REPO, create/check private $HF_T2_REPO)"
hfpy "$HF_EVAL_REPO" "$HF_T2_REPO" "${T2_FILES[@]}" <<'EOF'
import sys
from huggingface_hub import HfApi
eval_repo, t2_repo, *t2_files = sys.argv[1:]
api = HfApi()
who = api.whoami()
role = (who.get("auth") or {}).get("accessToken", {}).get("role")
print(f"  token user={who['name']} role={role}")
files = set(api.list_repo_files(eval_repo, repo_type="dataset"))
print(f"  read {eval_repo}: {len(files)} files")
api.create_repo(t2_repo, repo_type="dataset", private=True, exist_ok=True)
private = api.repo_info(t2_repo, repo_type="dataset").private
print(f"  write {t2_repo}: create_repo ok, private={private}")
if not private:
    sys.exit(f"{t2_repo} exists and is PUBLIC; make it private first")
missing = [f for f in t2_files if f not in files]
print(f"  T2 scripts on HF: missing={missing}")
sys.exit(2 if missing else 0)
EOF
rc=$?
T2_MISSING_ON_HF=0
case $rc in
    0) ;;
    2) if dry; then T2_MISSING_ON_HF=1; say "WARN: T2 scripts not on HF yet; DRY_RUN uses the local $REPO_DIR/e3/ copies";
       else fail "T2 scripts missing on HF $HF_EVAL_REPO/e3/"; fi ;;
    *) fail "HF preflight (token, read or write)" ;;
esac

TIP="$(git ls-remote --heads "$REPO_URL" "$CLOUD_BRANCH" | cut -c1-7)"
[ -n "$TIP" ] || fail "branch $CLOUD_BRANCH not found on $REPO_URL"
say "remote $CLOUD_BRANCH tip $TIP (expected $CLOUD_EXPECTED)"
[ "$TIP" = "$CLOUD_EXPECTED" ] || say "WARN: Cloud's branch moved since 2026-12-18; the default-position check in the collector still guards the scenes"

# Installed environment = .venv-sim whose python imports isaaclab, simulator (from this checkout), leisaac, lerobot.
env_ready() {
    [ -x "$REPO_DIR/.venv-sim/bin/python" ] || { echo "no $REPO_DIR/.venv-sim/bin/python"; return 1; }
    (cd "$REPO_DIR" && source scripts/sim_env.sh >/dev/null 2>&1 \
        && python -c 'import pathlib, isaaclab, leisaac, lerobot, simulator; print(pathlib.Path(simulator.__file__).resolve())') \
        > "$WORK/env_ready.txt" 2>&1 || { echo "import check failed: $(tail -1 "$WORK/env_ready.txt")"; return 1; }
    grep -q "^$REPO_DIR/packages/simulator/" "$WORK/env_ready.txt" \
        || { echo "simulator imported from $(tail -1 "$WORK/env_ready.txt")"; return 1; }
}
if dry; then
    git -C "$REPO_DIR" fetch --quiet origin || fail "git fetch"
    say "local $CLOUD_REF = $(git -C "$REPO_DIR" rev-parse --short "$CLOUD_REF")"
    echo "[DRY_RUN] would run: git clone $REPO_URL ~/physical-ai26-course-project (or reuse T1's), git checkout $CLOUD_BRANCH"
    echo "[DRY_RUN] would check: .venv-sim imports isaaclab, leisaac, lerobot, simulator (this checkout) -> skip make install-sim"
    heavy make install-sim
else
    if [ -d "$REPO_DIR/.git" ]; then
        say "reusing $REPO_DIR (T1 or an earlier run)"; git -C "$REPO_DIR" fetch --quiet origin || fail "git fetch"
    else
        git clone "$REPO_URL" "$REPO_DIR" || fail "git clone"
    fi
    git -C "$REPO_DIR" checkout "$CLOUD_BRANCH" || fail "git checkout $CLOUD_BRANCH"
    say "checkout: $(git -C "$REPO_DIR" log --oneline -1)"
    if WHY="$(env_ready)"; then
        say "environment already installed ($(tail -1 "$WORK/env_ready.txt")): make install-sim skipped"
    else
        say "environment not ready ($WHY): running make install-sim"
        (cd "$REPO_DIR" && heavy make install-sim) || fail "make install-sim"
        WHY="$(env_ready)" || fail "environment still not ready after make install-sim: $WHY"
    fi
fi

for f in Makefile scripts/sim_env.sh scripts/datagen/collect_vision_blocks.py scripts/datagen/vision_block_probe.py \
         scripts/datagen/generate.py scripts/datagen/verify_two_view_batch.py \
         packages/simulator/src/simulator/utils/scene_factors.py \
         packages/simulator/src/simulator/tasks/template/single_arm_franka_cfg.py \
         packages/simulator/src/simulator/tasks/toy_blocks_collection/toy_blocks_collection_env_cfg.py; do
    have "$f" || fail "missing on Cloud's branch: $f"
done
say "required repository files present on Cloud's branch"
contains packages/simulator/src/simulator/tasks/toy_blocks_collection/toy_blocks_collection_env_cfg.py \
    "pos=(3.45, 0.82, 0.45)" || fail "task default green position is not the eval centre (3.45, 0.82)"
say "task default green position = eval centre (3.45, 0.82)"
# collect_t2_recovery.py relies on these names and values; check them before Isaac Sim starts
SF=packages/simulator/src/simulator/utils/scene_factors.py
SM=packages/simulator/src/simulator/datagen/state_machine/toy_blocks_collection.py
contains $SF '^def light_values' || fail "scene_factors.light_values missing"
contains $SF '^def env_prims' || fail "scene_factors.env_prims missing"
contains scripts/datagen/vision_block_probe.py '^HEIGHTS = ' || fail "vision_block_probe.HEIGHTS missing"
contains scripts/datagen/collect_vision_blocks.py 'env.recorder_manager = RecorderManager(None, env)' \
    || fail "collect_vision_blocks.py no longer swaps in RecorderManager(None, env) (the mechanism T2 reuses)"
for name in 'def _yaw_from_quat_wxyz' '^_PHASE_DURATIONS_PER_OBJECT = (250, 100, 30, 100, 250, 50, 30)' \
            '^_GRASP_XY_OFFSET_PER_OBJECT' '^_GRASP_Z_AT_CLOSE_PER_OBJECT' '^_GRASP_YAW_OFFSET_PER_OBJECT' \
            '_EE_BODY_NAME = "panda_hand"' '"panda_finger_joint1"' '"panda_finger_joint2"'; do
    contains $SM "$name" || fail "controller: '$name' not found"
done
contains packages/simulator/src/simulator/tasks/template/single_arm_franka_cfg.py 'offset=OffsetCfg(pos=\[0.0, 0.0, 0.1034\])' \
    || fail "end_effector TCP offset is not 0.1034 m (TCP_OFFSET_M in the collector)"
say "names and values used by collect_t2_recovery.py exist on Cloud's branch"

if dry; then
    echo "[DRY_RUN] would run: source scripts/sim_env.sh  (expects python = $REPO_DIR/.venv-sim/bin/python)"
    SIMPY=python3
else
    cd "$REPO_DIR" || fail "cd $REPO_DIR"
    # shellcheck disable=SC1091
    source scripts/sim_env.sh || fail "source scripts/sim_env.sh"
    [ "$(command -v python)" = "$REPO_DIR/.venv-sim/bin/python" ] || fail "python is $(command -v python), not .venv-sim"
    SIM_PKG="$(python -c 'import simulator, pathlib; print(pathlib.Path(simulator.__file__).resolve())')"
    say "simulator package: $SIM_PKG"
    [[ "$SIM_PKG" == "$REPO_DIR/packages/simulator/"* ]] || fail "simulator is imported from $SIM_PKG, not this checkout"
    SKIP="$(python -c 'import inspect, leisaac.enhance.managers.lerobot_recorder_manager as m; import re; print(re.search(r"_skip_frames = (\d+)", inspect.getsource(m)).group(1))' 2>/dev/null)"
    say "leisaac LeRobotRecorderManager _skip_frames = ${SKIP:-?} (the collector reads the live value; 5 on 2026-12-18)"
    SIMPY=python
fi
step_done

# ---------------------------------------------------------------------------------------------- step 4
begin 4 "T2 scripts from HF"
DL="$WORK/t2dl"
if [ "$T2_MISSING_ON_HF" = 1 ]; then
    mkdir -p "$DL/e3"; for f in "${T2_FILES[@]}"; do cp "$REPO_DIR/$f" "$DL/$f"; done
    say "DRY_RUN: copied local e3/ scripts to $DL (they are not on HF yet)"
else
    hf download "$HF_EVAL_REPO" "${T2_FILES[@]}" --repo-type dataset --local-dir "$DL" >/dev/null || fail "hf download of T2 scripts"
    say "downloaded ${T2_FILES[*]} to $DL"
fi
for f in "${T2_FILES[@]}"; do
    [ -s "$DL/$f" ] || fail "empty or missing after download: $f"
    [[ "$f" == *.py ]] && { python3 -I -m py_compile "$DL/$f" || fail "syntax error in $f"; }
    say "  $(sha256sum "$DL/$f" | cut -c1-12)  $f"
done
grep -q 'def run_miss' "$DL/e3/$COLLECTOR" && grep -q 'def restart_for_recovery' "$DL/e3/$COLLECTOR" \
    || fail "$COLLECTOR on HF is not the T2 version (run_miss / restart_for_recovery missing)"
PREVIEW="$(cd "$WORK" && "$SIMPY" -I "$DL/e3/preview_scenes.py" --collector "$DL/e3/$COLLECTOR" \
           --miss-csv "$DL/e3/miss_offsets.csv" --dataset "$WORK/no-dataset" --out "$WORK/scenes_preview.png" 2>&1)"
echo "$PREVIEW" | sed -n '1p;/^MISS_POINTS/p;/^If every/p;/^All /p;/^CHECKS/,$p'
grep -q "sha256\[:12\] $SCENE_HASH" <<<"$PREVIEW" || fail "scene list hash is not $SCENE_HASH"
grep -q "^MISS_POINTS = the 21 " <<<"$PREVIEW" || fail "MISS_POINTS do not match miss_offsets.csv"
grep -q "^CHECKS: PASS" <<<"$PREVIEW" || fail "preview_scenes checks did not pass"
if dry; then
    say "DRY_RUN: self-test of check_t2_dataset.py on synthetic datasets"
    for mode in good shut_bad fixed_light; do
        pdpy - "$WORK/synth-$mode" "$mode" "$DL/e3/check_t2_dataset.py" <<'EOF' || fail "synthetic dataset $mode"
import json, sys, importlib.util
from pathlib import Path
import pandas as pd
out, mode, checker = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
spec = importlib.util.spec_from_file_location("chk", checker)
chk = importlib.util.module_from_spec(spec); spec.loader.exec_module(chk)
(out / "meta").mkdir(parents=True); (out / "data/chunk-000").mkdir(parents=True)
feats = {k: {"dtype": d, "shape": s} for k, (d, s) in chk.EXPECTED_FEATURES.items()}
(out / "meta/info.json").write_text(json.dumps(dict(chk.EXPECTED_META, features=feats)))
rows, att = [], []
for ep in range(9):   # one episode per lighting cell and per green cell
    i, j = ep % 3, ep // 3
    light = (5000.0, 5600.0) if mode == "fixed_light" else (3400.0 + 1833.3 * i, 3600.0 + 1166.7 * j)
    green = [3.45 - 0.02 + 0.02 * i, 0.82 - 0.02 + 0.02 * j, 0.394]
    w0 = 0.03 if mode == "shut_bad" and ep == 4 else 0.0002
    for f in range(chk.T2_LENGTH):
        w = w0 if f == 0 else 0.08
        rows.append({"episode_index": ep, "frame_index": f, "lighting.rect_light": list(light),
                     "action": [0.0] * 7 + [1.0], "observation.state": [0.0] * 7 + [w / 2, w / 2],
                     "object_position.green_block": green, "object_position.blue_block": [3.33, 0.82, 0.385],
                     "object_position.red_block": [3.39, 0.72, 0.365]})
    att.append({"scene_id": f"T2-{ep:02d}-mid-x{i}-I{i}T{j}-m00", "success": True, "saved_episode_index": ep,
                "lighting": {"planned": list(light), "cell": f"I{i}T{j}"}, "recovery_success": True,
                "first_frame_w_mm": w0 * 1000, "expected_saved_frames": chk.T2_LENGTH,
                "miss": {"ok": True, "actual_dx_mm": 30.0, "actual_dy_mm": -15.0, "actual_dz_mm": -21.0, "dz_reached": True}})
pd.DataFrame(rows).to_parquet(out / "data/chunk-000/file-000.parquet")
(out / "attempts.jsonl").write_text("".join(json.dumps(a) + "\n" for a in att))
EOF
    done
    expect() {   # dataset expected_exit [check args]
        local ds=$1 want=$2; shift 2
        local out; out="$(pdpy "$DL/e3/check_t2_dataset.py" "$WORK/synth-$ds" --attempts "$WORK/synth-$ds/attempts.jsonl" "$@")"
        local got=$?
        say "  check $ds $* -> exit $got (want $want): $(grep -E '^(LIGHT_CELLS|FAIL)' <<<"$out" | head -2 | tr '\n' ' ')"
        [ "$got" = "$want" ]
    }
    expect good 0 --require-cells 9 || fail "self-test: good synthetic dataset should PASS"
    expect shut_bad 1 || fail "self-test: frame 0 with open fingers should FAIL"
    expect fixed_light 1 --require-cells 9 || fail "self-test: one lighting cell should FAIL --require-cells 9"
fi
if dry; then
    echo "[DRY_RUN] would copy: $DL/e3/$COLLECTOR -> $REPO_DIR/scripts/datagen/"
    echo "[DRY_RUN] would copy: $DL/e3/check_t2_dataset.py $DL/e3/preview_scenes.py $DL/e3/miss_offsets.csv -> $REPO_DIR/e3/"
else
    cp "$DL/e3/$COLLECTOR" "$REPO_DIR/scripts/datagen/" || fail "copy collector"
    mkdir -p "$REPO_DIR/e3" && cp "$DL/e3/check_t2_dataset.py" "$DL/e3/preview_scenes.py" "$DL/e3/miss_offsets.csv" "$REPO_DIR/e3/" \
        || fail "copy e3 scripts"
    say "collector in scripts/datagen/; check, preview and miss table in e3/"
fi
step_done

# ---------------------------------------------------------------------------------------------- step 5
begin 5 "trial: 2 scenes"
collect_part trial 0 2 2 || fail "$COLLECT_ERR"
TRIAL_ATTEMPTS="$GREEN_RESULT/attempts.jsonl"
read -r T_ATT T_OK T_MEAN T_NEXT < <(log_stats "$T2_LOG") || fail "cannot parse $T2_LOG"
say "TRIAL attempts=$T_ATT successes=$T_OK mean_attempt_s=$T_MEAN next_scene_start=$T_NEXT"
grep '^T2_RECORDER \|^T2_MISS \|^T2_ATTEMPT_DONE ' "$T2_LOG" | cut -c1-500
finish_part trial "$T_OK" 0 || say "WARN: trial checks failed (uploaded and marked CHECK FAIL)"
GATE=""
[ "$T_ATT" -gt 0 ] || GATE="no attempt finished"
[ -z "$GATE" ] && awk -v k="$T_OK" -v n="$T_ATT" -v r="$TRIAL_MIN_RATE" 'BEGIN { exit !(k / n < r) }' \
    && GATE="success rate $T_OK/$T_ATT < $TRIAL_MIN_RATE"
[ -z "$GATE" ] && [ "$T_MEAN" -gt "$TRIAL_MAX_MEAN_S" ] && GATE="mean attempt ${T_MEAN}s > ${TRIAL_MAX_MEAN_S}s"
if [ -n "$GATE" ]; then
    if [ "${T2_SKIP_TRIAL_GATE:-0}" = 1 ]; then
        say "trial gate would stop ($GATE), continuing because T2_SKIP_TRIAL_GATE=1"
    else
        say "trial gate: $GATE. Waiting for a decision; to continue anyway rerun with T2_SKIP_TRIAL_GATE=1"
        fail "trial gate: $GATE"
    fi
fi
step_done

# ---------------------------------------------------------------------------------------------- step 6
begin 6 "main collection to $TARGET demos"
# Step 6 never stops the run: problems are reported with STEP6_* markers.
NEED=$((TARGET - T_OK))
M_OK=0; M_NEXT=$T_NEXT; COLLECT_ERR=""
if collect_part part1 "$T_NEXT" "$NEED" 0 && read -r M_ATT M_OK M_MEAN M_NEXT < <(log_stats "$T2_LOG"); then
    say "MAIN attempts=$M_ATT successes=$M_OK mean_attempt_s=$M_MEAN next_scene_start=$M_NEXT"
else
    M_OK="$(count_successes)"
    echo "STEP6_COLLECT_FAILED ${COLLECT_ERR:-cannot parse $T2_LOG}; successes recorded: $M_OK"
fi
if [ "$M_OK" -eq 0 ]; then
    echo "STEP6_COLLECT_FAILED 0 successful demos in part1: step-6 upload skipped"
elif ! finish_part part1 "$M_OK" 9; then
    echo "STEP6_CHECK_FAILED $CHECK_REASON (part1 data uploaded, marked CHECK FAIL)"
fi
TOTAL=$((T_OK + M_OK))
say "T2_TOTAL collected $TOTAL successful demos (trial $T_OK + part1 $M_OK), target $TARGET"
[ "$TOTAL" -lt "$TARGET" ] && say "WARN: T2_SHORTFALL collected $TOTAL of $TARGET ($((TARGET - TOTAL)) missing); a follow-up run would start at scene $M_NEXT (T2_SCENE_START)"
if dry; then
    say "DRY_RUN: no attempts.jsonl to summarise (the collector is not run)"
else
    t2_summary "$TRIAL_ATTEMPTS" "$GREEN_RESULT/attempts.jsonl"
fi
step_done

echo "ALL_DONE"
say "total $(( ($(date +%s) - T_START) / 60 )) min"
upload_log "ALL_DONE"
