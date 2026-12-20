#!/usr/bin/env bash
# T1 green-row demos with evaluation-range lighting, end to end, on a GlowsAI L40S VM (image img-nlb95mqg, user glows).
# Copied from e2/run_all_on_vm.sh (2026-12-18): same setup, trial and collection steps, no evaluation.
#
#   bash ~/run_t1_on_vm.sh               real run: inside tmux, after `conda deactivate`, with HF_TOKEN exported
#   DRY_RUN=1 bash e2/run_t1_on_vm.sh    commands that start Isaac Sim or `make install-sim` are printed, not run;
#                                        every other check (paths, file names, HF read/write) runs as usual
#
# Steps: 1 user check + log   2 conda check   3 uv, clone, install, HF preflight   4 T1 scripts from HF
#        5 trial (2 scenes)   6 main collection to 24 demos + check + upload
# Differences from run_all_on_vm.sh:
#   - collector e2/collect_t1.py (eval-range lighting per scene, true block poses for the scripted controller)
#   - dataset check: e2/check_e2_dataset.py --lighting grid9 (the main part must cover all 9 lighting cells)
#   - private HF dataset mimimaomao11/toy-blocks-t1-green-rows; local dataset ids glows/toy-blocks-t1-green-rows-*
#   - log ~/t1_run.log, uploaded as t1_run.log; no model download, no evaluation (old step 7)
# Markers in the log: STEP_DONE:<n>  FAILED:<n> <reason>  ALL_DONE
#   Step 6 never stops the run: STEP6_CHECK_FAILED <reason> (data uploaded anyway) or STEP6_COLLECT_FAILED <reason>.
#   T1_TOTAL gives the demos collected; fewer than 24 only warns. T1_LIGHT_CELLS: lighting cells of all demos.
# The log is uploaded to HF mimimaomao11/toy-blocks-ella-eval/t1_run.log after every step and on failure.
#
# Resume: run the same command again. A collection part whose log already has E2_STOP is reused, not run again.
#   E2_SKIP_TRIAL_GATE=1   continue after the step-5 stop (trial success < 50 % or mean attempt > 6 min)
#   E2_TIME_LIMIT_MIN      per-collection-run time limit in minutes (default 150)
#   E2_DRY_SIMULATE        DRY_RUN only, for part1: check_fail | zero_success | collect_crash

DRY_RUN="${DRY_RUN:-0}"
set -o pipefail

# ---------------------------------------------------------------------------------------------- settings
REPO_URL=https://github.com/DiracRanma/physical-ai26-course-project.git
CLOUD_BRANCH=experiment/toy-blocks-two-view-20261210
CLOUD_EXPECTED=9dc6130                     # tip on 2026-12-18; a newer tip only warns
HF_EVAL_REPO=mimimaomao11/toy-blocks-ella-eval      # T1 scripts in, run log out
HF_T1_REPO=mimimaomao11/toy-blocks-t1-green-rows    # private dataset for the T1 demos
T1_FILES=(e2/collect_t1.py e2/check_e2_dataset.py e2/preview_scenes.py)
COLLECTOR=collect_t1.py
SCENE_HASH=7b61e169d277                    # sha256[:12] of the 30-scene list (preview_scenes.py), same as E2
TARGET=24                                  # successful T1 demos wanted (trial + main)
TRIAL_MIN_RATE=0.5                         # step 5 stops below this success rate ...
TRIAL_MAX_MEAN_S=360                       # ... or above this mean attempt time (6 min)
export E2_TIME_LIMIT_MIN="${E2_TIME_LIMIT_MIN:-150}"

dry() { [ "$DRY_RUN" = 1 ]; }
if dry; then
    REPO_DIR="${E2_REPO_DIR:-$(git -C "$(dirname "$(readlink -f "$0")")" rev-parse --show-toplevel)}"
    LOG="${T1_RUN_LOG:-$HOME/t1_run_dryrun.log}"
    HF_LOG_PATH=t1_run_dryrun.log          # keeps a dry run from overwriting the real t1_run.log on HF
    CLOUD_REF="origin/$CLOUD_BRANCH"       # files are read from git, nothing is cloned or checked out
else
    REPO_DIR="${E2_REPO_DIR:-$HOME/physical-ai26-course-project}"
    LOG="$HOME/t1_run.log"
    HF_LOG_PATH=t1_run.log
    CLOUD_REF=HEAD
fi
WORK="$(mktemp -d "${TMPDIR:-/tmp}/t1run.XXXXXX")"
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
          --commit-message "t1_run log: $1" >/dev/null 2>"$WORK/upload.err"; then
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
# Does a repository file on Cloud's branch contain a pattern? Not `show | grep -q`: under pipefail, grep -q exits at
# the first match, show can then die of SIGPIPE, and the pipeline reports failure although the pattern is there.
contains() { grep -q -- "$2" <<<"$(show "$1")"; }

# Summary of a collection log: attempts successes mean_attempt_s next_scene_start
log_stats() {
    python3 -I - "$1" <<'EOF'
import json, sys
lines = open(sys.argv[1], errors="replace").read().splitlines()
get = lambda tag: [json.loads(l.split(" ", 1)[1]) for l in lines if l.startswith(tag + " ")]
stop, done = get("E2_STOP"), get("E2_ATTEMPT_DONE")
if not stop:
    sys.exit("no E2_STOP line")
s = stop[-1]
mean = sum(d["attempt_s"] for d in done) / len(done) if done else 0
print(s["attempts"], s["accepted"], round(mean), s["next_scene_start"])
EOF
}

# A simulated collection log for DRY_RUN, in the format the collector prints.
fake_collect_log() {   # file start num_demos max_attempts mode(ok|zero_success|collect_crash)
    python3 -I - "$@" <<'EOF'
import json, sys
path, start, num, cap, mode = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
succeed = mode in ("ok", "check_fail")   # check_fail: collection succeeds, the dataset check fails
n = min(cap or 99, num, 30 - start) if succeed else min(cap or 99, 30 - start)
with open(path, "w") as f:
    f.write(f"[DRY_RUN] simulated collector output, mode={mode}, 300 s per attempt\n")
    f.write("E2_START " + json.dumps(dict(scenes=30, start=start, num_demos=num, max_attempts=cap,
            time_limit_min=150.0, startup_min=6.0, minutes_left=144.0)) + "\n")
    if mode == "collect_crash":
        f.write("Traceback (most recent call last):\n  ...\nRuntimeError: simulated crash before the first attempt\n")
        sys.exit(0)
    ok = 0
    for i in range(n):
        ok += succeed
        f.write("E2_ATTEMPT_DONE " + json.dumps(dict(attempt=f"scene-{start + i}", success=succeed,
                elapsed_min=6.0 + 5 * (i + 1), attempt_s=300, mean_attempt_s=300, accepted=ok,
                num_demos=num, scenes_left=30 - start - i - 1, est_attempts_left=0)) + "\n")
    f.write("E2_STOP " + json.dumps(dict(reason="simulated", attempts=n, accepted=ok,
            elapsed_min=6.0 + 5 * n, next_scene_start=start + n)) + "\n")
EOF
}

# DRY_RUN simulation mode for a part: E2_DRY_SIMULATE applies to part1 only.
sim_mode() { if dry && [ "$1" = part1 ]; then echo "${E2_DRY_SIMULATE:-ok}"; else echo ok; fi; }

# Successful attempts recorded in GREEN_RESULT/attempts.jsonl (used when a collector died without E2_STOP).
count_successes() {
    [ -f "$GREEN_RESULT/attempts.jsonl" ] || { echo 0; return; }
    python3 -I -c 'import json,sys; print(sum(bool(json.loads(l).get("success")) for l in open(sys.argv[1]) if l.strip()))' \
        "$GREEN_RESULT/attempts.jsonl"
}

# Run one collection part (or reuse it). Sets GREEN_RESULT, T1_REPO_ID, T1_LOG, DS for the part.
# Returns 1 with COLLECT_ERR set if the collector did not finish (no E2_STOP); the caller decides what to do.
collect_part() {   # part scene_start num_demos max_attempts
    local part=$1 start=$2 num=$3 cap=$4
    GREEN_RESULT="$REPO_DIR/outputs/course/t1-green-rows-$part"
    T1_REPO_ID="glows/toy-blocks-t1-green-rows-20261218-$part"
    T1_LOG="$REPO_DIR/outputs/course/t1-green-rows-$part.log"
    DS="$REPO_DIR/datasets/$T1_REPO_ID"
    dry && T1_LOG="$WORK/t1-green-rows-$part.log"
    if [ -f "$T1_LOG" ] && grep -q '^E2_STOP ' "$T1_LOG"; then
        say "part $part already finished, reusing $T1_LOG"; return 0
    fi
    if ! dry && [ -e "$GREEN_RESULT" ]; then
        COLLECT_ERR="$GREEN_RESULT exists but $T1_LOG has no E2_STOP (interrupted earlier run)"
        return 1
    fi
    say "collect part=$part E2_SCENE_START=$start num_demos=$num E2_MAX_ATTEMPTS=$cap time_limit=${E2_TIME_LIMIT_MIN}min"
    local cmd=(env "E2_SCENE_START=$start" "E2_MAX_ATTEMPTS=$cap" "GREEN_RESULT=$GREEN_RESULT"
               python -u "scripts/datagen/$COLLECTOR"
               --task HCIS-ToyBlocksCollection-SingleArm-v0 --device cuda --num_envs 1
               --headless --enable_cameras --seed 42 --num_demos "$num"
               --record --use_lerobot_recorder --lerobot_dataset_repo_id "$T1_REPO_ID")
    if dry; then
        heavy "${cmd[@]}"; echo "[DRY_RUN]   ... 2>&1 | tee $REPO_DIR/outputs/course/t1-green-rows-$part.log"
        fake_collect_log "$T1_LOG" "$start" "$num" "$cap" "$(sim_mode "$part")"
    else
        mkdir -p "$REPO_DIR/outputs/course"
        (cd "$REPO_DIR" && "${cmd[@]}") 2>&1 | tee "$T1_LOG"
        say "collector exit code ${PIPESTATUS[0]}"
    fi
    grep -q '^E2_STOP ' "$T1_LOG" || { COLLECT_ERR="collector for part $part ended without E2_STOP (see log above)"; return 1; }
}

# Verify a finished part, then upload dataset + logs to the private HF dataset.
# Returns 1 if a check failed (CHECK_REASON says which); the upload happens either way.
finish_part() {   # part successes required_light_cells
    local part=$1 ok=$2 cells=$3 checks=0
    CHECK_REASON=""
    if [ "$ok" -gt 0 ]; then
        local v=(python scripts/datagen/verify_two_view_batch.py "$DS" "$GREEN_RESULT/attempts.jsonl")
        local c=(python e2/check_e2_dataset.py "$DS" --attempts "$GREEN_RESULT/attempts.jsonl" --json "$GREEN_RESULT/t1_check.json"
                 --lighting grid9 --require-cells "$cells")
        if dry; then
            echo "[DRY_RUN] would run: ${v[*]} > $GREEN_RESULT/verify.json"
            echo "[DRY_RUN] would run: ${c[*]}"
            if [ "$(sim_mode "$part")" = check_fail ]; then
                checks=1; CHECK_REASON="E2_CHECK FAIL (simulated by E2_DRY_SIMULATE=check_fail)"; say "$CHECK_REASON"
            fi
        else
            (cd "$REPO_DIR" && "${v[@]}") | tee "$GREEN_RESULT/verify.json"
            grep -q '"verified": *true' "$GREEN_RESULT/verify.json" \
                || { checks=1; CHECK_REASON="verify_two_view_batch: not verified;"; say "VERIFY FAIL for $part"; }
            (cd "$REPO_DIR" && "${c[@]}") \
                || { checks=1; CHECK_REASON="$CHECK_REASON check_e2_dataset: FAIL (see $part-logs/t1_check.json)"; say "T1_CHECK FAIL for $part"; }
        fi
    else
        say "part $part has no successes: dataset checks skipped, uploading logs only"
    fi
    if dry; then
        echo "[DRY_RUN] would upload $DS -> $HF_T1_REPO/$part/ and $GREEN_RESULT -> $HF_T1_REPO/$part-logs/"
        return $checks
    fi
    cp "$T1_LOG" "$GREEN_RESULT/"
    hfpy "$HF_T1_REPO" "$part" "$DS" "$GREEN_RESULT" "$checks" <<'EOF' || fail "upload of part $part to $HF_T1_REPO failed"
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
                      commit_message=f"T1 {part}: {dest}{tag}")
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
    say "part $part uploaded to $HF_T1_REPO ($part/, $part-logs/)"
    return $checks
}

# Lighting cells of the successful attempts of all parts (planned cell from each summary).
light_cells() {   # attempts.jsonl files
    python3 -I - "$@" <<'EOF'
import json, sys
from collections import Counter
cells = Counter()
for path in sys.argv[1:]:
    try:
        lines = open(path).read().splitlines()
    except OSError:
        continue
    for line in lines:
        if line.strip():
            r = json.loads(line)
            if r.get("success"):
                cells[(r.get("lighting") or {}).get("cell")] += 1
print(f"T1_LIGHT_CELLS covered {sum(1 for c in cells if c)}/9 " + json.dumps(dict(sorted((str(k), v) for k, v in cells.items()))))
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
begin 2 "conda check"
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
step_done

# ---------------------------------------------------------------------------------------------- step 3
begin 3 "uv, HF preflight, clone, install"
if ! command -v uv >/dev/null; then
    say "installing uv"
    curl -LsSf https://astral.sh/uv/install.sh | sh || fail "uv install"
    export PATH="$HOME/.local/bin:$PATH"
fi
say "uv: $(uv --version)"
command -v nvidia-smi >/dev/null && say "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
say "disk: $(df -h "$HOME" | awk 'NR==2 {print $4 " free on " $6}')"

say "HF preflight (token, read $HF_EVAL_REPO, create/check private $HF_T1_REPO)"
hfpy "$HF_EVAL_REPO" "$HF_T1_REPO" "${T1_FILES[@]}" <<'EOF'
import sys
from huggingface_hub import HfApi
eval_repo, t1_repo, *t1_files = sys.argv[1:]
api = HfApi()
who = api.whoami()
role = (who.get("auth") or {}).get("accessToken", {}).get("role")
print(f"  token user={who['name']} role={role}")
files = set(api.list_repo_files(eval_repo, repo_type="dataset"))
print(f"  read {eval_repo}: {len(files)} files")
api.create_repo(t1_repo, repo_type="dataset", private=True, exist_ok=True)
private = api.repo_info(t1_repo, repo_type="dataset").private
print(f"  write {t1_repo}: create_repo ok, private={private}")
if not private:
    sys.exit(f"{t1_repo} exists and is PUBLIC; make it private first")
missing = [f for f in t1_files if f not in files]
print(f"  T1 scripts on HF: missing={missing}")
sys.exit(2 if missing else 0)
EOF
rc=$?
T1_MISSING_ON_HF=0
case $rc in
    0) ;;
    2) if dry; then T1_MISSING_ON_HF=1; say "WARN: T1 scripts not on HF yet; DRY_RUN uses the local $REPO_DIR/e2/ copies";
       else fail "T1 scripts missing on HF $HF_EVAL_REPO/e2/"; fi ;;
    *) fail "HF preflight (token, read or write)" ;;
esac

TIP="$(git ls-remote --heads "$REPO_URL" "$CLOUD_BRANCH" | cut -c1-7)"
[ -n "$TIP" ] || fail "branch $CLOUD_BRANCH not found on $REPO_URL"
say "remote $CLOUD_BRANCH tip $TIP (expected $CLOUD_EXPECTED)"
[ "$TIP" = "$CLOUD_EXPECTED" ] || say "WARN: Cloud's branch moved since 2026-12-18; the default-position check in the collector still guards the scenes"
if dry; then
    git -C "$REPO_DIR" fetch --quiet origin || fail "git fetch"
    say "local $CLOUD_REF = $(git -C "$REPO_DIR" rev-parse --short "$CLOUD_REF")"
    echo "[DRY_RUN] would run: git clone $REPO_URL ~/physical-ai26-course-project && git checkout $CLOUD_BRANCH"
    heavy make install-sim
else
    if [ -d "$REPO_DIR/.git" ]; then
        say "reusing $REPO_DIR"; git -C "$REPO_DIR" fetch --quiet origin || fail "git fetch"
    else
        git clone "$REPO_URL" "$REPO_DIR" || fail "git clone"
    fi
    git -C "$REPO_DIR" checkout "$CLOUD_BRANCH" || fail "git checkout $CLOUD_BRANCH"
    say "checkout: $(git -C "$REPO_DIR" log --oneline -1)"
    if [ -x "$REPO_DIR/.venv-sim/bin/python" ]; then
        say ".venv-sim exists, make install-sim skipped"
    else
        (cd "$REPO_DIR" && heavy make install-sim) || fail "make install-sim"
    fi
fi

for f in Makefile scripts/sim_env.sh scripts/datagen/collect_vision_blocks.py scripts/datagen/vision_block_probe.py \
         scripts/datagen/generate.py scripts/datagen/verify_two_view_batch.py \
         packages/simulator/src/simulator/utils/scene_factors.py \
         packages/simulator/src/simulator/tasks/toy_blocks_collection/toy_blocks_collection_env_cfg.py; do
    have "$f" || fail "missing on Cloud's branch: $f"
done
say "required repository files present on Cloud's branch"
contains packages/simulator/src/simulator/tasks/toy_blocks_collection/toy_blocks_collection_env_cfg.py \
    "pos=(3.45, 0.82, 0.45)" || fail "task default green position is not the eval centre (3.45, 0.82)"
say "task default green position = eval centre (3.45, 0.82)"
# collect_t1.py imports these names; check they exist on Cloud's branch before Isaac Sim starts
contains packages/simulator/src/simulator/utils/scene_factors.py '^def light_values' || fail "scene_factors.light_values missing"
contains packages/simulator/src/simulator/utils/scene_factors.py '^def env_prims' || fail "scene_factors.env_prims missing"
contains scripts/datagen/vision_block_probe.py '^HEIGHTS = ' || fail "vision_block_probe.HEIGHTS missing"
contains packages/simulator/src/simulator/datagen/state_machine/toy_blocks_collection.py 'def _yaw_from_quat_wxyz' \
    || fail "controller._yaw_from_quat_wxyz missing"
say "names used by collect_t1.py exist on Cloud's branch (light_values, env_prims, HEIGHTS, _yaw_from_quat_wxyz)"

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
    SIMPY=python
fi
step_done

# ---------------------------------------------------------------------------------------------- step 4
begin 4 "T1 scripts from HF"
DL="$WORK/t1dl"
if [ "$T1_MISSING_ON_HF" = 1 ]; then
    mkdir -p "$DL/e2"; for f in "${T1_FILES[@]}"; do cp "$REPO_DIR/$f" "$DL/$f"; done
    say "DRY_RUN: copied local e2/ scripts to $DL (they are not on HF yet)"
else
    hf download "$HF_EVAL_REPO" "${T1_FILES[@]}" --repo-type dataset --local-dir "$DL" >/dev/null || fail "hf download of T1 scripts"
    say "downloaded ${T1_FILES[*]} to $DL"
fi
for f in "${T1_FILES[@]}"; do
    [ -s "$DL/$f" ] || fail "empty or missing after download: $f"
    python3 -I -m py_compile "$DL/$f" || fail "syntax error in $f"
    say "  $(sha256sum "$DL/$f" | cut -c1-12)  $f"
done
grep -q 'def set_light' "$DL/e2/$COLLECTOR" && grep -q 'def true_pose' "$DL/e2/$COLLECTOR" \
    || fail "$COLLECTOR on HF is not the T1 version (set_light / true_pose missing)"
grep -q -- '--lighting' "$DL/e2/check_e2_dataset.py" || fail "check_e2_dataset.py on HF has no --lighting grid9 mode"
PREVIEW="$(cd "$WORK" && "$SIMPY" -I "$DL/e2/preview_scenes.py" --collector "$DL/e2/$COLLECTOR" \
           --dataset "$WORK/no-dataset" --out "$WORK/scenes_preview.png" 2>&1)"
echo "$PREVIEW" | sed -n '1p;/^CHECKS/p'
grep -q "sha256\[:12\] $SCENE_HASH" <<<"$PREVIEW" || fail "scene list hash is not $SCENE_HASH"
grep -q "^CHECKS: PASS" <<<"$PREVIEW" || fail "preview_scenes checks did not pass"
# Lighting plan: one light per scene, every 9 consecutive scenes cover the 3x3 grid once.
python3 -I - "$DL/e2/$COLLECTOR" <<'EOF' || fail "lighting plan check"
import math, random, sys
from collections import Counter
from itertools import combinations
src = open(sys.argv[1]).read()
ns = {"math": math, "random": random, "combinations": combinations}
exec(src[src.index("# --- BEGIN E2 SCENES"):src.index("# --- END E2 SCENES ---")], ns)
scenes, lights = ns["SCENES"], ns["LIGHTS"]
ok = len(lights) == len(scenes) and ns["make_lights"](len(scenes)) == lights
lo_i, hi_i = ns["LIGHT_INTENSITY"]; lo_t, hi_t = ns["LIGHT_TEMPERATURE_K"]
ok &= all(lo_i < i < hi_i and lo_t < t < hi_t for i, t, _ in lights)
for k in range(0, len(lights) - 8, 9):
    ok &= len({c for _, _, c in lights[k:k + 9]}) == 9
grid = Counter(c for _, _, c in lights)
print(f"  lighting plan: {len(lights)} scenes, seed {ns['T1_LIGHT_SEED']}, intensity {lo_i:g}-{hi_i:g}, {lo_t:g}-{hi_t:g} K")
print("  scenes per cell (rows: intensity thirds, columns: temperature thirds):")
for i in range(3):
    print("    " + "  ".join(f"{grid[f'I{i}T{j}']:2d}" for j in range(3)))
for k, ((label, _, _), (i, t, c)) in enumerate(zip(scenes, lights)):
    print(f"    {k:2d} {label:24s} {i:7.1f} {t:7.1f} K  {c}")
print("  LIGHT_PLAN", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
EOF
if dry; then
    say "DRY_RUN: self-test of check_e2_dataset.py --lighting grid9 on synthetic datasets"
    for mode in grid9 fixed bad_light; do
        pdpy - "$WORK/synth-$mode" "$mode" "$DL/e2/check_e2_dataset.py" <<'EOF' || fail "synthetic dataset $mode"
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
for ep in range(9):   # one episode per lighting cell (fixed: all 5000 / 5600 K)
    i, j = ep % 3, ep // 3
    light = (5000.0, 5600.0) if mode == "fixed" else (3400.0 + 1833.3 * i, 3600.0 + 1166.7 * j)
    for f in range(5):
        l = (light[0] + (300.0 if mode == "bad_light" and ep == 0 and f > 2 else 0.0), light[1])
        rows.append({"episode_index": ep, "frame_index": f, "lighting.rect_light": list(l),
                     "object_position.green_block": [3.45, 0.825, 0.4], "object_position.blue_block": [3.33, 0.82, 0.4],
                     "object_position.red_block": [3.39, 0.72, 0.4]})
    att.append({"scene_id": "E2-mid-dx00-dyp06-r1", "success": True, "saved_episode_index": ep,
                "lighting": {"planned": list(light), "cell": f"I{i}T{j}"}})
pd.DataFrame(rows).to_parquet(out / "data/chunk-000/file-000.parquet")
(out / "attempts.jsonl").write_text("".join(json.dumps(a) + "\n" for a in att))
EOF
    done
    expect() {   # dataset expected_exit [check args]
        local ds=$1 want=$2; shift 2
        local out; out="$(pdpy "$DL/e2/check_e2_dataset.py" "$WORK/synth-$ds" --attempts "$WORK/synth-$ds/attempts.jsonl" "$@")"
        local got=$?
        say "  check $ds $* -> exit $got (want $want): $(grep -E '^(LIGHT_CELLS|FAIL lighting|FAIL episode 0)' <<<"$out" | head -2 | tr '\n' ' ')"
        [ "$got" = "$want" ]
    }
    expect grid9 0 --lighting grid9 --require-cells 9 || fail "self-test: 9 cells should PASS"
    expect fixed 1 --lighting grid9 --require-cells 9 || fail "self-test: fixed light should FAIL grid9"
    expect bad_light 1 --lighting grid9 || fail "self-test: light changing within an episode should FAIL"
    expect fixed 0 || fail "self-test: default (E2) mode should PASS on fixed light"
fi
if dry; then
    echo "[DRY_RUN] would copy: $DL/e2/$COLLECTOR -> $REPO_DIR/scripts/datagen/"
    echo "[DRY_RUN] would copy: $DL/e2/check_e2_dataset.py $DL/e2/preview_scenes.py -> $REPO_DIR/e2/"
else
    cp "$DL/e2/$COLLECTOR" "$REPO_DIR/scripts/datagen/" || fail "copy collector"
    mkdir -p "$REPO_DIR/e2" && cp "$DL/e2/check_e2_dataset.py" "$DL/e2/preview_scenes.py" "$REPO_DIR/e2/" \
        || fail "copy e2 scripts"
    say "collector in scripts/datagen/; check and preview in e2/"
fi
step_done

# ---------------------------------------------------------------------------------------------- step 5
begin 5 "trial: 2 scenes"
collect_part trial 0 2 2 || fail "$COLLECT_ERR"
TRIAL_ATTEMPTS="$GREEN_RESULT/attempts.jsonl"
read -r T_ATT T_OK T_MEAN T_NEXT < <(log_stats "$T1_LOG") || fail "cannot parse $T1_LOG"
say "TRIAL attempts=$T_ATT successes=$T_OK mean_attempt_s=$T_MEAN next_scene_start=$T_NEXT"
dry || grep '^T1_LIGHT \|^GREEN_CAMERA_CHECK ' "$T1_LOG" | cut -c1-400
finish_part trial "$T_OK" 0 || say "WARN: trial checks failed (uploaded and marked CHECK FAIL)"
GATE=""
[ "$T_ATT" -gt 0 ] || GATE="no attempt finished"
[ -z "$GATE" ] && awk -v k="$T_OK" -v n="$T_ATT" -v r="$TRIAL_MIN_RATE" 'BEGIN { exit !(k / n < r) }' \
    && GATE="success rate $T_OK/$T_ATT < $TRIAL_MIN_RATE"
[ -z "$GATE" ] && [ "$T_MEAN" -gt "$TRIAL_MAX_MEAN_S" ] && GATE="mean attempt ${T_MEAN}s > ${TRIAL_MAX_MEAN_S}s"
if [ -n "$GATE" ]; then
    if [ "${E2_SKIP_TRIAL_GATE:-0}" = 1 ]; then
        say "trial gate would stop ($GATE), continuing because E2_SKIP_TRIAL_GATE=1"
    else
        say "trial gate: $GATE. Waiting for a decision; to continue anyway rerun with E2_SKIP_TRIAL_GATE=1"
        fail "trial gate: $GATE"
    fi
fi
step_done

# ---------------------------------------------------------------------------------------------- step 6
begin 6 "main collection to $TARGET demos"
# Step 6 never stops the run: problems are reported with STEP6_* markers.
NEED=$((TARGET - T_OK))
M_OK=0; M_NEXT=$T_NEXT; COLLECT_ERR=""
if collect_part part1 "$T_NEXT" "$NEED" 0 && read -r M_ATT M_OK M_MEAN M_NEXT < <(log_stats "$T1_LOG"); then
    say "MAIN attempts=$M_ATT successes=$M_OK mean_attempt_s=$M_MEAN next_scene_start=$M_NEXT"
else
    M_OK="$(count_successes)"
    echo "STEP6_COLLECT_FAILED ${COLLECT_ERR:-cannot parse $T1_LOG}; successes recorded: $M_OK"
fi
if [ "$M_OK" -eq 0 ]; then
    echo "STEP6_COLLECT_FAILED 0 successful demos in part1: step-6 upload skipped"
elif ! finish_part part1 "$M_OK" 9; then
    echo "STEP6_CHECK_FAILED $CHECK_REASON (part1 data uploaded, marked CHECK FAIL)"
fi
TOTAL=$((T_OK + M_OK))
say "T1_TOTAL collected $TOTAL successful demos (trial $T_OK + part1 $M_OK), target $TARGET"
[ "$TOTAL" -lt "$TARGET" ] && say "WARN: T1_SHORTFALL collected $TOTAL of $TARGET ($((TARGET - TOTAL)) missing); a follow-up run would start at scene $M_NEXT"
if dry; then
    say "DRY_RUN: no attempts.jsonl to count lighting cells from (the collector is not run)"
else
    light_cells "$TRIAL_ATTEMPTS" "$GREEN_RESULT/attempts.jsonl"
fi
step_done

echo "ALL_DONE"
say "total $(( ($(date +%s) - T_START) / 60 )) min"
upload_log "ALL_DONE"
