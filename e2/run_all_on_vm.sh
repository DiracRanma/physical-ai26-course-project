#!/usr/bin/env bash
# E2 green-row demos + E1e evaluation, end to end, on a GlowsAI L40S VM (image img-nlb95mqg, user glows).
#
#   bash ~/run_all_on_vm.sh               real run: inside tmux, after `conda deactivate`, with HF_TOKEN exported
#   DRY_RUN=1 bash e2/run_all_on_vm.sh    commands that start Isaac Sim or `make install-sim` are printed, not run;
#                                         every other check (paths, file names, HF read/write) runs as usual
#
# Steps: 1 user check + log   2 conda check   3 uv, clone, install, HF preflight   4 E2 scripts from HF
#        5 trial (2 scenes)   6 main collection to 24 demos + check + upload
#        7 E1e evaluation with Cloud's scripts/rollout_four_recorded.py (+ per-episode block positions) + upload
# Markers in the log: STEP_DONE:<n>  FAILED:<n> <reason>  ALL_DONE
#   Step 6 never stops the run: STEP6_CHECK_FAILED <reason> (data uploaded anyway) or STEP6_COLLECT_FAILED <reason>
#   (0 successes: step-6 upload skipped), then step 7 runs. E2_TOTAL gives the demos collected; fewer than 24 only warns.
# The log is uploaded to HF mimimaomao11/toy-blocks-ella-eval/e2_run.log after every step and on failure.
#
# Resume: run the same command again. A collection part whose log already has E2_STOP and an E1e JSONL with
# 48 episodes are reused, not run again.
#   E2_SKIP_TRIAL_GATE=1   continue after the step-5 stop (trial success < 50 % or mean attempt > 6 min)
#   E2_FROM_STEP=7         skip steps 5-6 (setup steps 1-4 always run)
#   E2_TIME_LIMIT_MIN      per-collection-run time limit in minutes (default 150)
#   E2_DRY_SIMULATE        DRY_RUN only, for part1: check_fail | zero_success | collect_crash

DRY_RUN="${DRY_RUN:-0}"
set -o pipefail

# ---------------------------------------------------------------------------------------------- settings
REPO_URL=https://github.com/DiracRanma/physical-ai26-course-project.git
CLOUD_BRANCH=experiment/toy-blocks-two-view-20261210
CLOUD_EXPECTED=9dc6130                     # tip on 2026-12-18; a newer tip only warns
HF_EVAL_REPO=mimimaomao11/toy-blocks-ella-eval      # E2 scripts in, run log + E1e results out
HF_E2_REPO=mimimaomao11/toy-blocks-e2-green-rows    # private dataset for the E2 demos
MODEL_REPO=physical-ai26-toy-blocks/toy-blocks-act-bluelift-lighting86-ft10k-20261217
E1E=E1e-lighting86-TE-48
E2_FILES=(e2/collect_e2_green_rows.py e2/check_e2_dataset.py e2/preview_scenes.py e2/stage_breakdown.py)
ROLLOUT=scripts/rollout_four_recorded.py    # Cloud's branch: rollout.py + per-episode diagnostics
DIAG=outputs/e1e-diag                       # --toy_blocks_diagnostics_dir, relative to the repository
SCENE_HASH=7b61e169d277                    # sha256[:12] of the 30-scene list (preview_scenes.py)
EVAL_SHA256=e14a0997c2c786ecbf1511824ad2f3ed17d164f7793d1e38441e28088ddb0813  # eval file used for E1-E1d
TARGET=24                                  # successful E2 demos wanted (trial + main)
TRIAL_MIN_RATE=0.5                         # step 5 stops below this success rate ...
TRIAL_MAX_MEAN_S=360                       # ... or above this mean attempt time (6 min)
export E2_TIME_LIMIT_MIN="${E2_TIME_LIMIT_MIN:-150}"
FROM_STEP="${E2_FROM_STEP:-1}"

dry() { [ "$DRY_RUN" = 1 ]; }
if dry; then
    REPO_DIR="${E2_REPO_DIR:-$(git -C "$(dirname "$(readlink -f "$0")")" rev-parse --show-toplevel)}"
    LOG="${E2_RUN_LOG:-$HOME/e2_run_dryrun.log}"
    HF_LOG_PATH=e2_run_dryrun.log          # keeps a dry run from overwriting the real e2_run.log on HF
    CLOUD_REF="origin/$CLOUD_BRANCH"       # files are read from git, nothing is cloned or checked out
else
    REPO_DIR="${E2_REPO_DIR:-$HOME/physical-ai26-course-project}"
    LOG="$HOME/e2_run.log"
    HF_LOG_PATH=e2_run.log
    CLOUD_REF=HEAD
fi
WORK="$(mktemp -d "${TMPDIR:-/tmp}/e2run.XXXXXX")"
STEP=0
T_START=$(date +%s)

# ---------------------------------------------------------------------------------------------- helpers
say() { echo "[$(date -u +%H:%M:%S) +$(( ($(date +%s) - T_START) / 60 ))m] $*"; }
hf() { uvx --quiet --from huggingface_hub hf "$@"; }
hfpy() { uv run --quiet --no-project --with huggingface_hub python -I - "$@"; }   # Python script on stdin

upload_log() {
    command -v uvx >/dev/null || { say "log upload skipped: uvx not installed yet"; return 0; }
    sleep 2   # let tee write the last lines
    if hf upload "$HF_EVAL_REPO" "$LOG" "$HF_LOG_PATH" --repo-type dataset \
          --commit-message "e2_run log: $1" >/dev/null 2>"$WORK/upload.err"; then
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

# Run one collection part (or reuse it). Sets GREEN_RESULT, E2_REPO_ID, E2_LOG, DS for the part.
# Returns 1 with COLLECT_ERR set if the collector did not finish (no E2_STOP); the caller decides what to do.
collect_part() {   # part scene_start num_demos max_attempts
    local part=$1 start=$2 num=$3 cap=$4
    GREEN_RESULT="$REPO_DIR/outputs/course/e2-green-rows-$part"
    E2_REPO_ID="glows/toy-blocks-e2-green-rows-20261218-$part"
    E2_LOG="$REPO_DIR/outputs/course/e2-green-rows-$part.log"
    DS="$REPO_DIR/datasets/$E2_REPO_ID"
    dry && E2_LOG="$WORK/e2-green-rows-$part.log"
    if [ -f "$E2_LOG" ] && grep -q '^E2_STOP ' "$E2_LOG"; then
        say "part $part already finished, reusing $E2_LOG"; return 0
    fi
    if ! dry && [ -e "$GREEN_RESULT" ]; then
        COLLECT_ERR="$GREEN_RESULT exists but $E2_LOG has no E2_STOP (interrupted earlier run)"
        return 1
    fi
    say "collect part=$part E2_SCENE_START=$start num_demos=$num E2_MAX_ATTEMPTS=$cap time_limit=${E2_TIME_LIMIT_MIN}min"
    local cmd=(env "E2_SCENE_START=$start" "E2_MAX_ATTEMPTS=$cap" "GREEN_RESULT=$GREEN_RESULT"
               python -u scripts/datagen/collect_e2_green_rows.py
               --task HCIS-ToyBlocksCollection-SingleArm-v0 --device cuda --num_envs 1
               --headless --enable_cameras --seed 42 --num_demos "$num"
               --record --use_lerobot_recorder --lerobot_dataset_repo_id "$E2_REPO_ID")
    if dry; then
        heavy "${cmd[@]}"; echo "[DRY_RUN]   ... 2>&1 | tee $REPO_DIR/outputs/course/e2-green-rows-$part.log"
        fake_collect_log "$E2_LOG" "$start" "$num" "$cap" "$(sim_mode "$part")"
    else
        mkdir -p "$REPO_DIR/outputs/course"
        (cd "$REPO_DIR" && "${cmd[@]}") 2>&1 | tee "$E2_LOG"
        say "collector exit code ${PIPESTATUS[0]}"
    fi
    grep -q '^E2_STOP ' "$E2_LOG" || { COLLECT_ERR="collector for part $part ended without E2_STOP (see log above)"; return 1; }
}

# Verify a finished part, then upload dataset + logs to the private HF dataset.
# Returns 1 if a check failed (CHECK_REASON says which); the upload happens either way.
finish_part() {   # part successes
    local part=$1 ok=$2 checks=0
    CHECK_REASON=""
    if [ "$ok" -gt 0 ]; then
        local v=(python scripts/datagen/verify_two_view_batch.py "$DS" "$GREEN_RESULT/attempts.jsonl")
        local c=(python e2/check_e2_dataset.py "$DS" --attempts "$GREEN_RESULT/attempts.jsonl" --json "$GREEN_RESULT/e2_check.json")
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
                || { checks=1; CHECK_REASON="$CHECK_REASON check_e2_dataset: FAIL (see $part-logs/e2_check.json)"; say "E2_CHECK FAIL for $part"; }
        fi
    else
        say "part $part has no successes: dataset checks skipped, uploading logs only"
    fi
    if dry; then
        echo "[DRY_RUN] would upload $DS -> $HF_E2_REPO/$part/ and $GREEN_RESULT -> $HF_E2_REPO/$part-logs/"
        return $checks
    fi
    cp "$E2_LOG" "$GREEN_RESULT/"
    hfpy "$HF_E2_REPO" "$part" "$DS" "$GREEN_RESULT" "$checks" <<'EOF' || fail "upload of part $part to $HF_E2_REPO failed"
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
                      commit_message=f"E2 {part}: {dest}{tag}")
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
    say "part $part uploaded to $HF_E2_REPO ($part/, $part-logs/)"
    return $checks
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

say "HF preflight (token, read $HF_EVAL_REPO and $MODEL_REPO, create/check private $HF_E2_REPO)"
hfpy "$HF_EVAL_REPO" "$MODEL_REPO" "$HF_E2_REPO" "${E2_FILES[@]}" <<'EOF'
import sys
from huggingface_hub import HfApi
eval_repo, model_repo, e2_repo, *e2_files = sys.argv[1:]
api = HfApi()
who = api.whoami()
role = (who.get("auth") or {}).get("accessToken", {}).get("role")
print(f"  token user={who['name']} role={role}")
files = set(api.list_repo_files(eval_repo, repo_type="dataset"))
print(f"  read {eval_repo}: {len(files)} files")
model = set(api.list_repo_files(model_repo))
need = {"config.json", "model.safetensors", "SHA256SUMS"}
print(f"  read {model_repo}: {sorted(model)}")
if not need <= model:
    sys.exit(f"model repo lacks {sorted(need - model)}")
api.create_repo(e2_repo, repo_type="dataset", private=True, exist_ok=True)
private = api.repo_info(e2_repo, repo_type="dataset").private
print(f"  write {e2_repo}: create_repo ok, private={private}")
if not private:
    sys.exit(f"{e2_repo} exists and is PUBLIC; make it private first")
missing = [f for f in e2_files if f not in files]
print(f"  E2 scripts on HF: missing={missing}")
sys.exit(2 if missing else 0)
EOF
rc=$?
E2_MISSING_ON_HF=0
case $rc in
    0) ;;
    2) if dry; then E2_MISSING_ON_HF=1; say "WARN: E2 scripts not on HF yet; DRY_RUN uses the local $REPO_DIR/e2/ copies";
       else fail "E2 scripts missing on HF $HF_EVAL_REPO/e2/"; fi ;;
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

for f in Makefile scripts/sim_env.sh "$ROLLOUT" eval/toy_blocks_collection_eval.py \
         scripts/datagen/collect_vision_blocks.py scripts/datagen/vision_block_probe.py \
         scripts/datagen/generate.py scripts/datagen/verify_two_view_batch.py \
         packages/simulator/src/simulator/tasks/toy_blocks_collection/toy_blocks_collection_env_cfg.py; do
    have "$f" || fail "missing on Cloud's branch: $f"
done
say "required repository files present on Cloud's branch"
show packages/simulator/src/simulator/tasks/toy_blocks_collection/toy_blocks_collection_env_cfg.py \
    | grep -q "pos=(3.45, 0.82, 0.45)" || fail "task default green position is not the eval centre (3.45, 0.82)"
say "task default green position = eval centre (3.45, 0.82)"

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
begin 4 "E2 scripts from HF"
DL="$WORK/e2dl"
if [ "$E2_MISSING_ON_HF" = 1 ]; then
    mkdir -p "$DL/e2"; for f in "${E2_FILES[@]}"; do cp "$REPO_DIR/$f" "$DL/$f"; done
    say "DRY_RUN: copied local e2/ scripts to $DL (they are not on HF yet)"
else
    hf download "$HF_EVAL_REPO" "${E2_FILES[@]}" --repo-type dataset --local-dir "$DL" >/dev/null || fail "hf download of E2 scripts"
    say "downloaded ${E2_FILES[*]} to $DL"
fi
for f in "${E2_FILES[@]}"; do
    [ -s "$DL/$f" ] || fail "empty or missing after download: $f"
    python3 -I -m py_compile "$DL/$f" || fail "syntax error in $f"
done
grep -q E2_TIME_LIMIT_MIN "$DL/e2/collect_e2_green_rows.py" || fail "collect_e2_green_rows.py on HF is the old version (no E2_TIME_LIMIT_MIN)"
PREVIEW="$(cd "$WORK" && "$SIMPY" -I "$DL/e2/preview_scenes.py" --collector "$DL/e2/collect_e2_green_rows.py" \
           --dataset "$WORK/no-dataset" --out "$WORK/scenes_preview.png" 2>&1)"
echo "$PREVIEW" | sed -n '1p;/^CHECKS/p'
echo "$PREVIEW" | grep -q "sha256\[:12\] $SCENE_HASH" || fail "scene list hash is not $SCENE_HASH"
echo "$PREVIEW" | grep -q "^CHECKS: PASS" || fail "preview_scenes checks did not pass"
if dry; then
    echo "[DRY_RUN] would copy: $DL/e2/collect_e2_green_rows.py -> $REPO_DIR/scripts/datagen/"
    echo "[DRY_RUN] would copy: $DL/e2/check_e2_dataset.py $DL/e2/preview_scenes.py $DL/e2/stage_breakdown.py -> $REPO_DIR/e2/"
else
    cp "$DL/e2/collect_e2_green_rows.py" "$REPO_DIR/scripts/datagen/" || fail "copy collector"
    mkdir -p "$REPO_DIR/e2" && cp "$DL/e2/check_e2_dataset.py" "$DL/e2/preview_scenes.py" "$DL/e2/stage_breakdown.py" "$REPO_DIR/e2/" \
        || fail "copy e2 scripts"
    say "collector in scripts/datagen/; check, preview and stage_breakdown in e2/"
fi
step_done

# ---------------------------------------------------------------------------------------------- step 5
if [ "$FROM_STEP" -le 5 ]; then
    begin 5 "trial: 2 scenes"
    collect_part trial 0 2 2 || fail "$COLLECT_ERR"
    read -r T_ATT T_OK T_MEAN T_NEXT < <(log_stats "$E2_LOG") || fail "cannot parse $E2_LOG"
    say "TRIAL attempts=$T_ATT successes=$T_OK mean_attempt_s=$T_MEAN next_scene_start=$T_NEXT"
    finish_part trial "$T_OK" || say "WARN: trial checks failed (uploaded and marked CHECK FAIL)"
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

    # ------------------------------------------------------------------------------------------ step 6
    begin 6 "main collection to $TARGET demos"
    # Step 6 never stops the run: problems are reported with STEP6_* markers and step 7 still runs.
    NEED=$((TARGET - T_OK))
    M_OK=0; M_NEXT=$T_NEXT; COLLECT_ERR=""
    if collect_part part1 "$T_NEXT" "$NEED" 0 && read -r M_ATT M_OK M_MEAN M_NEXT < <(log_stats "$E2_LOG"); then
        say "MAIN attempts=$M_ATT successes=$M_OK mean_attempt_s=$M_MEAN next_scene_start=$M_NEXT"
    else
        M_OK="$(count_successes)"
        echo "STEP6_COLLECT_FAILED ${COLLECT_ERR:-cannot parse $E2_LOG}; successes recorded: $M_OK"
    fi
    if [ "$M_OK" -eq 0 ]; then
        echo "STEP6_COLLECT_FAILED 0 successful demos in part1: step-6 upload skipped, continuing with step 7"
    elif ! finish_part part1 "$M_OK"; then
        echo "STEP6_CHECK_FAILED $CHECK_REASON (part1 data uploaded, marked CHECK FAIL); continuing with step 7"
    fi
    TOTAL=$((T_OK + M_OK))
    say "E2_TOTAL collected $TOTAL successful demos (trial $T_OK + part1 $M_OK), target $TARGET"
    [ "$TOTAL" -lt "$TARGET" ] && say "WARN: E2_SHORTFALL collected $TOTAL of $TARGET ($((TARGET - TOTAL)) missing); a follow-up run would start at scene $M_NEXT"
    step_done
else
    say "steps 5-6 skipped (E2_FROM_STEP=$FROM_STEP)"
fi

# ---------------------------------------------------------------------------------------------- step 7
begin 7 "evaluate $MODEL_REPO with temporal ensembling -> $E1E"
if ! dry; then git -C "$REPO_DIR" fetch --quiet origin main || fail "git fetch origin main"; fi
EVAL_FILE=eval/toy_blocks_collection_eval.py
# The rollout script is Cloud's rollout_four_recorded.py (not on main). The eval file must match main.
main_blob="$(git -C "$REPO_DIR" rev-parse "origin/main:$EVAL_FILE")"
if dry; then here_blob="$(git -C "$REPO_DIR" rev-parse "$CLOUD_REF:$EVAL_FILE")"; else here_blob="$(git -C "$REPO_DIR" hash-object "$EVAL_FILE")"; fi
if [ "$main_blob" = "$here_blob" ]; then
    say "$EVAL_FILE: same as main (${main_blob:0:12})"
else
    alt="${EVAL_FILE%.py}_main.py"
    say "$EVAL_FILE differs from main (${here_blob:0:12} vs ${main_blob:0:12}): using main's version as $alt"
    if dry; then echo "[DRY_RUN] would run: git show origin/main:$EVAL_FILE > $alt"
    else git -C "$REPO_DIR" show "origin/main:$EVAL_FILE" > "$REPO_DIR/$alt" || fail "git show origin/main:$EVAL_FILE"; fi
    EVAL_FILE="$alt"
fi
# On 2026-12-18 it is main's scripts/rollout.py plus added lines only (diagnostics recorder, snapshot option):
# no line of main's policy / action / JSONL code is removed or changed. Check that this still holds.
ROLLOUT_DIFF="$(diff <(git -C "$REPO_DIR" show "origin/main:scripts/rollout.py") <(show "$ROLLOUT"))"
ADDED="$(grep -c '^>' <<<"$ROLLOUT_DIFF")"; REMOVED="$(grep -c '^<' <<<"$ROLLOUT_DIFF")"
say "$ROLLOUT vs main's scripts/rollout.py: $ADDED lines added, $REMOVED removed or changed"
[ "$REMOVED" -eq 0 ] || say "WARN: ROLLOUT_DIFFERS_FROM_MAIN $REMOVED lines of main's rollout.py are changed in $ROLLOUT; results may not be comparable with E1-E1d"
ROLLOUT_SRC="$(show "$ROLLOUT")"
for flag in --task --policy_type --policy_checkpoint_path --policy_action_horizon --seed --num_envs --eval_rounds \
            --episode_length_s --toy_blocks_diagnostics_dir; do
    grep -q -- "\"$flag\"" <<<"$ROLLOUT_SRC" || fail "$ROLLOUT has no $flag"
done
grep -q '"lerobot-act"' <<<"$ROLLOUT_SRC" || fail "$ROLLOUT does not accept lerobot-act"
grep -q 'RolloutLogWriter(path, header)' <<<"$ROLLOUT_SRC" || fail "$ROLLOUT does not write the rollout JSONL"
grep -q 'block-positions.json' <<<"$ROLLOUT_SRC" || fail "$ROLLOUT does not write block-positions.json"
say "$ROLLOUT accepts every flag used below, writes the rollout JSONL and block-positions.json"

if dry; then CK="$WORK/checkpoints"; else CK="$REPO_DIR/checkpoints"; fi
BASE="$CK/lighting86"; TE="$CK/lighting86-te"
if dry; then
    hf download "$MODEL_REPO" config.json SHA256SUMS --local-dir "$BASE" >/dev/null || fail "hf download $MODEL_REPO (config)"
    (cd "$BASE" && grep ' config.json$' SHA256SUMS | sha256sum -c -) || fail "config.json checksum"
    say "DRY_RUN: downloaded config.json + SHA256SUMS only (model.safetensors 207 MB is fetched on the VM)"
    mkdir -p "$TE"; cp "$BASE/config.json" "$TE/"
else
    hf download "$MODEL_REPO" --local-dir "$BASE" >/dev/null || fail "hf download $MODEL_REPO"
    (cd "$BASE" && sha256sum -c SHA256SUMS) || fail "model checksum"
    rm -rf "$TE" && cp -r "$BASE" "$TE" && rm -rf "$TE/.cache" || fail "copy checkpoint"
fi
python3 -I - "$TE/config.json" <<'EOF' || fail "TE config edit"
import json, sys
p = sys.argv[1]
c = json.load(open(p))
before = {k: c.get(k) for k in ("type", "chunk_size", "n_action_steps", "temporal_ensemble_coeff")}
if c.get("type") != "act":
    sys.exit(f"not an ACT checkpoint: {c.get('type')}")
c["temporal_ensemble_coeff"], c["n_action_steps"] = 0.01, 1
json.dump(c, open(p, "w"), indent=2)
print("  TE copy config:", before, "->", {k: c[k] for k in ("n_action_steps", "temporal_ensemble_coeff")})
EOF

E1E_JSONL="$REPO_DIR/outputs/rollout/$E1E.jsonl"; E1E_LOG="$REPO_DIR/outputs/rollout/$E1E.log"
dry && { E1E_JSONL="$WORK/$E1E.jsonl"; E1E_LOG="$WORK/$E1E.log"; }
check_jsonl() {   # file -> prints "episodes successes eval_sha256"; fails if not 48 episodes or wrong eval file
    python3 -I - "$1" "$EVAL_SHA256" <<'EOF'
import json, sys
recs = [json.loads(l) for l in open(sys.argv[1])]
head = [r for r in recs if r.get("type") == "header"]
eps = [r for r in recs if r.get("type") == "episode"]
ok = sum(r.get("status") == "succeeded" for r in eps)
sha = head[0].get("eval_sha256") if head else None
print(f"  {sys.argv[1]}: header={bool(head)} episodes={len(eps)} succeeded={ok} "
      f"eval_sha256={str(sha)[:12]} checkpoint={head[0].get('checkpoint') if head else None}")
sys.exit(0 if head and len(eps) == 48 and sha == sys.argv[2] else 1)
EOF
}
if dry && [ -f "$REPO_DIR/outputs/rollout/ella-eval/E1d-A50k-TE-48.jsonl" ]; then
    say "DRY_RUN: self-test of the JSONL check on the existing E1d result"
    check_jsonl "$REPO_DIR/outputs/rollout/ella-eval/E1d-A50k-TE-48.jsonl" || fail "JSONL check self-test"
fi
if dry; then
    say "DRY_RUN: self-test of stage_breakdown.py on 2 synthetic episodes (1 success, 1 green never lifted)"
    python3 -I - "$WORK/diag-selftest" <<'EOF' || fail "synthetic diagnostics"
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
start = {"green_block": [0.03, -0.45, 0.031], "blue_block": [0.0, -0.33, 0.021], "red_block": [-0.1, -0.4, 0.001]}
boxed = {"green_block": [0.02, 0.0, 0.03], "blue_block": [-0.02, -0.04, 0.025], "red_block": [0.02, 0.0, 0.116]}
for name, status, path in (("episode-01", "succeeded", [start, {k: [v[0], v[1], v[2] + 0.15] for k, v in start.items()}, boxed]),
                           ("episode-02", "failed", [start, start])):
    (root / name).mkdir(parents=True)
    rec = {"status": status, "final_pre_reset": {"sim_seconds": 30.0, "box_frame_m": path[-1]},
           "samples": [{"sim_seconds": 0.25 * i, "box_frame_m": p} for i, p in enumerate(path)]}
    (root / name / "block-positions.json").write_text(json.dumps(rec))
EOF
    ST="$(python3 -I "$DL/e2/stage_breakdown.py" "$WORK/diag-selftest")" || fail "stage_breakdown self-test"
    grep -E '^\| (green not lifted|success) ' <<<"$ST"
    grep -q '^| success | 1/2' <<<"$ST" && grep -q '^| green not lifted | 1/2' <<<"$ST" \
        && grep -q 'disagrees with the rollout status: 0' <<<"$ST" || fail "stage_breakdown self-test gave the wrong stages"
fi

RCMD=(python "$ROLLOUT" --task "$EVAL_FILE" --policy_type lerobot-act --policy_checkpoint_path checkpoints/lighting86-te
      --policy_action_horizon 1 --seed 42 --num_envs 4 --eval_rounds 48 --episode_length_s 60
      --toy_blocks_diagnostics_dir "$DIAG" --headless --enable_cameras --device cuda)
if [ -f "$E1E_JSONL" ] && check_jsonl "$E1E_JSONL" >/dev/null; then
    say "$E1E_JSONL already complete, rollout skipped"
elif dry; then
    heavy "${RCMD[@]}"; echo "[DRY_RUN]   ... 2>&1 | tee $REPO_DIR/outputs/rollout/$E1E.log"
    echo "[DRY_RUN] would copy the 'per-episode log written to outputs/rollout/<time>.jsonl' file to $REPO_DIR/outputs/rollout/$E1E.jsonl"
else
    if [ -e "$REPO_DIR/$DIAG" ]; then   # the recorder creates episode-NN/ with exist_ok=False
        mv "$REPO_DIR/$DIAG" "$REPO_DIR/$DIAG.prev-$(date +%H%M%S)" && say "moved an earlier, incomplete $DIAG aside"
    fi
    (cd "$REPO_DIR" && "${RCMD[@]}") 2>&1 | tee "$E1E_LOG"
    say "rollout exit code ${PIPESTATUS[0]}"
    SRC="$(grep -o 'per-episode log written to [^;]*' "$E1E_LOG" | tail -1 | sed 's/per-episode log written to //')"
    [ -n "$SRC" ] && [ -f "$REPO_DIR/$SRC" ] || fail "rollout wrote no per-episode JSONL"
    cp "$REPO_DIR/$SRC" "$E1E_JSONL"
    grep 'Final success rate' "$E1E_LOG" | tail -1
fi
if dry; then
    echo "[DRY_RUN] would upload $E1E.jsonl and $E1E.log to $HF_EVAL_REPO/"
else
    check_jsonl "$E1E_JSONL" || fail "$E1E.jsonl is incomplete or used another eval file"
    hf upload "$HF_EVAL_REPO" "$E1E_JSONL" "$E1E.jsonl" --repo-type dataset --commit-message "$E1E rollout log" >/dev/null \
        || fail "upload $E1E.jsonl"
    hf upload "$HF_EVAL_REPO" "$E1E_LOG" "$E1E.log" --repo-type dataset --commit-message "$E1E console log" >/dev/null \
        || fail "upload $E1E.log"
    say "uploaded $E1E.jsonl and $E1E.log to $HF_EVAL_REPO"
fi

# Per-episode block positions (no videos, no images) and the first-failing-stage table -> HF e1e-diag/
STAGE_PY="$REPO_DIR/e2/stage_breakdown.py"; DIAG_DIR="$REPO_DIR/$DIAG"
dry && STAGE_PY="$DL/e2/stage_breakdown.py"
SB=(python3 -I "$STAGE_PY" "$DIAG_DIR" --jsonl "$E1E_JSONL" --md "$DIAG_DIR/stage_breakdown.md" --csv "$DIAG_DIR/stage_breakdown.csv")
if dry; then
    echo "[DRY_RUN] would run: ${SB[*]}"
    echo "[DRY_RUN] would upload $DIAG_DIR/episode-*/block-positions.json and stage_breakdown.{md,csv} -> $HF_EVAL_REPO/e1e-diag/ (no .mp4 / .jpg)"
else
    NPOS="$(find "$DIAG_DIR" -name block-positions.json 2>/dev/null | wc -l)"
    say "$DIAG: $NPOS block-positions.json files (expected 48), $(du -sh "$DIAG_DIR" | cut -f1) incl. videos (not uploaded)"
    [ "$NPOS" -eq 48 ] || say "WARN: E1E_DIAG_INCOMPLETE $NPOS of 48 block-positions.json"
    [ "$NPOS" -gt 0 ] || fail "no block-positions.json in $DIAG"
    "${SB[@]}" || say "WARN: stage_breakdown.py failed; block positions are still uploaded"
    hfpy "$HF_EVAL_REPO" "$DIAG_DIR" <<'EOF' || fail "upload of $DIAG to $HF_EVAL_REPO/e1e-diag failed"
import sys
from pathlib import Path
from huggingface_hub import HfApi
repo, d = sys.argv[1], Path(sys.argv[2])
patterns = ["episode-*/block-positions.json", "stage_breakdown.md", "stage_breakdown.csv"]
api = HfApi()
api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=d, path_in_repo="e1e-diag",
                  allow_patterns=patterns, commit_message="E1e: per-episode block positions and stage breakdown")
local = {f"e1e-diag/{p.relative_to(d).as_posix()}" for pat in patterns for p in d.glob(pat)}
remote = {f for f in api.list_repo_files(repo, repo_type="dataset") if f.startswith("e1e-diag/")}
print(f"  e1e-diag: {len(local)} files, missing on HF: {sorted(local - remote)[:5]}, "
      f"videos/images on HF: {sum(f.endswith(('.mp4', '.jpg')) for f in remote)}")
sys.exit(1 if local - remote else 0)
EOF
    say "uploaded block positions and stage breakdown to $HF_EVAL_REPO/e1e-diag/"
fi
step_done

echo "ALL_DONE"
say "total $(( ($(date +%s) - T_START) / 60 )) min"
upload_log "ALL_DONE"
