#!/usr/bin/env bash
# Three 48-episode evaluations (2b -> 2a -> 2c) on a GlowsAI L40S VM (image img-nlb95mqg, user glows).
# Copied from e2/run_all_on_vm.sh (2026-12-18): same setup steps; the E2 collection is removed and the E1e
# evaluation step is repeated for three policies / execution modes.
#
#   bash ~/run_eval_today.sh               real run: inside tmux, after `conda deactivate`, with HF_TOKEN exported
#   DRY_RUN=1 bash e2/run_eval_today.sh    commands that start Isaac Sim or `make install-sim` are printed, not run;
#                                          every other check (paths, file names, HF read/write, checksums of the
#                                          configs, analysis scripts on existing data) runs as usual
#
# Steps: 1 user check + log   2 conda check   3 uv, clone, install, HF preflight
#        4 scripts from HF, eval file / rollout checks, temporal-ensembling direction check
#        5 2b  lighting86 (bluelift-lighting86-ft10k), TE coeff +0.01, n_action_steps 1, horizon 1 -> E2b-lighting86-TE001-48
#        6 2a  A10K (act-checkpoints root), no TE, n_action_steps 1, horizon 1 (replan every step) -> E2a-A10k-replan-noTE-48
#        7 2c  A50K (checkpoints/act120-a-full/050000), TE coeff -0.01 (newer predictions weigh more),
#              n_action_steps 1, horizon 1 -> E2c-A50k-TEnew-48
# Every evaluation: Cloud's scripts/rollout_four_recorded.py with --toy_blocks_diagnostics_dir, the official
# eval/toy_blocks_collection_eval.py (main's version), seed 42, num_envs 4, eval_rounds 48, episode_length_s 60.
# After each evaluation (uploads go to HF dataset mimimaomao11/toy-blocks-ella-eval):
#   <RUN>.jsonl, <RUN>.log                            rollout JSONL and console log
#   <RUN>-diag/episode-NN/block-positions.json         per-episode block positions (no videos, no images)
#   <RUN>-diag/gripper/gripper_{episodes,events,timeseries}.csv   gripper opening from wrist.mp4 (e2/gripper_wrist.py)
#   <RUN>-diag/stage_breakdown.{md,csv}               first failing stage (e2/stage_breakdown.py), also printed
#   <RUN>-diag/factor/{summary.txt,per_episode.csv}    success vs start factors (e2/factor_success.py), also printed
# Markers in the log: STEP_DONE:<n>  FAILED:<n> <reason>  ALL_DONE
#   A failed evaluation step (5-7) prints FAILED:<n>, uploads the log and the next evaluation still runs;
#   the run then ends with EVAL_TODAY_INCOMPLETE instead of ALL_DONE. Steps 1-4 stop the run on failure.
#   A failed analysis (gripper / stage / factor) only warns (ANALYSIS_WARN); the JSONL is what counts.
# The log is uploaded to HF mimimaomao11/toy-blocks-ella-eval/eval_today_run.log after every step and on failure.
#
# Same VM after run_t1_on_vm.sh: step 3 reuses the checkout (no clone) and skips make install-sim when
# ~/physical-ai26-course-project/.venv-sim/bin/python exists; a broken .venv-sim still fails the simulator check.
#   E2_VM_REPO_DIR         DRY_RUN only: directory whose clone / install decision is shown (default the VM path)
#
# Resume: run the same command again. An evaluation whose JSONL already has 48 episodes is not run again
# (its analyses and uploads are redone).
#   EVAL_RUNS="2b 2a 2c"   which evaluations to run, in this order (default all three)

DRY_RUN="${DRY_RUN:-0}"
set -o pipefail

# ---------------------------------------------------------------------------------------------- settings
REPO_URL=https://github.com/DiracRanma/physical-ai26-course-project.git
CLOUD_BRANCH=experiment/toy-blocks-two-view-20261210
CLOUD_EXPECTED=9dc6130                     # tip on 2026-12-18; a newer tip only warns
HF_EVAL_REPO=mimimaomao11/toy-blocks-ella-eval      # scripts in, logs + results out
L86_REPO=physical-ai26-toy-blocks/toy-blocks-act-bluelift-lighting86-ft10k-20261217
ACT_REPO=physical-ai26-toy-blocks/toy-blocks-act-checkpoints-20261212-13   # root = A10K
A50K_SUB=checkpoints/act120-a-full/050000
CK_FILES=(config.json model.safetensors policy_postprocessor.json
          policy_postprocessor_step_0_unnormalizer_processor.safetensors policy_preprocessor.json
          policy_preprocessor_step_3_normalizer_processor.safetensors)
EVAL_SCRIPTS=(e2/stage_breakdown.py e2/factor_success.py e2/gripper_wrist.py e2/gripper_common.py)
ROLLOUT=scripts/rollout_four_recorded.py    # Cloud's branch: rollout.py + per-episode diagnostics
EVAL_SHA256=e14a0997c2c786ecbf1511824ad2f3ed17d164f7793d1e38441e28088ddb0813  # eval file used for E1-E1d
TE_OLD=0.01     # LeRobot / ACT default: w_i = exp(-c i), i = 0 oldest -> c > 0 weighs older predictions more
TE_NEW=-0.01    # c < 0 weighs newer predictions more (same strength, opposite direction)
EVAL_RUNS="${EVAL_RUNS:-2b 2a 2c}"

dry() { [ "$DRY_RUN" = 1 ]; }
if dry; then
    REPO_DIR="${E2_REPO_DIR:-$(git -C "$(dirname "$(readlink -f "$0")")" rev-parse --show-toplevel)}"
    LOG="${EVAL_RUN_LOG:-$HOME/eval_today_run_dryrun.log}"
    HF_LOG_PATH=eval_today_run_dryrun.log  # keeps a dry run from overwriting the real log on HF
    CLOUD_REF="origin/$CLOUD_BRANCH"       # files are read from git, nothing is cloned or checked out
else
    REPO_DIR="${E2_REPO_DIR:-$HOME/physical-ai26-course-project}"
    LOG="$HOME/eval_today_run.log"
    HF_LOG_PATH=eval_today_run.log
    CLOUD_REF=HEAD
fi
WORK="$(mktemp -d "${TMPDIR:-/tmp}/evaltoday.XXXXXX")"
STEP=0
T_START=$(date +%s)
FAILED_STEPS=()

# ---------------------------------------------------------------------------------------------- helpers
say() { echo "[$(date -u +%H:%M:%S) +$(( ($(date +%s) - T_START) / 60 ))m] $*"; }
hf() { uvx --quiet --from huggingface_hub hf "$@"; }
hfpy() { uv run --quiet --no-project --with huggingface_hub python -I - "$@"; }   # Python script on stdin
cvpy() { uv run --quiet --no-project --with opencv-python-headless --with pandas --with numpy python -I "$@"; }

upload_log() {
    command -v uvx >/dev/null || { say "log upload skipped: uvx not installed yet"; return 0; }
    sleep 2   # let tee write the last lines
    if hf upload "$HF_EVAL_REPO" "$LOG" "$HF_LOG_PATH" --repo-type dataset \
          --commit-message "eval_today log: $1" >/dev/null 2>"$WORK/upload.err"; then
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

# Download one checkpoint (all six files; DRY_RUN: config.json only), verify it against the repo's SHA256SUMS,
# copy it flat to $CK/<name> and set the execution mode in its config.json.
get_checkpoint() {   # repo subdir name te_coeff(null|number)
    local repo=$1 sub=$2 name=$3 coeff=$4 src="$CK/src-$3" dest="$CK/$3" files=() f
    for f in "${CK_FILES[@]}"; do
        if dry && [ "$f" != config.json ]; then continue; fi
        if [ "$sub" = . ]; then files+=("$f"); else files+=("$sub/$f"); fi
    done
    hf download "$repo" "${files[@]}" SHA256SUMS --local-dir "$src" >/dev/null || { EVAL_ERR="hf download $repo ${files[*]}"; return 1; }
    for f in "${files[@]}"; do
        grep -q . <<<"$(awk -v p="$f" '$2 == p' "$src/SHA256SUMS")" || { EVAL_ERR="$f not listed in $repo SHA256SUMS"; return 1; }
    done
    (cd "$src" && for f in "${files[@]}"; do awk -v p="$f" '$2 == p' SHA256SUMS; done | sha256sum -c --quiet -) \
        || { EVAL_ERR="checksum mismatch for $repo ${files[*]}"; return 1; }
    say "  $repo/$sub: ${#files[@]} file(s) match SHA256SUMS$(dry && echo ' (DRY_RUN: config.json only; model.safetensors is fetched on the VM)')"
    rm -rf "$dest" && mkdir -p "$dest" || { EVAL_ERR="mkdir $dest"; return 1; }
    for f in "${files[@]}"; do cp "$src/$f" "$dest/" || { EVAL_ERR="copy $f"; return 1; }; done
    python3 -I - "$dest/config.json" "$coeff" <<'EOF' || { EVAL_ERR="config edit for $name"; return 1; }
import json, sys
p, coeff = sys.argv[1], sys.argv[2]
c = json.load(open(p))
keys = ("type", "chunk_size", "n_action_steps", "temporal_ensemble_coeff")
before = {k: c.get(k) for k in keys}
if c.get("type") != "act":
    sys.exit(f"not an ACT checkpoint: {c.get('type')}")
c["temporal_ensemble_coeff"] = None if coeff == "null" else float(coeff)
c["n_action_steps"] = 1
json.dump(c, open(p, "w"), indent=2)
print("  config:", before, "->", {k: c[k] for k in keys[2:]})
EOF
}

# One evaluation: checkpoint, rollout (or reuse), checks, analyses, uploads. Returns 1 with EVAL_ERR set on failure.
run_eval() {   # run_name repo subdir te_coeff
    local run=$1 repo=$2 sub=$3 coeff=$4
    local ckname="${run%-48}" jsonl="$REPO_DIR/outputs/rollout/$run.jsonl" clog="$REPO_DIR/outputs/rollout/$run.log"
    local diag_rel="outputs/$run-diag" diag="$REPO_DIR/outputs/$run-diag"
    dry && { jsonl="$WORK/$run.jsonl"; clog="$WORK/$run.log"; }
    EVAL_ERR=""
    get_checkpoint "$repo" "$sub" "$ckname" "$coeff" || return 1
    local rcmd=(python "$ROLLOUT" --task "$EVAL_FILE" --policy_type lerobot-act --policy_checkpoint_path "checkpoints/$ckname"
                --policy_action_horizon 1 --seed 42 --num_envs 4 --eval_rounds 48 --episode_length_s 60
                --toy_blocks_diagnostics_dir "$diag_rel" --headless --enable_cameras --device cuda)
    if [ -f "$jsonl" ] && check_jsonl "$jsonl" >/dev/null; then
        say "$jsonl already complete, rollout skipped"
    elif dry; then
        heavy "${rcmd[@]}"; echo "[DRY_RUN]   ... 2>&1 | tee $REPO_DIR/outputs/rollout/$run.log"
        echo "[DRY_RUN] would copy the 'per-episode log written to outputs/rollout/<time>.jsonl' file to $REPO_DIR/outputs/rollout/$run.jsonl"
    else
        mkdir -p "$REPO_DIR/outputs/rollout"
        if [ -e "$diag" ]; then   # the recorder creates episode-NN/ with exist_ok=False
            mv "$diag" "$diag.prev-$(date +%H%M%S)" && say "moved an earlier, incomplete $diag_rel aside"
        fi
        (cd "$REPO_DIR" && "${rcmd[@]}") 2>&1 | tee "$clog"
        say "rollout exit code ${PIPESTATUS[0]}"
        local src
        src="$(grep -o 'per-episode log written to [^;]*' "$clog" | tail -1 | sed 's/per-episode log written to //')"
        [ -n "$src" ] && [ -f "$REPO_DIR/$src" ] || { EVAL_ERR="rollout wrote no per-episode JSONL (see $clog)"; return 1; }
        cp "$REPO_DIR/$src" "$jsonl"
        grep 'Final success rate' "$clog" | tail -1
        grep -q "\[SyncPolicy\] chunk_size=120, n_action_steps=1" "$clog" \
            || say "WARN: the console log does not show n_action_steps=1"
    fi
    if dry; then
        echo "[DRY_RUN] would check $run.jsonl (48 episodes, eval_sha256 ${EVAL_SHA256:0:12}) and upload it with $run.log to $HF_EVAL_REPO/"
        echo "[DRY_RUN] would run: ${CVPY_DESC} e2/gripper_wrist.py --diag $diag --label $run --out $diag/gripper"
        echo "[DRY_RUN] would run: python3 -I e2/stage_breakdown.py $diag --jsonl $jsonl --md $diag/stage_breakdown.md --csv $diag/stage_breakdown.csv"
        echo "[DRY_RUN] would run: python3 -I e2/factor_success.py $jsonl --out $diag/factor"
        echo "[DRY_RUN] would upload $diag/{episode-*/block-positions.json, gripper/*.csv, stage_breakdown.*, factor/*} -> $HF_EVAL_REPO/$run-diag/"
        return 0
    fi
    check_jsonl "$jsonl" || { EVAL_ERR="$run.jsonl is incomplete or used another eval file"; return 1; }
    hf upload "$HF_EVAL_REPO" "$jsonl" "$run.jsonl" --repo-type dataset --commit-message "$run rollout log" >/dev/null \
        || { EVAL_ERR="upload $run.jsonl"; return 1; }
    hf upload "$HF_EVAL_REPO" "$clog" "$run.log" --repo-type dataset --commit-message "$run console log" >/dev/null \
        || { EVAL_ERR="upload $run.log"; return 1; }
    say "uploaded $run.jsonl and $run.log to $HF_EVAL_REPO"

    local npos
    npos="$(find "$diag" -name block-positions.json 2>/dev/null | wc -l)"
    say "$diag_rel: $npos block-positions.json files (expected 48), $(du -sh "$diag" 2>/dev/null | cut -f1) incl. videos (not uploaded)"
    [ "$npos" -eq 48 ] || say "WARN: DIAG_INCOMPLETE $npos of 48 block-positions.json"
    [ "$npos" -gt 0 ] || { EVAL_ERR="no block-positions.json in $diag_rel"; return 1; }
    mkdir -p "$diag/gripper" "$diag/factor"
    say "gripper opening from wrist.mp4 (method of scripts/analysis/gripper_video_ella.py)"
    (cd "$REPO_DIR" && cvpy e2/gripper_wrist.py --diag "$diag" --label "$run" --out "$diag/gripper") \
        || say "ANALYSIS_WARN gripper_wrist.py failed for $run"
    say "first failing stage"
    if (cd "$REPO_DIR" && python3 -I e2/stage_breakdown.py "$diag" --jsonl "$jsonl" \
            --md "$diag/stage_breakdown.md" --csv "$diag/stage_breakdown.csv" >/dev/null); then
        cat "$diag/stage_breakdown.md"
    else
        say "ANALYSIS_WARN stage_breakdown.py failed for $run"
    fi
    say "success vs start factors"
    if (cd "$REPO_DIR" && python3 -I e2/factor_success.py "$jsonl" --out "$diag/factor" >/dev/null); then
        cat "$diag/factor/summary.txt"
    else
        say "ANALYSIS_WARN factor_success.py failed for $run"
    fi
    hfpy "$HF_EVAL_REPO" "$diag" "$run" <<'EOF' || { EVAL_ERR="upload of $diag_rel to $HF_EVAL_REPO/$run-diag failed"; return 1; }
import sys
from pathlib import Path
from huggingface_hub import HfApi
repo, d, run = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
patterns = ["episode-*/block-positions.json", "gripper/*.csv", "stage_breakdown.md", "stage_breakdown.csv",
            "factor/summary.txt", "factor/per_episode.csv"]
api = HfApi()
api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=d, path_in_repo=f"{run}-diag",
                  allow_patterns=patterns, commit_message=f"{run}: block positions, gripper CSV, stage and factor tables")
local = {f"{run}-diag/{p.relative_to(d).as_posix()}" for pat in patterns for p in d.glob(pat)}
remote = {f for f in api.list_repo_files(repo, repo_type="dataset") if f.startswith(f"{run}-diag/")}
print(f"  {run}-diag: {len(local)} files, missing on HF: {sorted(local - remote)[:5]}, "
      f"videos/images on HF: {sum(f.endswith(('.mp4', '.jpg')) for f in remote)}")
sys.exit(1 if local - remote else 0)
EOF
    say "uploaded block positions, gripper CSV, stage and factor tables to $HF_EVAL_REPO/$run-diag/"
}

# ---------------------------------------------------------------------------------------------- step 1
STEP=1
if ! dry && [ "$(whoami)" != glows ]; then
    echo "FAILED:1 whoami=$(whoami): run this only on the GlowsAI VM (user glows)"; exit 1
fi
exec > >(tee -a "$LOG") 2>&1
begin 1 "user check and log"
say "DRY_RUN=$DRY_RUN user=$(whoami) host=$(hostname) log=$LOG repo=$REPO_DIR work=$WORK EVAL_RUNS='$EVAL_RUNS'"
dry && say "DRY_RUN: whoami check skipped"
for r in $EVAL_RUNS; do case $r in 2a|2b|2c) ;; *) fail "unknown evaluation '$r' in EVAL_RUNS (use 2b 2a 2c)";; esac; done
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

say "HF preflight (token, read/write $HF_EVAL_REPO, read $L86_REPO and $ACT_REPO)"
hfpy "$HF_EVAL_REPO" "$L86_REPO" "$ACT_REPO" "$A50K_SUB" "${EVAL_SCRIPTS[@]}" <<'EOF'
import sys
from huggingface_hub import HfApi
eval_repo, l86, act, a50k, *scripts = sys.argv[1:]
api = HfApi()
who = api.whoami()
role = (who.get("auth") or {}).get("accessToken", {}).get("role")
print(f"  token user={who['name']} role={role}")
if role not in (None, "write", "fineGrained"):
    sys.exit(f"token role {role}: uploads need a write token")
files = set(api.list_repo_files(eval_repo, repo_type="dataset"))
print(f"  read {eval_repo}: {len(files)} files")
need = {"config.json", "model.safetensors", "SHA256SUMS"}
for repo, prefix in ((l86, ""), (act, ""), (act, a50k + "/")):
    have = set(api.list_repo_files(repo))
    lack = sorted(f for f in need if (f if f == "SHA256SUMS" else prefix + f) not in have)
    print(f"  read {repo}/{prefix or '.'}: {'ok' if not lack else 'MISSING ' + str(lack)}")
    if lack:
        sys.exit(f"{repo} lacks {lack}")
missing = [f for f in scripts if f not in files]
print(f"  evaluation scripts on HF: missing={missing}")
sys.exit(2 if missing else 0)
EOF
rc=$?
SCRIPTS_MISSING_ON_HF=0
case $rc in
    0) ;;
    2) if dry; then SCRIPTS_MISSING_ON_HF=1; say "WARN: scripts not on HF yet; DRY_RUN uses the local $REPO_DIR/e2/ copies";
       else fail "evaluation scripts missing on HF $HF_EVAL_REPO/e2/"; fi ;;
    *) fail "HF preflight (token, read or write)" ;;
esac

TIP="$(git ls-remote --heads "$REPO_URL" "$CLOUD_BRANCH" | cut -c1-7)"
[ -n "$TIP" ] || fail "branch $CLOUD_BRANCH not found on $REPO_URL"
say "remote $CLOUD_BRANCH tip $TIP (expected $CLOUD_EXPECTED)"
[ "$TIP" = "$CLOUD_EXPECTED" ] || say "WARN: Cloud's branch moved since 2026-12-18; the rollout checks in step 4 still apply"
# Same VM after run_t1_on_vm.sh: the checkout and .venv-sim are already there, so clone and install are skipped.
# The decision depends only on these two paths; DRY_RUN applies it to E2_VM_REPO_DIR (default: the VM path).
setup_plan() {   # repo dir -> CLONE_PLAN (reuse|clone), INSTALL_PLAN (skip|install)
    if [ -d "$1/.git" ]; then CLONE_PLAN=reuse; else CLONE_PLAN=clone; fi
    if [ -x "$1/.venv-sim/bin/python" ]; then INSTALL_PLAN=skip; else INSTALL_PLAN=install; fi
}
if dry; then
    git -C "$REPO_DIR" fetch --quiet origin || fail "git fetch"
    say "local $CLOUD_REF = $(git -C "$REPO_DIR" rev-parse --short "$CLOUD_REF")"
    VM_REPO_DIR="${E2_VM_REPO_DIR:-$HOME/physical-ai26-course-project}"
    setup_plan "$VM_REPO_DIR"
    say "DRY_RUN: setup plan for $VM_REPO_DIR: SETUP_CLONE=$CLONE_PLAN SETUP_INSTALL=$INSTALL_PLAN"
    if [ "$CLONE_PLAN" = reuse ]; then
        echo "[DRY_RUN] would run: git -C $VM_REPO_DIR fetch origin && git -C $VM_REPO_DIR checkout $CLOUD_BRANCH   (no clone)"
    else
        echo "[DRY_RUN] would run: git clone $REPO_URL $VM_REPO_DIR && git -C $VM_REPO_DIR checkout $CLOUD_BRANCH"
    fi
    if [ "$INSTALL_PLAN" = skip ]; then
        echo "[DRY_RUN] make install-sim skipped: $VM_REPO_DIR/.venv-sim/bin/python exists"
    else
        heavy make install-sim
    fi
else
    setup_plan "$REPO_DIR"
    say "setup plan for $REPO_DIR: SETUP_CLONE=$CLONE_PLAN SETUP_INSTALL=$INSTALL_PLAN"
    if [ "$CLONE_PLAN" = reuse ]; then
        say "reusing $REPO_DIR (no clone)"; git -C "$REPO_DIR" fetch --quiet origin || fail "git fetch"
    else
        git clone "$REPO_URL" "$REPO_DIR" || fail "git clone"
    fi
    git -C "$REPO_DIR" checkout "$CLOUD_BRANCH" || fail "git checkout $CLOUD_BRANCH"
    say "checkout: $(git -C "$REPO_DIR" log --oneline -1)"
    if [ "$INSTALL_PLAN" = skip ]; then
        say ".venv-sim exists, make install-sim skipped"
    else
        (cd "$REPO_DIR" && heavy make install-sim) || fail "make install-sim"
    fi
fi

for f in Makefile scripts/sim_env.sh "$ROLLOUT" eval/toy_blocks_collection_eval.py \
         packages/simulator/src/simulator/tasks/toy_blocks_collection/toy_blocks_collection_env_cfg.py; do
    have "$f" || fail "missing on Cloud's branch: $f"
done
say "required repository files present on Cloud's branch"

if dry; then
    echo "[DRY_RUN] would run: source scripts/sim_env.sh  (expects python = $REPO_DIR/.venv-sim/bin/python)"
    SIMPY=python3
    TEPY="$REPO_DIR/.venv/bin/python"      # local LeRobot for the direction check
else
    cd "$REPO_DIR" || fail "cd $REPO_DIR"
    # shellcheck disable=SC1091
    source scripts/sim_env.sh || fail "source scripts/sim_env.sh"
    [ "$(command -v python)" = "$REPO_DIR/.venv-sim/bin/python" ] || fail "python is $(command -v python), not .venv-sim"
    SIM_PKG="$(python -c 'import simulator, pathlib; print(pathlib.Path(simulator.__file__).resolve())')"
    say "simulator package: $SIM_PKG"
    [[ "$SIM_PKG" == "$REPO_DIR/packages/simulator/"* ]] || fail "simulator is imported from $SIM_PKG, not this checkout"
    SIMPY=python
    TEPY=python                             # .venv-sim: the LeRobot the rollout uses
fi
step_done

# ---------------------------------------------------------------------------------------------- step 4
begin 4 "scripts from HF, eval file and rollout checks, temporal-ensembling direction"
DL="$WORK/evaldl"
if [ "$SCRIPTS_MISSING_ON_HF" = 1 ]; then
    mkdir -p "$DL/e2"; for f in "${EVAL_SCRIPTS[@]}"; do cp "$REPO_DIR/$f" "$DL/$f"; done
    say "DRY_RUN: copied local e2/ scripts to $DL (they are not on HF yet)"
else
    hf download "$HF_EVAL_REPO" "${EVAL_SCRIPTS[@]}" --repo-type dataset --local-dir "$DL" >/dev/null || fail "hf download of evaluation scripts"
    say "downloaded ${EVAL_SCRIPTS[*]} to $DL"
fi
for f in "${EVAL_SCRIPTS[@]}"; do
    [ -s "$DL/$f" ] || fail "empty or missing after download: $f"
    python3 -I -m py_compile "$DL/$f" || fail "syntax error in $f"
    say "  $(sha256sum "$DL/$f" | cut -c1-12)  $f"
done
grep -q 'def run_diag' "$DL/e2/gripper_wrist.py" || fail "gripper_wrist.py on HF has no --diag mode"
if dry; then
    echo "[DRY_RUN] would copy: ${EVAL_SCRIPTS[*]} from $DL -> $REPO_DIR/e2/"
    CVPY_DESC="uv run --no-project --with opencv-python-headless --with pandas --with numpy python -I"
else
    mkdir -p "$REPO_DIR/e2" && for f in "${EVAL_SCRIPTS[@]}"; do cp "$DL/$f" "$REPO_DIR/$f" || fail "copy $f"; done
    say "analysis scripts in $REPO_DIR/e2/"
fi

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
grep -q 'f"{camera}.mp4"' <<<"$ROLLOUT_SRC" || fail "$ROLLOUT does not write wrist.mp4 (needed for the gripper CSV)"
say "$ROLLOUT accepts every flag used below, writes the rollout JSONL, block-positions.json and wrist.mp4"

# Step 0 of the plan, checked on the LeRobot the rollout uses: w_i = exp(-coeff * i), i = 0 the oldest prediction.
say "temporal-ensembling direction (LeRobot ACTTemporalEnsembler)"
if [ -x "$(command -v "$TEPY")" ]; then
    "$TEPY" -I - "$TE_OLD" "$TE_NEW" <<'EOF' || fail "temporal-ensembling direction check"
import sys, inspect
import torch
import lerobot
from lerobot.policies.act.modeling_act import ACTTemporalEnsembler
old, new = float(sys.argv[1]), float(sys.argv[2])
doc = inspect.getdoc(ACTTemporalEnsembler.__init__) or ""
line = next((l.strip() for l in doc.splitlines() if "w₀ is the oldest" in l or "oldest action" in l), "(not found)")
print(f"  lerobot {lerobot.__version__}: {line}")
out = {}
for c in (old, new):
    e = ACTTemporalEnsembler(c, 120)
    for k in range(200):   # call k predicts the constant k: the output at step 199 averages calls 80 (oldest) .. 199 (newest)
        y = e.update(torch.full((1, 120, 1), float(k)))
    out[c] = y.item()
print(f"  output at step 199 (plain mean of calls 80..199 = 139.5): coeff {old:+g} -> {out[old]:.1f}, coeff {new:+g} -> {out[new]:.1f}")
ok = out[old] < 139.5 < out[new]
print(f"  TE_DIRECTION {'PASS' if ok else 'FAIL'}: {old:+g} weighs older predictions more, {new:+g} newer")
sys.exit(0 if ok else 1)
EOF
else
    say "WARN: no python with LeRobot at $TEPY; direction check skipped"
fi

if dry; then
    CK="$WORK/checkpoints"
    if [ -f "$REPO_DIR/outputs/rollout/ella-eval/E1d-A50k-TE-48.jsonl" ]; then
        say "DRY_RUN: self-test of the JSONL check and factor_success.py on the existing E1d result"
        check_jsonl "$REPO_DIR/outputs/rollout/ella-eval/E1d-A50k-TE-48.jsonl" || fail "JSONL check self-test"
        python3 -I "$DL/e2/factor_success.py" "$REPO_DIR/outputs/rollout/ella-eval/E1d-A50k-TE-48.jsonl" --out "$WORK/factor-selftest" >/dev/null \
            || fail "factor_success self-test"
        grep -m3 -E 'E1d|succe' "$WORK/factor-selftest/summary.txt" | sed 's/^/    /'
    fi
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
    VID="$REPO_DIR/outputs/ella-videos-E1b/videos-E1b"
    if [ -d "$VID" ]; then
        say "DRY_RUN: self-test of gripper_wrist.py --diag on the 8 recorded E1b episodes"
        mkdir -p "$WORK/gripper-selftest"
        cvpy "$DL/e2/gripper_wrist.py" --diag "$VID" --label E1b-selftest --out "$WORK/gripper-selftest" | tail -1 \
            || fail "gripper_wrist self-test"
        grep -q . "$WORK/gripper-selftest/gripper_events.csv" || fail "gripper_wrist self-test wrote no events"
        REF="$REPO_DIR/results/2026-12-18_gripper-behavior/ella_events.csv"
        if [ -f "$REF" ]; then
            python3 -I - "$REF" "$WORK/gripper-selftest/gripper_events.csv" <<'EOF' || fail "gripper_wrist events differ from the E1b analysis"
import csv, sys
ref = [{k: v for k, v in r.items() if k not in ("group", "checkpoint")} for r in csv.DictReader(open(sys.argv[1]))]
new = [{k: v for k, v in r.items() if k != "group"} for r in csv.DictReader(open(sys.argv[2]))]
same = len(ref) == len(new) and all(all(n.get(k) == v for k, v in r.items()) for r, n in zip(ref, new))
print(f"  close events: E1b analysis {len(ref)}, gripper_wrist.py {len(new)}, identical={same}")
sys.exit(0 if same else 1)
EOF
        fi
    fi
else
    CK="$REPO_DIR/checkpoints"
fi
step_done

# ---------------------------------------------------------------------------------------------- steps 5-7
step_of() { case $1 in 2b) echo 5;; 2a) echo 6;; 2c) echo 7;; esac; }
for r in $EVAL_RUNS; do
    case $r in
        2b) begin "$(step_of 2b)" "2b: lighting86, TE coeff $TE_OLD, n_action_steps 1, horizon 1"
            args=(E2b-lighting86-TE001-48 "$L86_REPO" . "$TE_OLD") ;;
        2a) begin "$(step_of 2a)" "2a: A10K, no TE, n_action_steps 1, horizon 1 (replan every step)"
            args=(E2a-A10k-replan-noTE-48 "$ACT_REPO" . null) ;;
        2c) begin "$(step_of 2c)" "2c: A50K, TE coeff $TE_NEW (newer predictions weigh more), n_action_steps 1, horizon 1"
            args=(E2c-A50k-TEnew-48 "$ACT_REPO" "$A50K_SUB" "$TE_NEW") ;;
    esac
    if run_eval "${args[@]}"; then
        step_done
    else
        echo "FAILED:$STEP ${args[0]}: $EVAL_ERR"
        FAILED_STEPS+=("$STEP")
        upload_log "FAILED:$STEP"
        say "continuing with the next evaluation"
    fi
done

if [ "${#FAILED_STEPS[@]}" -gt 0 ]; then
    echo "EVAL_TODAY_INCOMPLETE failed steps: ${FAILED_STEPS[*]}"
    say "total $(( ($(date +%s) - T_START) / 60 )) min"
    upload_log "INCOMPLETE"
    exit 1
fi
echo "ALL_DONE"
say "total $(( ($(date +%s) - T_START) / 60 )) min"
upload_log "ALL_DONE"
