#!/usr/bin/env bash
# One 48-episode evaluation (2d) of Cloud's best model on the GlowsAI L40S VM (user glows), on its own.
# Copied from e2/run_eval_today.sh (2026-12-18): same rollout, eval file and analyses, but only one run, no clone,
# no install, and a model repo without SHA256SUMS (files are checked against the Hub's sha256 / git blob ids).
#
#   bash ~/run_eval_2d.sh               real run, inside tmux; asks for the HF token (not echoed) if HF_TOKEN is unset
#   DRY_RUN=1 bash e2/run_eval_2d.sh    Isaac Sim is not started; every other check runs (HF read, model download
#                                       and checksums, decoder-layer check, analysis self-tests)
#
# 2d: physical-ai26-toy-blocks/toy-blocks-act-decoder2-lighting86-expert3-50k-temporal001-20261218
#     n_decoder_layers 2 (from the model's own config.json, checked after loading), temporal_ensemble_coeff 0.01,
#     n_action_steps 1, --policy_action_horizon 1  (same execution mode as 2b)
#     official eval file (main's version), seed 42, num_envs 4, eval_rounds 48, episode_length_s 60,
#     --toy_blocks_diagnostics_dir  -> E2d-cloud-decoder2-50k-TE001-48
# Steps: 1 GPU busy check, user, log   2 conda check   3 HF token + preflight, reuse checkout and .venv-sim
#        4 analysis scripts from HF, eval file and rollout checks   5 checkpoint download, checksums, decoder check
#        6 rollout + uploads (jsonl, log, block positions, gripper CSV, stage_breakdown, factor_success)
#        7 diag videos/images/json -> eval-videos/E2d-cloud-decoder2-50k-TE001-48-diag/ + eval-videos/VIDEOS_UPLOADED_2D
# Log: /home/glows/eval_2d_run.log, uploaded to HF mimimaomao11/toy-blocks-ella-eval/eval_2d_run.log after every step.
# Markers: STEP_DONE:<n>, then EVAL2D_DONE, or EVAL2D_FAILED step=<n> line=<line> <reason>.
# Resume: run the same command again; a JSONL that already has 48 episodes is not run again.

DRY_RUN="${DRY_RUN:-0}"
set -o pipefail

# ---------------------------------------------------------------------------------------------- settings
CLOUD_BRANCH=experiment/toy-blocks-two-view-20261210
HF_EVAL_REPO=mimimaomao11/toy-blocks-ella-eval
MODEL_REPO=physical-ai26-toy-blocks/toy-blocks-act-decoder2-lighting86-expert3-50k-temporal001-20261218
RUN=E2d-cloud-decoder2-50k-TE001-48
CKNAME=E2d-cloud-decoder2-50k-TE001
TE_COEFF=0.01
EXPECT_DECODER_LAYERS=2
CK_FILES=(config.json model.safetensors policy_postprocessor.json
          policy_postprocessor_step_0_unnormalizer_processor.safetensors policy_preprocessor.json
          policy_preprocessor_step_3_normalizer_processor.safetensors)
EVAL_SCRIPTS=(e2/stage_breakdown.py e2/factor_success.py e2/gripper_wrist.py e2/gripper_common.py)
ROLLOUT=scripts/rollout_four_recorded.py
EVAL_SHA256=e14a0997c2c786ecbf1511824ad2f3ed17d164f7793d1e38441e28088ddb0813  # eval file used for E1-E2c

dry() { [ "$DRY_RUN" = 1 ]; }
if dry; then
    REPO_DIR="${E2_REPO_DIR:-$(git -C "$(dirname "$(readlink -f "$0")")" rev-parse --show-toplevel)}"
    LOG="${EVAL_RUN_LOG:-$HOME/eval_2d_run_dryrun.log}"
    HF_LOG_PATH=eval_2d_run_dryrun.log     # a dry run never overwrites the real log on HF
    CLOUD_REF="origin/$CLOUD_BRANCH"       # files are read from git, nothing is checked out
else
    REPO_DIR=/home/glows/physical-ai26-course-project
    LOG=/home/glows/eval_2d_run.log
    HF_LOG_PATH=eval_2d_run.log
    CLOUD_REF=HEAD
fi
WORK="$(mktemp -d "${TMPDIR:-/tmp}/eval2d.XXXXXX")"
STEP=0
T_START=$(date +%s)

# ---------------------------------------------------------------------------------------------- helpers
say() { echo "[$(date -u +%H:%M:%S) +$(( ($(date +%s) - T_START) / 60 ))m] $*"; }
hf() { uvx --quiet --from huggingface_hub hf "$@"; }
hfpy() { uv run --quiet --no-project --with huggingface_hub python -I - "$@"; }   # Python script on stdin
cvpy() { uv run --quiet --no-project --with opencv-python-headless --with pandas --with numpy python -I "$@"; }

upload_log() {
    command -v uvx >/dev/null || { say "log upload skipped: uvx not installed"; return 0; }
    [ -n "${HF_TOKEN:-}" ] || { say "log upload skipped: no HF token yet"; return 0; }
    sleep 2   # let tee write the last lines
    if hf upload "$HF_EVAL_REPO" "$LOG" "$HF_LOG_PATH" --repo-type dataset \
          --commit-message "eval_2d log: $1" >/dev/null 2>"$WORK/upload.err"; then
        say "log uploaded to $HF_EVAL_REPO/$HF_LOG_PATH ($1)"
    else
        say "WARN: log upload failed:"; tail -3 "$WORK/upload.err"
    fi
}
fail() {   # reason [line]
    echo "EVAL2D_FAILED step=$STEP line=${2:-${BASH_LINENO[0]}} $1"
    say "total $(( ($(date +%s) - T_START) / 60 )) min"
    upload_log "EVAL2D_FAILED step $STEP"
    exit 1
}
step_done() { echo "STEP_DONE:$STEP"; upload_log "STEP_DONE:$STEP"; }
begin() { STEP=$1; echo; say "===== STEP $1: $2"; }
heavy() {   # commands that start Isaac Sim: printed in DRY_RUN, run otherwise
    if dry; then printf '[DRY_RUN] would run:'; printf ' %q' "$@"; echo; return 0; fi
    "$@"
}
have() { if dry; then git -C "$REPO_DIR" cat-file -e "$CLOUD_REF:$1" 2>/dev/null; else [ -e "$REPO_DIR/$1" ]; fi; }
show() { if dry; then git -C "$REPO_DIR" show "$CLOUD_REF:$1"; else cat "$REPO_DIR/$1"; fi; }

check_jsonl() {   # file -> prints a summary; fails if not 48 episodes or wrong eval file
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

# ---------------------------------------------------------------------------------------------- step 1
STEP=1
if ! dry && [ "$(whoami)" != glows ]; then
    echo "EVAL2D_FAILED step=1 whoami=$(whoami): run this only on the GlowsAI VM (user glows)"; exit 1
fi
exec > >(tee -a "$LOG") 2>&1
begin 1 "GPU busy check, user, log"
say "DRY_RUN=$DRY_RUN user=$(whoami) host=$(hostname) log=$LOG repo=$REPO_DIR work=$WORK run=$RUN"
# Another rollout or Isaac Sim on the GPU: list it and stop. Nothing is killed.
BUSY=""
if command -v nvidia-smi >/dev/null; then
    GPU_APPS="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | grep -v '^\s*$')"
    [ -n "$GPU_APPS" ] && BUSY+="GPU compute processes (nvidia-smi):"$'\n'"$GPU_APPS"$'\n'
fi
PROCS="$(pgrep -af 'rollout|isaac|kit/python|omni\.kit|isaacsim' 2>/dev/null | grep -v -E "^($$|$BASHPID) " | grep -v 'pgrep' )"
[ -n "$PROCS" ] && BUSY+="rollout / Isaac processes (pgrep):"$'\n'"$PROCS"$'\n'
if [ -n "$BUSY" ]; then
    echo "$BUSY"
    echo "GPU_BUSY: the processes above are running. Nothing was killed. Stop them yourself, then rerun."
    if dry; then say "DRY_RUN: would stop here (continuing for the dry run)"; else fail "GPU busy (see list above)"; fi
else
    say "GPU free: no compute processes, no rollout / Isaac processes"
fi
step_done

# ---------------------------------------------------------------------------------------------- step 2
begin 2 "conda check"
PY="$(command -v python || true)"
PY_REAL="$(readlink -f "$PY" 2>/dev/null || true)"
say "python=${PY:-<none>} -> ${PY_REAL:-<none>}  CONDA_PREFIX=${CONDA_PREFIX:-<none>}"
if dry; then
    say "DRY_RUN: conda check skipped"
elif [ -n "${CONDA_PREFIX:-}" ] || [[ "$PY" == /home/glows/projects/IsaacLab* ]] || [[ "$PY_REAL" == /home/glows/projects/IsaacLab* ]]; then
    echo "ERROR: conda / the image's Isaac Lab python is active. Run:  conda deactivate; conda deactivate  and rerun."
    fail "conda active"
fi
step_done

# ---------------------------------------------------------------------------------------------- step 3
begin 3 "HF token and preflight, reuse checkout and .venv-sim"
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || fail "uv not installed (expected from the earlier runs on this VM)"
say "uv: $(uv --version)"
command -v nvidia-smi >/dev/null && say "GPU: $(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | head -1)"
say "disk: $(df -h "$HOME" | awk 'NR==2 {print $4 " free on " $6}')"
if [ -z "${HF_TOKEN:-}" ] && dry; then
    say "DRY_RUN: no HF_TOKEN; HF checks run anonymously (read only), no uploads"
    export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_TOKEN_PATH="$WORK/no-token"
else
    if [ -z "${HF_TOKEN:-}" ]; then
        read -r -s -p "HF token (write access to $HF_EVAL_REPO, not shown): " HF_TOKEN </dev/tty; echo
        [ -n "${HF_TOKEN:-}" ] || fail "no HF token"
    fi
    export HF_TOKEN
    say "HF token: set (${#HF_TOKEN} characters, not printed)"
fi

hfpy "$HF_EVAL_REPO" "$MODEL_REPO" "${EVAL_SCRIPTS[@]}" -- "${CK_FILES[@]}" <<'EOF'
import sys
from huggingface_hub import HfApi
eval_repo, model, *rest = sys.argv[1:]
cut = rest.index("--")
scripts, ck_files = rest[:cut], rest[cut + 1:]
import os
api = HfApi()
if os.environ.get("HF_TOKEN"):
    who = api.whoami()
    role = (who.get("auth") or {}).get("accessToken", {}).get("role")
    print(f"  token user={who['name']} role={role}")
    if role not in (None, "write", "fineGrained"):
        sys.exit(f"token role {role}: uploads need a write token")
else:
    print("  no token: anonymous read only (DRY_RUN)")
try:
    files = set(api.list_repo_files(eval_repo, repo_type="dataset"))
except Exception as e:
    if os.environ.get("HF_TOKEN"):
        raise
    print(f"  {eval_repo} is private, not readable without a token ({type(e).__name__})")
    files = set()
print(f"  read {eval_repo}: {len(files)} files")
have = set(api.list_repo_files(model))
lack = [f for f in ck_files if f not in have]
print(f"  read {model}: {'all 6 checkpoint files present' if not lack else 'MISSING ' + str(lack)}")
if lack:
    sys.exit(f"{model} lacks {lack}")
missing = [f for f in scripts if f not in files]
print(f"  evaluation scripts on HF: missing={missing}")
sys.exit(2 if missing else 0)
EOF
rc=$?
SCRIPTS_MISSING_ON_HF=0
case $rc in
    0) ;;
    2) if dry; then SCRIPTS_MISSING_ON_HF=1; say "WARN: scripts not on HF; DRY_RUN uses the local e2/ copies"
       else fail "evaluation scripts missing on HF $HF_EVAL_REPO/e2/"; fi ;;
    *) fail "HF preflight (token, read or write)" ;;
esac

# Reuse the checkout and .venv-sim of the earlier runs: no clone, no install.
VM_REPO_DIR=/home/glows/physical-ai26-course-project
if dry; then
    git -C "$REPO_DIR" fetch --quiet origin || fail "git fetch"
    say "local $CLOUD_REF = $(git -C "$REPO_DIR" rev-parse --short "$CLOUD_REF")"
    echo "[DRY_RUN] on the VM: require $VM_REPO_DIR/.git and $VM_REPO_DIR/.venv-sim/bin/python (no clone, no make install-sim)"
    echo "[DRY_RUN] on the VM: git checkout $CLOUD_BRANCH only if another branch is checked out (no fetch of the branch)"
else
    [ -d "$REPO_DIR/.git" ] || fail "$REPO_DIR is not a git checkout (this script does not clone)"
    [ -x "$REPO_DIR/.venv-sim/bin/python" ] || fail "$REPO_DIR/.venv-sim/bin/python missing (this script does not install)"
    CUR="$(git -C "$REPO_DIR" rev-parse --abbrev-ref HEAD)"
    if [ "$CUR" != "$CLOUD_BRANCH" ]; then
        say "checkout is on $CUR, switching to $CLOUD_BRANCH"
        git -C "$REPO_DIR" checkout "$CLOUD_BRANCH" || fail "git checkout $CLOUD_BRANCH"
    fi
    say "reusing $REPO_DIR: $(git -C "$REPO_DIR" log --oneline -1) (branch $CLOUD_BRANCH)"
fi
for f in Makefile scripts/sim_env.sh "$ROLLOUT" eval/toy_blocks_collection_eval.py; do
    have "$f" || fail "missing on Cloud's branch: $f"
done
if dry; then
    echo "[DRY_RUN] would run: source scripts/sim_env.sh  (expects python = $VM_REPO_DIR/.venv-sim/bin/python)"
    LRPY="$REPO_DIR/.venv/bin/python"       # local LeRobot for the decoder check
else
    cd "$REPO_DIR" || fail "cd $REPO_DIR"
    # shellcheck disable=SC1091
    source scripts/sim_env.sh || fail "source scripts/sim_env.sh"
    [ "$(command -v python)" = "$REPO_DIR/.venv-sim/bin/python" ] || fail "python is $(command -v python), not .venv-sim"
    SIM_PKG="$(python -c 'import simulator, pathlib; print(pathlib.Path(simulator.__file__).resolve())')"
    say "simulator package: $SIM_PKG"
    [[ "$SIM_PKG" == "$REPO_DIR/packages/simulator/"* ]] || fail "simulator is imported from $SIM_PKG, not this checkout"
    LRPY=python                              # .venv-sim: the LeRobot the rollout uses
fi
step_done

# ---------------------------------------------------------------------------------------------- step 4
begin 4 "analysis scripts from HF, eval file and rollout checks"
DL="$WORK/evaldl"
if [ "$SCRIPTS_MISSING_ON_HF" = 1 ]; then
    mkdir -p "$DL/e2"; for f in "${EVAL_SCRIPTS[@]}"; do cp "$REPO_DIR/$f" "$DL/$f"; done
else
    hf download "$HF_EVAL_REPO" "${EVAL_SCRIPTS[@]}" --repo-type dataset --local-dir "$DL" >/dev/null || fail "hf download of analysis scripts"
fi
for f in "${EVAL_SCRIPTS[@]}"; do
    [ -s "$DL/$f" ] || fail "empty or missing after download: $f"
    python3 -I -m py_compile "$DL/$f" || fail "syntax error in $f"
    say "  $(sha256sum "$DL/$f" | cut -c1-12)  $f"
done
grep -q 'def run_diag' "$DL/e2/gripper_wrist.py" || fail "gripper_wrist.py on HF has no --diag mode"
if dry; then
    echo "[DRY_RUN] would copy: ${EVAL_SCRIPTS[*]} -> $VM_REPO_DIR/e2/"
else
    mkdir -p "$REPO_DIR/e2" && for f in "${EVAL_SCRIPTS[@]}"; do cp "$DL/$f" "$REPO_DIR/$f" || fail "copy $f"; done
fi

if ! dry; then git -C "$REPO_DIR" fetch --quiet origin main || fail "git fetch origin main"; fi
EVAL_FILE=eval/toy_blocks_collection_eval.py
main_blob="$(git -C "$REPO_DIR" rev-parse "origin/main:$EVAL_FILE")"
if dry; then here_blob="$(git -C "$REPO_DIR" rev-parse "$CLOUD_REF:$EVAL_FILE")"; else here_blob="$(git -C "$REPO_DIR" hash-object "$EVAL_FILE")"; fi
if [ "$main_blob" = "$here_blob" ]; then
    say "$EVAL_FILE: same as main (${main_blob:0:12})"
else
    alt="${EVAL_FILE%.py}_main.py"   # a separate copy of main's version; the official file is not edited
    say "$EVAL_FILE differs from main: using main's version as $alt"
    if dry; then echo "[DRY_RUN] would run: git show origin/main:$EVAL_FILE > $alt"
    else git -C "$REPO_DIR" show "origin/main:$EVAL_FILE" > "$REPO_DIR/$alt" || fail "git show origin/main:$EVAL_FILE"; fi
    EVAL_FILE="$alt"
fi
ROLLOUT_SRC="$(show "$ROLLOUT")"
for flag in --task --policy_type --policy_checkpoint_path --policy_action_horizon --seed --num_envs --eval_rounds \
            --episode_length_s --toy_blocks_diagnostics_dir; do
    grep -q -- "\"$flag\"" <<<"$ROLLOUT_SRC" || fail "$ROLLOUT has no $flag"
done
# The decoder depth must come from the checkpoint: the rollout must load with from_pretrained(<dir>) and have no
# CLI flag or override for decoder layers. Only n_action_steps is overridden (--policy_action_horizon).
grep -q 'policy_class.from_pretrained(pretrained_name_or_path, local_files_only=True)' <<<"$ROLLOUT_SRC" \
    || fail "$ROLLOUT no longer loads the policy with from_pretrained(<checkpoint dir>)"
if grep -n -i 'decoder' <<<"$ROLLOUT_SRC"; then fail "$ROLLOUT mentions decoder settings; check it before running"; fi
say "$ROLLOUT: policy built from the checkpoint's config.json; no decoder-layer flag or override"
grep -q 'block-positions.json' <<<"$ROLLOUT_SRC" || fail "$ROLLOUT does not write block-positions.json"
grep -q 'f"{camera}.mp4"' <<<"$ROLLOUT_SRC" || fail "$ROLLOUT does not write wrist.mp4"

if dry && [ -f "$REPO_DIR/outputs/rollout/ella-eval/E1d-A50k-TE-48.jsonl" ]; then
    say "DRY_RUN: self-test of the JSONL check and factor_success.py on the existing E1d result"
    check_jsonl "$REPO_DIR/outputs/rollout/ella-eval/E1d-A50k-TE-48.jsonl" || fail "JSONL check self-test"
    python3 -I "$DL/e2/factor_success.py" "$REPO_DIR/outputs/rollout/ella-eval/E1d-A50k-TE-48.jsonl" --out "$WORK/factor-selftest" >/dev/null \
        || fail "factor_success self-test"
    say "DRY_RUN: factor_success self-test wrote $(ls "$WORK/factor-selftest" | tr '\n' ' ')"
    VID="$REPO_DIR/outputs/ella-videos-E1b/videos-E1b"
    if [ -d "$VID" ]; then
        python3 -I "$DL/e2/stage_breakdown.py" "$VID" >/dev/null || fail "stage_breakdown self-test"
        say "DRY_RUN: stage_breakdown.py ran on the 8 recorded E1b episodes"
        say "DRY_RUN: video-upload file selection on E1b: $(find "$VID" -type f \( -name '*.mp4' -o -name '*.jpg' -o -name '*.json' \) | wc -l) files, $(du -sh "$VID" | cut -f1)"
    fi
fi
step_done

# ---------------------------------------------------------------------------------------------- step 5
begin 5 "checkpoint $MODEL_REPO: download, checksums, decoder layers"
if dry; then CK="$WORK/checkpoints"; else CK="$REPO_DIR/checkpoints"; fi
SRC="$CK/src-$CKNAME"; DEST="$CK/$CKNAME"
mkdir -p "$SRC"
# The repo has no SHA256SUMS: download at a pinned commit and compare with the Hub's sha256 (LFS files)
# or git blob id (small files).
hfpy "$MODEL_REPO" "$SRC" "${CK_FILES[@]}" <<'EOF' || fail "checkpoint download or checksum"
import hashlib, sys
from huggingface_hub import HfApi, hf_hub_download
repo, out, *files = sys.argv[1:]
api = HfApi()
rev = api.model_info(repo).sha
print(f"  {repo} @ {rev}")
info = {p.path: p for p in api.get_paths_info(repo, files, revision=rev)}
bad = []
for f in files:
    path = hf_hub_download(repo, f, revision=rev, local_dir=out)
    data = open(path, "rb").read()
    p = info[f]
    if p.lfs:
        ok = hashlib.sha256(data).hexdigest() == p.lfs.sha256
        kind = f"sha256 {p.lfs.sha256[:12]}"
    else:
        ok = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == p.blob_id
        kind = f"blob {p.blob_id[:12]}"
    print(f"  {'ok ' if ok else 'BAD'} {f} ({len(data)} bytes, {kind})")
    if not ok:
        bad.append(f)
sys.exit(f"checksum mismatch: {bad}" if bad else 0)
EOF
rm -rf "$DEST" && mkdir -p "$DEST" || fail "mkdir $DEST"
for f in "${CK_FILES[@]}"; do cp "$SRC/$f" "$DEST/" || fail "copy $f"; done
# Same execution mode as 2b, written into the checkpoint's own config (the model's file already has these values).
python3 -I - "$DEST/config.json" "$TE_COEFF" "$EXPECT_DECODER_LAYERS" <<'EOF' || fail "config check for $CKNAME"
import json, sys
p, coeff, layers = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
c = json.load(open(p))
keys = ("type", "n_decoder_layers", "chunk_size", "n_action_steps", "temporal_ensemble_coeff")
before = {k: c.get(k) for k in keys}
if c.get("type") != "act":
    sys.exit(f"not an ACT checkpoint: {c.get('type')}")
if c.get("n_decoder_layers") != layers:
    sys.exit(f"n_decoder_layers={c.get('n_decoder_layers')}, expected {layers}")
c["temporal_ensemble_coeff"] = coeff
c["n_action_steps"] = 1
json.dump(c, open(p, "w"), indent=2)
print("  config:", before, "->", {k: c[k] for k in keys})
EOF
# Load it the way the rollout does (from_pretrained on the directory) and count decoder layers; the weights must
# match the model exactly (no missing or unused keys), so a 1-layer model cannot silently load 2-layer weights.
if [ -x "$(command -v "$LRPY")" ]; then
    (cd "$WORK" && "$LRPY" -I - "$DEST" "$EXPECT_DECODER_LAYERS" "$TE_COEFF") <<'EOF' || fail "decoder-layer check"
import sys
from safetensors import safe_open
from lerobot.policies.act.modeling_act import ACTPolicy
d, layers, coeff = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
pol = ACTPolicy.from_pretrained(d, local_files_only=True)
c = pol.config
n = len(pol.model.decoder.layers)
with safe_open(f"{d}/model.safetensors", "pt") as f:
    saved = set(f.keys())
model = set(pol.state_dict().keys())
print(f"  loaded: decoder layers={n} config.n_decoder_layers={c.n_decoder_layers} chunk_size={c.chunk_size} "
      f"n_action_steps={c.n_action_steps} temporal_ensemble_coeff={c.temporal_ensemble_coeff}")
print(f"  weights: {len(saved)} tensors in file, {len(model)} in model, missing={len(model - saved)} unused={len(saved - model)}")
ok = (n == layers == c.n_decoder_layers and c.n_action_steps == 1 and c.temporal_ensemble_coeff == coeff
      and model == saved)
print(f"  DECODER_CHECK {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
EOF
else
    say "WARN: no python with LeRobot at $LRPY; decoder-layer check skipped"
fi
step_done

# ---------------------------------------------------------------------------------------------- step 6
begin 6 "2d rollout: $RUN (decoder 2, TE $TE_COEFF, n_action_steps 1, horizon 1, seed 42, 4 envs, 48 rounds)"
JSONL="$REPO_DIR/outputs/rollout/$RUN.jsonl"; CLOG="$REPO_DIR/outputs/rollout/$RUN.log"
DIAG_REL="outputs/$RUN-diag"; DIAG="$REPO_DIR/$DIAG_REL"
dry && { JSONL="$WORK/$RUN.jsonl"; CLOG="$WORK/$RUN.log"; }
RCMD=(python "$ROLLOUT" --task "$EVAL_FILE" --policy_type lerobot-act --policy_checkpoint_path "checkpoints/$CKNAME"
      --policy_action_horizon 1 --seed 42 --num_envs 4 --eval_rounds 48 --episode_length_s 60
      --toy_blocks_diagnostics_dir "$DIAG_REL" --headless --enable_cameras --device cuda)
if [ -f "$JSONL" ] && check_jsonl "$JSONL" >/dev/null; then
    say "$JSONL already complete, rollout skipped"
elif dry; then
    heavy "${RCMD[@]}"; echo "[DRY_RUN]   ... 2>&1 | tee $VM_REPO_DIR/outputs/rollout/$RUN.log   (cwd $VM_REPO_DIR)"
else
    mkdir -p "$REPO_DIR/outputs/rollout"
    if [ -e "$DIAG" ]; then   # the recorder creates episode-NN/ with exist_ok=False
        mv "$DIAG" "$DIAG.prev-$(date +%H%M%S)" && say "moved an earlier, incomplete $DIAG_REL aside"
    fi
    say "running: ${RCMD[*]}"
    (cd "$REPO_DIR" && "${RCMD[@]}") 2>&1 | tee "$CLOG"
    say "rollout exit code ${PIPESTATUS[0]}"
    src="$(grep -o 'per-episode log written to [^;]*' "$CLOG" | tail -1 | sed 's/per-episode log written to //')"
    [ -n "$src" ] && [ -f "$REPO_DIR/$src" ] || fail "rollout wrote no per-episode JSONL (see $CLOG)"
    cp "$REPO_DIR/$src" "$JSONL"
    grep 'Final success rate' "$CLOG" | tail -1
    grep -m1 '\[SyncPolicy\] chunk_size' "$CLOG"
    grep -q "\[SyncPolicy\] chunk_size=120, n_action_steps=1" "$CLOG" || say "WARN: the console log does not show n_action_steps=1"
fi
if dry; then
    echo "[DRY_RUN] would check $RUN.jsonl (48 episodes, eval_sha256 ${EVAL_SHA256:0:12}); upload $RUN.jsonl, $RUN.log -> $HF_EVAL_REPO/"
    echo "[DRY_RUN] would run: cvpy e2/gripper_wrist.py --diag $DIAG --label $RUN --out $DIAG/gripper"
    echo "[DRY_RUN] would run: python3 -I e2/stage_breakdown.py $DIAG --jsonl $JSONL --md $DIAG/stage_breakdown.md --csv $DIAG/stage_breakdown.csv"
    echo "[DRY_RUN] would run: python3 -I e2/factor_success.py $JSONL --out $DIAG/factor"
    echo "[DRY_RUN] would upload $DIAG/{episode-*/block-positions.json, gripper/*.csv, stage_breakdown.*, factor/*} -> $HF_EVAL_REPO/$RUN-diag/"
else
    check_jsonl "$JSONL" || fail "$RUN.jsonl is incomplete or used another eval file"
    hf upload "$HF_EVAL_REPO" "$JSONL" "$RUN.jsonl" --repo-type dataset --commit-message "$RUN rollout log" >/dev/null || fail "upload $RUN.jsonl"
    hf upload "$HF_EVAL_REPO" "$CLOG" "$RUN.log" --repo-type dataset --commit-message "$RUN console log" >/dev/null || fail "upload $RUN.log"
    say "uploaded $RUN.jsonl and $RUN.log to $HF_EVAL_REPO"
    upload_log "jsonl uploaded"
    NPOS="$(find "$DIAG" -name block-positions.json 2>/dev/null | wc -l)"
    say "$DIAG_REL: $NPOS block-positions.json files (expected 48), $(du -sh "$DIAG" 2>/dev/null | cut -f1)"
    [ "$NPOS" -eq 48 ] || say "WARN: DIAG_INCOMPLETE $NPOS of 48 block-positions.json"
    [ "$NPOS" -gt 0 ] || fail "no block-positions.json in $DIAG_REL"
    mkdir -p "$DIAG/gripper" "$DIAG/factor"
    say "gripper opening from wrist.mp4"
    (cd "$REPO_DIR" && cvpy e2/gripper_wrist.py --diag "$DIAG" --label "$RUN" --out "$DIAG/gripper") \
        || say "ANALYSIS_WARN gripper_wrist.py failed"
    say "first failing stage (stage_breakdown.py)"
    if (cd "$REPO_DIR" && python3 -I e2/stage_breakdown.py "$DIAG" --jsonl "$JSONL" \
            --md "$DIAG/stage_breakdown.md" --csv "$DIAG/stage_breakdown.csv" >/dev/null); then
        cat "$DIAG/stage_breakdown.md"
    else
        say "ANALYSIS_WARN stage_breakdown.py failed"
    fi
    say "success vs start factors (factor_success.py)"
    if (cd "$REPO_DIR" && python3 -I e2/factor_success.py "$JSONL" --out "$DIAG/factor" >/dev/null); then
        cat "$DIAG/factor/summary.txt"
    else
        say "ANALYSIS_WARN factor_success.py failed"
    fi
    hfpy "$HF_EVAL_REPO" "$DIAG" "$RUN" <<'EOF' || fail "upload of $DIAG_REL to $HF_EVAL_REPO/$RUN-diag"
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
print(f"  {run}-diag: {len(local)} files, missing on HF: {sorted(local - remote)[:5]}")
sys.exit(1 if local - remote else 0)
EOF
    say "uploaded block positions, gripper CSV, stage and factor tables to $HF_EVAL_REPO/$RUN-diag/"
fi
step_done

# ---------------------------------------------------------------------------------------------- step 7
begin 7 "diag videos, images and json -> $HF_EVAL_REPO/eval-videos/$RUN-diag/"
if dry; then
    echo "[DRY_RUN] would upload $DIAG/**/*.{mp4,jpg,json} -> $HF_EVAL_REPO/eval-videos/$RUN-diag/, check the file list,"
    echo "[DRY_RUN] then upload the marker eval-videos/VIDEOS_UPLOADED_2D"
else
    hfpy "$HF_EVAL_REPO" "$DIAG" "$RUN" <<'EOF' || fail "video upload to eval-videos/$RUN-diag"
import sys, time
from pathlib import Path
from huggingface_hub import HfApi
repo, d, run = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
dest = f"eval-videos/{run}-diag"
patterns = ["episode-*/*.mp4", "episode-*/*.jpg", "episode-*/*.json"]
local = sorted({p.relative_to(d).as_posix() for pat in patterns for p in d.glob(pat)})
size = sum((d / f).stat().st_size for f in local) / 1e9
print(f"  {len(local)} files ({sum(f.endswith('.mp4') for f in local)} mp4, {sum(f.endswith('.jpg') for f in local)} jpg, "
      f"{sum(f.endswith('.json') for f in local)} json), {size:.2f} GB", flush=True)
api = HfApi()
for attempt in range(1, 4):
    try:
        api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=d, path_in_repo=dest,
                          allow_patterns=patterns, commit_message=f"{run}: diagnostics videos, images, json")
        break
    except Exception as e:
        print(f"  upload attempt {attempt} failed: {e}", flush=True)
        if attempt == 3:
            raise
        time.sleep(30)
remote = {f[len(dest) + 1:] for f in api.list_repo_files(repo, repo_type="dataset") if f.startswith(dest + "/")}
missing = sorted(set(local) - remote)
print(f"  on HF under {dest}: {len(remote)} files, missing {len(missing)} {missing[:5]}")
sys.exit(1 if missing or not local else 0)
EOF
    echo "$RUN diagnostics videos uploaded $(date -u +%FT%TZ)" > "$WORK/VIDEOS_UPLOADED_2D"
    hf upload "$HF_EVAL_REPO" "$WORK/VIDEOS_UPLOADED_2D" eval-videos/VIDEOS_UPLOADED_2D --repo-type dataset \
        --commit-message "$RUN videos uploaded" >/dev/null || fail "upload of eval-videos/VIDEOS_UPLOADED_2D"
    say "uploaded eval-videos/$RUN-diag/ and eval-videos/VIDEOS_UPLOADED_2D"
fi
step_done

echo "EVAL2D_DONE"
say "total $(( ($(date +%s) - T_START) / 60 )) min"
upload_log "EVAL2D_DONE"
