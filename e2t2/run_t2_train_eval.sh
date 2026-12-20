#!/usr/bin/env bash
# E2t2 on one GlowsAI L40S VM (Isaac Sim 5.1 image, user glows), in one go:
#   R42's training setup unchanged (toy-blocks-r42-reproduction-evidence/03-training), training data + t2 recovery 16,
#   50K from scratch (10K, then resume AdamW + RNG to 50K, as R42), official evaluation as 2d, preregistered analysis.
#
#   bash ~/run_t2_train_eval.sh              real run, inside tmux; asks for the HF token (read -s, not echoed)
#   DRY_RUN=1 bash e2t2/run_t2_train_eval.sh local: Isaac Sim, GPU training and every upload are printed, not run;
#                                            a tiny CPU smoke run (t2 trial only, 2 + 2 steps) exercises the same
#                                            prepare / train / resume / decoder-check code, and the analysis runs
#                                            on the existing E2d result as a self-test.
#
# Steps:  1 user, GPU busy check, log          2 conda check
#         3 uv, HF token + preflight, clone / reuse Cloud's branch, install if needed, .venv-sim
#         4 E2t2 scripts and analysis scripts from HF, store.py (b87be77), preregistration upload (before training)
#         5 fetch sources + R40 clips (sha256), pre-merge checks (counts, features, manifests, t2 gripper start)
#         6 merge (prepare_r42_t2.py) -> integrity + store.py -> private dataset upload, sha256 check
#         7 train 0 -> 10K (run_r42.sh command)      8 resume 10K -> 50K (run_extend_50k.sh command)  -> TRAIN_DONE
#         9 checkpoints 10K / 20K / 50K + model card -> private model repo, sha256 check
#        10 preregistration check, 50K checkpoint (TE 0.01, 1 action/step), decoder check, rollout, result uploads
#        11 diag videos -> eval-videos/<run>-diag/ + eval-videos/VIDEOS_UPLOADED_E2T2                    -> EVAL_DONE
#        12 preregistered analysis -> E2t2/README.md, E2t2/e2t2_result.json                               -> ALL_DONE
# Log: /home/glows/t2_train_eval.log, uploaded to physical-ai26-toy-blocks/toy-blocks-ella-eval/t2_train_eval.log
#      after every step (and every 20 min during training).
# Markers: STEP_DONE:<n>, TRAIN_DONE, EVAL_DONE, ALL_DONE; on any failure FAILED:<n> <reason> and stop.
# Resume: run the same command again. Finished parts are kept (dataset, 10K, 50K, JSONL); an interrupted training
#         phase is moved aside and that phase restarts from its start (10K phase from scratch, 50K phase from 10K).

DRY_RUN="${DRY_RUN:-0}"
set -o pipefail

# ---------------------------------------------------------------------------------------------- settings
ORG=physical-ai26-toy-blocks
HF_EVAL_REPO=$ORG/toy-blocks-ella-eval
DATA_REPO=$ORG/toy-blocks-r42data-plus-t2recovery16-20261219
MODEL_REPO=$ORG/toy-blocks-act-decoder2-r42data-t2recovery16-50k-20261219
REPO_URL=https://github.com/DiracRanma/physical-ai26-course-project.git
CLOUD_BRANCH=experiment/toy-blocks-two-view-20261210
VERIFY_COMMIT=b87be77          # store.py + specs of results/verification-62 (branch ella/data-verification)
RUN=E2t2-r42data-t2recovery16-50k-TE001-48
CKNAME=E2t2-r42data-t2recovery16-50k-TE001
JOB=act-decoder2-r42data-t2recovery16-scratch-10k
TE_COEFF=0.01
EXPECT_DECODER_LAYERS=2
N_FULL=102; N_FRAMES=260870    # 62+24+1+15 episodes; 158750+61800+2520+37800 frames (+ 674 R40 = 261544)
E2T2_FILES=(e2t2/run_t2_train_eval.sh e2t2/e2t2_tools.py e2t2/prepare_r42_t2.py e2t2/train_r42_t2.py
            e2t2/resume_r42_t2_10k_to50k.py e2t2/PREREGISTRATION.md e2t2/r42_reference_starts.json)
EVAL_SCRIPTS=(e2/stage_breakdown.py e2/factor_success.py e2/gripper_wrist.py e2/gripper_common.py)
ROLLOUT=scripts/rollout_four_recorded.py
EVAL_SHA256=e14a0997c2c786ecbf1511824ad2f3ed17d164f7793d1e38441e28088ddb0813
RESNET=resnet18-f37072fd.pth

dry() { [ "$DRY_RUN" = 1 ]; }
if dry; then
    REPO_DIR="$(git -C "$(dirname "$(readlink -f "$0")")" rev-parse --show-toplevel)"
    LOG="${E2T2_LOG:-$HOME/t2_train_eval_dryrun.log}"
    ROOT="${E2T2_DRY_ROOT:-$HOME/e2t2-dryrun}"       # kept between dry runs (downloads)
    CLOUD_REF="origin/$CLOUD_BRANCH"
else
    REPO_DIR=/home/glows/physical-ai26-course-project
    LOG=/home/glows/t2_train_eval.log
    ROOT=/home/glows/e2t2
    CLOUD_REF=HEAD
fi
HOMEDIR="$ROOT/r42t2"                 # R42 layout: <root>/<run dir> with sources/, and <root>/green-placement-train/data
OUT="$HOMEDIR/$JOB"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/e2t2.XXXXXX")"
STEP=0
T_START=$(date +%s)

# ---------------------------------------------------------------------------------------------- helpers
say() { echo "[$(date -u +%H:%M:%S) +$(( ($(date +%s) - T_START) / 60 ))m] $*"; }
hf() { uvx --quiet --from huggingface_hub hf "$@"; }
hfpy() { uv run --quiet --no-project --with huggingface_hub python -I - "$@"; }
cvpy() { uv run --quiet --no-project --with opencv-python-headless --with pandas --with numpy python -I "$@"; }
upload_log() {
    dry && return 0
    [ -n "${HF_TOKEN:-}" ] || { say "log upload skipped: no HF token yet"; return 0; }
    sleep 2
    if hf upload "$HF_EVAL_REPO" "$LOG" t2_train_eval.log --repo-type dataset --commit-message "t2_train_eval log: $1" \
          >/dev/null 2>"$WORK/upload.err"; then say "log uploaded ($1)"; else say "WARN: log upload failed: $(tail -1 "$WORK/upload.err")"; fi
}
fail() { echo "FAILED:$STEP $1"; say "total $(( ($(date +%s) - T_START) / 60 )) min"; stop_log_loop; upload_log "FAILED:$STEP"; exit 1; }
step_done() { echo "STEP_DONE:$STEP"; upload_log "STEP_DONE:$STEP"; }
begin() { STEP=$1; echo; say "===== STEP $1: $2"; }
heavy() { if dry; then printf '[DRY_RUN] would run:'; printf ' %q' "$@"; echo; return 0; fi; "$@"; }
have() { if dry; then git -C "$REPO_DIR" cat-file -e "$CLOUD_REF:$1" 2>/dev/null; else [ -e "$REPO_DIR/$1" ]; fi; }
show() { if dry; then git -C "$REPO_DIR" show "$CLOUD_REF:$1"; else cat "$REPO_DIR/$1"; fi; }
LOG_LOOP_PID=""
start_log_loop() { dry && return 0; ( while sleep 1200; do upload_log "training in progress"; done ) & LOG_LOOP_PID=$!; }
stop_log_loop() { [ -n "$LOG_LOOP_PID" ] && kill "$LOG_LOOP_PID" 2>/dev/null; LOG_LOOP_PID=""; }
tools() { (cd "$WORK" && "$PY" -I "$HOMEDIR/e2t2_tools.py" "$@"); }
check_jsonl() {
    python3 -I - "$1" "$EVAL_SHA256" <<'EOF'
import json, sys
recs = [json.loads(l) for l in open(sys.argv[1])]
head = [r for r in recs if r.get("type") == "header"]
eps = [r for r in recs if r.get("type") == "episode"]
sha = head[0].get("eval_sha256") if head else None
print(f"  {sys.argv[1]}: episodes={len(eps)} succeeded={sum(r.get('status') == 'succeeded' for r in eps)} eval_sha256={str(sha)[:12]}")
sys.exit(0 if head and len(eps) == 48 and sha == sys.argv[2] else 1)
EOF
}

# ---------------------------------------------------------------------------------------------- step 1
STEP=1
if ! dry && [ "$(whoami)" != glows ]; then echo "FAILED:1 whoami=$(whoami): run this only on the GlowsAI VM (user glows)"; exit 1; fi
exec > >(tee -a "$LOG") 2>&1
begin 1 "user, GPU busy check, log"
say "DRY_RUN=$DRY_RUN user=$(whoami) host=$(hostname) log=$LOG repo=$REPO_DIR root=$ROOT work=$WORK"
BUSY=""
if command -v nvidia-smi >/dev/null; then
    GPU_APPS="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | grep -v '^\s*$')"
    [ -n "$GPU_APPS" ] && BUSY+="GPU compute processes:"$'\n'"$GPU_APPS"$'\n'
fi
PROCS="$(pgrep -af 'rollout|isaac|kit/python|omni\.kit|lerobot_train|train_r42|resume_r42' 2>/dev/null | grep -v -E "^($$|$BASHPID) " | grep -v pgrep)"
[ -n "$PROCS" ] && BUSY+="rollout / Isaac / training processes:"$'\n'"$PROCS"$'\n'
if [ -n "$BUSY" ]; then
    echo "$BUSY"; echo "GPU_BUSY: nothing was killed."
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
say "disk: ${FREE_GB} GB free (needs about 30: sources 1.9, merged 1.9, 13 checkpoints about 9, videos, caches)"
dry || [ "$FREE_GB" -ge 30 ] || fail "less than 30 GB free on $HOME"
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
hfpy "$HF_EVAL_REPO" "$DATA_REPO" "$MODEL_REPO" "$DRY_RUN" "${E2T2_FILES[@]}" -- "${EVAL_SCRIPTS[@]}" <<'EOF'
import sys
from huggingface_hub import HfApi
eval_repo, data_repo, model_repo, dry, *rest = sys.argv[1:]
cut = rest.index("--"); e2t2, scripts = rest[:cut], rest[cut + 1:]
api = HfApi()
who = api.whoami()
role = (who.get("auth") or {}).get("accessToken", {}).get("role")
print(f"  token user={who['name']} role={role}")
if dry != "1" and role not in ("write", "fineGrained"):
    sys.exit(f"token role {role}: uploads need a write token")
files = set(api.list_repo_files(eval_repo, repo_type="dataset"))
print(f"  read {eval_repo}: {len(files)} files")
for repo, kind in ((data_repo, "dataset"), (model_repo, "model")):
    try:
        info = api.repo_info(repo, repo_type=kind)
        print(f"  {repo}: exists, private={info.private}")
        if not info.private:
            sys.exit(f"{repo} is PUBLIC; make it private first")
    except Exception as e:
        if type(e).__name__ not in ("RepositoryNotFoundError",):
            raise
        print(f"  {repo}: does not exist yet (created private in step {6 if kind == 'dataset' else 9})")
miss_e2t2 = [f for f in e2t2 if f not in files]
miss_scripts = [f for f in scripts if f not in files]
print(f"  on HF: e2t2 files missing={miss_e2t2}, analysis scripts missing={miss_scripts}")
sys.exit(3 if miss_scripts else (2 if miss_e2t2 else 0))
EOF
rc=$?
E2T2_LOCAL=0
case $rc in
    0) ;;
    2) if dry; then E2T2_LOCAL=1; say "DRY_RUN: e2t2/ not on HF yet; using the local copies"; else fail "e2t2/ scripts missing on HF $HF_EVAL_REPO"; fi ;;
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
    echo "[DRY_RUN] on the VM: reuse or git clone $REPO_URL $REPO_DIR, git checkout $CLOUD_BRANCH,"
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
"$PY" -I -c 'import importlib.metadata as m; print("  training python:", __import__("sys").executable, "lerobot", m.version("lerobot"), "torch", m.version("torch"), "transformers", m.version("transformers"))' \
    || fail "training python"
[ "$("$PY" -I -c 'import importlib.metadata as m; print(m.version("lerobot"))')" = 0.4.4 ] || fail "lerobot is not 0.4.4 (R42's train_config matches 0.4.4's fields)"
for f in "$ROLLOUT" eval/toy_blocks_collection_eval.py scripts/sim_env.sh; do have "$f" || fail "missing on Cloud's branch: $f"; done
step_done

# ---------------------------------------------------------------------------------------------- step 4
begin 4 "E2t2 scripts, analysis scripts, store.py $VERIFY_COMMIT, preregistration upload"
mkdir -p "$HOMEDIR" "$ROOT/verify" || fail "mkdir"
DL="$WORK/dl"
if [ "$E2T2_LOCAL" = 1 ]; then
    mkdir -p "$DL"; for f in "${E2T2_FILES[@]}" "${EVAL_SCRIPTS[@]}"; do mkdir -p "$DL/$(dirname "$f")"; cp "$REPO_DIR/$f" "$DL/$f" || fail "copy $f"; done
else
    hf download "$HF_EVAL_REPO" "${E2T2_FILES[@]}" "${EVAL_SCRIPTS[@]}" --repo-type dataset --local-dir "$DL" >/dev/null || fail "hf download of scripts"
fi
for f in "${E2T2_FILES[@]}" "${EVAL_SCRIPTS[@]}"; do
    [ -s "$DL/$f" ] || fail "missing after download: $f"
    case "$f" in *.py) python3 -I -m py_compile "$DL/$f" || fail "syntax error in $f";; *.sh) bash -n "$DL/$f" || fail "syntax error in $f";; esac
    say "  $(sha256sum "$DL/$f" | cut -c1-12)  $f"
done
cp "$DL"/e2t2/*.py "$DL"/e2t2/*.md "$DL"/e2t2/*.json "$HOMEDIR/" || fail "copy e2t2 scripts"
(cd "$HOMEDIR" && sha256sum prepare_r42_t2.py train_r42_t2.py resume_r42_t2_10k_to50k.py e2t2_tools.py > e2t2-code.sha256)
EVAL_TOOLS="$WORK/evaltools"; mkdir -p "$EVAL_TOOLS/e2"; cp "$DL"/e2/*.py "$EVAL_TOOLS/e2/"
grep -q 'def run_diag' "$EVAL_TOOLS/e2/gripper_wrist.py" || fail "gripper_wrist.py has no --diag mode"
# store.py and the specs exactly as in results/verification-62 (commit b87be77 on ella/data-verification)
git -C "$REPO_DIR" fetch --quiet origin ella/data-verification || fail "git fetch ella/data-verification"
git -C "$REPO_DIR" cat-file -e "$VERIFY_COMMIT^{commit}" || fail "commit $VERIFY_COMMIT not found"
rm -rf "$ROOT/verify" && mkdir -p "$ROOT/verify"
git -C "$REPO_DIR" archive "$VERIFY_COMMIT" scripts/store.py packages/data_verification my_specs | tar -x -C "$ROOT/verify" || fail "git archive store.py"
say "store.py + data_verification + my_specs from $VERIFY_COMMIT in $ROOT/verify"
# preregistration: on HF before training (and checked byte-identical again before the evaluation)
if dry; then tools prereg --prereg "$HOMEDIR/PREREGISTRATION.md" --starts "$HOMEDIR/r42_reference_starts.json" --tmp "$WORK/prereg" --dry || fail "preregistration"
else tools prereg --prereg "$HOMEDIR/PREREGISTRATION.md" --starts "$HOMEDIR/r42_reference_starts.json" --tmp "$WORK/prereg" || fail "preregistration upload"; fi
step_done

# ---------------------------------------------------------------------------------------------- step 5
begin 5 "sources (pinned, sha256) + R40 clips, pre-merge checks"
if dry; then
    say "DRY_RUN: videos of base62, light24, t2part1 not downloaded (manifest entries checked against the Hub); t2trial in full (17 MB) for the smoke run"
    tools fetch --home "$HOMEDIR" --no-videos base62,light24,t2part1 || fail "fetch"
    tools precheck --home "$HOMEDIR" --hub-for-missing --stats || fail "pre-merge checks"
else
    tools fetch --home "$HOMEDIR" || fail "fetch"
    tools precheck --home "$HOMEDIR" --stats || fail "pre-merge checks"
fi
step_done

# ---------------------------------------------------------------------------------------------- step 6
if dry; then MERGED="$HOMEDIR/smoke-verified"; N_EP=1; N_FR=2520; SMOKE_ENV=(env E2T2_SMOKE=1 E2T2_SMOKE_EPISODES=1)
else MERGED="$HOMEDIR/lighting86-t2recovery16-verified"; N_EP=$N_FULL; N_FR=$N_FRAMES; SMOKE_ENV=(env); fi
begin 6 "merge -> integrity + store.py -> private dataset $DATA_REPO"
if [ -f "$HOMEDIR/data_manifest.json" ] && [ -d "$MERGED" ] && tools integrity --home "$HOMEDIR" --dataset "$MERGED" --episodes "$N_EP" --frames "$N_FR" >/dev/null 2>&1; then
    say "merged dataset already complete: $MERGED"
else
    [ -e "$MERGED" ] && mv "$MERGED" "$MERGED.prev-$(date +%H%M%S)" && rm -f "$HOMEDIR/data_manifest.json"
    dry && say "DRY_RUN: smoke merge of t2trial only (prepare_r42_t2.py with E2T2_SMOKE=1)"
    (cd "$HOMEDIR" && "${SMOKE_ENV[@]}" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 "$PY" -u prepare_r42_t2.py) || fail "prepare_r42_t2.py"
fi
tools integrity --home "$HOMEDIR" --dataset "$MERGED" --episodes "$N_EP" --frames "$N_FR" --clips || fail "integrity"
say "store.py ingest + verify (same specs as verification-62; coverage findings are recorded, not a gate)"
VERIFY_OUT="$HOMEDIR/store-verify"; rm -rf "$ROOT/stores/e2t2" "$VERIFY_OUT"; mkdir -p "$VERIFY_OUT"
# store.py runs isolated from .venv-sim (only these commands; the shell keeps .venv-sim for training/evaluation):
# with .venv-sim active, `uv run --no-project --with ...` layers on it and reuses its pyparsing 3.0.9 (Isaac Sim pin),
# which has no DelimitedList (rdflib >= 7.1 needs pyparsing >= 3.1). So: no VIRTUAL_ENV/PYTHONPATH/PYTHONHOME,
# .venv-sim/bin off PATH, a fresh --isolated uv environment, and PYTHONPATH set to store.py's package only.
STORE_PATH="$(tr ':' '\n' <<<"$PATH" | grep -vxF "${VIRTUAL_ENV:-/nonexistent}/bin" | paste -sd: -)"
SPY=(env -u VIRTUAL_ENV -u PYTHONPATH -u PYTHONHOME PATH="$STORE_PATH" PYTHONPATH=packages/data_verification/src
     uv run --quiet --no-project --isolated --python 3.11
     --with "rdflib>=7.1" --with "pyshacl>=0.30" --with matplotlib --with rich --with pyarrow --with numpy python)
(cd "$ROOT/verify" && "${SPY[@]}" -c 'import sys, pyparsing, rdflib, pyshacl
print("  store.py env:", sys.executable, "| pyparsing", pyparsing.__version__, pyparsing.__file__, "| rdflib", rdflib.__version__, "| pyshacl", pyshacl.__version__)
sys.exit(0 if hasattr(pyparsing, "DelimitedList") and ".venv-sim" not in pyparsing.__file__ else "pyparsing too old or from .venv-sim")') \
    || fail "store.py environment (pyparsing)"
(cd "$ROOT/verify" && "${SPY[@]}" scripts/store.py ingest --dataset "$MERGED" \
    --stores "$ROOT/stores" --name e2t2) | tee "$VERIFY_OUT/ingest.txt" || fail "store.py ingest"
grep -q "$N_EP episode(s)" "$VERIFY_OUT/ingest.txt" || fail "store.py ingest did not see $N_EP episodes"
(cd "$ROOT/verify" && "${SPY[@]}" scripts/store.py verify --store "$ROOT/stores/e2t2" \
    --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl --format text --json "$VERIFY_OUT/verify.json") > "$VERIFY_OUT/verify.txt"
[ -s "$VERIFY_OUT/verify.json" ] || fail "store.py verify wrote no report"
grep -E '^\[|^RESULT' "$VERIFY_OUT/verify.txt"
if dry; then tools upload-dataset --home "$HOMEDIR" --dataset "$MERGED" --dry || fail "dataset upload (dry)"
else
    tools upload-dataset --home "$HOMEDIR" --dataset "$MERGED" || fail "dataset upload or sha256 check"
    hf upload "$DATA_REPO" "$VERIFY_OUT" store-verify --repo-type dataset --commit-message "store.py verify (b87be77 specs)" >/dev/null \
        || fail "upload store.py report"
fi
step_done

# ---------------------------------------------------------------------------------------------- training
# R42 environment of run_r42.sh / run_extend_50k.sh (offline hub, no wandb, unbuffered, 4 OMP threads)
TRAIN_ENV=(env HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4)
if dry; then
    TRAIN_ENV+=(E2T2_SMOKE=1 E2T2_SMOKE_EPISODES=1); DEVICE=cpu; P1_STEPS=2; P1_SAVE=1; P2_STEPS=4; P2_SAVE=1; ANCHOR=000002
    TRAIN_ENV+=(E2T2_SMOKE_ANCHOR=$ANCHOR); OUT="$HOMEDIR/smoke-$JOB"; rm -rf "$OUT"
else
    DEVICE=cuda; P1_STEPS=10000; P1_SAVE=2000; P2_STEPS=50000; P2_SAVE=5000; ANCHOR=010000
fi
begin 7 "train 0 -> $P1_STEPS (R42 run_r42.sh command; ResNet18 IMAGENET1K_V1, seed 42)"
"$PY" -I - "$RESNET" <<'EOF' || fail "ResNet18 weights"
import hashlib, sys, torch
from torchvision.models import ResNet18_Weights
ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=False)
p = f"{torch.hub.get_dir()}/checkpoints/{sys.argv[1]}"
h = hashlib.sha256(open(p, "rb").read()).hexdigest()
print(f"  {p}: sha256 {h[:12]}")
sys.exit(0 if h.startswith(sys.argv[1].split("-")[1].split(".")[0]) else 1)
EOF
(cd "$HOMEDIR" && sha256sum -c e2t2-code.sha256 >/dev/null) || fail "training code changed since step 4"
P1_DONE="$OUT/checkpoints/$ANCHOR/pretrained_model/model.safetensors"
if [ -s "$P1_DONE" ] && [ -d "$OUT/checkpoints/$ANCHOR/training_state" ] && grep -q '^R42_T2_10K_COMPLETE$' "$HOMEDIR/train_p1.log" 2>/dev/null; then
    say "phase 1 already complete ($ANCHOR)"
else
    [ -e "$OUT" ] && { mv "$OUT" "$OUT.interrupted-$(date +%H%M%S)"; say "moved an interrupted phase-1 output aside; restarting from scratch"; }
    start_log_loop
    (cd "$HOMEDIR" && "${TRAIN_ENV[@]}" E2T2_SMOKE_STEPS=$P1_STEPS "$PY" -u train_r42_t2.py \
     --policy.type=act --policy.device=$DEVICE --policy.push_to_hub=false --policy.n_obs_steps=1 --policy.chunk_size=120 --policy.n_action_steps=30 \
     --policy.n_decoder_layers=2 --policy.n_encoder_layers=4 --policy.n_vae_encoder_layers=4 --policy.use_vae=true --policy.dim_model=512 --policy.n_heads=8 --policy.dim_feedforward=3200 \
     --policy.vision_backbone=resnet18 --policy.pretrained_backbone_weights=ResNet18_Weights.IMAGENET1K_V1 --policy.kl_weight=10.0 --policy.optimizer_lr=0.0001 --policy.optimizer_lr_backbone=0.00001 --policy.optimizer_weight_decay=0.0001 \
     --dataset.repo_id=$(dry && echo local/smoke || echo local/r42-lighting86-t2recovery16) --dataset.root="$MERGED" --dataset.video_backend=pyav --resume=false --wandb.enable=false --eval_freq=0 \
     --output_dir="$OUT" --job_name=$JOB \
     --steps=$P1_STEPS --save_freq=$P1_SAVE --log_freq=100 --batch_size=16 --num_workers=4 --seed=42) 2>&1 | tee "$HOMEDIR/train_p1.log"
    rc=${PIPESTATUS[0]}; stop_log_loop
    [ "$rc" = 0 ] || fail "phase 1 training exit code $rc"
    [ -s "$P1_DONE" ] && [ -d "$OUT/checkpoints/$ANCHOR/training_state" ] || fail "no $ANCHOR checkpoint"
    grep -q "R42_DATA_AUDIT_OK $N_EP full + 3 verified fragments $((N_FR + 674))" "$HOMEDIR/train_p1.log" || fail "data audit line missing (expected $((N_FR + 674)) frames)"
    grep -q 'R42_TWO_LAYERS_VERIFIED trainable= 56997384' "$HOMEDIR/train_p1.log" || fail "two-layer check line missing"
    echo R42_T2_10K_COMPLETE | tee -a "$HOMEDIR/train_p1.log"
fi
step_done

begin 8 "resume $ANCHOR -> $P2_STEPS (R42 run_extend_50k.sh command: AdamW + RNG restored)"
FINAL=$(printf '%06d' "$P2_STEPS")
if [ -s "$OUT/checkpoints/$FINAL/pretrained_model/model.safetensors" ] && grep -q '^R42_T2_50K_COMPLETE$' "$HOMEDIR/train_p2.log" 2>/dev/null; then
    say "phase 2 already complete ($FINAL)"
else
    for d in "$OUT"/checkpoints/*; do   # an interrupted phase 2: later checkpoints aside, restart from the anchor
        n="$(basename "$d")"; [[ "$n" =~ ^[0-9]{6}$ ]] && [ "$((10#$n))" -gt "$((10#$ANCHOR))" ] && mv "$d" "$OUT/interrupted-$n-$(date +%H%M%S)"
    done
    ln -sfn "$ANCHOR" "$OUT/checkpoints/last"
    (cd "$ROOT" && sha256sum "r42t2/$(basename "$OUT")/checkpoints/$ANCHOR/pretrained_model/model.safetensors") > "$HOMEDIR/anchor.sha256"
    start_log_loop
    (cd "$HOMEDIR" && "${TRAIN_ENV[@]}" E2T2_SMOKE_STEPS=$P2_STEPS "$PY" -u resume_r42_t2_10k_to50k.py --config_path="$OUT/checkpoints/$ANCHOR/pretrained_model/train_config.json" \
        --resume=true --steps=$P2_STEPS --save_freq=$P2_SAVE) 2>&1 | tee "$HOMEDIR/train_p2.log"
    rc=${PIPESTATUS[0]}; stop_log_loop
    [ "$rc" = 0 ] || fail "phase 2 training exit code $rc"
    grep -q "R42_RESUME_VERIFIED step=$((10#$ANCHOR)) AdamW state loaded" "$HOMEDIR/train_p2.log" || fail "resume check line missing"
    (cd "$ROOT" && sha256sum -c "$HOMEDIR/anchor.sha256" >/dev/null) || fail "the $ANCHOR checkpoint changed during phase 2"
    echo R42_T2_50K_COMPLETE | tee -a "$HOMEDIR/train_p2.log"
fi
if dry; then KEEP=("$ANCHOR" 000004); else KEEP=(010000 020000 050000); fi
for s in "${KEEP[@]}"; do
    [ -s "$OUT/checkpoints/$s/pretrained_model/model.safetensors" ] && [ -s "$OUT/checkpoints/$s/training_state/training_step.json" ] || fail "checkpoint $s incomplete"
done
say "checkpoints: $(ls "$OUT/checkpoints" | tr '\n' ' ')"
step_done
echo TRAIN_DONE; upload_log TRAIN_DONE

# ---------------------------------------------------------------------------------------------- step 9
begin 9 "checkpoints ${KEEP[*]} + model card -> private $MODEL_REPO (sha256 checked)"
CKSEL="$WORK/ckpt-select"; mkdir -p "$CKSEL"
for i in 0 1 2; do   # upload layout always checkpoints/010000, 020000, 050000 (dry: smoke checkpoints stand in)
    s="${KEEP[$i]:-${KEEP[-1]}}"; t=(010000 020000 050000); ln -sfn "$OUT/checkpoints/$s" "$CKSEL/${t[$i]}"
done
if dry; then tools upload-checkpoints --home "$HOMEDIR" --checkpoints "$CKSEL" --dry || fail "checkpoint upload (dry)"
else tools upload-checkpoints --home "$HOMEDIR" --checkpoints "$CKSEL" || fail "checkpoint upload or sha256 check"; fi
step_done

# ---------------------------------------------------------------------------------------------- step 10
begin 10 "preregistration check, 50K checkpoint, rollout $RUN"
if dry; then tools prereg --prereg "$HOMEDIR/PREREGISTRATION.md" --starts "$HOMEDIR/r42_reference_starts.json" --tmp "$WORK/prereg2" --dry || fail "preregistration"
else tools prereg --prereg "$HOMEDIR/PREREGISTRATION.md" --starts "$HOMEDIR/r42_reference_starts.json" --tmp "$WORK/prereg2" --check-only \
    || fail "E2t2/PREREGISTRATION.md on HF is missing or differs: not evaluating"; fi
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
if grep -n -i 'decoder' <<<"$ROLLOUT_SRC"; then fail "$ROLLOUT mentions decoder settings"; fi
grep -q 'block-positions.json' <<<"$ROLLOUT_SRC" || fail "$ROLLOUT does not write block-positions.json"
if dry; then CKDIR="$WORK/checkpoints/$CKNAME"; else CKDIR="$REPO_DIR/checkpoints/$CKNAME"; fi
rm -rf "$CKDIR"; mkdir -p "$CKDIR"; cp "$OUT/checkpoints/$FINAL/pretrained_model/"* "$CKDIR/" || fail "copy 50K checkpoint"
python3 -I - "$CKDIR/config.json" "$TE_COEFF" "$EXPECT_DECODER_LAYERS" <<'EOF' || fail "config for evaluation"
import json, sys
p, coeff, layers = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
c = json.load(open(p)); keys = ("type", "n_decoder_layers", "chunk_size", "n_action_steps", "temporal_ensemble_coeff")
before = {k: c.get(k) for k in keys}
if c.get("type") != "act" or c.get("n_decoder_layers") != layers:
    sys.exit(f"unexpected checkpoint: {before}")
c["temporal_ensemble_coeff"] = coeff; c["n_action_steps"] = 1
json.dump(c, open(p, "w"), indent=2)
print("  config:", before, "->", {k: c[k] for k in keys})
EOF
(cd "$WORK" && "$PY" -I - "$CKDIR" "$EXPECT_DECODER_LAYERS" "$TE_COEFF") <<'EOF' || fail "decoder-layer check"
import sys
from safetensors import safe_open
from lerobot.policies.act.modeling_act import ACTPolicy
d, layers, coeff = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
pol = ACTPolicy.from_pretrained(d, local_files_only=True); c = pol.config
with safe_open(f"{d}/model.safetensors", "pt") as f: saved = set(f.keys())
model = set(pol.state_dict().keys()); n = len(pol.model.decoder.layers)
ok = n == layers == c.n_decoder_layers and c.n_action_steps == 1 and c.temporal_ensemble_coeff == coeff and model == saved
print(f"  decoder layers={n} chunk={c.chunk_size} n_action_steps={c.n_action_steps} TE={c.temporal_ensemble_coeff} missing={len(model - saved)} unused={len(saved - model)}  DECODER_CHECK {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
EOF
JSONL="$REPO_DIR/outputs/rollout/$RUN.jsonl"; CLOG="$REPO_DIR/outputs/rollout/$RUN.log"
DIAG_REL="outputs/$RUN-diag"; DIAG="$REPO_DIR/$DIAG_REL"
RCMD=(python "$ROLLOUT" --task "$EVAL_FILE" --policy_type lerobot-act --policy_checkpoint_path "checkpoints/$CKNAME"
      --policy_action_horizon 1 --seed 42 --num_envs 4 --eval_rounds 48 --episode_length_s 60
      --toy_blocks_diagnostics_dir "$DIAG_REL" --headless --enable_cameras --device cuda)
if dry; then
    heavy "${RCMD[@]}"; echo "[DRY_RUN]   ... 2>&1 | tee outputs/rollout/$RUN.log   (cwd $REPO_DIR on the VM)"
    echo "[DRY_RUN] then: check 48 episodes + eval_sha256, upload $RUN.jsonl / .log, gripper_wrist.py --diag, stage_breakdown.py, factor_success.py,"
    echo "[DRY_RUN]       upload $DIAG_REL/{episode-*/block-positions.json, gripper/*.csv, stage_breakdown.*, factor/*} -> $HF_EVAL_REPO/$RUN-diag/"
elif [ -f "$JSONL" ] && check_jsonl "$JSONL" >/dev/null; then
    say "$JSONL already complete, rollout skipped"
else
    mkdir -p "$REPO_DIR/outputs/rollout"
    [ -e "$DIAG" ] && mv "$DIAG" "$DIAG.prev-$(date +%H%M%S)" && say "moved an earlier, incomplete $DIAG_REL aside (technical rerun; reported)"
    say "running: ${RCMD[*]}"
    (cd "$REPO_DIR" && "${RCMD[@]}") 2>&1 | tee "$CLOG"
    say "rollout exit code ${PIPESTATUS[0]}"
    src="$(grep -o 'per-episode log written to [^;]*' "$CLOG" | tail -1 | sed 's/per-episode log written to //')"
    [ -n "$src" ] && [ -f "$REPO_DIR/$src" ] || fail "rollout wrote no per-episode JSONL (see $CLOG)"
    cp "$REPO_DIR/$src" "$JSONL"
    grep 'Final success rate' "$CLOG" | tail -1
fi
if ! dry; then
    # values the evaluation actually used: n_action_steps from the rollout's own [SyncPolicy] line, TE from the
    # config.json the rollout loaded (the rollout does not print TE; it only strips use_peft/resize_shape/...)
    SYNC="$(grep -o '\[SyncPolicy\] chunk_size=[0-9]*, n_action_steps=[0-9]*' "$CLOG" 2>/dev/null | tail -1)"
    USED_TE="$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1])).get("temporal_ensemble_coeff"))' "$CKDIR/config.json")"
    say "EVAL_POLICY_CONFIG rollout console: '${SYNC:-none}'; temporal_ensemble_coeff=$USED_TE ($CKDIR/config.json)"
    [ "$SYNC" = "[SyncPolicy] chunk_size=120, n_action_steps=1" ] || fail "evaluation did not use chunk_size=120, n_action_steps=1 (${SYNC:-no [SyncPolicy] line in $CLOG})"
    [ "$USED_TE" = "$TE_COEFF" ] || fail "evaluation config has temporal_ensemble_coeff=$USED_TE, not $TE_COEFF"
fi
if ! dry; then
    check_jsonl "$JSONL" || fail "$RUN.jsonl incomplete or another eval file"
    hf upload "$HF_EVAL_REPO" "$JSONL" "$RUN.jsonl" --repo-type dataset --commit-message "$RUN rollout log" >/dev/null || fail "upload jsonl"
    hf upload "$HF_EVAL_REPO" "$CLOG" "$RUN.log" --repo-type dataset --commit-message "$RUN console log" >/dev/null || fail "upload console log"
    NPOS="$(find "$DIAG" -name block-positions.json | wc -l)"; say "$NPOS block-positions.json (expected 48)"
    [ "$NPOS" -gt 0 ] || fail "no block-positions.json"
    mkdir -p "$DIAG/gripper" "$DIAG/factor"
    (cd "$EVAL_TOOLS" && cvpy e2/gripper_wrist.py --diag "$DIAG" --label "$RUN" --out "$DIAG/gripper") || say "ANALYSIS_WARN gripper_wrist.py failed"
    (cd "$EVAL_TOOLS" && python3 -I e2/stage_breakdown.py "$DIAG" --jsonl "$JSONL" --md "$DIAG/stage_breakdown.md" --csv "$DIAG/stage_breakdown.csv" >/dev/null) \
        || say "ANALYSIS_WARN stage_breakdown.py failed"
    (cd "$EVAL_TOOLS" && python3 -I e2/factor_success.py "$JSONL" --out "$DIAG/factor" >/dev/null) || say "ANALYSIS_WARN factor_success.py failed"
    hfpy "$HF_EVAL_REPO" "$DIAG" "$RUN" <<'EOF' || fail "upload of $RUN-diag"
import sys
from pathlib import Path
from huggingface_hub import HfApi
repo, d, run = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
pats = ["episode-*/block-positions.json", "gripper/*.csv", "stage_breakdown.md", "stage_breakdown.csv", "factor/summary.txt", "factor/per_episode.csv"]
api = HfApi()
api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=d, path_in_repo=f"{run}-diag", allow_patterns=pats,
                  commit_message=f"{run}: block positions, gripper CSV, stage and factor tables")
local = {f"{run}-diag/{p.relative_to(d).as_posix()}" for pat in pats for p in d.glob(pat)}
remote = {f for f in api.list_repo_files(repo, repo_type="dataset") if f.startswith(f"{run}-diag/")}
print(f"  {run}-diag: {len(local)} files, missing on HF: {sorted(local - remote)[:5]}")
sys.exit(1 if local - remote else 0)
EOF
fi
step_done

# ---------------------------------------------------------------------------------------------- step 11
begin 11 "diag videos -> $HF_EVAL_REPO/eval-videos/$RUN-diag/"
if dry; then
    echo "[DRY_RUN] would upload $DIAG/**/*.{mp4,jpg,json} -> eval-videos/$RUN-diag/, check the list, then eval-videos/VIDEOS_UPLOADED_E2T2"
else
    hfpy "$HF_EVAL_REPO" "$DIAG" "$RUN" <<'EOF' || fail "video upload"
import sys, time
from pathlib import Path
from huggingface_hub import HfApi
repo, d, run = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
dest = f"eval-videos/{run}-diag"; pats = ["episode-*/*.mp4", "episode-*/*.jpg", "episode-*/*.json"]
local = sorted({p.relative_to(d).as_posix() for pat in pats for p in d.glob(pat)})
print(f"  {len(local)} files, {sum((d / f).stat().st_size for f in local) / 1e9:.2f} GB", flush=True)
api = HfApi()
for attempt in range(1, 4):
    try:
        api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=d, path_in_repo=dest, allow_patterns=pats,
                          commit_message=f"{run}: diagnostics videos, images, json"); break
    except Exception as e:
        print(f"  attempt {attempt} failed: {e}", flush=True)
        if attempt == 3: raise
        time.sleep(30)
remote = {f[len(dest) + 1:] for f in api.list_repo_files(repo, repo_type="dataset") if f.startswith(dest + "/")}
missing = sorted(set(local) - remote)
print(f"  on HF: {len(remote)} files, missing {len(missing)} {missing[:5]}")
sys.exit(1 if missing or not local else 0)
EOF
    echo "$RUN diagnostics videos uploaded $(date -u +%FT%TZ)" > "$WORK/VIDEOS_UPLOADED_E2T2"
    hf upload "$HF_EVAL_REPO" "$WORK/VIDEOS_UPLOADED_E2T2" eval-videos/VIDEOS_UPLOADED_E2T2 --repo-type dataset \
        --commit-message "$RUN videos uploaded" >/dev/null || fail "upload of VIDEOS_UPLOADED_E2T2"
fi
step_done
echo EVAL_DONE; upload_log EVAL_DONE

# ---------------------------------------------------------------------------------------------- step 12
begin 12 "preregistered analysis -> $HF_EVAL_REPO/E2t2/"
REF="$WORK/ref"
hfpy "$HF_EVAL_REPO" "$REF" <<'EOF' || fail "download R42 reference logs"
import sys
from huggingface_hub import hf_hub_download
repo, out = sys.argv[1:]
hf_hub_download(repo, "E2d-cloud-decoder2-50k-TE001-48.jsonl", repo_type="dataset", local_dir=out)
hf_hub_download("physical-ai26-toy-blocks/toy-blocks-r42-reproduction-evidence", "01-public48/50K-seed42.jsonl", repo_type="dataset", local_dir=out)
EOF
if dry; then
    # self-test: the existing Ella E2d result stands in for the new evaluation (expected: 0/7 and 35/35 by construction)
    ST="$REPO_DIR/datasets/physical-ai26-toy-blocks/toy-blocks-ella-eval"
    tools analyze --new "$ST/E2d-cloud-decoder2-50k-TE001-48.jsonl" --diag "$ST/E2d-cloud-decoder2-50k-TE001-48-diag" \
        --cloud "$REF/01-public48/50K-seed42.jsonl" --ella "$REF/E2d-cloud-decoder2-50k-TE001-48.jsonl" \
        --starts "$HOMEDIR/r42_reference_starts.json" --out "$WORK/analysis-selftest" || fail "analysis self-test"
    say "DRY_RUN: analysis self-test README -> $WORK/analysis-selftest/README.md"
    echo "[DRY_RUN] would upload README.md, e2t2_result.json -> $HF_EVAL_REPO/E2t2/"
else
    tools analyze --new "$JSONL" --diag "$DIAG" --cloud "$REF/01-public48/50K-seed42.jsonl" --ella "$REF/E2d-cloud-decoder2-50k-TE001-48.jsonl" \
        --starts "$HOMEDIR/r42_reference_starts.json" --out "$WORK/analysis" || fail "analysis"
    cat "$WORK/analysis/README.md"
    hf upload "$HF_EVAL_REPO" "$WORK/analysis" E2t2 --repo-type dataset --commit-message "E2t2: preregistered analysis" >/dev/null || fail "upload analysis"
fi
step_done
echo ALL_DONE
say "total $(( ($(date +%s) - T_START) / 60 )) min"
upload_log ALL_DONE
