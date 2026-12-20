#!/usr/bin/env bash
# One GlowsAI L40S VM (image img-nlb95mqg, user glows) for the whole day, in this order:
#   1. T1 collection          e2/run_t1_on_vm.sh      (fresh VM: clone + make install-sim)
#   2. T2 recovery collection e3/run_t2_on_vm.sh      (reuses T1's checkout; skips make install-sim when installed)
#   3. three evaluations      e2/run_eval_today.sh    (reuses the checkout; skips make install-sim when installed)
# A script that fails does not stop the next one. At the end a summary of all three is printed.
#
#   bash ~/run_today_all.sh                real run: inside tmux, after `conda deactivate`
#   DRY_RUN=1 bash e2/run_today_all.sh     every script in DRY_RUN mode (nothing starts Isaac Sim or installs it);
#                                          uses the local e2/ and e3/ copies and reports whether HF has the same bytes
#
# HF token: asked once at the start if HF_TOKEN is not exported, then exported to all three scripts.
# Scripts are downloaded from HF mimimaomao11/toy-blocks-ella-eval (e2/run_t1_on_vm.sh, e3/run_t2_on_vm.sh,
# e2/run_eval_today.sh) into ~/today-scripts/; their sha256[:12] are printed.
#
# T2 trial gate, 8 min instead of 6: e3/run_t2_on_vm.sh hard-codes TRIAL_MAX_MEAN_S=360 and has no environment
# variable for it. This wrapper therefore reads T2's result: if T2 stopped with
#   FAILED:5 trial gate: mean attempt <s>s > 360s
# (T2 checks the success rate first, so this message means the rate passed) and <s> <= TODAY_T2_TRIAL_MAX_S
# (default 480), T2 is run again with T2_SKIP_TRIAL_GATE=1. The trial part is reused (its log has T2_STOP), not
# collected again. Any other gate stop (rate < 50 %, no attempt, mean > 8 min) is left as it is.
#
# Log: ~/today_all.log (DRY_RUN: ~/today_all_dryrun.log), uploaded to HF as today_all.log after each script.
# Each script keeps its own log and markers (t1_run.log, t2_run.log, eval_today_run.log).
# Final marker: TODAY_ALL_DONE (all three ended with ALL_DONE) or TODAY_INCOMPLETE <scripts>.
#
# Resume: run the same command again; each script reuses what it already finished.
#   TODAY_RUN="t1 t2 eval"    which scripts to run, in this order (default all three)
#   TODAY_T2_TRIAL_MAX_S      T2 trial mean-attempt limit applied by this wrapper (default 480)
#   TODAY_DRY_T2_GATE=<s>     DRY_RUN only: pretend T2's first run stopped at the time gate with mean <s> seconds

DRY_RUN="${DRY_RUN:-0}"
set -o pipefail

HF_EVAL_REPO=mimimaomao11/toy-blocks-ella-eval
declare -A SRC=([t1]=e2/run_t1_on_vm.sh [t2]=e3/run_t2_on_vm.sh [eval]=e2/run_eval_today.sh)
declare -A TITLE=([t1]="T1 collection" [t2]="T2 recovery collection" [eval]="three evaluations")
TODAY_RUN="${TODAY_RUN:-t1 t2 eval}"
T2_GATE_S=360                                       # hard-coded in e3/run_t2_on_vm.sh
T2_TRIAL_MAX_S="${TODAY_T2_TRIAL_MAX_S:-480}"       # today's limit (8 min)
export PATH="$HOME/.local/bin:$PATH"                # uv installed by T1 is found by T2, eval and the log upload

dry() { [ "$DRY_RUN" = 1 ]; }
if dry; then
    REPO_DIR="$(git -C "$(dirname "$(readlink -f "$0")")" rev-parse --show-toplevel)"
    LOG="${TODAY_LOG:-$HOME/today_all_dryrun.log}"
    HF_LOG_PATH=today_all_dryrun.log
else
    LOG="$HOME/today_all.log"
    HF_LOG_PATH=today_all.log
fi
WORK="$(mktemp -d "${TMPDIR:-/tmp}/today.XXXXXX")"
T_START=$(date +%s)

say() { echo "[$(date -u +%H:%M:%S) +$(( ($(date +%s) - T_START) / 60 ))m] $*" | tee -a "$LOG"; }
upload_log() {
    command -v uvx >/dev/null || { say "log upload skipped: uvx not installed yet"; return 0; }
    if uvx --quiet --from huggingface_hub hf upload "$HF_EVAL_REPO" "$LOG" "$HF_LOG_PATH" --repo-type dataset \
          --commit-message "today_all log: $1" >/dev/null 2>"$WORK/upload.err"; then
        say "log uploaded to $HF_EVAL_REPO/$HF_LOG_PATH ($1)"
    else
        say "WARN: log upload failed: $(tail -1 "$WORK/upload.err")"
    fi
}
die() { say "TODAY_ABORT $*"; upload_log "TODAY_ABORT"; exit 1; }

# ---------------------------------------------------------------------------------------------- checks
say "===== run_today_all DRY_RUN=$DRY_RUN user=$(whoami) host=$(hostname) order='$TODAY_RUN' log=$LOG"
for k in $TODAY_RUN; do [ -n "${SRC[$k]:-}" ] || die "unknown name '$k' in TODAY_RUN (use t1 t2 eval)"; done
if ! dry; then
    [ "$(whoami)" = glows ] || die "whoami=$(whoami): run this only on the GlowsAI VM (user glows)"
    PY="$(command -v python || true)"; PY_REAL="$(readlink -f "$PY" 2>/dev/null || true)"
    if [ -n "${CONDA_PREFIX:-}" ] || [[ "$PY" == /home/glows/projects/IsaacLab* ]] || [[ "$PY_REAL" == /home/glows/projects/IsaacLab* ]]; then
        die "conda / the image's Isaac Lab python is active (CONDA_PREFIX=${CONDA_PREFIX:-}); run: conda deactivate; conda deactivate"
    fi
fi

# HF token: once, shared by the three scripts.
if [ -z "${HF_TOKEN:-}" ]; then
    read -rsp "HF token: " HF_TOKEN; echo
fi
export HF_TOKEN
HF_USER="$(curl -fsS -H "Authorization: Bearer $HF_TOKEN" https://huggingface.co/api/whoami-v2 \
           | python3 -I -c 'import json, sys; print(json.load(sys.stdin)["name"])')" || die "HF token rejected"
say "HF token ok (user $HF_USER); exported to all scripts"

# ---------------------------------------------------------------------------------------------- scripts
if dry; then SCRIPT_DIR="$WORK/scripts"; else SCRIPT_DIR="$HOME/today-scripts"; fi
mkdir -p "$SCRIPT_DIR/hf"
declare -A RUN_PATH
for k in $TODAY_RUN; do
    f="${SRC[$k]}"; hfcopy="$SCRIPT_DIR/hf/$(basename "$f")"
    if curl -fsSL -H "Authorization: Bearer $HF_TOKEN" -o "$hfcopy" \
            "https://huggingface.co/datasets/$HF_EVAL_REPO/resolve/main/$f"; then
        hfsha="$(sha256sum "$hfcopy" | cut -c1-12)"
    else
        rm -f "$hfcopy"; hfsha=none
    fi
    if dry; then
        RUN_PATH[$k]="$REPO_DIR/$f"
        locsha="$(sha256sum "$REPO_DIR/$f" | cut -c1-12)"
        if [ "$hfsha" = "$locsha" ]; then same="HF copy identical"; else same="HF copy $hfsha DIFFERS (upload before the real run)"; fi
        say "  $k: local $f $locsha; $same"
    else
        [ "$hfsha" != none ] || die "cannot download $f from $HF_EVAL_REPO"
        RUN_PATH[$k]="$hfcopy"
        say "  $k: $f from HF, sha256[:12] $hfsha"
    fi
done
upload_log "start"

# ---------------------------------------------------------------------------------------------- run
declare -A RC MIN NOTE
run_script() {   # key tag [VAR=value ...]  -> output in $WORK/<tag>.out, exit code in RC[key]
    local k=$1 tag=$2; shift 2
    local t0; t0=$(date +%s)
    say "===== ${TITLE[$k]}: bash ${RUN_PATH[$k]} ${*:-}"
    env "$@" DRY_RUN="$DRY_RUN" bash "${RUN_PATH[$k]}" </dev/null 2>&1 | tee "$WORK/$tag.out"
    RC[$k]=${PIPESTATUS[0]}
    MIN[$k]=$(( ${MIN[$k]:-0} + ($(date +%s) - t0) / 60 ))
    say "${TITLE[$k]} ($tag) exit ${RC[$k]} after $(( ($(date +%s) - t0) / 60 )) min"
    # T2's step 2 stops if a process with the previous script's name is still alive; wait for stragglers (tee etc.)
    local base; base="$(basename "${RUN_PATH[$k]}")"
    for _ in $(seq 30); do pgrep -f "$base" >/dev/null || break; sleep 2; done
    pgrep -af "$base" >/dev/null && say "WARN: processes named $base still running: $(pgrep -f "$base" | tr '\n' ' ')"
}

# Does T2's output show the time gate with a mean within today's limit? Prints the decision.
t2_gate_decision() {   # output file -> "rerun <s>" | "keep <reason>" | "none"
    local line s
    line="$(grep -E '^FAILED:5 trial gate: ' "$1" | tail -1)"
    [ -n "$line" ] || { echo none; return; }
    if [[ "$line" =~ mean\ attempt\ ([0-9]+)s\ \>\ ${T2_GATE_S}s ]]; then
        s=${BASH_REMATCH[1]}
        if [ "$s" -le "$T2_TRIAL_MAX_S" ]; then echo "rerun $s"; else echo "keep mean ${s}s > ${T2_TRIAL_MAX_S}s"; fi
    else
        echo "keep ${line#FAILED:5 trial gate: }"
    fi
}

if dry; then   # self-test of the gate decision on synthetic T2 outputs
    for c in "400|FAILED:5 trial gate: mean attempt 400s > 360s|rerun 400" \
             "500|FAILED:5 trial gate: mean attempt 500s > 360s|keep mean 500s > ${T2_TRIAL_MAX_S}s" \
             "rate|FAILED:5 trial gate: success rate 0/2 < 0.5|keep success rate 0/2 < 0.5" \
             "ok|STEP_DONE:5|none"; do
        IFS='|' read -r name line want <<<"$c"
        printf '%s\n' "$line" > "$WORK/gate-$name.out"
        got="$(t2_gate_decision "$WORK/gate-$name.out")"
        [ "$got" = "$want" ] || die "gate self-test $name: got '$got', want '$want'"
        say "  gate self-test $name -> $got"
    done
fi

for k in $TODAY_RUN; do
    case $k in
        t1|eval) run_script "$k" "$k" ;;
        t2)
            if dry && [ -n "${TODAY_DRY_T2_GATE:-}" ]; then
                say "===== ${TITLE[t2]}: DRY_RUN simulated first run stopping at the time gate (mean ${TODAY_DRY_T2_GATE}s)"
                echo "FAILED:5 trial gate: mean attempt ${TODAY_DRY_T2_GATE}s > ${T2_GATE_S}s" | tee "$WORK/t2.out"
                RC[t2]=1
            else
                run_script t2 t2
            fi
            DEC="$(t2_gate_decision "$WORK/t2.out")"
            case $DEC in
                rerun*) NOTE[t2]="trial mean ${DEC#rerun }s > 6 min but <= $((T2_TRIAL_MAX_S / 60)) min: rerun with T2_SKIP_TRIAL_GATE=1"
                        say "T2 ${NOTE[t2]}"
                        run_script t2 t2-rerun T2_SKIP_TRIAL_GATE=1 ;;
                keep*)  NOTE[t2]="trial gate stopped T2: ${DEC#keep } (not relaxed)"; say "T2 ${NOTE[t2]}" ;;
            esac ;;
    esac
    upload_log "${k} exit ${RC[$k]}"
done

# ---------------------------------------------------------------------------------------------- summary
last_out() { local f; for f in "$WORK/$1-rerun.out" "$WORK/$1.out"; do [ -f "$f" ] && { echo "$f"; return; }; done; }
pick() { grep -E "$2" "$1" | sed -E 's/^\[[0-9:]+ \+[0-9]+m\] //' | cut -c1-260; }
say "===== TODAY SUMMARY"
INCOMPLETE=()
for k in $TODAY_RUN; do
    out="$(last_out "$k")"
    end="$(grep -E '^(ALL_DONE|FAILED:[0-9]+ |EVAL_TODAY_INCOMPLETE)' "$out" | tail -1)"
    [ "$end" = ALL_DONE ] || INCOMPLETE+=("$k")
    say "[$k] ${TITLE[$k]}: exit ${RC[$k]}, ${MIN[$k]} min, end: ${end:-<no end marker>}"
    [ -n "${NOTE[$k]:-}" ] && say "  note: ${NOTE[$k]}"
    case $k in
        t1)   pat='T1_TOTAL|T1_LIGHT_CELLS|STEP6_|^FAILED:' ;;
        t2)   pat='T2_TOTAL|T2_SHORTFALL|T2_SUMMARY|STEP6_|^FAILED:|TRIAL attempts' ;;
        eval) pat='episodes=[0-9]+ succeeded=|Final success rate|^FAILED:|DIAG_INCOMPLETE|ANALYSIS_WARN' ;;
    esac
    [ "$k" = t1 ] || pat="$pat|make install-sim skipped|running make install-sim|SETUP_CLONE=|reusing .*\(|git clone|DRY_RUN\] would run: (git clone|make install-sim)"
    while IFS= read -r l; do say "  $l"; done < <(pick "$out" "$pat")
done
if [ "${#INCOMPLETE[@]}" -eq 0 ]; then
    say "TODAY_ALL_DONE"
else
    say "TODAY_INCOMPLETE ${INCOMPLETE[*]}"
fi
say "total $(( ($(date +%s) - T_START) / 60 )) min"
upload_log "summary"
[ "${#INCOMPLETE[@]}" -eq 0 ]
