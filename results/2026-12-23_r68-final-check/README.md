# 19 · R68 final check: recomputed reports, overlap with the training data, the 6 new expert clips

## Purpose
YAW-FG amendment 3 evaluated R68 (R64 FT5K fine-tuned with 10 pre-close expert corrections) against R64 FT5K, first
on the official task (NORMAL_PAIRED), then on mirrored-green scenes with the green bridge at 15°–25°, each scene run once at +|g| and once at −|g|
(YAW25_HARD). This folder closes the
three checks left open after the run:

1. Do the two `REPORT.md` files on HF follow from the raw per-seed results? (local recompute)
2. Are any evaluation scenes near duplicates of R64's or R68's training data, and do the results change without them?
   (amendment 3 §5: a local sensitivity analysis, because the training data is private)
3. Are the 6 expert clips that R68 added beyond the 4 already verified intact and consistent? (the method of
   `2026-12-23_dagger4-verify`, which is not in this repository)

## Date, status
- Evaluation run: 2026-12-23 on the VM (amendment 3 runner `e2/r68_paired/run_r68_paired.sh`, sha256
  `70b85a48be5e…`); NORMAL_PAIRED finished 12:06 UTC, YAW25_HARD 15:08 UTC (`ALL_DONE`).
- Checks: 2026-12-24, locally. Status: done.
- Neither stage is an official score (`official_leaderboard: false`); they are not pooled with other runs.

## Inputs
| item | source |
| --- | --- |
| Evaluation results | HF `physical-ai26-toy-blocks/toy-blocks-ella-eval` (private) @ `a8ef48e7dba6` (the VM's last commit): `NORMAL_PAIRED/`, `YAW25_HARD/` (merged JSONLs, `*-diag/`, `parts/` with the per-seed JSONL, console logs, block positions and traces, the analysis outputs) |
| Tools (pinned by the runner) | same HF revision; the runner and the YAW25_HARD and NORMAL_PAIRED scripts are also in this repository, byte-identical to HF (`e2/r68_paired/`, `e2/yaw25_hard/`): `e2/r68_paired/r68_tools.py` (`e07fec35285c…`), `e2/yaw25_hard/yaw25_hard_tools.py` (`00212d83e859…`), `wrist_reference.py` (`a1ed1220386c…`), `e2/yaw25_eval/yaw25_tools.py` (`06b843f8767e…`), `e2/gripper_common.py` (`21f86cb17bcb…`), `e2/verify_final/verify_final_tools.py` (`40f711b45222…`), `e2/yaw-firstgrasp-prereg/analyze_yaw_firstgrasp.py` (`09762038f6bb…`) |
| Rules | `e2/yaw-firstgrasp-prereg/PREREGISTRATION.md` (`211c5c311aff…`), `AMENDMENT-1.md` §3.4 (overlap rule), `AMENDMENT-2.md` (`503908d67ae2…`), `AMENDMENT-3.md` (`2af4e1edd3e8…`), all in `e2/yaw-firstgrasp-prereg/` |
| R68 training data | model `physical-ai26-toy-blocks/toy-blocks-act-r68-preclose-dagger10-kd2-ft5k-20261223` @ `76fcf8fff9c2` (private): 86 normal episodes = merged-62 (`toy-blocks-merged-62-20261212` @ `9970de4e9eed`) + lighting-24 (`toy-blocks-lighting-supplement-24-20261217` @ `be8e24631f6b`), and the 10 clips in `training/expert-clips/` (4 `existing4-*`, 6 `fresh6-*`) |
| R64 training data | dataset `physical-ai26-toy-blocks/toy-blocks-r64-firstgrasp-regrasp-kd-data-20261220` @ `7f7bca4c2602` (private): 12 normal episodes (6 of merged-62, 6 of lighting-24, listed in `sources.json`), 24 T1 episodes (this project's own data), 5 R63 episodes, 8 R59 recovery clips |

## How to reproduce
```bash
# 1. evaluation results and pinned tools
hf download physical-ai26-toy-blocks/toy-blocks-ella-eval --repo-type dataset --revision a8ef48e7dba6714365a433205c13e2ff8d0ddd6e \
    --include 'NORMAL_PAIRED/*' 'YAW25_HARD/*' 'e2/r68_paired/*' 'e2/yaw25_hard/*' 'e2/yaw25_eval/*' \
              'e2/yaw-firstgrasp-prereg/*' 'e2/verify_final/*' 'e2/gripper_common.py' --local-dir outputs/r68/hf
# 2. recompute: put the tools in one folder as the runner does (r68_tools.py, yaw25_hard_tools.py, wrist_reference.py,
#    yaw25_tools.py, gripper_common.py, verify_final_tools.py; prereg/ with the four rule files and analyze_yaw_firstgrasp.py),
#    then, per stage and model (NP-<m>-48 / Y25H-<m>-hard-48), exactly the runner's commands:
python3 -I r68_tools.py merge-normal --name NP-R68-48 --parts outputs/r68/hf/NORMAL_PAIRED/parts/NP-R68-48 \
    --seeds 532931 ... 532942 --checkpoint-label checkpoints/R68P-R68-TE001 --model-sha256 <weight> --jsonl-out <jsonl> --diag-out <diag>
python3 -I r68_tools.py merge ...            # YAW25_HARD (seeds 532925-532930)
python3 -I r68_tools.py lift --name <name> --jsonl <jsonl> --diag <diag> --out <diag>/lift.json
r68_tools.py closes ...                      # NORMAL_PAIRED only (pandas, numpy, matplotlib)
python3 -I r68_tools.py starts --runs R64-FT5K=<jsonl> R68=<jsonl> --out <ana>/starts.json
python3 -I r68_tools.py mirror --runs R64-FT5K=<jsonl> R68=<jsonl> --out <ana>/mirror.json   # YAW25_HARD
r68_tools.py analyze-normal --prereg-script prereg/analyze_yaw_firstgrasp.py --runs R64-FT5K=<jsonl>:<diag> R68=<jsonl>:<diag> \
    --starts <ana>/starts.json --out <ana>
r68_tools.py analyze-hard ... --mirror <ana>/mirror.json --out <ana>
# 3. training data (private): merged-62 and lighting-24 data/ + meta/ at the revisions above; from the R64 dataset
#    sources.json, t1/, r63/ (data, meta) and recovery/*/results/*/{result.json, recovery.npz}; from the R68 model
#    UPLOAD_SHA256SUMS.txt and training/
# 4. overlap and sensitivity (three yaw variants)
uv run --no-sync python scripts/analysis/r68_final_check.py --merged62 <m62> --light24 <l24> --t1 <t1/part1> <t1/trial> \
    --r63 <r63/pilot-3> <r63/pilot30-3> --recovery <R64 data> --r64-sources <R64 data>/sources.json --clips <R68 model> \
    --np-runs R64-FT5K=<NP-R64-FT5K-48.jsonl> R68=<NP-R68-48.jsonl> --hard-runs R64-FT5K=<Y25H-R64-FT5K-hard-48.jsonl> R68=<Y25H-R68-hard-48.jsonl> \
    --prereg-script e2/yaw-firstgrasp-prereg/analyze_yaw_firstgrasp.py --private-out outputs/r68/overlap --summary outputs/r68/overlap.json
#    the same with --fk-green and with --pos-only
# 5. the 6 new clips: dagger_verify.py (the 2026-12-23_dagger4-verify script; not in this repository) on a view of the R68 model
#    folder: segments/<clip>/ = training/expert-clips/<clip>/, SHA256SUMS.json from UPLOAD_SHA256SUMS.txt,
#    provenance/qualified-segments.json from training/data-audit.json (expert_frames; full_frames = end + 1)
uv run --no-sync python -I scripts/analysis/dagger_verify.py --dataset <view of fresh6-*> --expect-expert-frames 1427 \
    --eval YAW25_EVAL=<Y25-R64-FT5K-yaw25-48.jsonl> YAW25_HARD=<Y25H-R68-hard-48.jsonl> NORMAL_PAIRED=<NP-R68-48.jsonl> --out <dir>
```
`analyze_yaw_firstgrasp.py` needs `gripper_common.py` in the folder above it. Steps 2 and 4 used Python 3.11 with
pandas, numpy and matplotlib in an isolated `uv` environment, as on the VM.

## Outputs
| file | content |
| --- | --- |
| `summary.json` | all check results as counts and ranges: recompute comparison, training-start counts, overlap and sensitivity for the three yaw variants, the 6 clips |
| `raw/NORMAL_PAIRED/REPORT.md`, `normal_paired_result.json` | the VM's NORMAL_PAIRED analysis (identical to the recompute) |
| `raw/YAW25_HARD/REPORT.md`, `yaw25_hard_result.json`, `figures/` | the VM's YAW25_HARD analysis (the report is identical to the recompute; the JSON differs by float rounding only) |
| `raw/NORMAL_PAIRED/closes.csv` | this project's NORMAL_PAIRED evaluation, one row per run and scene (96 rows): status, close events from the trace, the first close (time, block, outcome, stable lift), brief empty closes, and the TCP and nearest block at the first close command; copied from HF |
| `raw/YAW25_HARD/firstclose.csv` | this project's YAW25_HARD evaluation, one row per run and scene (96 rows): green sign and group, status, the first close command (time, target, hand minus the expert's wrist reference ΔX/ΔY/ΔZ/Δyaw), green pushed or turned before it, green first-grasp stable lift; copied from HF |
| not included | per-scene overlap files (they name training episodes of private datasets), the training-start list, and `dagger_verify.py` with its per-clip results for the 6 clips (`summary.json`, `segments.csv`, `overlap.csv`, figure): the per-clip results are not published; only the aggregates in `summary.json` and below are |

## Results

### 1. The two reports follow from the raw results
- All 14 files that the runner pins have the pinned sha256 on HF; the runner matches the sha256 recorded at upload.
- Recomputed from `parts/` with the runner's commands, **both `REPORT.md` files are byte-identical** to HF, as are
  `normal_paired_result.json`, both `starts.json`, `mirror.json`, the two figures, the four `lift.json` and every
  `block-positions.json` and trace (192 episodes).
- The four merged JSONLs are equal after parsing (only the key order in the header line differs).
- `closes.csv`, `firstclose.csv`, the two `closes.json` and `yaw25_hard_result.json` differ by float rounding only
  (largest difference 5.7e-14, from a different numpy version); no reported number changes.

| stage | R64-FT5K | R68 | pairs | b (only R68) | c (only R64) | exact McNemar p | decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| NORMAL_PAIRED (official task) | 46/48 | 44/48 | 48 | 0 | 2 | 0.500 | no measurable effect → **R68 submitted** (rule written before the run) |
| YAW25_HARD (green 15°–25°, + and − per group) | 22/48 | 18/48 | 48 | 4 | 8 | 0.388 | directionally worse (not significant) |

b = scenes where only R68 succeeded, c = scenes where only R64 FT5K succeeded (as `only_new_b` and `only_control_c` in
the HF reports).

YAW25_HARD secondary: green-first-grasp stable lift R68 21/48 vs R64 FT5K 23/48 (b = 2, c = 4, p = 0.688); gripper-yaw slope
R68 0.296 vs R64 FT5K 0.248, difference 0.049 (95% CI 0.036–0.063). The negative-angle drop flag is set (c − b = 4 on 24 pairs).

### 2. Overlap with the training data
Training starts: merged-62 62, lighting-24 24, T1 24, R63 5, R59 recovery 8, R68 clips 10. R64's set has 49 starts
(its 12 normal episodes, T1, R63, recovery), R68's 96 (86 normal + 10 clips), the union 133 (R68 is fine-tuned from
R64, so both sets are upstream of R68).

Block yaw of the training starts:
- **Clips:** measured from the quaternions in `reset.json`.
- **merged-62, lighting-24, T1:** 0. These were recorded with the official reset, which does not rotate the blocks
  (all 48 NORMAL_PAIRED starts have yaw offset 0.000).
  - Forward kinematics at the scripted expert's green close gives −10…+20° for merged-62 and −0.1…+5.9° for
    lighting-24, in whole-degree steps. T1 gives −0.1° every time.
  - The steps look like the older expert's choice of wrist angle, not like rotated blocks. That reading is used only in
    the variant "FK green" below.
- **R63 and R59 recovery:** no orientation is recorded, so their yaw is left out of D. This can only flag more scenes.
- **Positions only:** a robustness variant that ignores yaw everywhere except the clips.

Rule (AMENDMENT-1.md §3.4): D = max over blocks of xy distance / 5 mm and yaw difference / 10°; near duplicate if
D ≤ 1; green-only near duplicate the same test on green alone. Values are for the union (R64 + R68); the separate sets
are in `summary.json`.

| stage | variant | closest whole scene D | whole-scene near duplicates | green-only near duplicates | without green-only near duplicates |
| --- | --- | ---: | ---: | ---: | --- |
| NORMAL_PAIRED | all three | 1.211 | **0** | 43 of 48 | 5 pairs, b = 0, c = 0: no decision (< 40 pairs) |
| YAW25_HARD | default | 1.911 | **0** | 4 | 44 pairs, b = 4, c = 8, p = 0.388: directionally worse (not significant) |
| YAW25_HARD | FK green | 1.596 | **0** | 7 | 41 pairs, b = 4, c = 8, p = 0.388: directionally worse (not significant) |
| YAW25_HARD | positions only | 1.596 | **0** | 42 | 6 pairs, b = 1, c = 0: no decision (< 40 pairs) |

- **No whole-scene near duplicate in either stage, against either model's data, in any variant.** Both primary results
  are unchanged without them.
- **NORMAL_PAIRED:** most green starts sit on top of a normal training episode. That is expected: the evaluation uses
  the same official reset as the 86 normal demos.
  - Without the green-only near duplicates, 5–23 pairs remain, depending on the training set. In those pairs R68 never
    succeeds where R64 FT5K fails (b = 0), and R64 FT5K succeeds where R68 fails at most once (c ≤ 1).
  - Too few pairs for a decision (fewer than 40).
- **YAW25_HARD default and FK green:**
  - Default: the 4 green-only near duplicates are 2 scenes whose nearest green is the same R59 recovery clip (yaw
    unknown) and 2 whose nearest green is in two of R68's existing 4
    clips. FK green: the same 2 clip scenes, 4 scenes nearest a
    merged-62 episode and 1 nearest the R59 recovery clip (7).
  - Without them, b and c stay 4 and 8, and on the green − subset 3 and 7.
  - The result does not come from scenes the models were trained on.
- **YAW25_HARD positions only:** this ignores the 15–25° yaw difference that YAW25_HARD exists to test. The green
  positions overlap the normal demos as in NORMAL_PAIRED, and only 6 pairs remain.
  - Descriptive only; it is not a near-duplicate result under the rule.

### 3. The 6 new expert clips (R68 `training/expert-clips/fresh6-*`)
All 6 target green; 4 have positive yaw and 2 negative, |yaw| 16.4–24.1°. Verified with the dagger4 method; all
problems lists are empty.

| check | result |
| --- | --- |
| Checksums | 36/36 files match `UPLOAD_SHA256SUMS.txt`; 24/24 Hub LFS sha256 match (the 12 JSON files are not LFS); `data-audit.json` and `clip-manifest.json` sha256 = list = local for all 10 clips (60/60) |
| Existing 4 | the 24 files in R68's `existing4-*` are byte-identical to `toy-blocks-r64-yaw25-preclose-dagger4-20261222` @ `2a7e0d58`; re-running the check on all 10 reproduces the dagger4 numbers |
| Expert frames | 234 + 234 + 237 + 234 + 236 + 252 = **1,427** = `expert_mask` = `result.json` = `data-audit.json`; with the 884 of the existing 4: 2,311 = the model card |
| Label range | `data-audit.json` start = takeover tick = first expert frame, end = last frame, in 10/10 clips; `expert_mask` one contiguous run; stage `policy` exactly outside it |
| Integrity | array shapes as expected, ticks contiguous, 0 non-finite values; `jaw-joint-action.npz` = trace (joints, actions, ticks, finger width identical, jaw yaw within 0.34°); video frames (front, wrist) = trace frames; `reset.json` = tick 0 |
| Stages, gripper | policy → retract → align → descend → close → lift in all 6; expert gripper commands only −1 and +1; the expert close moves the fingers at the next row |
| Action–state alignment | motion correlation 0.86–0.90 at k = 0, 0.77–0.82 at k = −1: actions are not recorded one row late |
| Takeover | the commanded joint targets jump by 0.074–0.082 rad (2.3–6.0 times the 99th percentile around it); the joint state jump is below its 99th percentile in 6/6; hand speed after takeover 2.25–2.45 mm per tick against a segment 99th percentile of 4.8–5.1 |
| `result.json` proof | recomputed within 0.054 mm (xy error), 0.007° (jaw error), 0.001° (measured yaw) |

Hand minus the expert's wrist reference:
- **At takeover:**
  - The hand was 9.9–12.2 mm lower than the expert's close height and 8.5–16.0 mm off horizontally.
  - The jaw was 3.9–9.1° under-rotated for the positive angles. For the negative angles it was 24.1–29.2° off in the
    positive direction: it had not turned toward the negative angle at all. This is the same pattern as the existing 4.
- **At the expert's close:** within 1.6–3.2 mm horizontally and 0.4° in yaw.
- **Before the takeover:** the policy moved the green bridge by 0.1–2.3 mm and turned it by 0.1–1.6°. By amendment 2's
  rule (≥ 2 mm or ≥ 1°), 4 of 6 count as pushed.

End of the clips and ACT chunk 120: as in the existing 4.
- **End of each clip:** 79–91 frames (1.3–1.5 s) after the expert's close. The bridge is 63–74 mm up and still rising,
  with the fingers at 31.5–32.2 mm.
- **Held lift is short:** the bridge has been ≥ 20 mm up for only 0.45–0.47 s, so the 1-second stable-lift rule cannot
  be met inside a clip (0/6). Cloud's `first_stable_lift_tick` is 8–9 ticks after our 20 mm crossing.
- **Chunk targets run past the end:** 47–51% of the expert frames have a 120-step target that runs past the clip end,
  and 24–25% of all target steps are padding.

Overlap of the 6 clips with evaluation scenes (each clip against the scenes, the dagger4 direction):
- No whole-scene near duplicate with YAW25_EVAL (closest D 3.04), YAW25_HARD (2.89) or NORMAL_PAIRED (3.07).
- Green alone: none with YAW25_HARD (closest 1.35) or NORMAL_PAIRED (1.62).
- 2 green-only near duplicates are with YAW25_EVAL scenes (D 0.63 and 0.80). These matter only for a YAW25_EVAL run of
  a model trained on these clips; R68 was not evaluated on YAW25_EVAL.

## Conclusion
- **Recompute:** the HF reports are exactly what the raw per-seed results give.
- **NORMAL_PAIRED:** R68 vs R64 FT5K is "no measurable effect" (R68 44/48, R64 FT5K 46/48; only R64 FT5K succeeded
  in 2 scenes, only R68 in 0: b = 0, c = 2). Under the rule written
  before the run, R68 is submitted.
- **YAW25_HARD:** R68 is directionally worse (R68 18/48, R64 FT5K 22/48; only R64 FT5K succeeded in 8 scenes, only R68
  in 4: b = 4, c = 8, p = 0.39), mostly on the negative green angles (b = 3, c = 7). Its gripper-yaw slope is slightly higher (+0.05), but that does not turn into more successes.
- **Overlap:** no evaluation scene is a whole-scene near duplicate of R64's or R68's training data. Leaving out the
  green-only near duplicates does not change the YAW25_HARD result under the rule's yaw definition.
- **The 6 new clips:**
  - They are intact and consistent: checksums, frame counts, label range, alignment, proof values.
  - They share the existing 4's training caveats: truncated chunk targets, a lift held under 1 s at the clip end, and a
    target jump at the takeover.

## Limitations
- **Training-data yaw:**
  - The yaw of merged-62, lighting-24 and T1 is taken as 0 from the official reset, not measured. Their files store
    positions only.
  - R63 and the R59 recovery clips have no recorded yaw, so their yaw is left out of D.
  - The three variants bracket this.
- **Training lineage:** R64 itself was fine-tuned from R59. R59's and R53's training data beyond merged-62, lighting-24
  and the 8 recovery clips is not part of this check.
- **Nearest clip only:** the clip overlap uses one start per clip, the reset before the policy prefix. The clips'
  expert labels start later, from a state the policy reached.
- **Not independent, not official:** the 48 scenes of each stage come from 12 seeds (NORMAL_PAIRED) or 24 mirrored
  groups (YAW25_HARD), so they are not fully independent. Neither stage is an official score.

## Related
- [`../2026-12-23_yaw25-eval/`](../2026-12-23_yaw25-eval/): amendment 1 (R65, R66 vs R64 FT5K on ±25°)
- [`../2026-12-22_yaw25-verify/`](../2026-12-22_yaw25-verify/): the forward-kinematics yaw calibration used here
- [`../2026-12-21_new-data-verify/`](../2026-12-21_new-data-verify/): verification of R64's training data (R63, recovery, T1, normal 12)
