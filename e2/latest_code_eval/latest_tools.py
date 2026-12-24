"""Tools for LATEST_CODE_EVAL: R68 and R64 with the course's latest code (HCIS-Lab/physical-ai26-course-project @ 60e3e6e).

Standard library only, except: fetch-model (huggingface_hub), policy-check (LeRobot), selftest-probe (torch, Pillow).
Subcommands:
  fetch-model     download a model at a pinned revision, Hub checksums checked
  set-config      config.json of the local copy: n_action_steps 1, temporal_ensemble_coeff (ACT, 1 decoder layer)
  policy-check    load the copy with LeRobot: chunk 120, n_action_steps 1, TE, all weights used, (un)normalizer
  check-run       a finished run: JSONL header, 50 episodes, the console's final line, the horizon actually used
  damping         the probe's PhysX damping readings in the console log: every joint 10 in every env
  sanitize        a text file without local paths or tokens (and the JSONL checkpoint path replaced by a label)
  scan            fail if a file still holds a local path or a token
  frames          screenshots (front and wrist: grasp, transport, three in the box) from the probe's frames
  starts          the per-episode starts of two runs (block positions, lighting, instruction)
  analyze         Wilson 95% intervals, exact McNemar on the identical starts, REPORT.md / paired.json / episodes.csv
  old-starts      descriptive: how many new starts equal a start of the old-code seed-42 run (expected: none)
  fake-rollout    write a stand-in for scripts/rollout.py (no Isaac Sim) with the same entry points, for the self-tests
  selftest        statistics, sanitizer, starts, screenshot selection
  selftest-probe  latest_probe.py on the stand-in: hooks, damping stop, frames
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

B3 = ("green_block", "blue_block", "red_block")
CAMS = ("front", "wrist")
POS_TOL_MM, LIGHT_TOL = 0.1, 1.0
TE = 0.01


def die(msg: str, code: int = 1) -> None:
    print(f"ERROR {msg}", flush=True)
    sys.exit(code)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def blob_sha1(p: Path) -> str:
    data = Path(p).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


# ------------------------------------------------------------------------------------------- statistics
def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def pct(lo_hi: tuple[float, float]) -> str:
    return f"{100 * lo_hi[0]:.1f}%–{100 * lo_hi[1]:.1f}%"


# ------------------------------------------------------------------------------------------- model files
def cmd_fetch_model(a) -> None:
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    info = {p.path: p for p in api.get_paths_info(a.repo, a.files, revision=a.rev)}
    missing = [f for f in a.files if f not in info]
    if missing:
        die(f"{a.repo}@{a.rev[:8]} lacks {missing}")
    print(f"  {a.repo} @ {a.rev[:12]}")
    bad = []
    for f in a.files:
        local = Path(hf_hub_download(a.repo, f, revision=a.rev, local_dir=a.out))
        p = info[f]
        ok = sha256(local) == p.lfs.sha256 if p.lfs else blob_sha1(local) == p.blob_id
        print(f"  {'ok ' if ok else 'BAD'} {f} ({local.stat().st_size} bytes, "
              f"{'sha256 ' + p.lfs.sha256[:12] if p.lfs else 'blob ' + p.blob_id[:12]})")
        if not ok:
            bad.append(f)
    if bad:
        die(f"Hub checksum mismatch: {bad}")


def cmd_set_config(a) -> None:
    p = Path(a.dir) / "config.json"
    c = json.loads(p.read_text())
    keys = ("type", "n_decoder_layers", "chunk_size", "n_action_steps", "temporal_ensemble_coeff")
    before = {k: c.get(k) for k in keys}
    if c.get("type") != "act" or c.get("n_decoder_layers") != 1 or c.get("chunk_size") != 120:
        die(f"unexpected checkpoint: {before} (expected ACT, 1 decoder layer, chunk 120)")
    c["n_action_steps"] = 1
    c["temporal_ensemble_coeff"] = a.te
    p.write_text(json.dumps(c, indent=2))
    print(f"  config: {before} -> {({k: c[k] for k in keys})}")


def cmd_policy_check(a) -> None:
    import torch
    from safetensors import safe_open
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors
    d = a.dir
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pol = ACTPolicy.from_pretrained(d, local_files_only=True)
    pol.to(dev)
    c = pol.config
    with safe_open(f"{d}/model.safetensors", "pt") as f:
        saved = set(f.keys())
    model = set(pol.state_dict().keys())
    over = {"device_processor": {"device": dev}}
    pre, post = make_pre_post_processors(c, pretrained_path=d,
                                         preprocessor_overrides={**over, "rename_observations_processor": {"rename_map": {}}},
                                         postprocessor_overrides=over)
    pre_steps = [type(s).__name__ for s in pre.steps]
    post_steps = [type(s).__name__ for s in post.steps]
    norm = any("Normalizer" in s for s in pre_steps) and any("Unnormalizer" in s for s in post_steps)
    n = len(pol.model.decoder.layers)
    ok = (n == 1 == c.n_decoder_layers and c.n_action_steps == 1 and c.temporal_ensemble_coeff == a.te
          and c.chunk_size == 120 and model == saved and norm)
    print(f"EVAL_POLICY_CONFIG {a.name}: type={c.type} n_decoder_layers={n} chunk_size={c.chunk_size} "
          f"n_action_steps={c.n_action_steps} temporal_ensemble_coeff={c.temporal_ensemble_coeff} "
          f"weights(missing={len(model - saved)} unused={len(saved - model)}) preprocessor={pre_steps} "
          f"postprocessor={post_steps} -> {'OK' if ok else 'MISMATCH'}", flush=True)
    if not ok:
        die(f"EVAL_POLICY_CONFIG {a.name} does not match (1 decoder layer, chunk 120, n_action_steps 1, TE {a.te}, "
            f"all weights used, normalizer + unnormalizer)")


# ------------------------------------------------------------------------------------------- runs
def read_jsonl(p: Path) -> tuple[dict | None, list[dict]]:
    head, eps = None, []
    for line in Path(p).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("type") == "header":
            head = r
        elif r.get("type") == "episode":
            eps.append(r)
    return head, eps


def probe_lines(text: str, tag: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        if line.startswith(f"[latest-probe] {tag} "):
            out.append(json.loads(line[len(f"[latest-probe] {tag} "):]))
    return out


def cmd_check_run(a) -> None:
    head, eps = read_jsonl(a.jsonl)
    text = Path(a.console).read_text(errors="replace")
    errs = []
    if head is None:
        die(f"{a.jsonl}: no header")
    for k, v in (("eval_sha256", a.eval_sha256), ("seed", a.seed), ("num_envs", a.num_envs),
                 ("task", "Public-ToyBlocksCollection-Eval-v0")):
        if head.get(k) != v:
            errs.append(f"header {k}={head.get(k)!r}, expected {v!r}")
    if float(head.get("episode_length_s", -1)) != float(a.episode_length_s):
        errs.append(f"header episode_length_s={head.get('episode_length_s')}")
    if Path(str(head.get("eval_file", ""))).name != "toy_blocks_collection_eval.py":
        errs.append(f"header eval_file={head.get('eval_file')}")
    idx = [e["episode"] for e in eps]
    if sorted(idx) != list(range(a.episodes)):
        errs.append(f"episodes {len(eps)} (indices {idx[:3]}...{idx[-3:]}), expected 0..{a.episodes - 1} once each")
    st = [e["status"] for e in eps]
    if any(s not in ("succeeded", "failed") for s in st):
        errs.append(f"statuses {sorted(set(st))}")
    for e in eps:
        f = e.get("factors", {})
        if set(f.get("object_position", {})) != set(B3) or "rect_light" not in f.get("lighting", {}) or not e.get("instruction"):
            errs.append(f"episode {e['episode']}: incomplete factors or no instruction")
            break
    k = st.count("succeeded")
    fin = re.findall(r"\[Evaluation\] Final success rate: [0-9.]+\s+\[(\d+)/(\d+)\]", text)
    if not fin or fin[-1] != (str(k), str(a.episodes)):
        errs.append(f"console final line {fin[-1:] or 'missing'}, JSONL {k}/{a.episodes}")
    sync = re.findall(r"\[SyncPolicy\] chunk_size=(\d+), n_action_steps=(\d+)", text)
    over = re.findall(r"\[SyncPolicy\] n_action_steps: checkpoint (\d+) -> override (\d+)", text)
    pol = probe_lines(text, "POLICY")
    if sync[-1:] != [("120", "1")] or not over or over[-1][1] != "1":
        errs.append(f"horizon used: {sync[-1:]} override {over[-1:]}")
    if not pol or pol[-1].get("n_action_steps") != 1 or pol[-1].get("temporal_ensemble_coeff") != a.te or pol[-1].get("chunk_size") != 120:
        errs.append(f"policy as loaded: {pol[-1:] or 'no [latest-probe] POLICY line'}")
    if errs:
        die(f"check-run {a.name}: " + "; ".join(errs))
    lo, hi = wilson(k, a.episodes)
    res = {"model": a.name, "repo": a.repo, "revision": a.rev, "weight_sha256": a.weight_sha256,
           "code": "HCIS-Lab/physical-ai26-course-project@60e3e6e", "eval_sha256": head["eval_sha256"],
           "seed": head["seed"], "episodes": a.episodes, "num_envs": head["num_envs"], "episode_length_s": head["episode_length_s"],
           "n_action_steps": 1, "temporal_ensemble_coeff": a.te, "chunk_size": 120,
           "success": k, "total": a.episodes, "rate": k / a.episodes, "wilson95": [lo, hi]}
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    print(f"RUN_OK {a.name}: {k}/{a.episodes} three blocks in the box (Wilson 95% {pct((lo, hi))}); 50 episodes, seed {head['seed']}, "
          f"4 envs, 60 s, chunk 120, n_action_steps 1, TE {a.te}, eval {head['eval_sha256'][:12]}")


def damping_summary(text: str, want: float) -> tuple[bool, dict]:
    reads = probe_lines(text, "DAMPING")
    cfg = probe_lines(text, "CONFIG")
    errs = []
    if not cfg:
        errs.append("no CONFIG line")
    else:
        c = cfg[-1]
        if c.get("FRANKA_JOINT_DAMPING") != want:
            errs.append(f"FRANKA_JOINT_DAMPING={c.get('FRANKA_JOINT_DAMPING')}")
        acts = c.get("actuators", {})
        if not acts or any(v.get("damping") != want for v in acts.values()):
            errs.append(f"actuator config damping {({k: v.get('damping') for k, v in acts.items()})}")
        if not c.get("num_rerenders_on_reset"):
            errs.append(f"num_rerenders_on_reset={c.get('num_rerenders_on_reset')}")
    bad = [r["where"] for r in reads if not (abs(r["damping_min"] - want) < 1e-4 and abs(r["damping_max"] - want) < 1e-4)
           or len(r["joints"]) != 9 or len(r["damping_env0"]) != 9]
    if bad:
        errs.append(f"readings not {want}: {bad[:5]}")
    wheres = [r["where"] for r in reads]
    if not any(w.startswith("after-reset") for w in wheres) or "after-first-auto-reset" not in wheres:
        errs.append(f"missing readings (have {wheres[:4]}...)")
    summ = {"expected": want, "readings": len(reads), "where": wheres, "envs": sorted({r["envs"] for r in reads}),
            "joints": reads[0]["joints"] if reads else [], "damping_env0_first": reads[0]["damping_env0"] if reads else [],
            "stiffness_env0_first": reads[0]["stiffness_env0"] if reads else [],
            "min": min((r["damping_min"] for r in reads), default=None), "max": max((r["damping_max"] for r in reads), default=None),
            "config": cfg[-1] if cfg else None, "ok": not errs, "problems": errs}
    return not errs, summ


def cmd_damping(a) -> None:
    ok, s = damping_summary(Path(a.console).read_text(errors="replace"), a.want)
    if a.out:
        Path(a.out).write_text(json.dumps(s, indent=2) + "\n")
    if a.first:   # one live line (the first reading), not the full check
        r = probe_lines(Path(a.console).read_text(errors="replace"), "DAMPING")
        if not r:
            die("no DAMPING reading yet")
        r = r[0]
        good = abs(r["damping_min"] - a.want) < 1e-4 and abs(r["damping_max"] - a.want) < 1e-4
        print(f"DAMPING_LIVE {a.name}: {r['where']}: PhysX damping of {len(r['joints'])} joints x {r['envs']} envs = "
              f"{r['damping_min']:g}..{r['damping_max']:g} (arm and gripper), stiffness env0 {r['stiffness_env0']} -> {'OK' if good else 'NOT ' + str(a.want)}")
        sys.exit(0 if good else 3)
    print(f"DAMPING_CHECK {a.name}: {s['readings']} PhysX readings (after every reset, before every later reset, after the first "
          f"auto-reset), {len(s['joints'])} joints x {s['envs']} envs, damping {s['min']}..{s['max']}; config FRANKA_JOINT_DAMPING "
          f"{(s['config'] or {}).get('FRANKA_JOINT_DAMPING')}, num_rerenders_on_reset {(s['config'] or {}).get('num_rerenders_on_reset')} "
          f"-> {'OK' if ok else 'PROBLEM: ' + '; '.join(s['problems'])}")
    sys.exit(0 if ok else 3)


# ------------------------------------------------------------------------------------------- sanitize
# Built from parts, so this file itself holds no path-like or token-like literal (it is scanned too).
SEP = "/"
HOME_D, USERS_D, ROOT_D, TMP_D = SEP + "home", SEP + "Users", SEP + "root", SEP + "tmp"
TOKEN_RE = "hf" + "_[A-Za-z0-9]{20,}"
LEAK = re.compile("(" + "|".join(re.escape(d + SEP) for d in (HOME_D, USERS_D, ROOT_D)) + "|" + TOKEN_RE + ")")


def scrub(text: str, literals: list[tuple[str, str]]) -> str:
    for lit, rep in sorted((x for x in literals if x[0]), key=lambda x: -len(x[0])):
        text = text.replace(lit, rep)
    tok = os.environ.get("HF_TOKEN", "")
    if len(tok) >= 8:
        text = text.replace(tok, "<token>")
    text = re.sub(TOKEN_RE, "<token>", text)
    text = re.sub(re.escape(HOME_D + SEP) + r"[^/\s\"':]+", "<home>", text)
    text = re.sub(re.escape(USERS_D + SEP) + r"[^/\s\"':]+", "<home>", text)
    text = re.sub(re.escape(ROOT_D) + r"(?=[/\s\"':]|$)", "<root>", text)
    text = re.sub(re.escape(TMP_D + SEP) + r"[^\s\"':,]+", "<tmp>", text)
    return text


def cmd_sanitize(a) -> None:
    lits = [(a.repo_dir, "<repo>"), (a.root_dir, "<run>"), (a.work_dir, "<tmp>"), (a.home, "<home>")]
    text = scrub(Path(a.inp).read_text(errors="replace"), [(x, y) for x, y in lits if x])
    if a.checkpoint_label:
        lines = text.splitlines()
        for i, line in enumerate(lines):
            if line.strip().startswith("{") and '"type": "header"' in line:
                r = json.loads(line)
                r["checkpoint"] = a.checkpoint_label
                lines[i] = json.dumps(r)
        text = "\n".join(lines) + "\n"
    Path(a.out).write_text(text)
    hits = LEAK.findall(text)
    tok = os.environ.get("HF_TOKEN", "")
    if hits or (len(tok) >= 8 and tok in text):
        die(f"{Path(a.out).name}: still holds {len(hits)} local path / token pattern(s) after sanitizing")


def cmd_scan(a) -> None:
    tok = os.environ.get("HF_TOKEN", "")
    bad = []
    for f in a.files:
        p = Path(f)
        files = [x for x in p.rglob("*") if x.is_file()] if p.is_dir() else [p]
        for x in files:
            if x.suffix.lower() in (".jpg", ".jpeg", ".png", ".npz"):
                continue
            t = x.read_text(errors="replace")
            if LEAK.search(t) or (len(tok) >= 8 and tok in t):
                bad.append(x.name)
    if bad:
        die(f"local path or token in {bad[:8]}")
    print(f"  scan: no local path or token in {len(a.files)} item(s)")


# ------------------------------------------------------------------------------------------- screenshots
def select_moments(meta: dict) -> dict:
    """grasp: the first sample with a block >= 30 mm above its start while the gripper command is close;
    transport: that block, still held and >= 30 mm up, closest to halfway (horizontally) from its grasp point to the box;
    three in the box: the last frame before the success step."""
    rows = meta["samples"]
    if len(rows) < 3:
        return {}
    z0 = {b: rows[0]["blocks"][b][2] for b in B3}
    grasp = None
    for r in rows:
        lifted = [b for b in B3 if r["blocks"][b][2] - z0[b] >= 0.03]
        if lifted and r["gripper_cmd"] < 0:
            grasp = (r, max(lifted, key=lambda b: r["blocks"][b][2] - z0[b]))
            break
    out = {"three_in_box": {"row": meta["final"], "note": "last frame before the success step"}}
    if grasp is None:
        return out
    g, b = grasp
    out["grasp"] = {"row": g, "block": b, "lift_mm": round(1000 * (g["blocks"][b][2] - z0[b]), 1)}

    def dist(r):
        return math.hypot(r["blocks"][b][0] - r["box"][0], r["blocks"][b][1] - r["box"][1])
    d0 = dist(g)
    best = None
    for r in rows:
        if r["index"] <= g["index"]:
            continue
        if r["blocks"][b][2] - z0[b] < 0.03 or r["gripper_cmd"] >= 0:
            break
        prog = 1 - dist(r) / d0 if d0 > 1e-6 else 0.0
        if 0.2 <= prog <= 0.8 and (best is None or abs(prog - 0.5) < abs(best[1] - 0.5)):
            best = (r, prog)
    if best:
        out["transport"] = {"row": best[0], "block": b, "progress_to_box": round(best[1], 3),
                            "lift_mm": round(1000 * (best[0]["blocks"][b][2] - z0[b]), 1)}
    return out


def cmd_frames(a) -> None:
    probe = Path(a.probe_dir)
    _, eps = read_jsonl(a.jsonl)
    status = {e["episode"]: e["status"] for e in eps}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pj = json.loads((probe / "probe.json").read_text()) if (probe / "probe.json").is_file() else {}
    mism = [int(k) for k, v in pj.get("episodes", {}).items() if status.get(int(k)) != v["status"]]
    summary = {"model": a.name, "probe_status_mismatches": mism, "episodes": [], "chosen": None}
    dirs = sorted(probe.glob("episode-*/states.json"))
    for sj in dirs:
        meta = json.loads(sj.read_text())
        ep = meta["episode"]
        if status.get(ep) != "succeeded":
            summary["episodes"].append({"episode": ep, "skipped": f"JSONL status {status.get(ep)}"})
            continue
        m = select_moments(meta)
        rec = {"episode": ep, "instruction": next((e.get("instruction") for e in eps if e["episode"] == ep), None),
               "success_s": meta["final"]["sim_s"], "found": sorted(m), "files": {}}
        for k, label in (("grasp", "1-grasp"), ("transport", "2-transport"), ("three_in_box", "3-three-in-box")):
            if k not in m:
                continue
            row = m[k]["row"]
            rec[k] = {x: v for x, v in m[k].items() if x != "row"} | {"sim_s": row["sim_s"], "step": row["step"]}
            for c in CAMS:
                name = f"{a.name}-ep{ep:02d}-{label}-{c}.jpg"
                shutil.copyfile(sj.parent / row["files"][c], out / name)
                rec["files"][f"{k}-{c}"] = name
        summary["episodes"].append(rec)
        if summary["chosen"] is None and len(m) == 3:
            summary["chosen"] = ep
    (out / "screenshots.json").write_text(json.dumps(summary, indent=2) + "\n")
    n_img = len(list(out.glob("*.jpg")))
    full = [e["episode"] for e in summary["episodes"] if len(e.get("found", [])) == 3]
    print(f"SCREENSHOTS {a.name}: {n_img} images from {len(dirs)} saved successful episode(s); all three moments in episodes {full}; "
          f"main episode {summary['chosen']}; probe/JSONL status mismatches {mism}")
    if mism:
        die(f"probe statuses differ from the JSONL in episodes {mism}", 4)
    if summary["chosen"] is None:
        die("no saved successful episode with all three moments", 5)


# ------------------------------------------------------------------------------------------- starts, analysis
def start_of(e: dict) -> dict:
    f = e["factors"]
    return {"pos": {b: f["object_position"][b] for b in B3}, "light": f["lighting"]["rect_light"], "instruction": e.get("instruction")}


def start_diff(x: dict, y: dict) -> tuple[float, float, bool]:
    mm = max(abs(x["pos"][b][i] - y["pos"][b][i]) for b in B3 for i in range(3)) * 1000
    li = max(abs(x["light"][i] - y["light"][i]) for i in range(len(x["light"])))
    return mm, li, x["instruction"] == y["instruction"]


def cmd_starts(a) -> None:
    _, ea = read_jsonl(a.a)
    _, eb = read_jsonl(a.b)
    A = {e["episode"]: e for e in ea}
    B = {e["episode"]: e for e in eb}
    rows = []
    for ep in sorted(set(A) | set(B)):
        if ep not in A or ep not in B:
            rows.append({"episode": ep, "match": False, "reason": f"only in {a.name_a if ep in A else a.name_b}"})
            continue
        mm, li, same_instr = start_diff(start_of(A[ep]), start_of(B[ep]))
        ok = mm <= POS_TOL_MM and li <= LIGHT_TOL and same_instr
        rows.append({"episode": ep, "block_max_diff_mm": round(mm, 4), "light_max_diff": round(li, 3),
                     "same_instruction": same_instr, "match": ok})
    n = sum(r["match"] for r in rows)
    res = {"a": a.name_a, "b": a.name_b, "episodes": len(rows), "identical": n,
           "tolerance": {"block_mm": POS_TOL_MM, "light": LIGHT_TOL, "instruction": "equal"},
           "differ": [r["episode"] for r in rows if not r["match"]], "per_episode": rows}
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    print(f"STARTS {a.name_a} | {a.name_b}: {n}/{len(rows)} episodes start identically (blocks <= {POS_TOL_MM} mm, "
          f"light <= {LIGHT_TOL}, same instruction); differ: {res['differ'][:10]}")
    if n == 0:
        die("no common start", 3)


def cmd_old_starts(a) -> None:
    _, new = read_jsonl(a.new)
    _, old = read_jsonl(a.old)
    olds = [start_of(e) for e in old]
    hits, nearest = 0, []
    for e in new:
        s = start_of(e)
        best = min(start_diff(s, o)[0] for o in olds)
        nearest.append(best)
        hits += any(start_diff(s, o)[0] <= POS_TOL_MM and start_diff(s, o)[1] <= LIGHT_TOL for o in olds)
    nearest.sort()
    res = {"new": a.new_label, "old": a.old_label, "new_episodes": len(new), "old_episodes": len(old),
           "new_starts_equal_to_an_old_start": hits, "nearest_block_diff_mm": {"min": round(nearest[0], 3),
           "median": round(nearest[len(nearest) // 2], 3)}}
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    print(f"OLD_VS_NEW_STARTS: {hits} of {len(new)} new seed-42 starts equal one of the {len(old)} old-code seed-42 starts "
          f"(nearest block difference: min {nearest[0]:.1f} mm, median {nearest[len(nearest) // 2]:.1f} mm)")


def cmd_analyze(a) -> None:
    runs = {}
    for spec in a.runs:
        name, path = spec.split("=", 1)
        runs[name] = {e["episode"]: e for e in read_jsonl(Path(path))[1]}
    new, ctl = a.new, a.control
    st = json.loads(Path(a.starts).read_text())
    same = {r["episode"] for r in st["per_episode"] if r["match"]}
    res = {"models": {}, "paired": {}}
    for m, eps in runs.items():
        k = sum(e["status"] == "succeeded" for e in eps.values())
        res["models"][m] = {"success": k, "total": len(eps), "rate": k / len(eps), "wilson95": wilson(k, len(eps))}
    both = only_new = only_ctl = neither = 0
    for ep in sorted(same):
        x, y = runs[new][ep]["status"] == "succeeded", runs[ctl][ep]["status"] == "succeeded"
        both += x and y
        only_new += x and not y
        only_ctl += y and not x
        neither += not x and not y
    n = len(same)
    p = mcnemar_exact(only_new, only_ctl)
    kn, kc = both + only_new, both + only_ctl
    res["paired"] = {"new": new, "control": ctl, "pairs": n, "excluded_starts_differ": st["differ"],
                     "both": both, "only_new_b": only_new, "only_control_c": only_ctl, "neither": neither,
                     f"{new}_on_pairs": kn, f"{ctl}_on_pairs": kc, "exact_mcnemar_p": p,
                     "wilson95_on_pairs": {new: wilson(kn, n), ctl: wilson(kc, n)}}
    old = json.loads(Path(a.old_starts).read_text()) if a.old_starts and Path(a.old_starts).is_file() else None
    res["old_vs_new_starts"] = old
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "paired.json").write_text(json.dumps(res, indent=2) + "\n")
    with open(out / "episodes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", f"{new}_status", f"{ctl}_status", "starts_identical", "instruction"]
                   + [f"{b}_{c}" for b in B3 for c in "xyz"] + ["light_intensity", "light_color_temperature"])
        for ep in sorted(runs[new]):
            e = runs[new][ep]
            s = start_of(e)
            w.writerow([ep, e["status"], runs[ctl].get(ep, {}).get("status", ""), ep in same, s["instruction"]]
                       + [f"{v:.5f}" for b in B3 for v in s["pos"][b]] + [f"{v:.2f}" for v in s["light"]])
    synth = "\n> **SYNTHETIC (DRY_RUN): not a real evaluation.**\n" if a.synthetic else ""
    M = res["models"]
    L = [f"# LATEST_CODE_EVAL: {new} and {ctl} with the course's latest code (60e3e6e)", synth,
         "Official `scripts/rollout.py` and `eval/toy_blocks_collection_eval.py` of HCIS-Lab/physical-ai26-course-project at "
         "60e3e6e, unchanged; seed 42, 50 episodes, 4 environments, 60 s, n_action_steps 1, temporal_ensemble_coeff 0.01. "
         "See `README.md` for the setup, the results known before this run, and why these episodes cannot be paired with "
         "old-code seed-42 episodes.", "",
         "## Results (every episode)", "",
         "| model | three blocks in the box | rate | Wilson 95% |", "| --- | ---: | ---: | --- |"]
    for m in (new, ctl):
        L.append(f"| {m} | {M[m]['success']}/{M[m]['total']} | {100 * M[m]['rate']:.1f}% | {pct(M[m]['wilson95'])} |")
    P = res["paired"]
    L += ["", "## Starts", "",
          f"- {new} | {ctl}: {st['identical']}/{st['episodes']} episodes start identically (block positions <= {POS_TOL_MM} mm, "
          f"lighting <= {LIGHT_TOL}, same instruction); excluded from the pairing: {st['differ'] or 'none'}", "",
          f"## Paired: {new} vs {ctl} (identical starts only)", "",
          f"| | {ctl} succeeded | {ctl} failed |", "| --- | ---: | ---: |",
          f"| {new} succeeded | {both} | b = {only_new} |", f"| {new} failed | c = {only_ctl} | {neither} |", "",
          f"- Pairs: **{n}**; {new} {kn}/{n} ({pct(wilson(kn, n))}), {ctl} {kc}/{n} ({pct(wilson(kc, n))}); "
          f"b − c = {only_new - only_ctl}; **exact McNemar p = {p:.3f}** (two-sided, on the discordant pairs)", ""]
    L += ["## Not comparable episode by episode with the old code", ""]
    if old:
        L.append(f"- {old['new_starts_equal_to_an_old_start']} of the {old['new_episodes']} new seed-42 starts equal one of the "
                 f"{old['old_episodes']} starts of the old-code seed-42 run of {new} (nearest block difference: min "
                 f"{old['nearest_block_diff_mm']['min']} mm, median {old['nearest_block_diff_mm']['median']} mm). The scenes "
                 f"differ, as expected from 60e3e6e's new seed-to-scene mapping.")
    else:
        L.append("- The old-code seed-42 starts could not be read; see README.md for the reason the scenes differ.")
    L += ["", "## Damping (checked in every run)", ""]
    for m in (new, ctl):
        d = json.loads(Path(a.damping_dir, f"{m}-damping.json").read_text()) if Path(a.damping_dir, f"{m}-damping.json").is_file() else None
        if d:
            L.append(f"- {m}: {d['readings']} PhysX readings, {len(d['joints'])} joints x {d['envs']} envs, damping "
                     f"{d['min']:g}..{d['max']:g} -> {'OK' if d['ok'] else 'PROBLEM'} (`{m}/damping.json`)")
    L += ["", "## Files", "",
          f"- `{new}/`, `{ctl}/`: `rollout.jsonl` (the official per-episode log; checkpoint path replaced by a label), "
          "`console.log` (local paths removed), `result.json`, `damping.json`, `probe.json`, `config.json` (as evaluated)",
          f"- `{new}/screenshots/`: front and wrist frames of successful episodes (grasp, transport, three in the box), "
          "`screenshots.json`",
          "- `starts.json`, `paired.json`, `episodes.csv`, `old_vs_new_starts.json`"]
    (out / "REPORT.md").write_text("\n".join(L) + "\n")
    print(f"PAIRED {new} vs {ctl}: pairs {n}, both {both}, b(only {new}) {only_new}, c(only {ctl}) {only_ctl}, neither {neither}, "
          f"exact McNemar p = {p:.3f}; {new} {M[new]['success']}/{M[new]['total']} ({pct(M[new]['wilson95'])}), "
          f"{ctl} {M[ctl]['success']}/{M[ctl]['total']} ({pct(M[ctl]['wilson95'])})")


def cmd_line(a) -> None:
    """One summary line for the log and the marker files."""
    if a.result:
        r = json.loads(Path(a.result).read_text())
        print(f"{r['success']}/{r['total']} (Wilson 95% {pct(tuple(r['wilson95']))})")
    else:
        r = json.loads(Path(a.paired).read_text())
        P, M = r["paired"], r["models"]
        n, c = P["new"], P["control"]
        print(f"{n} {M[n]['success']}/{M[n]['total']}, {c} {M[c]['success']}/{M[c]['total']}; pairs {P['pairs']}, "
              f"b {P['only_new_b']}, c {P['only_control_c']}, exact McNemar p {P['exact_mcnemar_p']:.3f}")


# ------------------------------------------------------------------------------------------- stand-in rollout
FAKE_ROLLOUT = r'''
"""Stand-in for scripts/rollout.py (self-tests only, no Isaac Sim): the same option parsing at import, the same
module-level names (reset_rollout_round, LeRobotSyncPolicy, main), the same round loop and per-episode JSONL."""
import argparse, hashlib, json, os, time
parser = argparse.ArgumentParser()
for o in ("--task", "--policy_type", "--policy_checkpoint_path", "--device"):
    parser.add_argument(o, type=str, default=None)
for o in ("--policy_action_horizon", "--num_envs", "--eval_rounds", "--step_hz"):
    parser.add_argument(o, type=int, default=None)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--episode_length_s", type=float, default=None)
parser.add_argument("--headless", action="store_true")
parser.add_argument("--enable_cameras", action="store_true")
args_cli = parser.parse_args()
import math
import torch
from types import SimpleNamespace as NS
BLOCKS = ("green_block", "blue_block", "red_block")
BOX = (3.0, 0.8, 0.36348)
DAMP = float(os.environ.get("FAKE_DAMPING", "10"))


def h(*x):
    return int.from_bytes(hashlib.blake2b(":".join(map(str, x)).encode(), digest_size=8).digest(), "little")


class Scene(dict):
    pass


class Obj:
    def __init__(self, n):
        self.data = NS(root_pos_w=torch.zeros(n, 3))


class Robot:
    def __init__(self, n):
        self.data = NS(joint_names=[f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1", "panda_finger_joint2"],
                       joint_pos=torch.zeros(n, 9))
        self.root_physx_view = NS(get_dof_dampings=lambda: torch.full((n, 9), DAMP),
                                  get_dof_stiffnesses=lambda: torch.tensor([[80.0] * 7 + [400.0, 400.0]]).repeat(n, 1))


class Env:
    def __init__(self, n, steps):
        self.num_envs, self.step_dt, self.steps = n, 1 / 60, steps
        self.cfg = NS(num_rerenders_on_reset=5, scene=NS(robot=NS(actuators={
            "panda_shoulder": NS(damping=DAMP, stiffness=80.0, joint_names_expr=["panda_joint[1-4]"]),
            "panda_forearm": NS(damping=DAMP, stiffness=80.0, joint_names_expr=["panda_joint[5-7]"]),
            "panda_hand": NS(damping=DAMP, stiffness=2000.0, joint_names_expr=["panda_finger_joint.*"])})))
        self.scene = Scene({b: Obj(n) for b in BLOCKS + ("storage_box",)})
        self.scene["robot"] = Robot(n)
        self.scene.env_origins = torch.zeros(n, 3)
        self.cmd = torch.ones(n)
        self.t = [0] * n
        self.ep = [0] * n
        self.start = {}

    def _place(self, s):
        ep = self.ep[s]
        for j, b in enumerate(BLOCKS):
            x = 3.45 - 0.06 * j + (h(42, "x", b, ep) % 600 - 300) / 1e4
            y = 0.80 + (h(42, "y", b, ep) % 600 - 300) / 1e4
            self.start[(s, b)] = (x, y, 0.45)
            self.scene[b].data.root_pos_w[s] = torch.tensor([x, y, 0.45])
        self.scene["storage_box"].data.root_pos_w[s] = torch.tensor(BOX)
        self.t[s] = 0

    def reset(self):
        for s in range(self.num_envs):
            self.ep[s] = self._rollout_episode_ids[s]
            self._place(s)
        return self._obs(), {}

    def success_step(self, s):
        v = h(os.path.basename(str(args_cli.policy_checkpoint_path)), self.ep[s]) % 100
        return None if v < 25 else 600 + 6 * (h("t", self.ep[s]) % 100)

    def _move(self, s):
        T = self.success_step(s) or int(self.steps * 1.5)
        t = self.t[s]
        cmd = 1.0
        for j, b in enumerate(BLOCKS):
            a0, a1 = (0.15 + 0.27 * j) * T, (0.37 + 0.27 * j) * T
            x0, y0, z0 = self.start[(s, b)]
            if t < a0:
                p = (x0, y0, z0)
            elif t < a1:
                f = (t - a0) / (a1 - a0)
                p = (x0 + (BOX[0] - x0) * f, y0 + (BOX[1] - y0) * f, z0 + 0.06)
                cmd = -1.0
            else:
                p = (BOX[0], BOX[1], BOX[2] + 0.02)
            self.scene[b].data.root_pos_w[s] = torch.tensor(p)
        self.scene["robot"].data.joint_pos[s, 7:] = 0.015 if cmd < 0 else 0.04
        self.cmd[s] = cmd
        return cmd

    def _obs(self):
        n = self.num_envs
        img = torch.zeros(n, 48, 64, 3, dtype=torch.uint8)
        for s in range(n):
            img[s, :, :, 0] = min(255, self.t[s] // 10)
            img[s, :, :, 1] = 40 * s
        return {"policy": {"front": img, "wrist": img.flip(1).clone(), "fake_cmd": self.cmd.clone()}}

    def step(self, action):
        term = torch.zeros(self.num_envs, dtype=torch.bool)
        trunc = torch.zeros(self.num_envs, dtype=torch.bool)
        for s in range(self.num_envs):
            self.t[s] += 1
            self._move(s)
            T = self.success_step(s)
            if T is not None and self.t[s] >= T:
                term[s] = True
            elif self.t[s] >= self.steps:
                trunc[s] = True
            if term[s] or trunc[s]:
                self._place(s)            # auto-reset of this env
        return self._obs(), None, term, trunc, {}


def reset_rollout_round(env, episode_start):
    env._rollout_episode_ids = [episode_start + e for e in range(env.num_envs)]
    return env.reset()


class LeRobotSyncPolicy:
    def __init__(self, **k):
        self.policy = NS(config=NS(type="act", chunk_size=120, n_action_steps=args_cli.policy_action_horizon,
                                   temporal_ensemble_coeff=0.01, n_decoder_layers=1))
        print(f"[SyncPolicy] n_action_steps: checkpoint 1 -> override {args_cli.policy_action_horizon}", flush=True)
        print(f"[SyncPolicy] chunk_size=120, n_action_steps={args_cli.policy_action_horizon}", flush=True)

    def get_action(self, obs):
        a = torch.zeros(len(obs["policy"]["front"]), 8)
        a[:, 7] = obs["policy"]["fake_cmd"]          # the stand-in env decides the gripper; the probe reads it here
        return a


def main():
    steps = int(args_cli.episode_length_s / (1 / 60))
    env = Env(args_cli.num_envs, steps)
    print(f"[rollout] seed = {args_cli.seed}", flush=True)
    obs, _ = reset_rollout_round(env, 0)
    os.makedirs("outputs/rollout", exist_ok=True)
    path = os.path.join("outputs", "rollout", time.strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}.jsonl")
    f = open(path, "w")
    f.write(json.dumps({"type": "header", "version": 1, "eval_file": "eval/toy_blocks_collection_eval.py",
                        "eval_sha256": os.environ.get("FAKE_EVAL_SHA256", ""), "task": "Public-ToyBlocksCollection-Eval-v0",
                        "seed": args_cli.seed, "checkpoint": args_cli.policy_checkpoint_path, "num_envs": args_cli.num_envs,
                        "episode_length_s": args_cli.episode_length_s}) + "\n")
    policy = LeRobotSyncPolicy()
    R, n = args_cli.eval_rounds, env.num_envs
    done_n = succ = 0
    needs = False
    while done_n < R:
        batch = min(n, R - done_n)
        print(f"[Evaluation] Evaluating episodes {done_n + 1}-{done_n + batch} across {n} parallel env(s)...", flush=True)
        if needs:
            obs, _ = reset_rollout_round(env, done_n)
        needs = True
        factors = [{"object_position": {b: env.scene[b].data.root_pos_w[e].tolist() for b in BLOCKS},
                    "lighting": {"rect_light": [3000.0 + h(42, "l", env.ep[e]) % 5000, 3000.0 + h(42, "k", env.ep[e]) % 3500]}}
                   for e in range(batch)]
        instr = ["pick up the " + ("bridge" if h(42, "r", env.ep[e]) % 2 else "green object") + ", ..." for e in range(n)]
        done = torch.zeros(n, dtype=torch.bool)
        ok = torch.zeros(n, dtype=torch.bool)
        done[batch:] = True
        while True:
            a = policy.get_action(obs)
            obs, _, term, trunc, _ = env.step(a)
            newly = (term | trunc) & ~done
            ok |= term & newly
            done |= term | trunc
            if bool(done.all()):
                break
        for e in range(batch):
            f.write(json.dumps({"type": "episode", "episode": done_n + e, "status": "succeeded" if ok[e] else "failed",
                                "factors": factors[e], "instruction": instr[e]}) + "\n")
        f.flush()
        k = int(ok[:batch].sum())
        succ += k
        done_n += batch
        print(f"[Evaluation] round done: {k}/{batch} succeeded; cumulative success rate: {succ / done_n:.3f} [{succ}/{done_n}]", flush=True)
    print(f"[Evaluation] Final success rate: {succ / R:.3f}  [{succ}/{R}]", flush=True)
    f.close()
    print(f"[rollout] per-episode log written to {path}; compare it with your dataset's store: ...", flush=True)


if __name__ == "__main__":
    main()
'''


def cmd_fake_rollout(a) -> None:
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(FAKE_ROLLOUT.lstrip())
    print(f"  stand-in rollout written ({len(FAKE_ROLLOUT)} bytes)")


# ------------------------------------------------------------------------------------------- self-tests
def cmd_selftest(a) -> None:
    def eq(x, y, what):
        if x != y:
            die(f"selftest {what}: {x!r} != {y!r}")
    eq(round(mcnemar_exact(0, 2), 3), 0.5, "McNemar 0/2")
    eq(round(mcnemar_exact(4, 8), 3), 0.388, "McNemar 4/8")
    eq(mcnemar_exact(0, 0), 1.0, "McNemar 0/0")
    eq(round(mcnemar_exact(0, 6), 4), 0.0312, "McNemar 0/6")
    lo, hi = wilson(46, 48)
    eq((round(100 * lo, 1), round(100 * hi, 1)), (86.0, 98.8), "Wilson 46/48")
    lo, hi = wilson(18, 48)
    eq((round(100 * lo, 1), round(100 * hi, 1)), (25.2, 51.6), "Wilson 18/48")
    lo, hi = wilson(50, 50)
    eq((round(100 * lo, 1), round(hi, 3)), (92.9, 1.0), "Wilson 50/50")
    os.environ.setdefault("HF_TOKEN", "")
    chk = HOME_D + "/user/physical-ai26-official"
    t = scrub(f"a {chk}/x b {TMP_D}/latest.AbC/y c {ROOT_D}/z {'hf' + '_' + 'abcdefghijklmnopqrstuvwxyz0123'} "
              f"<repo>/eval/x.py {USERS_D}/me/q {HOME_D}/user/other", [(chk, "<repo>")])
    eq(LEAK.search(t), None, "scrub leaves no path")
    eq("<repo>/x" in t and "<tmp>" in t and "<token>" in t, True, "scrub replacements")
    base = {"samples": [], "final": None}
    rows = []
    z = 0.45
    for i in range(40):
        held = 5 <= i <= 25
        gz = z + 0.06 if held else (z if i < 5 else 0.38348)
        gx = 3.45 + (3.0 - 3.45) * min(1, max(0, (i - 5) / 20))
        rows.append({"index": i, "step": 15 * i, "sim_s": i / 4, "blocks": {"green_block": [gx, 0.8, gz], "blue_block": [3.39, 0.8, z],
                     "red_block": [3.33, 0.75, z]}, "box": [3.0, 0.8, 0.36348], "finger_width_m": 0.03 if held else 0.08,
                     "gripper_cmd": -1.0 if held else 1.0, "files": {c: f"{i:03d}-{c}.jpg" for c in CAMS}})
    base["samples"] = rows
    base["final"] = dict(rows[-1], final=True)
    m = select_moments(base)
    eq(sorted(m), ["grasp", "three_in_box", "transport"], "moments found")
    eq(m["grasp"]["row"]["index"], 5, "grasp sample")
    eq(m["grasp"]["block"], "green_block", "grasp block")
    eq(0.4 <= m["transport"]["progress_to_box"] <= 0.6, True, "transport halfway")
    print("SELFTEST_OK latest_tools: McNemar, Wilson, sanitizer, screenshot selection")


def cmd_selftest_probe(a) -> None:
    work = Path(a.work)
    shutil.rmtree(work, ignore_errors=True)
    (work / "scripts").mkdir(parents=True)
    fake = work / "scripts" / "rollout.py"
    fake.write_text(FAKE_ROLLOUT.lstrip())
    stub = work / "scripts" / "simulator" / "utils"          # stands in for simulator.utils.control (60e3e6e)
    stub.mkdir(parents=True)
    (work / "scripts" / "simulator" / "__init__.py").write_text("")
    (stub / "__init__.py").write_text("")
    (stub / "control.py").write_text("import os\nFRANKA_JOINT_DAMPING = float(os.environ.get('FAKE_DAMPING', '10'))\n")
    base = [a.python, "-I", str(Path(a.probe).resolve()), "--rollout", "scripts/rollout.py", "--probe_frames", "2", "--probe_every", "15",
            "--require_damping", "10", "--policy_type", "lerobot-act", "--policy_checkpoint_path", "checkpoints/SELFTEST",
            "--policy_action_horizon", "1", "--seed", "42", "--num_envs", "4", "--eval_rounds", "10",
            "--episode_length_s", "20", "--step_hz", "60", "--headless", "--enable_cameras", "--device", "cpu"]
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    r = subprocess.run(base + ["--probe_dir", str(work / "probe")], cwd=work, env=env, capture_output=True, text=True, timeout=600)
    text = r.stdout + r.stderr
    (work / "console.log").write_text(text)
    if r.returncode != 0:
        print(text[-3000:])
        die(f"selftest-probe: the probe run exited {r.returncode}")
    ok, s = damping_summary(text, 10.0)
    if not ok:
        die(f"selftest-probe: damping summary {s['problems']}")
    pol = probe_lines(text, "POLICY")
    if not pol or pol[-1]["n_action_steps"] != 1 or pol[-1]["temporal_ensemble_coeff"] != 0.01:
        die(f"selftest-probe: POLICY line {pol}")
    path = re.findall(r"per-episode log written to ([^;]+);", text)
    if not path:
        die("selftest-probe: no per-episode log line")
    _, eps = read_jsonl(work / path[-1])
    pj = json.loads((work / "probe" / "probe.json").read_text())
    status = {e["episode"]: e["status"] for e in eps}
    if len(eps) != 10 or any(status[int(k)] != v["status"] for k, v in pj["episodes"].items()) or len(pj["episodes"]) != 10:
        die(f"selftest-probe: probe statuses {pj['episodes']} vs JSONL {status}")
    saved = sorted(work.glob("probe/episode-*/states.json"))
    if len(saved) != min(2, sum(v == "succeeded" for v in status.values())) or pj["frames"]["saved"] != len(saved):
        die(f"selftest-probe: saved {len(saved)} episodes, probe.json {pj['frames']}")
    for sj in saved:
        meta = json.loads(sj.read_text())
        if status[meta["episode"]] != "succeeded":
            die("selftest-probe: frames kept for an episode that did not succeed")
        for c in CAMS:
            jpg = sj.parent / meta["final"]["files"][c]
            if jpg.read_bytes()[:2] != b"\xff\xd8":
                die(f"selftest-probe: {jpg.name} is not a JPEG")
        if len(select_moments(meta)) != 3:
            die(f"selftest-probe: moments in episode {meta['episode']}: {sorted(select_moments(meta))}")
    r2 = subprocess.run(base + ["--probe_dir", str(work / "probe-bad")], cwd=work, env={**env, "FAKE_DAMPING": "4"},
                        capture_output=True, text=True, timeout=600)
    if r2.returncode != 3 or "DAMPING_MISMATCH" not in r2.stdout:
        die(f"selftest-probe: damping 4 did not stop the run with exit code 3 (got {r2.returncode})")
    print(f"SELFTEST_OK latest_probe: hooks on the stand-in rollout, {s['readings']} damping readings, POLICY line, "
          f"{len(saved)} saved episodes with all three moments, probe statuses = JSONL, damping 4 stops the run (exit 3)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("fetch-model"); s.add_argument("--repo", required=True); s.add_argument("--rev", required=True)
    s.add_argument("--out", required=True); s.add_argument("--files", nargs="+", required=True)
    s = sub.add_parser("set-config"); s.add_argument("--dir", required=True); s.add_argument("--te", type=float, default=TE)
    s = sub.add_parser("policy-check"); s.add_argument("--name", required=True); s.add_argument("--dir", required=True)
    s.add_argument("--te", type=float, default=TE)
    s = sub.add_parser("check-run")
    for o in ("--name", "--jsonl", "--console", "--eval-sha256", "--out", "--repo", "--rev", "--weight-sha256"):
        s.add_argument(o, required=True)
    s.add_argument("--seed", type=int, default=42); s.add_argument("--num-envs", type=int, default=4)
    s.add_argument("--episodes", type=int, default=50); s.add_argument("--episode-length-s", type=float, default=60.0)
    s.add_argument("--te", type=float, default=TE)
    s = sub.add_parser("damping"); s.add_argument("--name", required=True); s.add_argument("--console", required=True)
    s.add_argument("--out"); s.add_argument("--want", type=float, default=10.0); s.add_argument("--first", action="store_true")
    s = sub.add_parser("sanitize"); s.add_argument("--in", dest="inp", required=True); s.add_argument("--out", required=True)
    for o in ("--repo-dir", "--root-dir", "--work-dir", "--home", "--checkpoint-label"):
        s.add_argument(o, default="")
    s = sub.add_parser("scan"); s.add_argument("files", nargs="+")
    s = sub.add_parser("frames")
    for o in ("--name", "--probe-dir", "--jsonl", "--out"):
        s.add_argument(o, required=True)
    s = sub.add_parser("starts")
    for o in ("--a", "--b", "--name-a", "--name-b", "--out"):
        s.add_argument(o, required=True)
    s = sub.add_parser("old-starts")
    for o in ("--new", "--old", "--new-label", "--old-label", "--out"):
        s.add_argument(o, required=True)
    s = sub.add_parser("analyze"); s.add_argument("--runs", nargs=2, required=True)
    for o in ("--new", "--control", "--starts", "--out-dir", "--damping-dir"):
        s.add_argument(o, required=True)
    s.add_argument("--old-starts", default=""); s.add_argument("--synthetic", action="store_true")
    s = sub.add_parser("line"); g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--result"); g.add_argument("--paired")
    s = sub.add_parser("fake-rollout"); s.add_argument("--out", required=True)
    sub.add_parser("selftest")
    s = sub.add_parser("selftest-probe"); s.add_argument("--probe", required=True); s.add_argument("--work", required=True)
    s.add_argument("--python", required=True)
    a = ap.parse_args()
    {"fetch-model": cmd_fetch_model, "set-config": cmd_set_config, "policy-check": cmd_policy_check, "check-run": cmd_check_run,
     "damping": cmd_damping, "sanitize": cmd_sanitize, "scan": cmd_scan, "frames": cmd_frames, "starts": cmd_starts,
     "old-starts": cmd_old_starts, "analyze": cmd_analyze, "line": cmd_line, "fake-rollout": cmd_fake_rollout, "selftest": cmd_selftest,
     "selftest-probe": cmd_selftest_probe}[a.cmd](a)


if __name__ == "__main__":
    main()
