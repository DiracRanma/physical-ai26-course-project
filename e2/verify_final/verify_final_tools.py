"""VERIFY_FINAL helpers for run_verify_final.sh.

Subcommands (each exits non-zero on any mismatch; the shell script turns that into FAILED:<step>):
  fetch-model   download a model repo at a pinned revision, check every file against the Hub's sha256 / blob id
                (and, when given, against SHA256SUMS or checkpoint-meta.json's weight_sha256)
  set-config    write n_action_steps 1 and temporal_ensemble_coeff 0.01 into a checkpoint's config.json
  policy-check  load the checkpoint the way the rollout does (from_pretrained + make_pre_post_processors) and print
                EVAL_POLICY_CONFIG; fail unless n_action_steps 1, TE 0.01 and the expected decoder layer count
  used-config   after a rollout: the rollout's own [SyncPolicy] lines + TE in the config it loaded -> EVAL_POLICY_CONFIG_USED
  check-jsonl   48 (or --episodes) episodes, the official eval file's sha256, expected seed and num_envs
  merge-v2      12 per-seed fixed-scene runs (4 episodes each) -> one 48-episode JSONL and one diagnostics directory
  lift          lift-only stage table from block-positions.json (no "in the box" judgment)
  starts-check  compare our 48 fixed-scene starts with Cloud's R53 evaluation-48.jsonl, scene by scene
  prereg        upload VERIFY_FINAL/PREREGISTRATION.md if absent; if present it must be byte-identical
  analyze       preregistered V1 / V2 / V2-R53 analysis -> REPORT.md, verify_final_result.json
  selftest-parts  DRY_RUN only: split an existing 48-episode run into 12 fake per-seed parts (tests merge-v2)
Hub subcommands need huggingface_hub, policy-check needs lerobot; the rest use only the standard library.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import sys
from pathlib import Path

EVAL_REPO = "physical-ai26-toy-blocks/toy-blocks-ella-eval"
PREREG_REMOTE = "VERIFY_FINAL/PREREGISTRATION.md"
B3 = ("green_block", "blue_block", "red_block")
SEEDS = tuple(range(532901, 532913))
REPORTED = {"R53": 44, "R64": 45}
REPORTED_SOURCE = {"R53": "Cloud's 48 fixed scenes (seeds 532901-532912), also used to choose the 50K checkpoint",
                   "R64": "seed 26021948 (toy-blocks-r64-firstgrasp-regrasp-kd-data-20261220, eval/public48-ft5k)"}
POS_TOL_MM, LIGHT_TOL = 0.1, 1.0
LIFT_M = 0.02
BOX_C = (3.0, 0.8000001907348633)       # storage box position (world); box frame = world rotated by +90 deg


def die(msg: str) -> None:
    print(f"ERROR {msg}", flush=True)
    sys.exit(1)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def blob_sha1(p: Path) -> str:
    data = p.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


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
    out = Path(a.out)
    if a.sha256sums:      # E2t2: root files must equal the SHA256SUMS entries written at upload time
        sums = {}
        for line in (out / a.sha256sums).read_text().splitlines():
            h, name = line.split(maxsplit=1)
            sums[name.lstrip("*")] = h
        for f in a.files:
            if f == a.sha256sums:
                continue
            if f not in sums:
                die(f"{f} is not listed in {a.sha256sums}")
            if sha256(out / f) != sums[f]:
                die(f"{f}: sha256 differs from {a.sha256sums}")
        print(f"  {a.sha256sums}: {len(a.files) - 1} files match")
    if a.meta_weight:     # R64: model.safetensors must be the weights named in checkpoint-meta.json
        meta = json.loads((out / a.meta_weight).read_text())
        h = sha256(out / "model.safetensors")
        if h != meta.get("weight_sha256"):
            die(f"model.safetensors sha256 {h[:12]} != {a.meta_weight} weight_sha256 {str(meta.get('weight_sha256'))[:12]}")
        print(f"  {a.meta_weight}: weight_sha256 matches ({h[:12]}), step {meta.get('step')}")


def cmd_set_config(a) -> None:
    p = Path(a.dir) / "config.json"
    c = json.loads(p.read_text())
    keys = ("type", "n_decoder_layers", "chunk_size", "n_action_steps", "temporal_ensemble_coeff")
    before = {k: c.get(k) for k in keys}
    if c.get("type") != "act" or c.get("n_decoder_layers") != a.layers:
        die(f"unexpected checkpoint: {before} (expected act with {a.layers} decoder layer(s))")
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
    ok = (n == a.layers == c.n_decoder_layers and c.n_action_steps == 1 and c.temporal_ensemble_coeff == a.te
          and c.chunk_size == 120 and model == saved and norm)
    print(f"EVAL_POLICY_CONFIG {a.name}: type={c.type} n_decoder_layers={n} chunk_size={c.chunk_size} "
          f"n_action_steps={c.n_action_steps} temporal_ensemble_coeff={c.temporal_ensemble_coeff} "
          f"rollout_flag(--policy_action_horizon)=1 weights(missing={len(model - saved)} unused={len(saved - model)}) "
          f"preprocessor={pre_steps} postprocessor={post_steps} source={d}/config.json "
          f"-> {'OK' if ok else 'MISMATCH'}", flush=True)
    if not ok:
        die(f"EVAL_POLICY_CONFIG {a.name} does not match (expected {a.layers} decoder layer(s), chunk 120, "
            f"n_action_steps 1, TE {a.te}, all weights used, normalizer + unnormalizer)")


def cmd_used_config(a) -> None:
    logs = [Path(p) for p in a.logs]
    c = json.loads(Path(a.config).read_text())
    te = c.get("temporal_ensemble_coeff")
    bad = []
    for p in logs:
        t = p.read_text(errors="replace")
        sync = re.findall(r"\[SyncPolicy\] chunk_size=(\d+), n_action_steps=(\d+)", t)
        over = re.findall(r"\[SyncPolicy\] n_action_steps: checkpoint (\d+) -> override (\d+)", t)
        good = sync[-1:] == [("120", "1")] and over[-1:] == [("1", "1")]
        print(f"EVAL_POLICY_CONFIG_USED {a.name} [{p.name}]: rollout '{('chunk_size=%s, n_action_steps=%s' % sync[-1]) if sync else 'no [SyncPolicy] line'}', "
              f"override '{('checkpoint %s -> %s' % over[-1]) if over else 'none'}', temporal_ensemble_coeff={te} ({a.config}) "
              f"-> {'OK' if good and te == a.te else 'MISMATCH'}")
        if not good:
            bad.append(p.name)
    if bad or te != a.te:
        die(f"evaluation of {a.name} did not use chunk 120, n_action_steps 1, TE {a.te} (logs {bad}, TE {te})")


# ------------------------------------------------------------------------------------------- JSONL
def read_jsonl(p: Path) -> tuple[dict | None, list[dict]]:
    recs = [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
    head = [r for r in recs if r.get("type") == "header"]
    eps = [r for r in recs if r.get("type") == "episode" or (r.get("type") is None and "status" in r)]
    return (head[0] if head else None), eps


def cmd_check_jsonl(a) -> None:
    head, eps = read_jsonl(a.jsonl)
    seed = head.get("seed") if head else None
    ok = (head is not None and len(eps) == a.episodes and sorted(r["episode"] for r in eps) == list(range(a.episodes))
          and head.get("eval_sha256") == a.eval_sha256 and head.get("num_envs") == 4
          and (a.seed is None or seed == a.seed) and all(r["status"] in ("succeeded", "failed") for r in eps))
    print(f"  {a.jsonl}: episodes={len(eps)} succeeded={sum(r['status'] == 'succeeded' for r in eps)} seed={seed} "
          f"num_envs={head.get('num_envs') if head else None} eval_sha256={str(head.get('eval_sha256') if head else None)[:12]} "
          f"-> {'OK' if ok else 'BAD'}")
    sys.exit(0 if ok else 1)


def cmd_merge_v2(a) -> None:
    """parts/seed-S/rollout.jsonl + parts/seed-S/diag/episode-01..04 -> scene order batch-01-1 ... batch-12-4."""
    parts, out_diag = Path(a.parts), Path(a.diag_out)
    if out_diag.exists():
        shutil.rmtree(out_diag)
    out_diag.mkdir(parents=True)
    header, episodes = None, []
    for b, seed in enumerate(SEEDS, start=1):
        head, eps = read_jsonl(parts / f"seed-{seed}" / "rollout.jsonl")
        if head is None or head.get("seed") != seed or len(eps) != 4:
            die(f"seed {seed}: header seed {head.get('seed') if head else None}, {len(eps)} episodes (expected {seed}, 4)")
        if header is None:
            header = {k: v for k, v in head.items() if k != "seed"}
            header.update(seed=None, seeds=list(SEEDS), episodes_per_seed=4,
                          scenes="seeds 532901-532912 x slots 0-3; episode = 4 * (seed - 532901) + slot",
                          merged_from=f"{a.name}: 12 rollout processes, --num_envs 4 --eval_rounds 4 each")
        elif any(head.get(k) != header.get(k) for k in ("eval_sha256", "task", "checkpoint", "num_envs", "episode_length_s")):
            die(f"seed {seed}: header differs from seed {SEEDS[0]}")
        for r in sorted(eps, key=lambda r: r["episode"]):
            slot = r["episode"]
            if slot not in range(4):
                die(f"seed {seed}: episode {slot}")
            src = parts / f"seed-{seed}" / "diag" / f"episode-{slot + 1:02d}"
            idx = 4 * (b - 1) + slot
            if not (src / "block-positions.json").is_file():
                die(f"seed {seed} slot {slot}: no block-positions.json in {src}")
            shutil.copytree(src, out_diag / f"episode-{idx + 1:02d}")
            episodes.append({**r, "episode": idx, "seed": seed, "slot": slot, "scene": f"batch-{b:02d}-{slot + 1}"})
    with open(a.jsonl_out, "w") as f:
        f.write(json.dumps({"type": "header", **header}) + "\n")
        for r in episodes:
            f.write(json.dumps(r) + "\n")
    ok = sum(r["status"] == "succeeded" for r in episodes)
    print(f"  merged {len(episodes)} episodes ({ok} succeeded) -> {a.jsonl_out}, {out_diag}")


# ------------------------------------------------------------------------------------------- lift-only stages
def lift_rows(diag: Path) -> list[dict]:
    rows = []
    for bp in sorted(diag.glob("episode-*/block-positions.json")):
        rec = json.loads(bp.read_text())
        s = rec["samples"] + [rec["final_pre_reset"]]
        row = {"episode": bp.parent.name, "status": rec["status"]}
        first = None
        for b in B3:
            z0 = s[0]["box_frame_m"][b][2]
            rise = max(x["box_frame_m"][b][2] for x in s) - z0
            k = b.split("_")[0]
            row[f"{k}_rise_mm"] = round(rise * 1000, 1)
            row[f"{k}_lifted"] = int(rise > LIFT_M)
            if first is None and rise <= LIFT_M:
                first = f"{k} not lifted"
        row["first_not_lifted"] = first or "all three lifted"
        rows.append(row)
    return rows


def cmd_lift(a) -> None:
    rows = lift_rows(Path(a.diag))
    if not rows:
        die(f"no block-positions.json under {a.diag}")
    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n = len(rows)
    order = ["green not lifted", "blue not lifted", "red not lifted", "all three lifted"]
    lines = [f"# {a.name}: lift-only stage table", "",
             f"A block counts as lifted when its z rises more than {LIFT_M * 100:.0f} cm above its first sample "
             "(all samples and the last sample before reset). No \"in the box\" judgment is used.", "",
             "| first block not lifted (green → blue → red) | episodes | succeeded |", "| --- | ---: | ---: |"]
    for k in order:
        sel = [r for r in rows if r["first_not_lifted"] == k]
        lines.append(f"| {k} | {len(sel)}/{n} | {sum(r['status'] == 'succeeded' for r in sel)} |")
    lines += ["", "| block | lifted |", "| --- | ---: |"]
    for b in ("green", "blue", "red"):
        lines.append(f"| {b} | {sum(r[f'{b}_lifted'] for r in rows)}/{n} |")
    Path(a.md).write_text("\n".join(lines) + "\n")
    print(f"  lift table: {n} episodes; " + ", ".join(f"{k} {sum(r['first_not_lifted'] == k for r in rows)}" for k in order))


# ------------------------------------------------------------------------------------------- scenes and starts
def scenes(path: Path) -> dict[str, dict]:
    """scene id -> {status, pos, light}; accepts a merged V2 JSONL or Cloud's R53 evaluation-48.jsonl."""
    _, eps = read_jsonl(path)
    out = {}
    for r in eps:
        if "batch" in r:                     # Cloud's format: batch (1-12), seed, episode = slot
            seed, slot = r["seed"], r["episode"]
            if seed != 532900 + r["batch"]:
                die(f"{path}: batch {r['batch']} has seed {seed}")
        else:
            seed, slot = r["seed"], r["slot"]
        sid = f"batch-{seed - 532900:02d}-{slot + 1}"
        f = r["factors"]
        if sid in out:
            die(f"{path}: scene {sid} twice")
        out[sid] = {"scene": sid, "seed": seed, "slot": slot, "episode": r["episode"], "status": r["status"],
                    "pos": {b: f["object_position"][b] for b in B3}, "light": f["lighting"]["rect_light"]}
    if len(out) != 48 or {v["seed"] for v in out.values()} != set(SEEDS):
        die(f"{path}: {len(out)} scenes, seeds {sorted({v['seed'] for v in out.values()})[:3]}...")
    return out


def start_diff(x: dict, y: dict) -> tuple[float, float]:
    mm = max(abs(x["pos"][b][i] - y["pos"][b][i]) for b in B3 for i in range(3)) * 1000
    li = max(abs(x["light"][i] - y["light"][i]) for i in range(2))
    return mm, li


def same_start(x: dict, y: dict) -> bool:
    mm, li = start_diff(x, y)
    return mm <= POS_TOL_MM and li <= LIGHT_TOL


def cmd_starts_check(a) -> None:
    ours, cloud = scenes(a.ours), scenes(a.cloud)
    rows = []
    for sid in sorted(cloud):
        mm, li = start_diff(ours[sid], cloud[sid])
        rows.append({"scene": sid, "block_max_diff_mm": round(mm, 4), "light_max_diff": round(li, 3),
                     "match": mm <= POS_TOL_MM and li <= LIGHT_TOL})
    n = sum(r["match"] for r in rows)
    res = {"ours": str(a.ours), "cloud": str(a.cloud), "matched": n, "scenes": 48, "all_match": n == 48,
           "tolerance": {"block_mm": POS_TOL_MM, "light": LIGHT_TOL}, "per_scene": rows}
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    print(f"STARTS_CHECK: {n}/48 scenes of {Path(a.ours).name} match Cloud's R53 evaluation-48.jsonl "
          f"(blocks <= {POS_TOL_MM} mm, light <= {LIGHT_TOL})")
    for r in [r for r in rows if not r["match"]][:8]:
        print(f"  differs: {r['scene']} blocks {r['block_max_diff_mm']} mm, light {r['light_max_diff']}")
    sys.exit(0 if n == 48 else 3)


# ------------------------------------------------------------------------------------------- preregistration
def cmd_prereg(a) -> None:
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    files = set(api.list_repo_files(EVAL_REPO, repo_type="dataset"))
    local = Path(a.file)
    if PREREG_REMOTE in files:
        got = Path(hf_hub_download(EVAL_REPO, PREREG_REMOTE, repo_type="dataset", force_download=True, local_dir=a.tmp)).read_bytes()
        if got != local.read_bytes():
            die(f"{PREREG_REMOTE} on HF differs from {local}; the preregistration must not change")
        print(f"  {PREREG_REMOTE}: on HF, byte-identical (sha256 {sha256(local)[:12]})")
    elif a.check_only:
        die(f"{PREREG_REMOTE} is not on HF; it must be uploaded before the evaluation")
    elif a.dry:
        print(f"  [DRY_RUN] would upload {local} -> {EVAL_REPO}/{PREREG_REMOTE} (sha256 {sha256(local)[:12]})")
    else:
        api.upload_file(path_or_fileobj=str(local), path_in_repo=PREREG_REMOTE, repo_id=EVAL_REPO, repo_type="dataset",
                        commit_message="VERIFY_FINAL preregistration (before the evaluations)")
        print(f"  uploaded {PREREG_REMOTE} (sha256 {sha256(local)[:12]})")


# ------------------------------------------------------------------------------------------- analysis
def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def recovery(diag: Path, sc: dict) -> dict:
    """First close empty (settled_w_m < 0.005) and green lifted > 2 cm after it (E2t2 preregistration definition)."""
    nn = sc["episode"] + 1
    bp = diag / f"episode-{nn:02d}" / "block-positions.json"
    ev_csv = diag / "gripper" / "gripper_events.csv"
    if not bp.is_file() or not ev_csv.is_file():
        return {"available": False}
    s = json.loads(bp.read_text())["samples"]
    world = {b: (BOX_C[0] - s[0]["box_frame_m"][b][1], BOX_C[1] + s[0]["box_frame_m"][b][0]) for b in B3}
    if max(abs(world[b][i] - sc["pos"][b][i]) for b in B3 for i in (0, 1)) > 1e-3:
        die(f"{diag.name}/episode-{nn:02d} does not match JSONL episode {sc['episode']} ({sc['scene']})")
    ev = [r for r in csv.DictReader(open(ev_csv)) if r["episode"] == f"episode-{nn:02d}"]
    if not ev:
        return {"available": True, "first_close_w_mm": None, "first_close_empty": False, "green_lifted_after": False,
                "recovery": False}
    w = ev[0]["settled_w_m"]
    w = float(w) if w not in ("", "nan") else float("nan")
    empty = w == w and w < 0.005
    t0 = float(ev[0]["t_close"])
    z0 = s[0]["box_frame_m"]["green_block"][2]
    lifted = any(x["box_frame_m"]["green_block"][2] - z0 > LIFT_M for x in s if x["sim_seconds"] > t0)
    return {"available": True, "first_close_w_mm": None if w != w else round(w * 1000, 1), "first_close_t_s": t0,
            "first_close_empty": empty, "green_lifted_after": lifted, "recovery": bool(empty and lifted)}


def v1_rule(d: int) -> str:
    if d <= -4:
        return "lower by 4 or more: the original score may include selection or scene effects"
    if d <= 3:
        return "consistent (within 3 episodes)"
    return "higher by 4 or more: reported as higher than the original; no selection claim"


def v2_decision(b: int, c: int, n_pair: int, rec_e2t2: int | None) -> str:
    if n_pair < 40:
        return "inconclusive (fewer than 40 paired scenes)"
    if abs(b - c) <= 2:
        return "no measurable effect (|b - c| <= 2)"
    if b - c >= 4:
        if rec_e2t2 is None:
            return "inconclusive (b - c >= 4, but recovery episodes could not be counted)"
        return ("supports recovery demonstrations (b - c >= 4 and at least 1 recovery episode)" if rec_e2t2 >= 1
                else "inconclusive (b - c >= 4 but no recovery episode in V2-E2t2)")
    if b - c == 3:
        return "inconclusive (b - c = 3)"
    return "inconclusive: R42 ahead (c - b >= 3); does not support recovery demonstrations"


def count(path: Path) -> tuple[int, int]:
    _, eps = read_jsonl(path)
    return sum(r["status"] == "succeeded" for r in eps), len(eps)


def cmd_analyze(a) -> None:
    res = {"preregistration": PREREG_REMOTE, "names": a.names}
    names = dict(x.split("=", 1) for x in a.names)
    # V1
    v1 = {}
    for model, path in (("R53", a.v1_r53), ("R64", a.v1_r64)):
        s, n = count(path)
        if n != 48:
            die(f"V1-{model}: {n} episodes")
        d = s - REPORTED[model]
        v1[model] = {"successes": s, "episodes": n, "reported": REPORTED[model], "difference": d, "verdict": v1_rule(d),
                     "reported_source": REPORTED_SOURCE[model]}
    res["V1"] = v1
    # V2 pairing
    r42, e2 = scenes(a.v2_r42), scenes(a.v2_e2t2)
    paired, excluded = [], []
    for sid in sorted(r42):
        (paired if same_start(r42[sid], e2[sid]) else excluded).append(sid)
    b = [s for s in paired if e2[s]["status"] == "succeeded" and r42[s]["status"] != "succeeded"]
    c = [s for s in paired if r42[s]["status"] == "succeeded" and e2[s]["status"] != "succeeded"]
    r42_fail = [s for s in paired if r42[s]["status"] != "succeeded"]
    rec = {}
    for label, sc, diag in (("E2t2", e2, a.e2t2_diag), ("R42", r42, a.r42_diag)):
        per = {s: recovery(Path(diag), sc[s]) for s in sorted(sc)}
        avail = all(v["available"] for v in per.values())
        rec[label] = {"available": avail, "count": sum(v.get("recovery", False) for v in per.values()) if avail else None,
                      "episodes": [{"scene": s, "episode": sc[s]["episode"], "status": sc[s]["status"], **v}
                                   for s, v in per.items() if v.get("recovery")]}
    decision = v2_decision(len(b), len(c), len(paired), rec["E2t2"]["count"])
    res["V2"] = {"paired": len(paired), "excluded": excluded,
                 "R42_successes": sum(r42[s]["status"] == "succeeded" for s in r42),
                 "E2t2_successes": sum(e2[s]["status"] == "succeeded" for s in e2),
                 "b_only_E2t2": b, "c_only_R42": c, "mcnemar_exact_p": mcnemar_exact(len(b), len(c)),
                 "R42_failed_paired": len(r42_fail), "E2t2_success_among_R42_failed": sum(e2[s]["status"] == "succeeded" for s in r42_fail),
                 "recovery": rec, "decision": decision}
    # starts check and V2-R53
    sc_check = json.loads(Path(a.starts_check).read_text())
    res["starts_check"] = {k: sc_check[k] for k in ("matched", "scenes", "all_match", "tolerance")}
    if a.v2_r53:
        r53, cloud_sc = scenes(a.v2_r53), scenes(a.cloud_r53)
        cloud = {row["scene"]: row["50K"] == "1" for row in csv.DictReader(open(a.by_scene))}
        ours = {s: r53[s]["status"] == "succeeded" for s in r53}
        res["V2_R53"] = {"run": True, "successes": sum(ours.values()), "cloud_successes": sum(cloud.values()),
                         "same_outcome": sum(ours[s] == cloud[s] for s in cloud),
                         "cloud_only": sorted(s for s in cloud if cloud[s] and not ours[s]),
                         "ours_only": sorted(s for s in cloud if ours[s] and not cloud[s]),
                         "starts_match_cloud": sum(same_start(r53[s], cloud_sc[s]) for s in r53)}
    else:
        res["V2_R53"] = {"run": False, "reason": "all 48 V2-R42 starts match Cloud's R53 evaluation-48.jsonl"}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "verify_final_result.json").write_text(json.dumps(res, indent=2) + "\n")
    (out / "REPORT.md").write_text(report(res, names, r42, e2))
    print((out / "REPORT.md").read_text())


def report(r: dict, names: dict, r42: dict, e2: dict) -> str:
    v1, v2, sr = r["V1"], r["V2"], r["V2_R53"]
    L = ["# VERIFY_FINAL: results", "",
         f"Judgment rules were fixed before the evaluations: `{PREREG_REMOTE}`. Every group used one action per step and "
         "temporal ensembling 0.01 (`EVAL_POLICY_CONFIG` lines in `verify_final.log`). Each group was evaluated once.", "",
         "## V1: official seed 42 (48 episodes, as 2d)", "",
         "| Model | Seed 42 | Reported | Difference | Reported on | Verdict |", "| --- | ---: | ---: | ---: | --- | --- |"]
    for m in ("R53", "R64"):
        x = v1[m]
        L.append(f"| {m} (`{names.get('V1-' + m, '')}`) | {x['successes']}/48 | {x['reported']}/48 | {x['difference']:+d} | "
                 f"{x['reported_source']} | {x['verdict']} |")
    L += ["", "V1 runs of different models share only their first round of starts, so they are not paired comparisons.", "",
          "## V2: Cloud's 48 fixed scenes (seeds 532901–532912 × 4 slots, one fresh process per seed)", "",
          f"- Starts check: {r['starts_check']['matched']}/48 V2-R42 starts match Cloud's R53 `evaluation-48.jsonl` "
          f"(blocks ≤ {POS_TOL_MM} mm, light ≤ {LIGHT_TOL}).",
          f"- Paired scenes (R42 vs E2t2, same scene and same logged starts): **{v2['paired']}/48**"
          + (f"; excluded: {', '.join(v2['excluded'])}" if v2["excluded"] else ""),
          f"- Successes: R42 {v2['R42_successes']}/48, E2t2 {v2['E2t2_successes']}/48", "",
          "### Primary metric (McNemar)", "",
          "| | E2t2 succeeded | E2t2 failed |", "| --- | ---: | ---: |"]
    p = [s for s in r42 if s not in v2["excluded"]]
    ss = sum(r42[s]["status"] == "succeeded" and e2[s]["status"] == "succeeded" for s in p)
    ff = sum(r42[s]["status"] != "succeeded" and e2[s]["status"] != "succeeded" for s in p)
    L += [f"| R42 succeeded | {ss} | c = {len(v2['c_only_R42'])} |", f"| R42 failed | b = {len(v2['b_only_E2t2'])} | {ff} |", "",
          f"- Only E2t2 succeeded (b): **{len(v2['b_only_E2t2'])}** {', '.join(v2['b_only_E2t2'])}",
          f"- Only R42 succeeded (c): **{len(v2['c_only_R42'])}** {', '.join(v2['c_only_R42'])}",
          f"- Exact two-sided McNemar p = {v2['mcnemar_exact_p']:.3f} (reported; the decision uses the counts)", "",
          "### Secondary metrics", "",
          f"- E2t2 succeeded in **{v2['E2t2_success_among_R42_failed']}** of the {v2['R42_failed_paired']} paired scenes where R42 failed."]
    for lab in ("E2t2", "R42"):
        x = v2["recovery"][lab]
        if x["count"] is None:
            L.append(f"- Recovery episodes in V2-{lab}: not countable (gripper CSV or block positions missing).")
        else:
            eps = "; ".join(f"{e['scene']} ({e['status']}, first close {e['first_close_w_mm']} mm)" for e in x["episodes"]) or "none"
            L.append(f"- Recovery episodes in V2-{lab} (first close empty, green bridge lifted afterwards): **{x['count']}**"
                     f"{' (context only)' if lab == 'R42' else ''}: {eps}")
    L += ["", f"### Decision: **{v2['decision']}**", "",
          "Rule: supports if b − c ≥ 4 and at least 1 recovery episode in V2-E2t2; no measurable effect if |b − c| ≤ 2; "
          "otherwise inconclusive.", "", "## V2-R53 (conditional anchor)", ""]
    if sr["run"]:
        L += [f"V2-R53 was run because not all V2-R42 starts matched Cloud's record ({r['starts_check']['matched']}/48).",
              f"- Our R53 50K: {sr['successes']}/48; Cloud's 50K column of `by-scene.csv`: {sr['cloud_successes']}/48",
              f"- Same outcome on {sr['same_outcome']}/48 scenes; V2-R53 starts matching Cloud's: {sr['starts_match_cloud']}/48",
              f"- Cloud-only successes: {', '.join(sr['cloud_only']) or 'none'}",
              f"- Ours-only successes: {', '.join(sr['ours_only']) or 'none'}"]
    else:
        L.append("Skipped: all 48 V2-R42 starts match Cloud's R53 `evaluation-48.jsonl`, so the fixed-scene procedure "
                 "reproduces Cloud's scenes.")
    L += ["", "## Limitations", "",
          "- One evaluation per group, one training seed per model.",
          "- Starts are matched on logged block positions and lighting only; unlogged state, such as block yaw, is not.",
          "- Cloud chose R53's checkpoint on the 48 V2 scenes; R42 and E2t2 were not selected on them.", "",
          "## Files (`physical-ai26-toy-blocks/toy-blocks-ella-eval`)", ""]
    for k, n in names.items():
        L.append(f"- {k}: `VERIFY_FINAL/{n}.jsonl`, `VERIFY_FINAL/{n}.log`, `VERIFY_FINAL/{n}-diag/` "
                 f"(block positions, gripper CSV, lift-only stage table), videos `eval-videos/{n}-diag/`")
    L += ["- Machine-readable results: `VERIFY_FINAL/verify_final_result.json`; log: `verify_final.log`"]
    return "\n".join(L) + "\n"


def cmd_selftest_parts(a) -> None:
    """DRY_RUN: episodes 4k..4k+3 of an existing run stand in for seed 532901+k (slots 0-3)."""
    head, eps = read_jsonl(a.jsonl)
    diag, parts = Path(a.diag), Path(a.parts)
    if parts.exists():
        shutil.rmtree(parts)
    for k, seed in enumerate(SEEDS):
        d = parts / f"seed-{seed}"
        (d / "diag").mkdir(parents=True)
        with open(d / "rollout.jsonl", "w") as f:
            f.write(json.dumps({**head, "seed": seed}) + "\n")
            for r in sorted(eps, key=lambda r: r["episode"])[4 * k:4 * k + 4]:
                slot = r["episode"] - 4 * k
                f.write(json.dumps({**r, "episode": slot}) + "\n")
                shutil.copytree(diag / f"episode-{r['episode'] + 1:02d}", d / "diag" / f"episode-{slot + 1:02d}")
    print(f"  self-test parts: {a.jsonl} -> 12 x 4 episodes under {parts}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("fetch-model"); s.add_argument("--repo", required=True); s.add_argument("--rev", required=True)
    s.add_argument("--out", required=True); s.add_argument("--files", nargs="+", required=True)
    s.add_argument("--sha256sums"); s.add_argument("--meta-weight")
    s = sub.add_parser("set-config"); s.add_argument("--dir", required=True); s.add_argument("--layers", type=int, required=True)
    s.add_argument("--te", type=float, required=True)
    s = sub.add_parser("policy-check"); s.add_argument("--name", required=True); s.add_argument("--dir", required=True)
    s.add_argument("--layers", type=int, required=True); s.add_argument("--te", type=float, required=True)
    s = sub.add_parser("used-config"); s.add_argument("--name", required=True); s.add_argument("--config", required=True)
    s.add_argument("--te", type=float, required=True); s.add_argument("--logs", nargs="+", required=True)
    s = sub.add_parser("check-jsonl"); s.add_argument("jsonl", type=Path); s.add_argument("--eval-sha256", required=True)
    s.add_argument("--episodes", type=int, default=48); s.add_argument("--seed", type=int)
    s = sub.add_parser("merge-v2"); s.add_argument("--name", required=True); s.add_argument("--parts", required=True)
    s.add_argument("--jsonl-out", required=True); s.add_argument("--diag-out", required=True)
    s = sub.add_parser("lift"); s.add_argument("--name", required=True); s.add_argument("--diag", required=True)
    s.add_argument("--csv", required=True); s.add_argument("--md", required=True)
    s = sub.add_parser("starts-check"); s.add_argument("--ours", type=Path, required=True); s.add_argument("--cloud", type=Path, required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("prereg"); s.add_argument("--file", required=True); s.add_argument("--tmp", required=True)
    s.add_argument("--check-only", action="store_true"); s.add_argument("--dry", action="store_true")
    s = sub.add_parser("analyze")
    for k in ("v1-r53", "v1-r64", "v2-r42", "v2-e2t2", "r42-diag", "e2t2-diag", "starts-check", "cloud-r53", "by-scene", "out"):
        s.add_argument(f"--{k}", required=True)
    s.add_argument("--v2-r53"); s.add_argument("--names", nargs="+", required=True)
    s = sub.add_parser("selftest-parts"); s.add_argument("--jsonl", type=Path, required=True); s.add_argument("--diag", required=True)
    s.add_argument("--parts", required=True)
    a = ap.parse_args()
    {"fetch-model": cmd_fetch_model, "set-config": cmd_set_config, "policy-check": cmd_policy_check,
     "used-config": cmd_used_config, "check-jsonl": cmd_check_jsonl, "merge-v2": cmd_merge_v2, "lift": cmd_lift,
     "starts-check": cmd_starts_check, "prereg": cmd_prereg, "analyze": cmd_analyze,
     "selftest-parts": cmd_selftest_parts}[a.cmd](a)


if __name__ == "__main__":
    main()
