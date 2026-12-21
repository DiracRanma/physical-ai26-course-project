"""Checks for results/2026-12-21_new-data-verify: the two datasets Cloud added for training (R59, R64).

Two steps (general env, repo root):

  # 1. File metadata from HF (path, size, LFS sha256 / git blob id) for the repo revisions involved.
  #    Reads metadata only, downloads nothing; uses the locally logged-in token.
  python scripts/analysis/new_data_verify.py hfmeta --out results/2026-12-21_new-data-verify

  # 2. Everything else, from local files (no videos needed) + raw/hf_files.json (written by step 1; git-ignored,
  #    not in the repository) + store.py verify JSONs:
  python scripts/analysis/new_data_verify.py summary --out results/2026-12-21_new-data-verify

What `summary` checks
  R59 clips (not LeRobot; same approach as R40 in 2026-12-19_store-verify):
    structure, dims (state 9 / action 8 as merged-62), NaN, tick continuity, expert_mask, counts vs
    episode-index.json / result.json, SHA-256 of local files vs SHA256SUMS.txt and training-manifest.json,
    and of the MP4s via HF's LFS sha256 (videos not downloaded).
  R64 recovery/: file-by-file SHA-256 against R59 (same clips?), manifest identical?
  R64 r63/ (LeRobot): integrity numbers as in store_verify_extra.py + store.py coverage (verify JSON).
  R64 t1/: SHA-256 against the original toy-blocks-t1-green-rows (local copy at the pinned revision,
    MP4s via HF LFS sha256).
  sources.json normal 12: pinned revisions of merged-62 / lighting-24 vs the local copies verified in
    2026-12-19_store-verify and vs current main (HF LFS sha256 per file).
  Miss offsets: TCP - green root at the moment the fingers shut, mm (definition of
    e3/miss_offsets.py and T2's summary.json `miss.actual_mm`).
    - R59: shut tick = first tick >= first_close_tick with finger opening (policy-trace col 4) < 12 mm.
      policy-trace has panda_hand xyz only; TCP = hand_xyz(shut) + (FK TCP - hand_xyz) at the first
      recovery.npz tick (FK from the 7 joints, vision_check.py DH, base pose from the eval header).
      Green = policy-trace green xyz at the shut tick (the miss pushed green in some clips; push reported).
    - t2: summary.json `miss.actual_{dx,dy,dz}_mm` of the 16 saved scenes (trial-logs + part1-logs),
      cross-checked against t2_check.json `miss_mm`.
    - R42 failures: green start (dx, dy) of the 7 starts that failed in both R42 runs
      (2026-12-19_failure-data-gap/episodes.csv) + first-close outcome / empty closes from the E2d gripper
      CSV. E2d has no hand pose, so the R42 miss offset itself cannot be computed from these files.
  Figure: figures/regrasp-coverage.png, (a) miss offsets dx-dy, (b) green start dx-dy.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from store_verify_extra import coverage_from_verify, dataset_metrics  # noqa: E402
from vision_check import tcp_in_scene  # noqa: E402

DS = Path("datasets/physical-ai26-toy-blocks")
ORG = "physical-ai26-toy-blocks"
R59 = DS / "toy-blocks-r59-green-regrasp-directional8-20261219"
R64 = DS / "toy-blocks-r64-firstgrasp-regrasp-kd-data-20261220"
T1 = DS / "toy-blocks-t1-green-rows"
T2 = DS / "toy-blocks-t2-recovery"
M62 = DS / "toy-blocks-merged-62-20261212"
L24 = DS / "toy-blocks-lighting-supplement-24-20261217"
E2D = DS / "toy-blocks-ella-eval/E2d-cloud-decoder2-50k-TE001-48-diag"
FAILGAP = Path("results/2026-12-19_failure-data-gap/episodes.csv")
R63_PARTS = [R64 / "r63/toy-blocks-r63-first-grasp-pilot-3", R64 / "r63/toy-blocks-r63-first-grasp-pilot30-3"]
CENTER = np.array([3.45, 0.82])            # green dx/dy reference, as episodes.csv / t2_check.json
BASE_POS = np.array([3.3, 0.35, 0.28])     # robot base, E2d rollout header (same task)
BASE_ROT = np.array([0.707, 0.0, 0.0, 0.707])
SHUT_M = 0.012
EDGES = [-30, -10, 10, 30]                 # eval 3x3 cell edges (mm), as e3 / store.py
LIGHT_EDGES = ([2500, 4333.33, 6166.67, 8000], [3000, 4166.67, 5333.33, 6500])
REVS = {  # repo -> revisions to list
    "toy-blocks-r59-green-regrasp-directional8-20261219": ["main"],
    "toy-blocks-r64-firstgrasp-regrasp-kd-data-20261220": ["main"],
    "toy-blocks-merged-62-20261212": ["9970de4e9eed710acc01ddbaf9dea2a2edb55379", "main"],
    "toy-blocks-lighting-supplement-24-20261217": ["be8e24631f6b8be3f8f3f60a112715d15e0c29af", "main"],
    "toy-blocks-t1-green-rows": ["c928fcaee3e55754c4ca92588c95dfd56e9c0a78", "main"],
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_blob(p: Path) -> str:
    data = p.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def local_matches_hf(p: Path, meta: dict) -> bool:
    """Compare a local file to HF metadata: LFS sha256 if the file is in LFS, else the git blob id."""
    return sha256(p) == meta["sha256"] if meta.get("sha256") else git_blob(p) == meta["blob_id"]


# ---------------------------------------------------------------- hfmeta
def cmd_hfmeta(args) -> None:
    from huggingface_hub import HfApi
    api = HfApi()
    out = {}
    for repo, revs in REVS.items():
        for rev in revs:
            info = api.dataset_info(f"{ORG}/{repo}", revision=rev, files_metadata=True)
            out[f"{repo}@{rev}"] = {"sha": info.sha, "files": {
                s.rfilename: {"size": s.size, "sha256": s.lfs.sha256 if s.lfs else None, "blob_id": s.blob_id}
                for s in info.siblings}}
            print(repo, rev, "->", info.sha, len(info.siblings), "files")
    (args.out / "raw").mkdir(parents=True, exist_ok=True)
    (args.out / "raw/hf_files.json").write_text(json.dumps(out, indent=1) + "\n")


# ---------------------------------------------------------------- helpers
def cell(v: float, edges) -> int | None:
    for i in range(3):
        if edges[i] <= v <= edges[i + 1]:
            return i
    return None


def green_cell(dx, dy) -> str:
    i, j = cell(dx, EDGES), cell(dy, EDGES)
    return "out" if i is None or j is None else f"x{i}y{j}"


def light_cell(light) -> str:
    i, j = cell(light[0], LIGHT_EDGES[0]), cell(light[1], LIGHT_EDGES[1])
    return "out" if i is None or j is None else f"I{i}T{j}"


def read_sums(p: Path) -> dict:
    out = {}
    for line in p.read_text().splitlines():
        if line.strip():
            h, name = line.split(maxsplit=1)
            out[name.strip().lstrip("*")] = h
    return out


# ---------------------------------------------------------------- R59
def r59_clip(d: Path, idx: dict, sums: dict, man: dict, hf: dict) -> dict:
    r = json.loads((d / "result.json").read_text())
    z = np.load(d / "recovery.npz", allow_pickle=False)
    pt = np.load(d / "policy-trace.npy", allow_pickle=False)
    rel = d.relative_to(R59).as_posix()
    tick, s, a, mask, ph = z["tick"], z["state"], z["action"], z["expert_mask"].astype(bool), z["phase"]
    n = len(tick)
    first_exp = int(np.flatnonzero(mask)[0])
    w = (s[:, 7] + s[:, 8]) * 1000

    # files and hashes
    files = sorted(p.name for p in d.iterdir())
    hashes = {}
    for fn in ("result.json", "recovery.npz", "policy-trace.npy", "front.mp4", "wrist.mp4"):
        key = f"{rel}/{fn}"
        h_sums, h_man = sums.get(key), man["sha256"].get(fn)
        if (d / fn).exists():
            h_loc, src = sha256(d / fn), "local"
        else:  # video: not downloaded, use HF's LFS sha256
            h_loc, src = hf.get(key, {}).get("sha256"), "hf-lfs"
        hashes[fn] = {"source": src, "matches_SHA256SUMS": h_loc == h_sums, "matches_manifest": h_loc == h_man}

    # miss offset at the moment the fingers shut
    ptick, pg, pw, phand = pt[:, 0].astype(int), pt[:, 1:4], pt[:, 4], pt[:, 6:9]
    cand = np.flatnonzero((ptick >= r["first_close_tick"]) & (pw < SHUT_M))
    k = int(cand[0])
    shut_tick = int(ptick[k])
    if shut_tick in set(tick.tolist()):  # shut tick inside recovery.npz: exact FK at that tick
        j0 = int(np.flatnonzero(tick == shut_tick)[0])
        tcp_method = "FK at shut tick"
    else:  # before recovery.npz starts: hand_xyz at the shut tick + hand -> TCP vector at the first npz tick
        j0 = 0
        tcp_method = f"hand_xyz + FK hand->TCP at tick {int(tick[0])} ({int(tick[0]) - shut_tick} ticks later)"
    tcp0 = tcp_in_scene(s[j0, :7], BASE_POS, BASE_ROT)
    hand_to_tcp = tcp0 - z["hand_xyz"][j0]
    tcp_shut = phand[k] + hand_to_tcp
    miss = (tcp_shut - pg[k]) * 1000
    # cross-checks on the overlap of policy-trace and recovery.npz
    ov = np.isin(ptick, tick)
    jj = np.searchsorted(tick, ptick[ov])
    hand_diff = float(np.abs(phand[ov] - z["hand_xyz"][jj]).max() * 1000)
    green_diff = float(np.abs(pg[ov] - z["block_xyz"][jj, 0]).max() * 1000)
    fk_vs_hand = [float(np.linalg.norm((tcp_in_scene(s[j, :7], BASE_POS, BASE_ROT) - z["hand_xyz"][j])[:2]) * 1000) for j in (0, first_exp)]
    # takeover distance as train.py computes it
    vt = z["hand_xyz"][first_exp, :2] - z["block_xyz"][first_exp, 0, :2]
    tk = float(np.linalg.norm(vt) * 1000)
    tk_dir = float(np.degrees(np.arctan2(vt[1], vt[0])))
    g0 = np.array(r["factors"]["object_position"]["green_block"])
    light = r["factors"]["lighting"]["rect_light"]
    dxy = (g0[:2] - CENTER) * 1000
    ie = [e for e in idx if e["path"] == rel][0]
    groups = {lab: int((mask & np.isin(ph, labs)).sum()) for lab, labs in
              [("reopen_retract", ("reopen", "retract")), ("align", ("align_green",)), ("descend_close", ("descend_green", "close_green"))]}
    return {
        "episode": ie["episode"], "source_id": ie["source_id"], "path": rel, "files": files,
        "steps_npz": n, "steps_index": ie["steps"], "frames_each_camera": r["frames_each_camera"],
        "expert_steps": int(mask.sum()), "expert_steps_index": ie["expert_labeled_steps"],
        "first_expert_tick": int(tick[first_exp]), "takeover_tick": r["takeover_tick"], "takeover_tick_index": ie["takeover_tick"],
        "mask_prefix_false_then_true": bool(not mask[:first_exp].any() and mask[first_exp:].all()),
        "ticks_contiguous": bool((np.diff(tick) == 1).all()),
        "policy_trace_ticks_contiguous": bool((np.diff(ptick) == 1).all() and ptick[0] == 1),
        "policy_trace_last_tick": int(ptick[-1]),
        "state_shape": list(s.shape), "action_shape": list(a.shape),
        "block_xyz_shape": list(z["block_xyz"].shape), "hand_xyz_shape": list(z["hand_xyz"].shape),
        "policy_trace_shape": list(pt.shape),
        "nonfinite": int(sum((~np.isfinite(x)).sum() for x in (s, a, z["block_xyz"], z["hand_xyz"], pt))),
        "accepted": r["accepted"], "official_success": r["official_success"], "official_success_index": ie["official_success"],
        "takeover_mm_result": r["takeover_xy_mm"], "takeover_mm_index": ie["takeover_mm"], "takeover_mm_recomputed": tk,
        "takeover_direction_deg_result": r.get("takeover_direction_deg"), "takeover_direction_deg": tk_dir,
        "first_close_tick": r["first_close_tick"], "empty_tick": r["empty_tick"], "shut_tick": shut_tick, "tcp_method": tcp_method,
        "npz_first_tick": int(tick[0]),
        "first_w_mm_npz": float(w[0]), "w_at_takeover_mm": float(w[first_exp]), "max_w_after_takeover_mm": float(w[first_exp:].max()),
        "first_expert_action_gripper": float(a[first_exp, 7]),
        "phase_steps": groups,
        "green_start_xy_mm": [float(v) for v in dxy], "green_cell": green_cell(*dxy),
        "light": light, "light_cell": light_cell(light),
        "light_in_eval_range": bool(2500 <= light[0] <= 8000 and 3000 <= light[1] <= 6500),
        "miss_mm": [float(v) for v in miss], "miss_dxy_mm": float(np.hypot(*miss[:2])),
        "green_push_at_shut_mm": float(np.linalg.norm(pg[k, :2] - g0[:2]) * 1000),
        "green_push_total_mm": float(np.linalg.norm(z["block_xyz"][first_exp, 0, :2] - g0[:2]) * 1000),
        "miss_vs_green_start_mm": [float(v) for v in (tcp_shut - np.r_[g0[:2], pg[k, 2]]) * 1000],
        "check_hand_trace_vs_npz_max_mm": hand_diff, "check_green_trace_vs_npz_max_mm": green_diff,
        "check_fk_tcp_vs_hand_xy_mm": fk_vs_hand,
        "hashes": hashes,
    }


def r59_all(hf: dict) -> dict:
    idx = json.loads((R59 / "episode-index.json").read_text())
    sums = read_sums(R59 / "SHA256SUMS.txt")
    man = json.loads((R59 / "training-manifest.json").read_text())["clips"]
    hf59 = hf["toy-blocks-r59-green-regrasp-directional8-20261219@main"]["files"]
    clips = []
    for e in idx:
        d = R59 / e["path"]
        sid = e["source_id"].split("/")[1]
        m = [c for c in man if c["dir"].endswith("/" + sid) and e["source_id"].split("/")[0] in c["dir"]]
        assert len(m) == 1, e
        clips.append(r59_clip(d, idx, sums, m[0], hf59))
    # top-level files listed in SHA256SUMS
    top = {k: (sha256(R59 / k) == v) for k, v in sums.items() if "/" not in k and (R59 / k).exists()}
    hf_vs_sums = {k: hf59.get(k, {}).get("sha256") == v for k, v in sums.items() if k.endswith(".mp4")}
    return {"clips": clips, "top_level_sums_ok": top, "mp4_hf_lfs_vs_SHA256SUMS_ok": sum(hf_vs_sums.values()),
            "mp4_listed": len(hf_vs_sums), "sums_entries": len(sums),
            "mp4_bytes": sum(v["size"] for k, v in hf59.items() if k.endswith(".mp4"))}


# ---------------------------------------------------------------- R64 recovery vs R59
def r64_recovery_vs_r59(hf: dict) -> dict:
    man59 = json.loads((R59 / "training-manifest.json").read_text())["clips"]
    hf59 = hf["toy-blocks-r59-green-regrasp-directional8-20261219@main"]["files"]
    hf64 = hf["toy-blocks-r64-firstgrasp-regrasp-kd-data-20261220@main"]["files"]
    idx = json.loads((R59 / "episode-index.json").read_text())
    rows = []
    for e in idx:
        grp, tid = e["source_id"].split("/")
        d64 = f"recovery/recovery-return-dagger-{grp}/results/{tid}"
        row = {"source_id": e["source_id"], "r59": e["path"], "r64": d64}
        for fn in ("result.json", "recovery.npz", "policy-trace.npy"):
            row[fn] = sha256(R59 / e["path"] / fn) == sha256(R64 / d64 / fn)
        for fn in ("front.mp4", "wrist.mp4"):
            a, b = hf59.get(f"{e['path']}/{fn}", {}).get("sha256"), hf64.get(f"{d64}/{fn}", {}).get("sha256")
            row[fn] = bool(a) and a == b
        rows.append(row)
    rec_dirs = sorted({"/".join(k.split("/")[:4]) for k in hf64 if k.startswith("recovery/")})
    return {"rows": rows, "r64_recovery_dirs": len(rec_dirs),
            "manifest_identical": sha256(R59 / "training-manifest.json") == sha256(R64 / "reproduce/recovery-manifest.json"),
            "manifest_sha256": sha256(R64 / "reproduce/recovery-manifest.json"),
            "run_json_recovery_manifest_sha256": json.loads((R64 / "reproduce/run.json").read_text())["recovery_manifest_sha256"],
            "manifest_dirs": [c["dir"] for c in man59]}


# ---------------------------------------------------------------- t1 and normal-12 checksums
def t1_vs_original(hf: dict) -> dict:
    hf64 = hf["toy-blocks-r64-firstgrasp-regrasp-kd-data-20261220@main"]["files"]
    rev = "c928fcaee3e55754c4ca92588c95dfd56e9c0a78"
    hft1 = hf[f"toy-blocks-t1-green-rows@{rev}"]["files"]
    hft1_main = hf["toy-blocks-t1-green-rows@main"]
    rows = []
    for k, m in sorted(hf64.items()):
        if not k.startswith("t1/"):
            continue
        orig = k[3:]
        o = hft1.get(orig)
        r = {"file": k, "in_original": o is not None}
        if o is not None:
            r["hf_same_as_original_rev"] = (m["sha256"] or m["blob_id"]) == (o["sha256"] or o["blob_id"])
            if (R64 / k).exists() and (T1 / orig).exists():
                r["local_sha256_equal"] = sha256(R64 / k) == sha256(T1 / orig)
            r["video"] = k.endswith(".mp4")
        rows.append(r)
    orig_only = sorted(set(k for k in hft1 if not k.startswith(".")) - {k[3:] for k in hf64 if k.startswith("t1/")})
    return {"rows": rows, "original_only_files": orig_only, "original_rev_sha": hf[f"toy-blocks-t1-green-rows@{rev}"]["sha"],
            "original_main_sha": hft1_main["sha"]}


def normal_vs_pinned(hf: dict) -> dict:
    src = json.loads((R64 / "sources.json").read_text())["normal"]
    out = {}
    for key, local in (("base62", M62), ("light24", L24)):
        repo = src[key]["repo_id"].split("/")[1]
        rev = src[key]["revision"]
        pinned, main = hf[f"{repo}@{rev}"], hf[f"{repo}@main"]
        files = {k: v for k, v in pinned["files"].items() if not k.startswith(".")}
        local_ok, local_missing = 0, []
        for k, v in files.items():
            p = local / k
            if p.exists():
                local_ok += local_matches_hf(p, v)
            else:
                local_missing.append(k)
        n_local = len(files) - len(local_missing)
        same_main = {k: (main["files"].get(k) or {}).get("sha256") == v["sha256"] and (main["files"].get(k) or {}).get("blob_id") == v["blob_id"] for k, v in files.items()}
        local_rev = None
        meta = local / ".cache/huggingface/download/meta/info.json.metadata"
        if meta.exists():
            local_rev = meta.read_text().splitlines()[0]
        # the selected episodes from the local copy (= pinned revision)
        import pyarrow.parquet as pq
        t = pq.read_table(next((local / "data").glob("**/*.parquet")),
                          columns=["episode_index", "frame_index", "object_position.green_block", "lighting.rect_light"]).to_pandas()
        t = t[t.frame_index == 0].set_index("episode_index")
        eps = []
        for e in src[key]["episode_indices"]:
            g = np.array(t.loc[e, "object_position.green_block"])
            li = list(map(float, t.loc[e, "lighting.rect_light"]))
            dxy = (g[:2] - CENTER) * 1000
            eps.append({"episode": e, "green_dxy_mm": [round(float(v), 1) for v in dxy], "green_cell": green_cell(*dxy),
                        "light": [round(v, 1) for v in li], "light_cell": light_cell(li)})
        out[key] = {"repo": repo, "revision": rev, "pinned_sha": pinned["sha"], "main_sha": main["sha"],
                    "local_download_revision": local_rev, "files_at_revision": len(files),
                    "local_files_checked": n_local, "local_files_match": local_ok, "local_missing": local_missing,
                    "videos_at_revision": sum(k.endswith(".mp4") for k in files),
                    "main_identical_files": sum(same_main.values()), "main_differs": [k for k, v in same_main.items() if not v],
                    "main_extra": sorted(set(main["files"]) - set(pinned["files"])),
                    "episodes": eps, "n_episodes_total": int(len(t))}
    return out


# ---------------------------------------------------------------- t2 and R42
def t2_misses() -> list[dict]:
    rows = []
    for part in ("trial", "part1"):
        chk = {e["scene"]: e for e in json.loads((T2 / f"{part}-logs/t2_check.json").read_text())["per_episode"]}
        for scene, e in chk.items():
            sm = json.loads((T2 / f"{part}-logs/{scene}/summary.json").read_text())
            m = sm["miss"]
            mm = [m["actual_dx_mm"], m["actual_dy_mm"], m["actual_dz_mm"]]
            rows.append({"part": part, "scene": scene, "miss_mm": mm, "miss_dxy_mm": float(np.hypot(*mm[:2])),
                         "target_mm": m["target_mm"], "source": m["plan"]["source"],
                         "check_json_miss_mm": e["miss_mm"],
                         "check_json_agrees": bool(np.allclose(np.round(mm, 1), e["miss_mm"], atol=0.051)),
                         "green_start_xy_mm": [e["green_dx_mm"], e["green_dy_mm"]], "green_cell": e["green_cell"],
                         "light_cell": e["light_cell"], "dz_reached": m["dz_reached"], "green_moved_mm": m["green_moved_mm"]})
    return rows


def r42_failures() -> list[dict]:
    rows = list(csv.DictReader(open(FAILGAP)))
    cloud = {r["episode"]: r for r in rows if r["run"] == "R42-Cloud"}
    ev = list(csv.DictReader(open(E2D / "gripper/gripper_events.csv")))
    out = []
    for r in rows:
        if r["run"] != "R42-Ella" or r["status"] != "failed":
            continue
        c = cloud.get(r["paired_with_cloud_episode"]) if r["paired_with_cloud_episode"] else None
        both = c is not None and c["status"] == "failed"
        epname = f"episode-{int(r['episode']) + 1:02d}"
        e = [x for x in ev if x["episode"] == epname]
        out.append({"episode": int(r["episode"]), "both_failed": both, "paired": c is not None,
                    "green_start_xy_mm": [float(r["green_dx_mm"]), float(r["green_dy_mm"])],
                    "green_cell": green_cell(float(r["green_dx_mm"]), float(r["green_dy_mm"])), "light_cell": r["light_cell"],
                    "gripper_episode": epname, "first_close_outcome": e[0]["outcome"] if e else None,
                    "first_close_block": e[0]["block"] if e else None,
                    "n_empty": sum(x["outcome"] == "empty" for x in e), "n_close": len(e),
                    "earliest_fail": r["earliest_fail"]})
    return out


def miss_coverage(s: dict, r42_miss: list) -> list:
    """Nearest R59 / t2 miss offset (dx, dy) to each estimated R42 first-close offset."""
    pts = {"R59": [(f"{c['episode']:02d}", c["miss_mm"][:2]) for c in s["r59"]["clips"]],
           "t2": [(r["scene"], r["miss_mm"][:2]) for r in s["t2_misses"]]}
    rows = []
    for r in r42_miss:
        g = np.array([r["dx_mm"], r["dy_mm"]])
        row = {"episode": r["r42_episode"], "miss_dx_mm": r["dx_mm"], "miss_dy_mm": r["dy_mm"], "miss_dz_mm": r["dz_mm"],
               "dx_bias_corrected_mm": round(r["dx_mm"] - 7.0, 1)}
        for k, v in pts.items():
            d = [float(np.hypot(*(np.array(p) - g))) for _, p in v]
            i = int(np.argmin(d))
            row[f"nearest_{k}"], row[f"nearest_{k}_mm"] = v[i][0], round(d[i], 1)
            row[f"{k}_within_8mm"] = int(sum(x <= 8 for x in d))
        rows.append(row)
    return rows


def start_coverage(s: dict) -> dict:
    """Nearest R59 / t2 / r63 green start to each R42 failure start, and the sign of the miss offsets."""
    pts = {"R59": [(f"{c['episode']:02d}", c["green_start_xy_mm"]) for c in s["r59"]["clips"]],
           "t2": [(r["scene"], r["green_start_xy_mm"]) for r in s["t2_misses"]],
           "r63": [(f"ep{i}", e["green_dxy_mm"]) for i, e in enumerate(s["r63"]["per_episode"])]}
    rows = []
    for f in s["r42_failures"]:
        g = np.array(f["green_start_xy_mm"])
        row = {"episode": f["episode"], "both_failed": f["both_failed"], "start": f["green_start_xy_mm"],
               "side": "+x" if g[0] > 0 else "-x"}
        for k, v in pts.items():
            d = [float(np.hypot(*(np.array(p) - g))) for _, p in v]
            i = int(np.argmin(d))
            row[f"nearest_{k}"] = v[i][0]
            row[f"nearest_{k}_mm"] = round(d[i], 1)
            row[f"{k}_within_10mm"] = int(sum(x <= 10 for x in d))
        rows.append(row)
    sides = {}
    for k in ("R59", "t2"):
        xy = np.array([p for _, p in pts[k]])
        sides[k] = {"start_dx_pos": int((xy[:, 0] > 0).sum()), "start_dx_neg": int((xy[:, 0] < 0).sum()),
                    "start_dx_neg_dy_neg": int(((xy[:, 0] < 0) & (xy[:, 1] < 0)).sum()),
                    "start_dx_pos_dy_neg": int(((xy[:, 0] > 0) & (xy[:, 1] < 0)).sum())}
    miss = {"R59": np.array([c["miss_mm"] for c in s["r59"]["clips"]]), "t2": np.array([r["miss_mm"] for r in s["t2_misses"]])}
    for k, m in miss.items():
        sides[k].update({"miss_dx_pos": int((m[:, 0] > 0).sum()), "miss_dx_neg": int((m[:, 0] < 0).sum()),
                         "miss_dy_pos": int((m[:, 1] > 0).sum()), "miss_dy_neg": int((m[:, 1] < 0).sum()),
                         "miss_dx_range": [round(float(m[:, 0].min()), 1), round(float(m[:, 0].max()), 1)],
                         "miss_dy_range": [round(float(m[:, 1].min()), 1), round(float(m[:, 1].max()), 1)],
                         "miss_dz_range": [round(float(m[:, 2].min()), 1), round(float(m[:, 2].max()), 1)],
                         "miss_angle_deg_range": [round(float(np.degrees(np.arctan2(m[:, 1], m[:, 0])).min())),
                                                  round(float(np.degrees(np.arctan2(m[:, 1], m[:, 0])).max()))],
                         "miss_dx_median": round(float(np.median(m[:, 0])), 1), "miss_dy_median": round(float(np.median(m[:, 1])), 1),
                         "miss_dxy_range": [round(float(np.hypot(m[:, 0], m[:, 1]).min()), 1), round(float(np.hypot(m[:, 0], m[:, 1]).max()), 1)]})
    return {"rows": rows, "sides": sides}


# ---------------------------------------------------------------- figure
def plot(r59: list, t2: list, r42: list, path: Path, r42_miss: list | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C = {"R59": "#d1495b", "t2": "#2e86ab", "R42": "#222222"}
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 6.0))
    # (a) miss offsets
    a = axs[0]
    a.axhline(0, color="#bbb", lw=0.8); a.axvline(0, color="#bbb", lw=0.8)
    t = np.array([r["miss_mm"] for r in t2]); m = np.array([r["miss_mm"] for r in r59])
    a.scatter(t[:, 0], t[:, 1], s=46, c=C["t2"], marker="o", label=f"t2 miss offset (n={len(t)}, scripted)", zorder=3, edgecolor="white", lw=0.6)
    a.scatter(m[:, 0], m[:, 1], s=70, c=C["R59"], marker="^", label=f"R59 miss offset (n={len(m)}, real policy miss)", zorder=4, edgecolor="white", lw=0.6)
    for r in r59:
        a.annotate(str(r["episode"]), r["miss_mm"][:2], xytext=(4, 3), textcoords="offset points", fontsize=8, color=C["R59"])
    if r42_miss:
        q = np.array([[r["dx_mm"], r["dy_mm"]] for r in r42_miss])
        a.errorbar(q[:, 0], q[:, 1], xerr=8, yerr=8, fmt="none", ecolor=C["R42"], alpha=0.25, lw=1, zorder=2)
        a.scatter(q[:, 0], q[:, 1], s=90, c=C["R42"], marker="X", zorder=5, edgecolor="white", lw=0.6,
                  label=f"R42 failed in both runs, first close (n={len(q)}, wrist-video estimate, error ~7-8 mm)")
        for r in r42_miss:
            lab = f"{r['r42_episode']}" + (" (dz +69)" if r["dz_mm"] > 60 else "")
            off = (-10, 8) if r["dz_mm"] > 60 else (5, -11)
            a.annotate(lab, (r["dx_mm"], r["dy_mm"]), xytext=off, textcoords="offset points", fontsize=8, color=C["R42"])
    else:
        a.text(0.02, 0.02, "R42 failures: E2d logs have block positions and the gripper CSV\nbut no hand pose, so no miss offset (needs wrist-video estimate; see README)",
               transform=a.transAxes, fontsize=8.5, color=C["R42"], va="bottom")
    a.set_xlabel("dx = TCP - green (mm)"); a.set_ylabel("dy = TCP - green (mm)")
    a.set_title("(a) Miss offset: TCP - green root when the fingers shut")
    lim = 65
    a.set_xlim(-lim, lim); a.set_ylim(-lim, lim); a.set_aspect("equal"); a.legend(loc="upper left", fontsize=8, frameon=False)
    # (b) green start positions
    b = axs[1]
    for e in EDGES:
        b.axvline(e, color="#ddd", lw=0.8); b.axhline(e, color="#ddd", lw=0.8)
    t = np.array([r["green_start_xy_mm"] for r in t2]); m = np.array([r["green_start_xy_mm"] for r in r59])
    f2 = [r for r in r42 if r["both_failed"]]; f1 = [r for r in r42 if not r["both_failed"]]
    g = np.array([r["green_start_xy_mm"] for r in f2])
    b.scatter(t[:, 0], t[:, 1], s=46, c=C["t2"], marker="o", label=f"t2 start (n={len(t)})", zorder=3, edgecolor="white", lw=0.6)
    b.scatter(m[:, 0], m[:, 1], s=70, c=C["R59"], marker="^", label=f"R59 start (n={len(m)})", zorder=4, edgecolor="white", lw=0.6)
    b.scatter(g[:, 0], g[:, 1], s=90, c=C["R42"], marker="X", label=f"R42 failed in both runs (n={len(g)})", zorder=5, edgecolor="white", lw=0.6)
    if f1:
        h = np.array([r["green_start_xy_mm"] for r in f1])
        b.scatter(h[:, 0], h[:, 1], s=70, facecolor="none", edgecolor=C["R42"], marker="X", lw=1.0,
                  label=f"R42-Ella other failures (n={len(f1)}, one run only)", zorder=5)
    for r in r59:
        off = (4, -10) if r["episode"] == 3 else (4, 3)
        b.annotate(str(r["episode"]), r["green_start_xy_mm"], xytext=off, textcoords="offset points", fontsize=8, color=C["R59"])
    for r in f2:
        off = (-14, 4) if r["episode"] == 1 else (4, -10)
        b.annotate(str(r["episode"]), r["green_start_xy_mm"], xytext=off, textcoords="offset points", fontsize=8, color=C["R42"])
    b.set_xlim(-40, 40); b.set_ylim(-40, 40); b.set_aspect("equal")
    b.set_xlabel("green start dx (from x = 3.45 m, mm)"); b.set_ylabel("green start dy (from y = 0.82 m, mm)")
    b.set_title("(b) Green start position (lines = eval 3x3 cells)")
    b.legend(loc="upper left", fontsize=8.5, frameon=False)
    fig.suptitle("Re-grasp coverage: R59, t2 and R42 failures", fontsize=13)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


# ---------------------------------------------------------------- summary
def cmd_summary(args) -> None:
    out: Path = args.out
    hf = json.loads((out / "raw/hf_files.json").read_text())
    s = {"hf_revisions": {k: v["sha"] for k, v in hf.items()}}
    s["r59"] = r59_all(hf)
    s["r64_recovery_vs_r59"] = r64_recovery_vs_r59(hf)
    m = dataset_metrics(R63_PARTS)
    feats62 = dataset_metrics([M62])["features"] if args.full else None
    m["features_equal_merged62"] = (m.pop("features") == feats62) if feats62 is not None else None
    m["coverage"] = coverage_from_verify(out / "raw/verify-r63-all.json")
    for e in m["per_episode"]:
        g = np.array(e["green_first"])
        e["green_dxy_mm"] = [round(float(v), 1) for v in (g[:2] - CENTER) * 1000]
        e["green_cell"] = green_cell(*e["green_dxy_mm"]); e["light_cell"] = light_cell(e["light"])
    s["r63"] = m
    s["t1_vs_original"] = t1_vs_original(hf)
    s["normal12_vs_pinned"] = normal_vs_pinned(hf)
    s["t2_misses"] = t2_misses()
    s["r42_failures"] = r42_failures()
    s["r42_start_coverage"] = start_coverage(s)
    r42_miss = None
    if (out / "r42_miss_offsets.csv").exists():  # from scripts/analysis/r42_miss_estimate.py
        r42_miss = [{k: (float(v) if k in ("dx_mm", "dy_mm", "dz_mm", "dxy_mm") else v) for k, v in r.items()}
                    for r in csv.DictReader(open(out / "r42_miss_offsets.csv"))]
        for r in r42_miss:
            r["r42_episode"] = int(r["r42_episode"])
        s["r42_miss_coverage"] = miss_coverage(s, r42_miss)
    (out / "summary.json").write_text(json.dumps(s, indent=1, default=float) + "\n")
    # per-clip offsets table
    with open(out / "regrasp_offsets.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "id", "green_start_dx_mm", "green_start_dy_mm", "green_cell", "light_cell",
                    "miss_dx_mm", "miss_dy_mm", "miss_dz_mm", "miss_dxy_mm", "note"])
        for r in s["r59"]["clips"]:
            w.writerow(["R59", f"{r['episode']:02d} {r['source_id']}", *np.round(r["green_start_xy_mm"], 1), r["green_cell"], r["light_cell"],
                        *np.round(r["miss_mm"], 1), round(r["miss_dxy_mm"], 1),
                        f"shut tick {r['shut_tick']}; green pushed {r['green_push_at_shut_mm']:.1f} mm at shut, {r['green_push_total_mm']:.1f} mm by takeover; takeover {r['takeover_mm_result']:.1f} mm @ {r['takeover_direction_deg']:.0f} deg"])
        for r in s["t2_misses"]:
            w.writerow(["t2", f"{r['part']}/{r['scene']}", *r["green_start_xy_mm"], r["green_cell"], r["light_cell"],
                        *np.round(r["miss_mm"], 1), round(r["miss_dxy_mm"], 1), f"plan {r['source']}; dz_reached {r['dz_reached']}"])
        for r in s["r42_failures"]:
            w.writerow(["R42-fail-both" if r["both_failed"] else "R42-Ella-fail-once", f"ep {r['episode']}", *r["green_start_xy_mm"],
                        r["green_cell"], r["light_cell"], "", "", "", "",
                        f"first close {r['first_close_outcome']} ({r['first_close_block']}); empty closes {r['n_empty']}/{r['n_close']}; {r['earliest_fail']}"])
    plot(s["r59"]["clips"], s["t2_misses"], s["r42_failures"], out / "figures/regrasp-coverage.png", r42_miss)
    print("wrote", out / "summary.json", out / "regrasp_offsets.csv", out / "figures/regrasp-coverage.png")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hfmeta"); h.add_argument("--out", type=Path, required=True); h.set_defaults(func=cmd_hfmeta)
    s = sub.add_parser("summary"); s.add_argument("--out", type=Path, required=True)
    s.add_argument("--no-full", dest="full", action="store_false", help="skip re-reading merged-62 for the schema comparison")
    s.set_defaults(func=cmd_summary)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
