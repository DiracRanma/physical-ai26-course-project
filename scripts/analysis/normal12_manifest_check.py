"""Independent check of R64 verification/normal12 manifest (no downloads of data files).

Usage: python -I normal12_check.py <manifest_dir> <repo_root> <out_json>
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi

man_dir, root, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
ORG = "physical-ai26-toy-blocks"
R64 = f"{ORG}/toy-blocks-r64-firstgrasp-regrasp-kd-data-20261220"
R64_REV = "e6e2cdbb0cfa0b22defd9085bb61c99120e56399"
LOCAL = {"base62": "toy-blocks-merged-62-20261212", "light24": "toy-blocks-lighting-supplement-24-20261217"}
SV = json.loads((root / "results/2026-12-19_store-verify/summary.json").read_text())
SV_KEY = {"base62": "merged62", "light24": "light24"}

api = HfApi()
episodes = json.loads((man_dir / "episodes.json").read_text())
sources = json.loads((root / f"datasets/{ORG}/toy-blocks-r64-firstgrasp-regrasp-kd-data-20261220/sources.json").read_text())
res = {"manifest": {"repo": R64, "revision": R64_REV, "path": "verification/normal12/"}, "sources": {}}

for key, cov in episodes["coverage"].items():
    repo, rev = cov["repo_id"], cov["revision"]
    src = sources["normal"][key]
    ds = root / f"datasets/{ORG}/{LOCAL[key]}"
    r = {"repo": repo, "revision": rev,
         "revision_equals_sources_json": src["repo_id"] == repo and src["revision"] == rev,
         "episodes_equal_sources_json": src["episode_indices"] == [e["episode_index"] for e in cov["episodes"]],
         "hf_main": api.repo_info(repo, repo_type="dataset").sha}
    # local copy revision (from HF download metadata, line 1 = commit)
    local_revs = set()
    # --- checksums
    lines = [l.split() for l in (man_dir / cov["checksums"]).read_text().splitlines() if l.strip()]
    paths = [p for _, p in lines]
    info = {p.path: p for p in api.get_paths_info(repo, paths, repo_type="dataset", revision=rev)}
    files = []
    for want, p in lines:
        hf = info[p]
        row = {"path": p, "manifest_sha256": want, "size": hf.size}
        if hf.lfs:
            row["hf_lfs_sha256"] = hf.lfs.sha256
        lp = ds / p
        if lp.exists():
            row["local_sha256"] = hashlib.sha256(lp.read_bytes()).hexdigest()
            meta = ds / ".cache/huggingface/download" / (p + ".metadata")
            if meta.exists():
                local_revs.add(meta.read_text().splitlines()[0])
        got = row.get("local_sha256") or row.get("hf_lfs_sha256")
        row["checked_by"] = "local bytes" if "local_sha256" in row else "HF LFS sha256 (metadata only)"
        row["match"] = got == want and all(row[k] == want for k in ("local_sha256", "hf_lfs_sha256") if k in row)
        files.append(row)
    r["files"] = files
    r["files_match"] = sum(f["match"] for f in files)
    r["files_total"] = len(files)
    r["local_copy_revisions"] = sorted(local_revs)

    # --- row ranges
    tab = pq.read_table(ds / "data/chunk-000/file-000.parquet",
                        columns=["index", "episode_index", "frame_index", "timestamp", "observation.state"])
    idx = tab["index"].to_numpy()
    epi = tab["episode_index"].to_numpy()
    fi = tab["frame_index"].to_numpy()
    meta = pq.read_table(ds / "meta/episodes/chunk-000/file-000.parquet").to_pandas().set_index("episode_index")
    fps = json.loads((ds / "meta/info.json").read_text())["fps"]
    sv = SV[SV_KEY[key]]["per_episode"]
    eps = []
    for e in cov["episodes"]:
        k, a, b = e["episode_index"], e["dataset_index_from"], e["dataset_index_to_exclusive"]
        sel = (idx >= a) & (idx < b)
        n_ep_rows = int((epi == k).sum())
        m = meta.loc[k]
        chk = {
            "episode_index": k,
            "rows_in_range": int(sel.sum()),
            "range_all_this_episode": bool((epi[sel] == k).all()),
            "episode_rows_total": n_ep_rows,
            "frames_manifest": e["frames"],
            "frame_index_0_to_n": bool((np.sort(fi[sel]) == np.arange(sel.sum())).all()),
            "meta_from_to": [int(m["dataset_from_index"]), int(m["dataset_to_index"])],
            "meta_length": int(m["length"]),
            "store_verify_frames": sv[k]["frames"],
        }
        st = np.stack(tab["observation.state"].to_numpy(zero_copy_only=False)[sel])
        vids = {}
        for cam in ("front", "wrist"):
            pre = f"videos/observation.images.{cam}/"
            f_expect = f"{pre}chunk-{int(m[pre + 'chunk_index']):03d}/file-{int(m[pre + 'file_index']):03d}.mp4"
            v = e["videos"][cam]
            vids[cam] = {
                "file_matches_meta": v["file"] == f_expect,
                "from_matches_meta": abs(v["from_seconds"] - float(m[pre + "from_timestamp"])) < 1e-6,
                "to_matches_meta": abs(v["to_seconds_exclusive"] - float(m[pre + "to_timestamp"])) < 1e-6,
                "duration_times_fps": round((v["to_seconds_exclusive"] - v["from_seconds"]) * fps, 6),
            }
        chk["videos"] = vids
        chk["state_finite"] = bool(np.isfinite(st).all())
        chk["ok"] = (chk["rows_in_range"] == e["frames"] == n_ep_rows == chk["meta_length"] == sv[k]["frames"]
                     and chk["range_all_this_episode"] and chk["frame_index_0_to_n"]
                     and chk["meta_from_to"] == [a, b]
                     and all(all(x for kk, x in vv.items() if kk != "duration_times_fps") and abs(vv["duration_times_fps"] - e["frames"]) < 1e-3
                             for vv in vids.values()))
        eps.append(chk)
    r["episodes"] = eps
    r["episodes_ok"] = sum(x["ok"] for x in eps)
    res["sources"][key] = r

res["files_match_total"] = sum(r["files_match"] for r in res["sources"].values())
res["files_total"] = sum(r["files_total"] for r in res["sources"].values())
res["episodes_ok_total"] = sum(r["episodes_ok"] for r in res["sources"].values())
out.write_text(json.dumps(res, indent=1))
for key, r in res["sources"].items():
    print(key, r["repo"].split("/")[1], r["revision"][:7], "| =sources.json", r["revision_equals_sources_json"],
          r["episodes_equal_sources_json"], "| main", r["hf_main"][:7], "| local", [x[:7] for x in r["local_copy_revisions"]])
    for f in r["files"]:
        print(f"  {'OK ' if f['match'] else 'BAD'} {f['checked_by']:30s} {f['path']}")
    for x in r["episodes"]:
        print(f"  ep {x['episode_index']:2d} rows {x['rows_in_range']} ep_rows {x['episode_rows_total']} manifest {x['frames_manifest']} "
              f"meta {x['meta_length']} {x['meta_from_to']} sv {x['store_verify_frames']} "
              f"vid {[ (c, all(v for k,v in d.items() if k!='duration_times_fps'), d['duration_times_fps']) for c,d in x['videos'].items()]} ok {x['ok']}")
print("files", res["files_match_total"], "/", res["files_total"], "episodes ok", res["episodes_ok_total"], "/ 12")
