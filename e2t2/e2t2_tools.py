"""E2t2 helpers for run_t2_train_eval.sh: fetch and verify sources, pre-merge checks, integrity check, HF uploads
with sha256 verification, model card, preregistration upload / check, and the final analysis.

Every subcommand exits non-zero on any mismatch; the shell script turns that into FAILED:<step>.
Needs huggingface_hub, numpy, pyarrow (and lerobot for `precheck --stats`); run with the .venv-sim python on the VM.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

ORG = "physical-ai26-toy-blocks"
EVIDENCE = f"{ORG}/toy-blocks-r42-reproduction-evidence"
EVAL_REPO = f"{ORG}/toy-blocks-ella-eval"
DATA_REPO = f"{ORG}/toy-blocks-r42data-plus-t2recovery16-20261219"
MODEL_REPO = f"{ORG}/toy-blocks-act-decoder2-r42data-t2recovery16-50k-20261219"
RUN = "E2t2-r42data-t2recovery16-50k-TE001-48"
# name -> (dataset repo, subfolder, episodes, frames, manifest from 03-training or None = generated here)
SOURCES = {
    "base62": (f"{ORG}/toy-blocks-merged-62-20261212", "", 62, 158750, "base62-expected.sha256"),
    "light24": (f"{ORG}/toy-blocks-lighting-supplement-24-20261217", "", 24, 61800, "light24-expected.sha256"),
    "t2trial": (f"{ORG}/toy-blocks-t2-recovery", "trial", 1, 2520, None),
    "t2part1": (f"{ORG}/toy-blocks-t2-recovery", "part1", 15, 37800, None),
}
R42_FRAMES, T2_FRAMES, CLIP_FRAMES = 221224, 40320, 674
CLIP_FILES = ("result.json", "expert.npz", "front.mp4", "wrist.mp4")
CKPT_STEPS = ("010000", "020000", "050000")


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


def hub_hash_ok(local: Path, info) -> bool:
    """Compare a local file with the Hub's record: sha256 for LFS files, git blob sha1 otherwise."""
    return sha256(local) == info.lfs.sha256 if info.lfs else blob_sha1(local) == info.blob_id


def api():
    from huggingface_hub import HfApi
    return HfApi()


# ------------------------------------------------------------------------------------------- fetch
def cmd_fetch(a) -> None:
    """Download the four sources (pinned revisions), the 03-training manifests and the R40 clips; verify all."""
    from huggingface_hub import hf_hub_download
    home, root = a.home, a.home.parent
    stage = root / "hf-stage"
    no_video = set(a.no_videos.split(",")) if a.no_videos else set()
    h = api()
    pins = {}
    for name, (repo, sub, *_rest) in SOURCES.items():
        rev = pins.setdefault(repo, h.dataset_info(repo).sha)
        prefix = f"{sub}/" if sub else ""
        files = [f for f in h.list_repo_files(repo, repo_type="dataset", revision=rev)
                 if f.startswith(prefix) and f[len(prefix):].split("/")[0] in ("meta", "data", "videos")]
        if name in no_video:
            files = [f for f in files if "/videos/" not in "/" + f]
        infos = {p.path: p for p in h.get_paths_info(repo, files, repo_type="dataset", revision=rev)}
        dest = stage / repo.split("/")[1]
        bad = []
        for f in files:
            p = Path(hf_hub_download(repo, f, repo_type="dataset", revision=rev, local_dir=dest))
            if not hub_hash_ok(p, infos[f]):
                bad.append(f)
        if bad:
            die(f"{name}: files differ from the Hub record: {bad[:5]}")
        link = home / "sources" / name
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to((dest / sub) if sub else dest, target_is_directory=True)
        # manifest: 03-training's for base62 / light24, generated (after the Hub check) for t2
        if SOURCES[name][4] is None:
            rel = sorted(f[len(prefix):] for f in files)
            (home / f"{name}-expected.sha256").write_text("".join(f"{sha256(link / r)}  {r}\n" for r in rel))
        n_vid = sum("/videos/" in "/" + f for f in files)
        print(f"  {name}: {repo}{'/' + sub if sub else ''} @ {rev[:10]}: {len(files)} files ({n_vid} videos), all match the Hub", flush=True)
    rev = h.dataset_info(EVIDENCE).sha
    for m in ("base62-expected.sha256", "light24-expected.sha256", "data_manifest.json"):
        p = Path(hf_hub_download(EVIDENCE, f"03-training/{m}", repo_type="dataset", revision=rev, local_dir=root / "evidence"))
        shutil.copy(p, home / (m if m.endswith(".sha256") else "r42_data_manifest.json"))
    man = json.loads(Path(hf_hub_download(EVIDENCE, "02-R40-placement/expert_manifest.json", repo_type="dataset",
                                          revision=rev, local_dir=root / "evidence")).read_text())
    clips = root / "green-placement-train" / "data"
    total = 0
    for c in man["clips"]:
        d = clips / c["name"] / "clip-00-green_block"
        d.mkdir(parents=True, exist_ok=True)
        for f in CLIP_FILES:
            p = Path(hf_hub_download(EVIDENCE, f"02-R40-placement/{c['name']}/clip-00-green_block/{f}", repo_type="dataset",
                                     revision=rev, local_dir=root / "evidence"))
            if sha256(p) != c["sha256"][f]:
                die(f"R40 {c['name']}/{f}: sha256 differs from expert_manifest.json")
            shutil.copy(p, d / f)
        total += c["frames"]
    if total != CLIP_FRAMES:
        die(f"R40 clips: {total} frames, expected {CLIP_FRAMES}")
    (home / "r40_expert_manifest.json").write_text(json.dumps(man, indent=2))
    json.dump({"sources": {k: v for k, v in pins.items()}, "evidence": rev}, open(home / "source_revisions.json", "w"), indent=2)
    print(f"  03-training manifests and R40 clips ({len(man['clips'])} clips, {total} frames, sha256 = expert_manifest.json) ready", flush=True)


# ------------------------------------------------------------------------------------------- precheck
def first_rows(src: Path, cols: list[str]):
    import pyarrow.parquet as pq
    t = pq.read_table(src / "data", columns=["episode_index", "frame_index", *cols]).to_pandas()
    return t, t.sort_values(["episode_index", "frame_index"]).groupby("episode_index").first()


def cmd_precheck(a) -> None:
    """Checks that need only meta/ and data/: counts, features, manifests, t2 gripper start, normalization preview."""
    import numpy as np
    home = a.home
    h = api() if a.hub_for_missing else None
    infos, ok = {}, True
    for name, (repo, sub, eps, frames, _m) in SOURCES.items():
        src = home / "sources" / name
        info = json.loads((src / "meta/info.json").read_text())
        infos[name] = info
        t, _ = first_rows(src, [])
        good = (info["total_episodes"], info["total_frames"], t["episode_index"].nunique(), len(t)) == (eps, frames, eps, frames)
        ok &= good
        print(f"  {name}: {info['total_episodes']} episodes, {info['total_frames']} frames (parquet {len(t)}), expected {eps} / {frames}: {'ok' if good else 'MISMATCH'}")
        # manifest: every listed file; local sha256 when present, else (DRY_RUN without videos) the Hub's LFS sha256
        lines = [l.split(maxsplit=1) for l in (home / f"{name}-expected.sha256").read_text().splitlines()]
        missing = [p for _, p in lines if not (src / p).exists()]
        hub = {}
        if missing:
            if not h:
                die(f"{name}: {len(missing)} manifest files missing locally")
            hub = {p.path: p for p in h.get_paths_info(repo, [f"{sub}/{m}" if sub else m for m in missing], repo_type="dataset")}
        bad = []
        for s, p in lines:
            if (src / p).exists():
                bad += [p] if sha256(src / p) != s else []
            else:
                i = hub.get(f"{sub}/{p}" if sub else p)
                bad += [p] if not (i and i.lfs and i.lfs.sha256 == s) else []
        ok &= not bad
        print(f"    manifest {name}-expected.sha256: {len(lines)} files ({len(missing)} checked on the Hub), mismatches {bad or 'none'}")
    feats = {k: v["features"] == infos["base62"]["features"] for k, v in infos.items()}
    ok &= all(feats.values())
    print(f"  features identical to merged-62 (incl. video info): {feats}")
    normal = sum(v[3] for v in SOURCES.values())
    total = normal + CLIP_FRAMES
    ok &= total == R42_FRAMES + T2_FRAMES
    print(f"  frames: full demos {normal} + R40 clips {CLIP_FRAMES} = {total}; expected {R42_FRAMES} + {T2_FRAMES} = {R42_FRAMES + T2_FRAMES}: {'ok' if total == R42_FRAMES + T2_FRAMES else 'MISMATCH'}")
    # t2 starts with the fingers shut and the first action = open; nothing in the training path may drop it
    for name in ("t2trial", "t2part1"):
        _, f = first_rows(home / "sources" / name, ["observation.state", "action"])
        w = [float(s[7] + s[8]) * 1000 for s in f["observation.state"]]
        g = sorted({float(x[7]) for x in f["action"]})
        good = all(x < 5 for x in w) and g == [1.0]
        ok &= good
        print(f"  {name}: first-frame finger opening {min(w):.1f}-{max(w):.1f} mm, first gripper action {g}: {'ok (starts shut)' if good else 'UNEXPECTED'}")
    scripts = [home / s for s in ("train_r42_t2.py", "resume_r42_t2_10k_to50k.py", "prepare_r42_t2.py")]
    hits = [f"{s.name}:{n}" for s in scripts for n, l in enumerate(s.read_text().splitlines(), 1)
            if any(w in l.lower() for w in ("gripper", "staged", "filter", "[1,-1", "[1, -1"))]
    keeps = all("assert not hasattr(cfg.policy,'drop_n_last_frames')" in s.read_text() for s in scripts[:2])
    print(f"  gripper-order / filtering code in the training path: {hits or 'none'}; drop_n_last_frames asserted absent: {keeps}"
          " (lerobot_train loads every frame of every episode)")
    ok &= keeps
    ok &= not hits
    if a.stats:
        from lerobot.datasets.compute_stats import aggregate_stats
        from lerobot.datasets.utils import load_stats
        st = {k: load_stats(home / "sources" / k) for k in SOURCES}
        r42 = aggregate_stats([st["base62"], st["light24"]])
        new = aggregate_stats(list(st.values()))
        for key, idx, label in (("observation.state", [7, 8], "finger joints"), ("action", [7], "gripper action")):
            print(f"  normalization {key} {label}: R42 mean {np.round(r42[key]['mean'][idx], 4).tolist()} std {np.round(r42[key]['std'][idx], 4).tolist()}"
                  f" -> with t2 mean {np.round(new[key]['mean'][idx], 4).tolist()} std {np.round(new[key]['std'][idx], 4).tolist()}")
    if not ok:
        die("precheck failed (see MISMATCH / UNEXPECTED above)")
    print("PRECHECK_OK")


# ------------------------------------------------------------------------------------------- integrity
def cmd_integrity(a) -> None:
    import numpy as np
    import pyarrow.parquet as pq
    d = a.dataset
    info = json.loads((d / "meta/info.json").read_text())
    t = pq.read_table(d / "data").to_pandas().sort_values(["episode_index", "frame_index"])
    eps = json.loads((a.home / "sources/base62/meta/info.json").read_text())["features"]
    g = t.groupby("episode_index")["frame_index"]
    checks = {
        "episodes": (info["total_episodes"], t["episode_index"].nunique(), a.episodes),
        "frames": (info["total_frames"], len(t), a.frames),
        "index 0..N-1": bool((np.sort(t["index"].to_numpy()) == np.arange(len(t))).all()),
        "frame_index contiguous": bool(((g.transform("min") == 0) & (g.transform("max") == g.transform("size") - 1)).all()),
        "timestamp = frame_index / fps": float(np.abs(t["timestamp"] - t["frame_index"] / info["fps"]).max()) < 1e-4,
        "finite action / state / factors": all(np.isfinite(np.stack(t[c].values)).all() for c in t.columns
                                               if c in ("action", "observation.state") or c.startswith(("object_position.", "lighting."))),
        "features = merged-62": info["features"] == eps,
    }
    ok = checks["episodes"][0] == checks["episodes"][1] == checks["episodes"][2] and checks["frames"][0] == checks["frames"][1] == checks["frames"][2] \
        and all(v for k, v in checks.items() if isinstance(v, bool))
    for k, v in checks.items():
        print(f"  {k}: {v}")
    if a.clips:
        print(f"  + R40 clips {CLIP_FRAMES} frames = {a.frames + CLIP_FRAMES} training frames")
    if not ok:
        die("integrity check failed")
    print("INTEGRITY_OK")


# ------------------------------------------------------------------------------------------- uploads
def ensure_private(repo: str, repo_type: str) -> None:
    h = api()
    h.create_repo(repo, repo_type=repo_type, private=True, exist_ok=True)
    info = h.dataset_info(repo) if repo_type == "dataset" else h.model_info(repo)
    if not info.private:
        die(f"{repo} exists and is not private; not uploading")


def verify_upload(repo: str, repo_type: str, pairs: list[tuple[Path, str]]) -> None:
    h = api()
    infos = {}
    paths = [p for _, p in pairs]
    for i in range(0, len(paths), 200):
        infos.update({p.path: p for p in h.get_paths_info(repo, paths[i:i + 200], repo_type=repo_type)})
    bad = [p for local, p in pairs if p not in infos or not hub_hash_ok(local, infos[p])]
    print(f"  verified {len(pairs) - len(bad)}/{len(pairs)} files on {repo} (sha256 for LFS, git blob id otherwise); bad: {bad[:5]}")
    if bad:
        die("uploaded files differ from the local files")


def dataset_card(manifest: dict, revisions: dict) -> str:
    return f"""---
tags: [lerobot, robotics, simulation]
---
# R42 training data + t2 recovery 16 (E2t2)

Private. The data of R42 (`{EVIDENCE}`, `03-training`) plus the 16 empty-close recovery demonstrations of
`{ORG}/toy-blocks-t2-recovery` (`trial/` 1 + `part1/` 15). Merged exactly as R42's `prepare_r42.py`:
full demonstrations with LeRobot `aggregate_datasets` (normalization recomputed over all full demonstrations),
the three R40 placement clips kept as separate verified fragments (`expert_clips/`, loaded by the training wrapper).

| part | episodes | frames |
| --- | ---: | ---: |
| merged-62 (`base62`) | 62 | 158,750 |
| lighting-supplement-24 (`light24`) | 24 | 61,800 |
| t2 recovery trial | 1 | 2,520 |
| t2 recovery part1 | 15 | 37,800 |
| **LeRobot dataset (this repo)** | **{manifest['total_normal_episodes']}** | **{manifest['total_normal_frames']:,}** |
| R40 clips (`expert_clips/`) | 3 clips | 674 |
| **training total** | | **{manifest['total_normal_frames'] + CLIP_FRAMES:,}** (= 221,224 + 40,320) |

t2 episodes start with the fingers shut after an unrecorded empty close (first-frame opening
{', '.join(f'{w:.1f}' for w in manifest['t2_first_frame_opening_mm'])} mm); they are kept, nothing filters them.
Source revisions: `{json.dumps(revisions)}`. `data_manifest.json`: per-source audit.
"""


def cmd_upload_dataset(a) -> None:
    from huggingface_hub import CommitOperationAdd
    home, d = a.home, a.dataset
    manifest = json.loads((home / "data_manifest.json").read_text())
    revisions = json.loads((home / "source_revisions.json").read_text())
    (d / "README.md").write_text(dataset_card(manifest, revisions))
    pairs = [(p, p.relative_to(d).as_posix()) for p in sorted(d.rglob("*")) if p.is_file() and ".cache" not in p.parts]
    pairs.append((home / "data_manifest.json", "data_manifest.json"))
    pairs.append((home / "r40_expert_manifest.json", "expert_clips/expert_manifest.json"))
    clips = home.parent / "green-placement-train" / "data"
    pairs += [(p, f"expert_clips/{p.relative_to(clips).as_posix()}") for p in sorted(clips.rglob("*")) if p.is_file()]
    if a.dry:
        print(f"  [DRY_RUN] would create private {DATA_REPO} and upload {len(pairs)} files "
              f"({sum(p.stat().st_size for p, _ in pairs) / 1e9:.2f} GB), then verify every sha256")
        return
    ensure_private(DATA_REPO, "dataset")
    h = api()
    h.upload_folder(repo_id=DATA_REPO, repo_type="dataset", folder_path=d, ignore_patterns=[".cache/**"],
                    commit_message="E2t2: R42 data + t2 recovery 16 (LeRobot dataset)")
    extra = [CommitOperationAdd(path_in_repo=r, path_or_fileobj=str(p)) for p, r in pairs if r.startswith("expert_clips/") or r == "data_manifest.json"]
    h.create_commit(DATA_REPO, extra, repo_type="dataset", commit_message="E2t2: data manifest and R40 expert clips")
    verify_upload(DATA_REPO, "dataset", pairs)


def model_card(home: Path) -> str:
    m = json.loads((home / "data_manifest.json").read_text())
    return f"""---
library_name: lerobot
tags: [robotics, act, isaac-sim]
---
# E2t2: ACT decoder 2, R42 data + t2 recovery 16, 50K

Private. **Same training setup as R42** (`{EVIDENCE}`, `03-training`: `run_r42.sh` 10K from scratch, then
`run_extend_50k.sh` resuming AdamW and RNG state from 10K to 50K). Every hyperparameter is unchanged:
2 decoder / 4 encoder / 4 VAE-encoder layers, dim 512, 8 heads, feedforward 3200, chunk 120, n_action_steps 30
(training), KL 10, AdamW lr 1e-4, backbone lr 1e-5, weight decay 1e-4, grad clip 10, ResNet18 IMAGENET1K_V1,
batch 16, seed 42, 4 workers, pyav, no image transforms, no scheduler.

**The only difference: the training data has the 16 t2 empty-close recovery demonstrations added**
(`{ORG}/toy-blocks-t2-recovery`, trial 1 + part1 15), merged like R42's full demonstrations:
{m['total_normal_episodes']} full demonstrations ({m['total_normal_frames']:,} frames) + the same 3 R40 clips (674) = {m['total_normal_frames'] + CLIP_FRAMES:,} frames.
Data: `{DATA_REPO}`. As a consequence of adding data, normalization statistics are computed over 102 instead of 86 demonstrations.

Checkpoints: `checkpoints/010000`, `checkpoints/020000`, `checkpoints/050000` (each `pretrained_model/` +
`training_state/`); the repository root holds the 50K `pretrained_model` for inference. `SHA256SUMS` lists every file.
Evaluation (TE 0.01, one action per step): `{EVAL_REPO}`, `{RUN}` and `E2t2/`.
"""


def cmd_upload_checkpoints(a) -> None:
    from huggingface_hub import CommitOperationAdd
    ck, home = a.checkpoints, a.home
    pairs = []
    for s in CKPT_STEPS:
        base = ck / s
        for p in sorted(base.rglob("*")):
            if p.is_file():
                pairs.append((p, f"checkpoints/{s}/{p.relative_to(base).as_posix()}"))
    final = ck / CKPT_STEPS[-1] / "pretrained_model"
    pairs += [(p, p.name) for p in sorted(final.iterdir()) if p.is_file()]
    missing = [s for s in CKPT_STEPS if not (ck / s / "pretrained_model/model.safetensors").is_file()]
    if missing:
        die(f"checkpoints missing: {missing}")
    sums = home / "SHA256SUMS.checkpoints"
    sums.write_text("".join(f"{sha256(p)}  {r}\n" for p, r in pairs))
    card = home / "MODEL_CARD.md"
    card.write_text(model_card(home))
    pairs += [(sums, "SHA256SUMS"), (card, "README.md")]
    if a.dry:
        print(f"  [DRY_RUN] would create private {MODEL_REPO} and upload {len(pairs)} files "
              f"({sum(p.stat().st_size for p, _ in pairs) / 1e9:.2f} GB), then verify every sha256")
        print("  [DRY_RUN] model card:\n" + "\n".join("    " + l for l in card.read_text().splitlines()))
        return
    ensure_private(MODEL_REPO, "model")
    ops = [CommitOperationAdd(path_in_repo=r, path_or_fileobj=str(p)) for p, r in pairs]
    api().create_commit(MODEL_REPO, ops, repo_type="model", commit_message="E2t2 checkpoints 10K, 20K, 50K")
    verify_upload(MODEL_REPO, "model", pairs)


STARTS_HF = "E2t2/r42_reference_starts.json"


def read_starts(path: Path) -> bytes:
    """Bytes of r42_reference_starts.json; stop with a clear message if the file is missing."""
    if not path.is_file():
        die(f"{path} not found. r42_reference_starts.json is not included in the GitHub repository; "
            f"download {STARTS_HF} from the private HF dataset {EVAL_REPO} "
            f"(commit 81a118be2031782749ebde3f8a0b29ee901607e4) and pass its path with --starts.")
    return path.read_bytes()


def cmd_prereg(a) -> None:
    """Upload E2t2/PREREGISTRATION.md (+ reference starts) if absent; if present it must be byte-identical."""
    read_starts(a.starts)
    from huggingface_hub import hf_hub_download
    h = api()
    files = set(h.list_repo_files(EVAL_REPO, repo_type="dataset"))
    for local, remote in ((a.prereg, "E2t2/PREREGISTRATION.md"), (a.starts, "E2t2/r42_reference_starts.json")):
        if remote in files:
            got = Path(hf_hub_download(EVAL_REPO, remote, repo_type="dataset", force_download=True, local_dir=a.tmp)).read_bytes()
            if got != local.read_bytes():
                die(f"{remote} on HF differs from {local}; the preregistration must not change")
            print(f"  {remote}: already on HF, identical (sha256 {sha256(local)[:12]})")
        elif a.check_only or a.dry:
            if a.check_only:
                die(f"{remote} is not on HF; it must be uploaded before the evaluation")
            print(f"  [DRY_RUN] would upload {local} -> {EVAL_REPO}/{remote} (sha256 {sha256(local)[:12]})")
        else:
            h.upload_file(path_or_fileobj=str(local), path_in_repo=remote, repo_id=EVAL_REPO, repo_type="dataset",
                          commit_message=f"E2t2 preregistration: {Path(remote).name} (before training and evaluation)")
            print(f"  uploaded {remote} (sha256 {sha256(local)[:12]})")


# ------------------------------------------------------------------------------------------- analysis
B3 = ("green_block", "blue_block", "red_block")


def load_runs(path: Path) -> list[dict]:
    out = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r.get("type") == "episode" or (r.get("type") is None and "status" in r):
            f = r["factors"]
            out.append({"episode": r["episode"], "status": r["status"], "pos": {b: f["object_position"][b] for b in B3},
                        "light": f["lighting"]["rect_light"]})
    return out


def same_start(x: dict, y: dict) -> bool:
    return max(abs(x["pos"][b][i] - y["pos"][b][i]) for b in B3 for i in range(3)) * 1000 <= 0.1 and \
        max(abs(x["light"][i] - y["light"][i]) for i in range(2)) <= 1.0


def match(ref: list[dict], new: list[dict]) -> dict[int, dict]:
    out = {}
    for r in ref:
        m = [n for n in new if same_start(r, n)]
        if len(m) > 1:
            die(f"reference start {r['r42_episode']}: {len(m)} candidates")
        if m:
            out[r["r42_episode"]] = m[0]
    if len({id(v) for v in out.values()}) != len(out):
        die("matching is not one-to-one")
    return out


def recovery(diag: Path, ep: dict) -> dict:
    """Secondary metric: first close empty (settled_w_m < 0.005) and green lifted > 2 cm after it."""
    nn = ep["episode"] + 1
    bp = diag / f"episode-{nn:02d}" / "block-positions.json"
    ev_csv = diag / "gripper" / "gripper_events.csv"
    if not bp.is_file() or not ev_csv.is_file():
        return {"available": False}
    s = json.loads(bp.read_text())["samples"]
    world = {b: (3.0 - s[0]["box_frame_m"][b][1], 0.8000001907348633 + s[0]["box_frame_m"][b][0]) for b in B3}
    if max(abs(world[b][i] - ep["pos"][b][i]) for b in B3 for i in (0, 1)) > 1e-3:
        die(f"diag episode-{nn:02d} does not match rollout episode {ep['episode']}")
    ev = [r for r in csv.DictReader(open(ev_csv)) if r["episode"] == f"episode-{nn:02d}"]
    if not ev:
        return {"available": True, "first_close_w_mm": None, "first_close_empty": False, "green_lifted_after": False, "recovery": False}
    w = ev[0]["settled_w_m"]
    w = float(w) if w not in ("", "nan") else float("nan")
    empty = w == w and w < 0.005
    t0 = float(ev[0]["t_close"])
    z0 = s[0]["box_frame_m"]["green_block"][2]
    lifted = any(x["box_frame_m"]["green_block"][2] - z0 > 0.02 for x in s if x["sim_seconds"] > t0)
    return {"available": True, "first_close_w_mm": None if w != w else round(w * 1000, 1), "first_close_t_s": t0,
            "first_close_empty": empty, "green_lifted_after": lifted, "recovery": bool(empty and lifted)}


def cmd_analyze(a) -> None:
    refs = json.loads(read_starts(a.starts))
    new, cloud, ella = load_runs(a.new), load_runs(a.cloud), load_runs(a.ella)
    if len(new) != 48:
        die(f"{a.new}: {len(new)} episodes, expected 48")
    for e in new:
        e.update(recovery(a.diag, e))
    for e in cloud + ella:
        e["r42_episode"] = e["episode"]
    rows = {}
    for group in ("both_failed", "both_succeeded"):
        ref = [{"r42_episode": r["r42_episode"], "pos": {b: r[b] for b in B3}, "light": r["rect_light"]} for r in refs[group]]
        m_new, m_cloud, m_ella = match(ref, new), match(ref, cloud), match(ref, ella)
        rows[group] = [{"r42_episode": r["r42_episode"], "cloud": m_cloud.get(r["r42_episode"], {}).get("status"),
                        "ella": m_ella.get(r["r42_episode"], {}).get("status"), "new": m_new.get(r["r42_episode"])} for r in ref]
    bf = [r for r in rows["both_failed"] if r["new"]]
    bs = [r for r in rows["both_succeeded"] if r["new"]]
    primary = sum(r["new"]["status"] == "succeeded" for r in bf)
    safety = sum(r["new"]["status"] == "succeeded" for r in bs)
    sec_ok = all(e["available"] for e in new)
    secondary = sum(e.get("recovery", False) for e in new) if sec_ok else None
    # preregistered rules
    if len(bf) < 5 or secondary is None:
        verdict = "insufficient evidence"
        why = "fewer than 5 of the 7 reference starts were paired" if len(bf) < 5 else "the secondary metric cannot be computed (gripper csv or block-positions missing)"
    elif primary >= 3 and secondary >= 1:
        verdict, why = "supports that recovery demos help", f"primary {primary} ≥ 3 and recovery episodes {secondary} ≥ 1"
    elif primary <= 1 and secondary == 0:
        verdict, why = "does not support", f"primary {primary} ≤ 1 and recovery episodes 0"
    else:
        verdict, why = "insufficient evidence", f"primary {primary}, recovery episodes {secondary}: meets neither the \"supports\" nor the \"does not support\" condition"
    side = (len(bs) - safety) > 5 if len(bs) < 35 else safety < 30
    result = {"run": RUN, "matched_both_failed": len(bf), "matched_both_succeeded": len(bs), "primary": primary,
              "secondary": secondary, "safety": safety, "verdict": verdict, "verdict_reason": why, "side_effect": side,
              "new_successes": sum(e["status"] == "succeeded" for e in new), "rows": rows, "episodes": new}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "e2t2_result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str) + "\n")
    (a.out / "README.md").write_text(readme(result, a))
    print(f"  E2t2: {result['new_successes']}/48; primary {primary}/{len(bf)}; recovery episodes {secondary}; safety {safety}/{len(bs)}")
    print(f"  VERDICT {verdict} ({why}); side effect: {'yes' if side else 'no'}")


def readme(r: dict, a) -> str:
    vid = f"eval-videos/{RUN}-diag/episode-{{:02d}}/"
    st = {"succeeded": "succeeded", "failed": "failed", None: "—"}
    lines = [
        "# 11 · E2t2: evaluation of retraining with the t2 missed-grasp recovery demos (R42 setup)",
        "", "## Purpose",
        "Using Cloud's R42 training setup (not a single parameter changed), add only the 16 t2 missed-grasp recovery demos to the "
        "training data, train from scratch to 50K, and see whether the 7 starts that failed in both R42 runs improve.",
        "", "## Date, status",
        f"- Evaluation: `{RUN}` (auto-generated by `e2t2/e2t2_tools.py analyze`, awaiting human review)",
        "- The interpretation rules were written and uploaded before training and evaluation: `E2t2/PREREGISTRATION.md`",
        "", "## Inputs",
        f"- Model: `{MODEL_REPO}` (50K); training data: `{DATA_REPO}`",
        f"- New evaluation: `{RUN}.jsonl`, `{RUN}-diag/` (block-positions, gripper csv); videos in `eval-videos/{RUN}-diag/`",
        "- R42 reference: Cloud `01-public48/50K-seed42.jsonl` (40/48), Ella `E2d-cloud-decoder2-50k-TE001-48.jsonl` (39/48)",
        "", "## Results",
        f"- New model overall: {r['new_successes']}/48",
        f"- **Primary metric** (starts that failed in both R42 runs): **{r['primary']}/{r['matched_both_failed']}** (0/7 in both R42 runs)",
        f"- **Secondary metric** (episodes whose first close was empty and in which the green bridge was lifted afterwards): **{r['secondary'] if r['secondary'] is not None else 'cannot be computed'}**",
        f"- **Safety metric** (starts that succeeded in both R42 runs): **{r['safety']}/{r['matched_both_succeeded']}**",
        "", "## Interpretation (per the preregistration)",
        f"- **{r['verdict']}**: {r['verdict_reason']}",
        f"- Side effect: {'**yes** (the safety metric is below the threshold)' if r['side_effect'] else 'none (the safety metric is not below the threshold)'}",
        "", "### The 7 starts that failed in both runs",
        "| R42 episode | Cloud | Ella | new model | new episode | first-close opening (mm) | first close empty | green bridge lifted afterwards | video |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in r["rows"]["both_failed"]:
        n = row["new"]
        if n:
            lines.append(f"| {row['r42_episode']} | {st[row['cloud']]} | {st[row['ella']]} | {st[n['status']]} | {n['episode']} | "
                         f"{n.get('first_close_w_mm')} | {'yes' if n.get('first_close_empty') else 'no'} | {'yes' if n.get('green_lifted_after') else 'no'} | `{vid.format(n['episode'] + 1)}` |")
        else:
            lines.append(f"| {row['r42_episode']} | {st[row['cloud']]} | {st[row['ella']]} | not paired | — | — | — | — | — |")
    lost = [row for row in r["rows"]["both_succeeded"] if row["new"] and row["new"]["status"] != "succeeded"]
    lines += ["", "### The 35 starts that succeeded in both runs",
              f"- New model succeeded {r['safety']}/{r['matched_both_succeeded']}; failed starts: "
              + ("none" if not lost else ", ".join(f"R42 {x['r42_episode']} (new episode {x['new']['episode']}, `{vid.format(x['new']['episode'] + 1)}`)" for x in lost))]
    rec = [e for e in r["episodes"] if e.get("recovery")]
    lines += ["", "### Recovery episodes (first close empty, green bridge lifted afterwards)",
              "- " + ("none" if not rec else ", ".join(f"episode {e['episode']} ({st[e['status']]}, opening {e['first_close_w_mm']} mm, `{vid.format(e['episode'] + 1)}`)" for e in rec))]
    lines += ["", "## Limitations",
              "- Only one training seed and one evaluation; the 7 starts are a very small sample.",
              "- The opening is an estimate from wrist video (`gripper_wrist.py`); \"lifted\" only checks whether the green bridge rose 2 cm.",
              "- The normalisation statistics are recomputed over 102 episodes (R42: 86), an unavoidable consequence of adding data.",
              "- The \"went into the box\" judgement of `stage_breakdown.py` is not used.",
              "", "## Related",
              "- `results/2026-12-19_failure-data-gap/`: the source of the 7 starts and of the interpretation \"the gap is in behaviour after a missed grasp\"",
              "- `results/2026-12-19_store-verify/`: verification of the t2 data"]
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("fetch"); s.add_argument("--home", type=Path, required=True); s.add_argument("--no-videos", default="")
    s.set_defaults(f=cmd_fetch)
    s = sub.add_parser("precheck"); s.add_argument("--home", type=Path, required=True); s.add_argument("--hub-for-missing", action="store_true")
    s.add_argument("--stats", action="store_true"); s.set_defaults(f=cmd_precheck)
    s = sub.add_parser("integrity"); s.add_argument("--home", type=Path, required=True); s.add_argument("--dataset", type=Path, required=True)
    s.add_argument("--episodes", type=int, required=True); s.add_argument("--frames", type=int, required=True); s.add_argument("--clips", action="store_true")
    s.set_defaults(f=cmd_integrity)
    s = sub.add_parser("upload-dataset"); s.add_argument("--home", type=Path, required=True); s.add_argument("--dataset", type=Path, required=True)
    s.add_argument("--dry", action="store_true"); s.set_defaults(f=cmd_upload_dataset)
    s = sub.add_parser("upload-checkpoints"); s.add_argument("--home", type=Path, required=True); s.add_argument("--checkpoints", type=Path, required=True)
    s.add_argument("--dry", action="store_true"); s.set_defaults(f=cmd_upload_checkpoints)
    s = sub.add_parser("prereg"); s.add_argument("--prereg", type=Path, required=True); s.add_argument("--starts", type=Path, required=True)
    s.add_argument("--tmp", type=Path, required=True); s.add_argument("--check-only", action="store_true"); s.add_argument("--dry", action="store_true")
    s.set_defaults(f=cmd_prereg)
    s = sub.add_parser("analyze")
    for k in ("new", "diag", "cloud", "ella", "starts", "out"):
        s.add_argument(f"--{k}", type=Path, required=True)
    s.set_defaults(f=cmd_analyze)
    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
