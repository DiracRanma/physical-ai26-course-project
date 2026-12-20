"""First failing stage per rollout episode, from rollout_four_recorded.py diagnostics.

Reads every <dir>/episode-NN/block-positions.json written by
`scripts/rollout_four_recorded.py --toy_blocks_diagnostics_dir <dir>` (Cloud's branch) and assigns each
episode the first of these stages that did not happen:

    green lifted -> green in box -> blue lifted -> blue in box -> red lifted -> red in box  (all six: success)

Rules (same as the earlier demo-quality / failure analysis):
  lifted   the block rose more than LIFT_M (2 cm) above its first sample at any time; a block that ends in
           the box also counts as lifted (samples are every 0.25 s, so a lift is never missed in practice)
  in box   the last sample before reset ("final_pre_reset") lies inside the success ranges of
           eval/toy_blocks_collection_eval.py, in the storage box frame (block-positions.json uses that frame).
           z gets Z_TOL (1 cm) of headroom: the last sample is taken one step before the success check, when a
           dropped block can still be a few mm above the 0.11 m limit.

The stage order is the scripted order (green, blue, red). A policy that lifts blue before green still fails
at "green lifted"; the per-episode CSV shows which blocks were lifted, so out-of-order runs are visible.

Usage:
  python e2/stage_breakdown.py outputs/e1e-diag [more dirs ...]
         [--jsonl outputs/rollout/E1e-lighting86-TE-48.jsonl ...]   # one per dir, adds the green dy row
         [--csv per_episode.csv] [--md summary.md]
Only the standard library is needed.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

LIFT_M = 0.02
Z_TOL = 0.01
BOX_RANGE = {"x": (-0.1425, 0.1332), "y": (-0.0959, 0.0932), "z": (0.0, 0.11)}  # eval file, box frame
BLOCKS = ("green_block", "blue_block", "red_block")
STAGES = [f"{b.split('_')[0]} {s}" for b in BLOCKS for s in ("not lifted", "not in box")]
GREEN_CENTER_Y = 0.82
ROWS = (("low", -30, -10), ("mid", -10, 10), ("high", 10, 30))


def in_box(p):
    (x0, x1), (y0, y1), (z0, z1) = BOX_RANGE["x"], BOX_RANGE["y"], BOX_RANGE["z"]
    return x0 <= p[0] <= x1 and y0 <= p[1] <= y1 and z0 - Z_TOL <= p[2] <= z1 + Z_TOL


def green_row(dy_mm):
    """Same bins as factor_success.py / the EVAL_SUMMARY eval tables: a value on an edge goes to the lower row,
    i.e. low [-30,-10], mid (-10,10], high (10,30]. Eval positions are continuous, so edge ties are rare."""
    if -30 <= dy_mm <= -10:
        return "low"
    for name, lo, hi in ROWS[1:]:
        if lo < dy_mm <= hi:
            return name
    return "outside"


def episode_row(path):
    rec = json.loads(path.read_text())
    samples = rec["samples"]
    final = rec["final_pre_reset"]["box_frame_m"]
    row = {"episode": path.parent.name, "status": rec["status"], "seconds": rec["final_pre_reset"]["sim_seconds"]}
    first_fail = None
    for b in BLOCKS:
        z0 = samples[0]["box_frame_m"][b][2] if samples else final[b][2]
        rise = max([s["box_frame_m"][b][2] for s in samples] + [final[b][2]]) - z0
        boxed = in_box(final[b])
        lifted = rise > LIFT_M or boxed
        k = b.split("_")[0]
        row[f"{k}_rise_mm"] = round(rise * 1000, 1)
        row[f"{k}_lifted"] = int(lifted)
        row[f"{k}_in_box"] = int(boxed)
        if first_fail is None and not lifted:
            first_fail = f"{k} not lifted"
        elif first_fail is None and not boxed:
            first_fail = f"{k} not in box"
    row["first_fail"] = first_fail or "success"
    row["consistent"] = int((row["first_fail"] == "success") == (rec["status"] == "succeeded"))
    return row


def load_jsonl(path):
    """episode index -> green dy (mm) from a rollout per-episode JSONL."""
    out = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if r.get("type") == "episode":
            g = r["factors"]["object_position"]["green_block"]
            out[r["episode"]] = round((g[1] - GREEN_CENTER_Y) * 1000, 1)
    return out


def table(title, groups, rows):
    """Markdown table: one row per stage, one column per group (plus total when >1 group)."""
    cols = list(groups) + (["total"] if len(groups) > 1 else [])
    sel = {g: [r for r in rows if r["group"] == g] for g in groups}
    sel["total"] = rows
    lines = [f"### {title}", "", "| first failing stage | " + " | ".join(cols) + " |",
             "| --- | " + " | ".join("---:" for _ in cols) + " |"]
    for stage in STAGES + ["success"]:
        cells = []
        for c in cols:
            n, k = len(sel[c]), sum(r["first_fail"] == stage for r in sel[c])
            cells.append(f"{k}/{n} ({100 * k / n:.0f}%)" if n else "-")
        lines.append(f"| {stage} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dirs", nargs="+", type=Path, help="diagnostics directories (each holds episode-NN/)")
    ap.add_argument("--jsonl", nargs="*", default=[], help="rollout JSONL per directory, same order")
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--md", type=Path)
    a = ap.parse_args()
    if a.jsonl and len(a.jsonl) != len(a.dirs):
        sys.exit("--jsonl needs one file per directory")

    rows = []
    for i, d in enumerate(a.dirs):
        files = sorted(d.glob("episode-*/block-positions.json"))
        if not files:
            sys.exit(f"no episode-*/block-positions.json under {d}")
        dy = load_jsonl(a.jsonl[i]) if a.jsonl else {}
        for f in files:
            r = {"group": d.name, **episode_row(f)}
            ep = int(f.parent.name.split("-")[1]) - 1   # episode-01 is episode index 0
            if dy:
                r["green_dy_mm"] = dy.get(ep)
                r["green_row"] = green_row(r["green_dy_mm"]) if r["green_dy_mm"] is not None else "unknown"
            rows.append(r)

    groups = list(dict.fromkeys(r["group"] for r in rows))
    out = [f"# First failing stage ({len(rows)} episodes)", "",
           f"Rules: lifted = rose > {LIFT_M * 100:.0f} cm (or ended in the box); in box = final sample inside the eval "
           f"success ranges (box frame, z + {Z_TOL * 100:.0f} cm headroom). Stage order green, blue, red.", "",
           table("By run", groups, rows)]
    if a.jsonl:
        by_row = [{**r, "group": r["green_row"]} for r in rows]
        out.append(table("By green dy row (all runs)", [n for n, _, _ in ROWS if any(r["group"] == n for r in by_row)]
                         + (["outside"] if any(r["group"] == "outside" for r in by_row) else []), by_row))
    lifted_any = sum(any(r[f"{b.split('_')[0]}_lifted"] for b in BLOCKS) for r in rows)
    out_of_order = [r for r in rows if r["first_fail"] == "green not lifted" and (r["blue_lifted"] or r["red_lifted"])]
    out.append(f"- Episodes where any block was lifted: {lifted_any}/{len(rows)}")
    out.append(f"- \"green not lifted\" but blue or red lifted (out of order): {len(out_of_order)}"
               + (f" ({', '.join(r['group'] + '/' + r['episode'] for r in out_of_order[:10])})" if out_of_order else ""))
    bad = [r for r in rows if not r["consistent"]]
    out.append(f"- Stage result disagrees with the rollout status: {len(bad)}"
               + (f" ({', '.join(r['group'] + '/' + r['episode'] + ':' + r['status'] for r in bad[:10])})" if bad else ""))
    text = "\n".join(out) + "\n"
    print(text)
    if a.md:
        a.md.write_text(text)
    if a.csv:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with a.csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
