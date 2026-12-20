"""Success rate vs. start factors (block position, lighting) for rollout logs.

Usage:
  uv run python scripts/analysis/factor_success.py outputs/rollout/ella-eval/E1b-A10k-TE-48.jsonl \
      outputs/rollout/ella-eval/E1d-A50k-TE-48.jsonl --out results/2026-12-17_eval-E1-E1d/factor-analysis

Writes summary.txt and per_episode.csv. Bins match my_specs (eval area +-3 cm, 3x3 cells;
lighting 2500-8000 x 3000-6500 K, 3x3 bins). Pools all logs given and also reports each log.
"""
import argparse
import csv
import json
from math import comb
from pathlib import Path

NOMINAL = {"green_block": (3.45, 0.82), "blue_block": (3.33, 0.82), "red_block": (3.39, 0.72)}
POS_EDGES = [-30, -10, 10, 30]          # mm offsets from nominal, 3 bins
INT_EDGES = [2500, 4333.33, 6166.67, 8000]
TEMP_EDGES = [3000, 4166.67, 5333.33, 6500]
TRAIN_LIGHT = ((4333.33, 6166.67), (5333.33, 6500))  # the one lighting cell covered by merged-62


def fisher(a, n1, c, n2):
    """Two-sided Fisher exact p for a/n1 vs c/n2."""
    t, n = a + c, n1 + n2
    prob = lambda k: comb(n1, k) * comb(n2, t - k) / comb(n, t)
    p0 = prob(a)
    return sum(prob(k) for k in range(max(0, t - n2), min(t, n1) + 1) if prob(k) <= p0 + 1e-12)


def bin_of(value, edges):
    for i in range(len(edges) - 1):
        if edges[i] - 1e-6 <= value <= edges[i + 1] + 1e-6:
            return i
    return None


def load(path):
    rows = []
    with open(path) as f:
        lines = [json.loads(l) for l in f if l.strip()]
    header = lines[0]
    for rec in lines[1:]:
        if rec.get("type") != "episode":
            continue
        pos = rec["factors"]["object_position"]
        light = rec["factors"]["lighting"]["rect_light"]
        row = {"run": Path(path).stem, "checkpoint": header.get("checkpoint"), "episode": rec["episode"],
               "success": int(rec["status"] == "succeeded"), "intensity": light[0], "temperature_K": light[1]}
        for b, (nx, ny) in NOMINAL.items():
            row[f"{b}_dx_mm"] = round((pos[b][0] - nx) * 1000, 1)
            row[f"{b}_dy_mm"] = round((pos[b][1] - ny) * 1000, 1)
        rows.append(row)
    return rows


def rate(rows):
    s = sum(r["success"] for r in rows)
    return s, len(rows), f"{s}/{len(rows)}" + (f" ({100 * s / len(rows):.0f}%)" if rows else "")


def report(rows, title):
    out = [f"== {title}: {rate(rows)[2]}"]
    for b in NOMINAL:
        out.append(f"  [{b}] success per cell (rows: dy high->low, cols: dx low->high, mm from nominal)")
        for j in (2, 1, 0):
            cells = []
            for i in range(3):
                sel = [r for r in rows if bin_of(r[f"{b}_dx_mm"], POS_EDGES) == i and bin_of(r[f"{b}_dy_mm"], POS_EDGES) == j]
                cells.append(f"{rate(sel)[2]:>12}")
            out.append(f"    dy {POS_EDGES[j]:+d}..{POS_EDGES[j + 1]:+d}: " + " ".join(cells))
        for axis in ("dx", "dy"):
            for k in range(3):
                inside = [r for r in rows if bin_of(r[f"{b}_{axis}_mm"], POS_EDGES) == k]
                outside = [r for r in rows if r not in inside]
                a, n1, _ = rate(inside)
                c, n2, _ = rate(outside)
                if n1 and n2:
                    p = fisher(a, n1, c, n2)
                    flag = "  <-- p<0.05" if p < 0.05 else ""
                    out.append(f"    {axis} {POS_EDGES[k]:+d}..{POS_EDGES[k + 1]:+d} mm: {a}/{n1} vs rest {c}/{n2}  Fisher p={p:.4f}{flag}")
    out.append("  [lighting]")
    for name, key, edges in (("intensity", "intensity", INT_EDGES), ("temperature", "temperature_K", TEMP_EDGES)):
        for k in range(3):
            inside = [r for r in rows if bin_of(r[key], edges) == k]
            outside = [r for r in rows if r not in inside]
            a, n1, _ = rate(inside)
            c, n2, _ = rate(outside)
            if n1 and n2:
                out.append(f"    {name} {edges[k]:.0f}..{edges[k + 1]:.0f}: {a}/{n1} vs rest {c}/{n2}  Fisher p={fisher(a, n1, c, n2):.4f}")
    (i0, i1), (t0, t1) = TRAIN_LIGHT
    cov = [r for r in rows if i0 <= r["intensity"] <= i1 and t0 <= r["temperature_K"] <= t1]
    unc = [r for r in rows if r not in cov]
    out.append(f"    lighting covered by training data: {rate(cov)[2]}  vs not covered: {rate(unc)[2]}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/2026-12-17_eval-E1-E1d/factor-analysis"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    all_rows, lines = [], []
    for log in args.logs:
        rows = load(log)
        all_rows += rows
        lines += report(rows, f"{log.stem} (checkpoint {rows[0]['checkpoint'] if rows else '?'})") + [""]
    if len(args.logs) > 1:
        lines += report(all_rows, "POOLED") + [""]
    lines.append("Note: many cells and bins are tested, so treat single p<0.05 results with care;")
    lines.append("an effect is credible when it repeats in each log separately.")
    text = "\n".join(lines)
    (args.out / "summary.txt").write_text(text + "\n")
    with open(args.out / "per_episode.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(text)
    print(f"\nWrote {args.out / 'summary.txt'} and {args.out / 'per_episode.csv'}")


if __name__ == "__main__":
    main()
