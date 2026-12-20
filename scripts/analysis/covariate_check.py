"""Covariate check for the E1-E1d evaluations: how much of the success-rate differences is
explained by where the green bridge started?

Each run used seed 42, but successful episodes end early and the scene sequence then drifts,
so the four runs saw different start positions (only some scenes are shared). This script:
  1. per run: green-bridge y rows (low / mid / high), blue / red positions, lighting, success per
     round of 4 episodes (num_envs = 4)
  2. direct standardisation of each run's success rate to common row shares
  3. logistic regression  success ~ low_row + TE + A50K  on E1, E1b, E1d (E1c listed separately);
     ordinary ML (statsmodels) and Firth-penalised ML (small-sample check)
  4. cut-point sensitivity: low row upper bound -15 / -10 / -5 mm, Fisher low vs rest
  5. merged-62: the y grid points of the green bridge inside each row, and their counts
  6. episodes whose lighting lies in the training-covered cell (E1b, E1d): their green y
  +  scenes shared between runs (same block positions), paired outcomes

Rows use the same bins as factor_success.py: y offset from 0.82 m, edges -30 / -10 / +10 / +30 mm,
a value on an edge goes to the lower row (rollout positions are continuous, so this only matters
for merged-62, which sits on a 10 mm grid; the strict rule is reported there too).

Usage (repository root; statsmodels is not in the project env, so run it in an isolated one):
  uv run --no-project --with statsmodels --with pandas --with scipy python -I \
      scripts/analysis/covariate_check.py --out results/2026-12-18_covariate-check
"""
import argparse
import glob
import json
import warnings
from collections import Counter
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

RUNS = {"E1": "E1-A10k-48", "E1b": "E1b-A10k-TE-48", "E1c": "E1c-A10k-TE-lightID-48", "E1d": "E1d-A50k-TE-48"}
SETTINGS = {"E1": dict(te=0, a50k=0, lightid=0), "E1b": dict(te=1, a50k=0, lightid=0),
            "E1c": dict(te=1, a50k=0, lightid=1), "E1d": dict(te=1, a50k=1, lightid=0)}
NOMINAL = {"green_block": (3.45, 0.82), "blue_block": (3.33, 0.82), "red_block": (3.39, 0.72)}
EDGES = [-30, -10, 10, 30]
ROWS = ["low", "mid", "high"]
TRAIN_LIGHT = ((4333.33, 6166.67), (5333.33, 6500))  # same as factor_success.py
CUTS = [-15, -10, -5]
SEED = 20261218


def row_of(dy):
    for i in range(3):
        if EDGES[i] - 1e-6 <= dy <= EDGES[i + 1] + 1e-6:
            return ROWS[i]
    return None


def wilson(k, n, z=1.959964):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def fmt(k, n):
    if n == 0:
        return "0/0"
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({100 * k / n:.0f}%, {100 * lo:.0f}-{100 * hi:.0f})"


def load(logs):
    rows = []
    for short, stem in RUNS.items():
        for rec in map(json.loads, open(logs / f"{stem}.jsonl")):
            if rec.get("type") != "episode":
                continue
            pos, light = rec["factors"]["object_position"], rec["factors"]["lighting"]["rect_light"]
            r = {"run": short, "episode": rec["episode"], "round": rec["episode"] // 4 + 1,
                 "success": int(rec["status"] == "succeeded"), "intensity": light[0], "temperature_K": light[1]}
            for b, (nx, ny) in NOMINAL.items():
                key = b.split("_")[0]
                r[f"{key}_dx_mm"] = round((pos[b][0] - nx) * 1000, 1)
                r[f"{key}_dy_mm"] = round((pos[b][1] - ny) * 1000, 1)
            r["scene_key"] = "|".join(f"{v:.4f}" for b in NOMINAL for v in pos[b][:2])
            (i0, i1), (t0, t1) = TRAIN_LIGHT
            r["light_covered"] = int(i0 <= light[0] <= i1 and t0 <= light[1] <= t1)
            r.update(SETTINGS[short])
            rows.append(r)
    df = pd.DataFrame(rows)
    df["row"] = df["green_dy_mm"].map(row_of)
    df["low"] = (df["row"] == "low").astype(int)
    return df


# ---------------------------------------------------------------- 1. per-run tables
def per_run_tables(df, out):
    lines, recs = ["== 1. Per run: green-bridge rows, blue / red, lighting, rounds",
                   "   green y rows: offset from y = 0.82 m; low -30..-10, mid -10..+10, high +10..+30 mm;"
                   " k/n (rate, Wilson 95% CI)"], []
    for run in RUNS:
        d = df[df.run == run]
        lines.append(f"\n-- {run} ({RUNS[run]}): total {fmt(d.success.sum(), len(d))}")
        for rw in ROWS:
            s = d[d.row == rw]
            lo, hi = wilson(s.success.sum(), len(s))
            recs.append({"run": run, "row": rw, "n": len(s), "share": round(len(s) / len(d), 3),
                         "successes": int(s.success.sum()),
                         "rate": round(s.success.mean(), 3) if len(s) else None,
                         "wilson_lo": round(lo, 3), "wilson_hi": round(hi, 3)})
            lines.append(f"   green {rw:4s}: n={len(s):2d} ({100 * len(s) / len(d):2.0f}%)  success {fmt(s.success.sum(), len(s))}")
        for b in ("blue", "red", "green"):
            dx, dy = d[f"{b}_dx_mm"], d[f"{b}_dy_mm"]
            lines.append(f"   {b:5s} dx {dx.mean():+6.1f} ± {dx.std():4.1f} [{dx.min():+.0f}, {dx.max():+.0f}]"
                         f"  dy {dy.mean():+6.1f} ± {dy.std():4.1f} [{dy.min():+.0f}, {dy.max():+.0f}] mm")
        for b in ("blue", "red"):
            c = Counter(d[f"{b}_dy_mm"].map(row_of))
            lines.append(f"   {b:5s} y rows low/mid/high: {c['low']}/{c['mid']}/{c['high']}")
        lines.append(f"   lighting intensity {d.intensity.mean():.0f} [{d.intensity.min():.0f}, {d.intensity.max():.0f}],"
                     f" temperature {d.temperature_K.mean():.0f} K [{d.temperature_K.min():.0f}, {d.temperature_K.max():.0f}],"
                     f" in training-covered cell {d.light_covered.sum()}/{len(d)}")
        per_round = d.groupby("round").success.sum()
        lines.append("   successes per round of 4: " + " ".join(str(int(v)) for v in per_round.values)
                     + f"   (rounds 1-6: {int(per_round.iloc[:6].sum())}, rounds 7-12: {int(per_round.iloc[6:].sum())})")
    pd.DataFrame(recs).to_csv(out / "rows_by_run.csv", index=False)
    rounds = df.pivot_table(index="round", columns="run", values="success", aggfunc="sum")[list(RUNS)]
    rounds.to_csv(out / "success_by_round.csv")
    return lines


# ---------------------------------------------------------------- 2. standardisation
def standardise(df, out):
    pooled = df.row.value_counts(normalize=True).reindex(ROWS)
    weights = {"pooled 4 runs": pooled,
               "E1b+E1d": df[df.run.isin(["E1b", "E1d"])].row.value_counts(normalize=True).reindex(ROWS),
               "equal thirds": pd.Series([1 / 3] * 3, index=ROWS)}
    rng = np.random.default_rng(SEED)
    lines = ["\n== 2. Direct standardisation of success rate to common green-row shares",
             "   shares low/mid/high: " + "; ".join(f"{k} {'/'.join(f'{v:.2f}' for v in w)}" for k, w in weights.items()),
             "   CI: stratified bootstrap (10,000 resamples within each run x row); a row with 0/n contributes no variance",
             f"   {'run':4s} {'raw':>22s} " + " ".join(f"{k:>24s}" for k in weights)]
    recs = []
    for run in RUNS:
        d = df[df.run == run]
        strata = {rw: d[d.row == rw].success.to_numpy() for rw in ROWS}
        rec = {"run": run, "raw_k": int(d.success.sum()), "raw_n": len(d), "raw_rate": round(d.success.mean(), 3)}
        cells = [f"{fmt(d.success.sum(), len(d)):>22s}"]
        boot = {rw: np.array([rng.choice(v, len(v)).mean() for _ in range(10000)]) if len(v) else None
                for rw, v in strata.items()}
        for name, w in weights.items():
            est = sum(w[rw] * strata[rw].mean() for rw in ROWS)
            dist = sum(w[rw] * boot[rw] for rw in ROWS)
            lo, hi = np.percentile(dist, [2.5, 97.5])
            rec[f"std_{name}"] = round(est, 3)
            rec[f"std_{name}_lo"], rec[f"std_{name}_hi"] = round(lo, 3), round(hi, 3)
            cells.append(f"{100 * est:5.1f}% ({100 * lo:4.1f}-{100 * hi:4.1f}){'':6s}")
        recs.append(rec)
        lines.append(f"   {run:4s} " + " ".join(cells))
    pd.DataFrame(recs).to_csv(out / "standardised_rates.csv", index=False)
    return lines


# ---------------------------------------------------------------- 3. logistic regression
def firth_logit(X, y, free=None, iters=200, tol=1e-10):
    """Firth-penalised logistic regression (Jeffreys prior). Columns not in `free` are held at 0
    while the penalty still uses the full design (as in R logistf), so penalised likelihoods of the
    full and restricted fits are comparable. Returns beta, se (full fit) and the penalised log-likelihood."""
    k = X.shape[1]
    free = np.arange(k) if free is None else np.asarray(free)

    def pll(b):
        p = 1 / (1 + np.exp(-X @ b))
        info = X.T @ (X * (p * (1 - p))[:, None])
        return np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)) + 0.5 * np.linalg.slogdet(info)[1]

    b = np.zeros(k)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b))
        w = p * (1 - p)
        info = X.T @ (X * w[:, None])
        inv = np.linalg.inv(info)
        xw = X * np.sqrt(w)[:, None]
        h = np.einsum("ij,jk,ik->i", xw, inv, xw)
        score = X.T @ (y - p + h * (0.5 - p))
        step = np.zeros(k)
        step[free] = np.linalg.solve(info[np.ix_(free, free)], score[free])
        while np.max(np.abs(step)) > 5:
            step /= 2
        b = b + step
        if np.max(np.abs(step)) < tol:
            break
    p = 1 / (1 + np.exp(-X @ b))
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))))
    return b, se, pll(b)


def firth_lr_p(X, y, j, pll_full):
    """Penalised likelihood-ratio p for beta_j = 0 (Heinze & Schemper 2002)."""
    from scipy.stats import chi2
    _, _, pll_red = firth_logit(X, y, free=[i for i in range(X.shape[1]) if i != j])
    return chi2.sf(max(2 * (pll_full - pll_red), 0), 1)


def logistic(df, out):
    import statsmodels.api as sm
    lines = ["\n== 3. Logistic regression"]
    recs = []

    def fit(d, cols, label):
        X = sm.add_constant(d[cols].astype(float)).to_numpy()
        y = d.success.to_numpy().astype(float)
        names = ["const"] + cols
        lines.append(f"\n-- {label}: n = {len(d)}, successes = {int(y.sum())}"
                     f" (events per parameter = {y.sum() / len(cols):.1f})")
        try:
            m = sm.Logit(y, X).fit(disp=0, maxiter=200)
            ci = m.conf_int()
            lines.append(f"   ML (statsmodels Logit), converged={m.mle_retvals['converged']}:")
            for i, nm in enumerate(names):
                lines.append(f"     {nm:6s} b={m.params[i]:+7.3f}  OR={np.exp(m.params[i]):8.2f}"
                             f"  95% CI OR {np.exp(ci[i, 0]):8.2f}-{np.exp(ci[i, 1]):8.2f}  Wald p={m.pvalues[i]:.4f}")
                recs.append({"model": label, "method": "ML", "term": nm, "coef": m.params[i], "se": m.bse[i],
                             "or": np.exp(m.params[i]), "or_lo": np.exp(ci[i, 0]), "or_hi": np.exp(ci[i, 1]),
                             "p": m.pvalues[i]})
            # likelihood-ratio p per term
            for i, nm in enumerate(names[1:], start=1):
                keep = [k for k in range(X.shape[1]) if k != i]
                m0 = sm.Logit(y, X[:, keep]).fit(disp=0, maxiter=200)
                from scipy.stats import chi2
                lines.append(f"     LR test drop {nm}: p={chi2.sf(2 * (m.llf - m0.llf), 1):.4f}")
        except Exception as e:  # perfect separation etc.
            lines.append(f"   ML failed: {type(e).__name__}: {e}")
        b, se, pll_full = firth_logit(X, y)
        lines.append("   Firth-penalised ML (small-sample / separation check), Wald CI, penalised-LR p:")
        for i, nm in enumerate(names):
            lo, hi = b[i] - 1.959964 * se[i], b[i] + 1.959964 * se[i]
            p_lr = firth_lr_p(X, y, i, pll_full) if i else float("nan")
            lines.append(f"     {nm:6s} b={b[i]:+7.3f}  OR={np.exp(b[i]):8.2f}  95% CI OR {np.exp(lo):8.2f}-{np.exp(hi):8.2f}"
                         + (f"  p={p_lr:.4f}" if i else ""))
            recs.append({"model": label, "method": "Firth", "term": nm, "coef": b[i], "se": se[i], "or": np.exp(b[i]),
                         "or_lo": np.exp(lo), "or_hi": np.exp(hi), "p": p_lr})

    main = df[df.run.isin(["E1", "E1b", "E1d"])]
    fit(main, ["low", "te", "a50k"], "E1+E1b+E1d: success ~ low + TE + A50K")
    lines.append("   design: E1 = A10K no-TE, E1b = A10K TE, E1d = A50K TE; there is no A50K no-TE run, so the"
                 " TE effect is estimated from E1 vs E1b only and the A50K effect from E1b vs E1d only.")
    fit(df[df.run.isin(["E1b", "E1c"])], ["low", "lightid"], "E1b+E1c (E1c listed separately): success ~ low + lightID")
    e1c = df[df.run == "E1c"]
    t = pd.crosstab(e1c.low, e1c.success).reindex(index=[1, 0], columns=[1, 0], fill_value=0)
    lines.append(f"\n-- E1c alone: low {t.loc[1, 1]}/{t.loc[1].sum()} vs rest {t.loc[0, 1]}/{t.loc[0].sum()}"
                 f"  Fisher p={fisher_exact(t.to_numpy())[1]:.2g} (0 successes outside the low row:"
                 " ordinary ML has no finite estimate, so only Fisher / Firth are meaningful)")
    fit(e1c, ["low"], "E1c alone: success ~ low")
    pd.DataFrame(recs).to_csv(out / "logistic.csv", index=False)
    return lines


# ---------------------------------------------------------------- 4. cut-point sensitivity
def cut_sensitivity(df, out):
    groups = {"E1b": ["E1b"], "E1d": ["E1d"], "E1b+E1d": ["E1b", "E1d"], "E1c": ["E1c"], "E1": ["E1"]}
    lines = ["\n== 4. Cut-point sensitivity: low = green dy <= cut (lower bound -30 mm), low vs rest, Fisher two-sided"]
    recs = []
    for name, runs in groups.items():
        d = df[df.run.isin(runs)]
        cells = []
        for cut in CUTS:
            lo_, rest = d[d.green_dy_mm <= cut], d[d.green_dy_mm > cut]
            a, n1, c, n2 = int(lo_.success.sum()), len(lo_), int(rest.success.sum()), len(rest)
            p = fisher_exact([[a, n1 - a], [c, n2 - c]])[1]
            recs.append({"group": name, "cut_mm": cut, "low_k": a, "low_n": n1, "rest_k": c, "rest_n": n2,
                         "low_rate": round(a / n1, 3), "rest_rate": round(c / n2, 3), "fisher_p": p})
            cells.append(f"cut {cut:+d}: {a}/{n1} ({100 * a / n1:.0f}%) vs {c}/{n2} ({100 * c / n2:.0f}%) p={p:.2g}")
        lines.append(f"   {name:8s} " + " | ".join(cells))
    pd.DataFrame(recs).to_csv(out / "cut_sensitivity.csv", index=False)
    return lines


# ---------------------------------------------------------------- 5. merged-62 grid
def merged62(dataset, out):
    files = sorted(glob.glob(str(Path(dataset) / "data/**/*.parquet"), recursive=True))
    df = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "object_position.green_block"])
                    for f in files]).sort_values(["episode_index", "frame_index"])
    first = df.groupby("episode_index").first()["object_position.green_block"]
    g = pd.DataFrame({"episode": first.index,
                      "dx_mm": [round((p[0] - 3.45) * 1000, 1) for p in first],
                      "dy_mm": [round((p[1] - 0.82) * 1000, 1) for p in first]})
    g["row_lower_edge"] = g.dy_mm.map(row_of)

    def strict(v):
        if -30 - 1e-6 <= v < -10 - 1e-6:
            return "low"
        if -10 + 1e-6 < v < 10 - 1e-6:
            return "mid"
        if 10 + 1e-6 < v <= 30 + 1e-6:
            return "high"
        return "on edge"
    g["row_strict"] = g.dy_mm.map(strict)
    g.to_csv(out / "merged62_green.csv", index=False)
    grid = g.groupby(["dy_mm"]).agg(n=("episode", "size"), dx_values=("dx_mm", lambda s: " ".join(f"{v:+.0f}" for v in sorted(s))),
                                    row_lower_edge=("row_lower_edge", "first"), row_strict=("row_strict", "first")).reset_index()
    grid.to_csv(out / "merged62_green_y_grid.csv", index=False)
    lines = ["\n== 5. merged-62: green-bridge y values (offset from 0.82 m) and counts",
             f"   {len(g)} episodes; first-frame object_position.green_block",
             f"   {'dy mm':>7s} {'n':>3s}  {'row (edge->lower)':18s} {'row (strict)':12s} dx values (mm)"]
    for _, r in grid.iterrows():
        lines.append(f"   {r.dy_mm:+7.1f} {r.n:3d}  {r.row_lower_edge:18s} {r.row_strict:12s} {r.dx_values}")
    le, st = Counter(g.row_lower_edge), Counter(g.row_strict)
    lines.append(f"   rows (edge -> lower row): low/mid/high = {le['low']}/{le['mid']}/{le['high']}")
    lines.append(f"   rows (strict): low/mid/high = {st['low']}/{st['mid']}/{st['high']}, on an edge {st['on edge']}")
    return lines


# ---------------------------------------------------------------- 6. light-covered episodes
def light_covered(df, out):
    d = df[(df.light_covered == 1)].sort_values(["run", "episode"])
    d[["run", "episode", "success", "green_dx_mm", "green_dy_mm", "row", "intensity", "temperature_K"]].to_csv(
        out / "light_covered_episodes.csv", index=False)
    lines = ["\n== 6. Episodes with lighting in the training-covered cell (intensity 4333-6167, 5333-6500 K)"]
    for run in RUNS:
        s = d[d.run == run]
        if run == "E1c":
            lines.append(f"   E1c: {len(s)}/48 covered (lighting restricted by design); rows "
                         + "/".join(str((s.row == rw).sum()) for rw in ROWS) + f", success {s.success.sum()}/{len(s)}")
            continue
        items = ", ".join(f"ep{r.episode} {r.green_dy_mm:+.0f} ({r.row}{', OK' if r.success else ''})" for r in s.itertuples())
        lines.append(f"   {run}: {len(s)} covered -> {items}")
        rest = df[(df.run == run) & (df.light_covered == 0)]
        lines.append(f"        rows low/mid/high covered {'/'.join(str((s.row == rw).sum()) for rw in ROWS)}"
                     f" vs not covered {'/'.join(str((rest.row == rw).sum()) for rw in ROWS)};"
                     f" low-row success covered {fmt(s[s.low == 1].success.sum(), (s.low == 1).sum())}"
                     f" vs not covered {fmt(rest[rest.low == 1].success.sum(), (rest.low == 1).sum())}")
    return lines


# ---------------------------------------------------------------- shared scenes (paired)
def shared_scenes(df, out):
    pairs = [("E1", "E1b"), ("E1b", "E1d"), ("E1b", "E1c"), ("E1", "E1d")]
    lines = ["\n== Extra: scenes shared between runs (identical block positions; E1c differs in lighting)",
             "   both / only first / only second / neither succeeded; exact McNemar (binomial on discordant pairs)"]
    from scipy.stats import binomtest
    recs = []
    for a, b in pairs:
        da = df[df.run == a].drop_duplicates("scene_key").set_index("scene_key")
        db = df[df.run == b].drop_duplicates("scene_key").set_index("scene_key")
        common = da.index.intersection(db.index)
        sa, sb = da.loc[common, "success"], db.loc[common, "success"]
        both, oa, ob, nei = int(((sa == 1) & (sb == 1)).sum()), int(((sa == 1) & (sb == 0)).sum()), \
            int(((sa == 0) & (sb == 1)).sum()), int(((sa == 0) & (sb == 0)).sum())
        p = binomtest(oa, oa + ob).pvalue if oa + ob else float("nan")
        rows = Counter(da.loc[common, "row"])
        lines.append(f"   {a} vs {b}: {len(common)} shared scenes (rows low/mid/high {rows['low']}/{rows['mid']}/{rows['high']});"
                     f" {a} {int(sa.sum())}/{len(common)}, {b} {int(sb.sum())}/{len(common)};"
                     f" both {both}, only {a} {oa}, only {b} {ob}, neither {nei}; McNemar p={p:.3g}")
        recs.append({"pair": f"{a} vs {b}", "shared": len(common), "both": both, f"only_first": oa,
                     "only_second": ob, "neither": nei, "mcnemar_p": p})
    pd.DataFrame(recs).to_csv(out / "shared_scenes.csv", index=False)
    return lines


def main():
    warnings.filterwarnings("ignore")  # separation / overflow warnings in the E1c ML fit; reported in the text
    np.seterr(over="ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", type=Path, default=Path("outputs/rollout/ella-eval"))
    ap.add_argument("--dataset", type=Path, default=Path("datasets/glows/toy-blocks-merged-62-20261212"))
    ap.add_argument("--out", type=Path, default=Path("results/2026-12-18_covariate-check"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    df = load(args.logs)
    df.drop(columns=["scene_key"]).to_csv(args.out / "per_episode.csv", index=False)
    lines = []
    for part in (per_run_tables(df, args.out), standardise(df, args.out), logistic(df, args.out),
                 cut_sensitivity(df, args.out), merged62(args.dataset, args.out), light_covered(df, args.out),
                 shared_scenes(df, args.out)):
        lines += part
    text = "\n".join(lines) + "\n"
    (args.out / "summary.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
