"""
surrogate_within_child.py
=========================
Is within-child change in the microstates
also reproduced by spectrum-preserving surrogates?

surrogates.py showed that each recording's surrogate reproduces that recording's
microstate measures and the group age effects. This script asks the
within-child question directly: when a child changes from one visit to the
next, does the change in their surrogates track the change in their real
microstates? It also checks whether the spectral account holds across the
wide age range of the 3y visit (about 2 to 4+ years).

No new backfits: uses the existing real (backfit_7map.csv) and surrogate
(7map_surrogate/surrogate_7map.csv) results, restricted to the analysis
sample (analysis/youth_ms_analysis_wide.csv, which also gives age).

Change scores
  For every child with both visits of a step (5m -> 10m, 10m -> 3y), per
  condition: delta = later - earlier. Coverage in points; duration and
  occurrence as log ratios (reported as % change).

A. Within-child change, real vs surrogate (Spearman across children)
  same      corr(delta real, delta surrogate), same condition; Fisher-averaged
            over the two conditions. How well the spectrum tracks each child's
            change.
  parallel  corr(delta real social, delta real nonsocial). The reliability
            ceiling: how well a child's change in one video predicts their
            change in the other. Change scores are noisy; this is the
            yardstick.
  cross     corr(delta real in one video, delta SURROGATE in the other),
            averaged over both directions. Same independence structure as
            'parallel', so cross / parallel = the share of the reliably
            measured change that the spectrum predicts (about 1 = all of it).
  mean      mean delta surrogate / mean delta real (% reproduced) on the
            same children.
  95% CIs: 1,000 bootstrap resamples of children.

B. Age within the 3y visit (between children, one value per child averaged
  over conditions): age range; slope per year of age, real vs surrogate,
  % reproduced, bootstrap CI.

C. Does the within-child account hold at older ages? Section A for
  10m -> 3y, split at the median age at the 3y visit (younger vs older half).

Usage: (a few minutes; no EEG is read):
  python surrogate_within_child.py
Output: OUTPUT_ROOT/spectral/within_child/
  change_real_vs_surrogate.csv, age3y_slopes.csv, change_by_age3y_half.csv,
  fig_within_child_change.png (working figure)
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

NAMES = ["S1", "S2", "S3", "S4", "S5", "Infant", "M7"]
MEAS = [("coverage", "points"), ("duration", "%"), ("occurrence", "%")]
STEPS = [("5m", "10m"), ("10m", "3y")]
CONDS = ["nonsocial", "social"]
N_BOOT, SEED = 1000, 20261005
pd.set_option("display.width", 220); pd.set_option("display.max_columns", None)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load():
    """Real + surrogate measures per recording, analysis sample, with age."""
    sys.argv = [sys.argv[0]]
    import surrogates as s4          # same paths and tidy()
    from config import OUTPUT_ROOT
    keys = ["participant_id", "base_id", "timepoint", "condition"]
    R = s4.tidy(pd.read_csv(s4.REAL_CSV))
    S = s4.tidy(pd.read_csv(os.path.join(s4.OUT, "surrogate_7map.csv")))
    cols = keys + [f"{n}_{m}" for n in NAMES for m, _ in MEAS]
    M = R[cols].merge(S[cols], on=keys, suffixes=("_real", "_sur"))
    A = pd.read_csv(os.path.join(OUTPUT_ROOT, "analysis", "youth_ms_analysis_wide.csv"),
                    usecols=keys + ["age_months"], dtype={"participant_id": str, "base_id": str})
    for k in keys:
        A[k] = A[k].astype(str).str.strip()
    M = M.merge(A, on=keys, how="inner")
    print(f"Recordings with real + surrogate backfits in the analysis sample: {len(M)} "
          f"({M.base_id.nunique()} children)")
    return M, os.path.join(OUTPUT_ROOT, "spectral", "within_child")


def value(M, col, log):
    v = M[col].astype(float)
    return np.log(v.where(v > 0)) if log else v


def deltas(M, n, meas, log, a, b):
    """One row per child with both visits a and b: delta real/surrogate per condition."""
    out = None
    for src in ("real", "sur"):
        v = M[["base_id", "timepoint", "condition"]].assign(v=value(M, f"{n}_{meas}_{src}", log))
        w = v.pivot_table(index="base_id", columns=["timepoint", "condition"], values="v")
        for c in CONDS:
            d = (w.get((b, c)) - w.get((a, c))) if (a, c) in w and (b, c) in w else pd.Series(np.nan, index=w.index)
            d = d.rename(f"{src}_{c}")
            out = d.to_frame() if out is None else out.join(d, how="outer")
    return out.dropna(how="all")


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def spear(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 20:
        return np.nan
    rx, ry = rankdata(x[m]), rankdata(y[m])
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return np.corrcoef(rx, ry)[0, 1]


def zmean(rs):
    rs = np.array([r for r in rs if np.isfinite(r)])
    return np.tanh(np.mean(np.arctanh(np.clip(rs, -0.999, 0.999)))) if len(rs) else np.nan


def change_stats(D):
    """D columns: real_nonsocial, real_social, sur_nonsocial, sur_social (arrays)."""
    rn, rs, sn, ss = D["real_nonsocial"], D["real_social"], D["sur_nonsocial"], D["sur_social"]
    same = zmean([spear(rn, sn), spear(rs, ss)])
    parallel = spear(rs, rn)
    cross = zmean([spear(rs, sn), spear(rn, ss)])
    real_all, sur_all = np.concatenate([rn, rs]), np.concatenate([sn, ss])
    m = np.isfinite(real_all) & np.isfinite(sur_all)
    mr, ms = real_all[m].mean(), sur_all[m].mean()
    return {"same": same, "parallel": parallel, "cross": cross,
            "ratio": cross / parallel if parallel and np.isfinite(parallel) and parallel > 0 else np.nan,
            "mean_real": mr, "mean_sur": ms}


def boot(Ddf, rng, n_boot=N_BOOT):
    arr = {c: Ddf[c].to_numpy(float) for c in ["real_nonsocial", "real_social", "sur_nonsocial", "sur_social"]}
    est = change_stats(arr)
    n = len(Ddf)
    B = {k: [] for k in est}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        s = change_stats({k: v[i] for k, v in arr.items()})
        for k in B:
            B[k].append(s[k])
    out = {"n_children": n,
           "n_both_conditions": int((np.isfinite(arr["real_social"]) & np.isfinite(arr["real_nonsocial"])).sum())}
    for k, v in est.items():
        v_b = np.array(B[k], float)
        out[k] = v
        out[f"{k}_l95"], out[f"{k}_u95"] = np.nanpercentile(v_b, [2.5, 97.5]) if np.isfinite(v_b).any() else (np.nan, np.nan)
    return out


def to_unit(x, log):
    return 100 * (np.exp(x) - 1) if log else x


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------
def section_a(M, rng):
    rows = []
    for a, b in STEPS:
        for n in NAMES:
            for meas, unit in MEAS:
                log = unit == "%"
                D = deltas(M, n, meas, log, a, b)
                r = boot(D, rng)
                r.update({"step": f"{a}->{b}", "map": n, "measure": meas, "unit": unit,
                          "change_real": to_unit(r["mean_real"], log), "change_sur": to_unit(r["mean_sur"], log)})
                r["pct_reproduced"] = 100 * r["mean_sur"] / r["mean_real"] if abs(r["mean_real"]) > 0 else np.nan
                rows.append(r)
    return pd.DataFrame(rows)


def section_b(M, rng):
    d3 = M[M.timepoint == "3y"]
    ages = d3.groupby("base_id").age_months.first() / 12
    print(f"\nB. Age at the 3y visit: n = {len(ages)} children; "
          f"median {ages.median():.2f} y, IQR {ages.quantile(.25):.2f}-{ages.quantile(.75):.2f}, "
          f"range {ages.min():.2f}-{ages.max():.2f} y")
    rows = []
    for n in NAMES:
        for meas, unit in MEAS:
            log = unit == "%"
            per_child = {}
            for src in ("real", "sur"):
                per_child[src] = d3.assign(v=value(d3, f"{n}_{meas}_{src}", log)).groupby("base_id").v.mean()
            X = pd.DataFrame({"age": ages, **per_child}).dropna()
            x, yr, ys = X.age.to_numpy(), X.real.to_numpy(), X.sur.to_numpy()

            def slopes(i):
                xi = x[i] - x[i].mean()
                den = (xi ** 2).sum()
                return (xi @ (yr[i] - yr[i].mean())) / den, (xi @ (ys[i] - ys[i].mean())) / den
            br, bs = slopes(np.arange(len(x)))
            bb = np.array([slopes(rng.integers(0, len(x), len(x))) for _ in range(N_BOOT)])
            dl, du = np.percentile(bb[:, 0] - bb[:, 1], [2.5, 97.5])
            rl, ru = np.percentile(bb[:, 0], [2.5, 97.5])
            rows.append({"map": n, "measure": meas, "unit": f"{unit} per year", "n": len(x),
                         "slope_real": to_unit(br, log), "real_l95": to_unit(rl, log), "real_u95": to_unit(ru, log),
                         "slope_sur": to_unit(bs, log),
                         "real_credible": (rl > 0) or (ru < 0),
                         "pct_reproduced": 100 * bs / br if br != 0 else np.nan,
                         "differs": (dl > 0) or (du < 0)})
    return pd.DataFrame(rows)


def section_c(M, rng):
    d3 = M[M.timepoint == "3y"].groupby("base_id").age_months.first()
    cut = d3.median()
    print(f"\nC. Split at median age at the 3y visit: {cut / 12:.2f} y")
    rows = []
    for half, ids in (("younger", d3.index[d3 < cut]), ("older", d3.index[d3 >= cut])):
        Mh = M[M.base_id.isin(ids)]
        for n in NAMES:
            for meas, unit in MEAS:
                log = unit == "%"
                r = boot(deltas(Mh, n, meas, log, "10m", "3y"), rng, n_boot=500)
                r.update({"half": half, "age_range_y": f"{Mh[Mh.timepoint == '3y'].age_months.min() / 12:.1f}-"
                                                       f"{Mh[Mh.timepoint == '3y'].age_months.max() / 12:.1f}",
                          "map": n, "measure": meas})
                r["pct_reproduced"] = 100 * r["mean_sur"] / r["mean_real"] if abs(r["mean_real"]) > 0 else np.nan
                rows.append(r)
    return pd.DataFrame(rows)


def ci(t, k, dp=2):
    return [f"{v:.{dp}f} [{l:.{dp}f},{u:.{dp}f}]" for v, l, u in zip(t[k], t[f"{k}_l95"], t[f"{k}_u95"])]


def report(A, B, C):
    print("\nA. Within-child change: real vs surrogate (Spearman across children; 95% CI)")
    print("   same = surrogate tracks the child's change; parallel = social vs nonsocial change (ceiling);")
    print("   ratio = cross / parallel (share of the reliable change the spectrum predicts)")
    for (step, meas), t in A.groupby(["step", "measure"], sort=False):
        t = t.copy()
        t["same_ci"], t["parallel_ci"], t["cross_ci"] = ci(t, "same"), ci(t, "parallel"), ci(t, "cross")
        print(f"\n  {step}  {meas}")
        print(t[["map", "n_children", "same_ci", "parallel_ci", "cross_ci", "ratio",
                 "change_real", "change_sur", "pct_reproduced"]].round(2).to_string(index=False))
    s = A.groupby(["step", "measure"], sort=False).agg(
        median_same=("same", "median"), median_parallel=("parallel", "median"),
        median_cross=("cross", "median"), median_ratio=("ratio", "median"),
        median_pct_reproduced=("pct_reproduced", "median"))
    print("\n  Summary (median over maps):"); print(s.round(2).to_string())

    print("\n  Slopes per year within the 3y visit (credible real slopes only):")
    t = B[B.real_credible]
    print(t[["map", "measure", "unit", "slope_real", "real_l95", "real_u95", "slope_sur", "pct_reproduced", "differs"]]
          .round(2).to_string(index=False) if len(t) else "  none credible")
    if len(t):
        print(f"  Median % reproduced: {t.pct_reproduced.median():.0f}%; differ credibly: {int(t.differs.sum())} of {len(t)}")

    print("\n  10m -> 3y within-child change by age half (median over maps):")
    print(C.groupby(["measure", "half"], sort=False).agg(
        same=("same", "median"), parallel=("parallel", "median"), cross=("cross", "median"),
        ratio=("ratio", "median"), pct_reproduced=("pct_reproduced", "median")).round(2).to_string())


def figure(A, out):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
    cols = {"5m->10m": "#7B5EA7", "10m->3y": "#2A9D8F"}
    for ax, (meas, _) in zip(axes, MEAS):
        t = A[A.measure == meas]
        for step, g in t.groupby("step"):
            ax.errorbar(g.parallel, g.cross, yerr=[g.cross - g.cross_l95, g.cross_u95 - g.cross],
                        fmt="o", color=cols[step], ms=6, lw=1, capsize=0, label=step)
            for _, r in g.iterrows():
                ax.annotate(r["map"], (r.parallel, r.cross), xytext=(4, 2), textcoords="offset points",
                            fontsize=7, color=cols[step])
        lo = min(0, np.nanmin(t[["parallel", "cross_l95"]].to_numpy()) - 0.05)
        ax.plot([lo, 1], [lo, 1], ls="--", color="grey", lw=1)
        ax.set_xlim(lo, 1); ax.set_ylim(lo, 1); ax.set_aspect("equal")
        ax.set_title(meas.capitalize()); ax.set_xlabel("Real change: social vs nonsocial (ceiling)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Real change vs surrogate change\n(other video)")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Within-child change: does the spectrum predict each child's change as well as the child's own other recording?",
                 fontsize=10)
    fig.savefig(os.path.join(out, "fig_within_child_change.png"), dpi=250); plt.close(fig)


def main():
    M, out = load()
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(SEED)
    A = section_a(M, rng); A.to_csv(os.path.join(out, "change_real_vs_surrogate.csv"), index=False)
    B = section_b(M, rng); B.to_csv(os.path.join(out, "age3y_slopes.csv"), index=False)
    C = section_c(M, rng); C.to_csv(os.path.join(out, "change_by_age3y_half.csv"), index=False)
    report(A, B, C)
    figure(A, out)
    print(f"\nTables and working figure: {out}")


if __name__ == "__main__":
    main()
