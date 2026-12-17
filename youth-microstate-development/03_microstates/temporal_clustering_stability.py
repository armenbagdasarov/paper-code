"""
temporal_clustering_stability.py
================================
Is the within-run clustering excess (temporal_clustering.py) a stable
individual difference, or only a group-level phenomenon?

Per recording (coverage-weighted over maps, for each window W = 1, 2, 4 s):
  excess_raw    log(var_real / var_sur): the contrast reported so far
  excess_resid  residual of log var_real regressed on log var_sur, within age x
                condition x W. Same idea (real clustering beyond what the
                recording's own spectrum predicts), without assuming a slope of 1.
  The two bracket the truth. With one surrogate per recording, var_sur is
  noisy: the raw ratio carries that noise (stability UNDER-estimated), while the
  regression slope is attenuated by it, so the residual keeps some of the
  spectral part, which is itself stable (stability possibly OVER-estimated).
  Conclusions are safe where both agree.
  For reference, the stability of log var_real (all clustering, spectral and
  beyond) and log var_sur (the part a stationary spectrum produces) is shown too:
  the spectral part is expected to be stable, because each child's spectrum is.

Stability (Spearman rho, 95% bootstrap CI over children; plus n):
  A. across conditions within a visit: social vs nonsocial
     (+ Spearman-Brown reliability of the two-condition mean: 2r / (1 + r))
  B. across visits: 5m-10m, 10m-3y, 5m-3y, using the mean of the two conditions
     at each visit (children with both conditions at both visits), and also
     per condition

Reading it: rho near 0 = the excess is real at the group level but not a
property of the child (state, or noise); a clearly positive cross-condition rho
that holds across visits = a trait-like dynamic measure worth relating to
temperament or outcomes.
Note: the single surrogate per recording adds noise to every excess estimate,
so these correlations are lower bounds.

Input:  backfit/7map_surrogate/clustering/clustering_by_recording.csv
Usage:
  python temporal_clustering_stability.py
Output: same folder, clustering_stability.csv
"""

import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from config import OUTPUT_ROOT

DIR = os.path.join(OUTPUT_ROOT, "backfit", "7map_surrogate", "clustering")
AGES, CONDS, WINDOWS = ["5m", "10m", "3y"], ["nonsocial", "social"], [1, 2, 4]
N_BOOT = 2000
SEED = 20261016
MEASURES = ["excess_raw", "excess_resid", "log_var_real", "log_var_sur"]
pd.set_option("display.width", 220); pd.set_option("display.max_columns", None)


def rho_ci(x, y, rng):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 20:
        return n, np.nan, np.nan, np.nan
    r = spearmanr(x, y)[0]
    b = []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        b.append(spearmanr(x[i], y[i])[0])
    lo, hi = np.nanpercentile(b, [2.5, 97.5])
    return n, r, lo, hi


def main():
    s = pd.read_csv(os.path.join(DIR, "clustering_by_recording.csv"), dtype={"child": str})
    s = s[(s.var_real > 0) & (s.var_sur > 0)].copy()
    s["log_var_real"], s["log_var_sur"] = np.log(s.var_real), np.log(s.var_sur)
    s["excess_raw"] = s.log_var_real - s.log_var_sur
    s["excess_resid"] = np.nan
    for (tp, c, W), g in s.groupby(["timepoint", "condition", "W"]):
        b = np.polyfit(g.log_var_sur, g.log_var_real, 1)
        s.loc[g.index, "excess_resid"] = g.log_var_real - np.polyval(b, g.log_var_sur)
        s.loc[g.index, "slope"] = b[0]
    print("Slope of log var_real on log var_sur (1 = real scales one-to-one with the spectrum's prediction):")
    print(s.groupby(["timepoint", "W"]).slope.first().unstack("W").reindex(AGES).round(2))

    rng = np.random.default_rng(SEED)
    rows = []
    # A. across conditions within a visit
    for W in WINDOWS:
        for tp in AGES:
            w = s[(s.W == W) & (s.timepoint == tp)].pivot_table(index="child", columns="condition", values=MEASURES)
            for m in MEASURES:
                if (m, "social") not in w or (m, "nonsocial") not in w:
                    continue
                n, r, lo, hi = rho_ci(w[(m, "nonsocial")].values, w[(m, "social")].values, rng)
                rows.append({"comparison": "social vs nonsocial", "timepoint": tp, "W": W, "measure": m,
                             "n": n, "rho": r, "lo": lo, "hi": hi,
                             "reliability_2cond_mean": 2 * r / (1 + r) if np.isfinite(r) and r > 0 else np.nan})
    # B. across visits (mean of conditions; and per condition)
    for W in WINDOWS:
        sw = s[s.W == W]
        both = sw.groupby(["child", "timepoint"]).filter(lambda g: g.condition.nunique() == 2)
        mean_c = both.groupby(["child", "timepoint"])[MEASURES].mean().unstack("timepoint")
        for a, b in (("5m", "10m"), ("10m", "3y"), ("5m", "3y")):
            for m in MEASURES:
                if (m, a) in mean_c and (m, b) in mean_c:
                    n, r, lo, hi = rho_ci(mean_c[(m, a)].values, mean_c[(m, b)].values, rng)
                    rows.append({"comparison": f"{a} vs {b} (mean of conditions)", "timepoint": f"{a}-{b}", "W": W,
                                 "measure": m, "n": n, "rho": r, "lo": lo, "hi": hi})
                for c in CONDS:
                    pc = sw[sw.condition == c].pivot_table(index="child", columns="timepoint", values=m)
                    if a in pc and b in pc:
                        n, r, lo, hi = rho_ci(pc[a].values, pc[b].values, rng)
                        rows.append({"comparison": f"{a} vs {b} ({c})", "timepoint": f"{a}-{b}", "W": W,
                                     "measure": m, "n": n, "rho": r, "lo": lo, "hi": hi})
    out = pd.DataFrame(rows)
    out["excludes_0"] = (out.lo > 0) | (out.hi < 0)
    out.to_csv(os.path.join(DIR, "clustering_stability.csv"), index=False)

    fmt = lambda d: d.round(3).to_string(index=False)
    print("\n=== A. Social vs nonsocial, same visit (Spearman rho, 95% CI) ===")
    a = out[out.comparison == "social vs nonsocial"]
    print(fmt(a.pivot_table(index=["measure", "W"], columns="timepoint", values="rho")
              .reindex(columns=AGES).reindex(MEASURES, level=0).reset_index()))
    for m in ("excess_raw", "excess_resid"):
        print(f"\nWith CIs, {m}:")
        print(fmt(a[a.measure == m][["timepoint", "W", "n", "rho", "lo", "hi", "reliability_2cond_mean"]]))
    print("\n=== B. Across visits, mean of both conditions (Spearman rho) ===")
    b = out[out.comparison.str.contains("mean of conditions")]
    print(fmt(b.pivot_table(index=["measure", "W"], columns="timepoint", values="rho")
              .reindex(columns=["5m-10m", "10m-3y", "5m-3y"]).reindex(MEASURES, level=0).reset_index()))
    for m in ("excess_raw", "excess_resid"):
        print(f"\nWith CIs, {m}:")
        print(fmt(b[b.measure == m][["timepoint", "W", "n", "rho", "lo", "hi"]]))
    print("\nPer-condition cross-visit results are in clustering_stability.csv.")
    print("Saved to", os.path.join(DIR, "clustering_stability.csv"))


if __name__ == "__main__":
    main()
