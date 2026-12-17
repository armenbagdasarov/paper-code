"""
spectral_condition_test.py
==========================
Paired test of social vs nonsocial relative band power, within child, per visit
(whole head), testing the condition differences described by spectral_measures.py
(e.g. more theta in social viewing).

Per visit x band: n children, median of each condition, median paired difference
(social - nonsocial) with a 95% bootstrap CI over children, Wilcoxon signed-rank p,
rank-biserial effect size, and Holm correction over the 15 tests (3 visits x 5 bands).
Also: share of children with more theta in social viewing.

Input:  spectral/spectral_measures.csv (spectral_measures.py)
Usage:
  python spectral_condition_test.py
Output: spectral/spectral_condition_test.csv
"""

import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from config import OUTPUT_ROOT

DIR = os.path.join(OUTPUT_ROOT, "spectral")
AGES = ["5m", "10m", "3y"]
BANDS = ["slow", "theta", "low_alpha", "high_alpha", "beta"]
N_BOOT, SEED = 2000, 20261016


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k]); adj[k] = min(1, run)
    return adj


def main():
    D = pd.read_csv(os.path.join(DIR, "spectral_measures.csv"), dtype={"base_id": str})
    W = D[D.region == "all"]
    rng = np.random.default_rng(SEED)
    rows = []
    for a in AGES:
        for b in BANDS:
            x = W[W.timepoint == a].pivot_table(index="base_id", columns="condition", values=f"rel_{b}").dropna()
            d = (x["social"] - x["nonsocial"]).values
            n = len(d)
            boot = [np.median(d[rng.integers(0, n, n)]) for _ in range(N_BOOT)]
            stat = wilcoxon(d)
            r = d[d != 0]
            ranks = pd.Series(np.abs(r)).rank().values
            rbc = (ranks[r > 0].sum() - ranks[r < 0].sum()) / ranks.sum()
            rows.append({"timepoint": a, "band": b, "n": n,
                         "median_nonsocial": x["nonsocial"].median(), "median_social": x["social"].median(),
                         "median_diff": np.median(d), "diff_lo": np.percentile(boot, 2.5),
                         "diff_hi": np.percentile(boot, 97.5), "pct_social_higher": 100 * np.mean(d > 0),
                         "rank_biserial": rbc, "p": stat.pvalue})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p)
    out.to_csv(os.path.join(DIR, "spectral_condition_test.csv"), index=False)
    pd.set_option("display.width", 200)
    print(out.round({"median_nonsocial": 3, "median_social": 3, "median_diff": 4, "diff_lo": 4, "diff_hi": 4,
                     "pct_social_higher": 1, "rank_biserial": 2}).to_string(index=False))
    print("\nSaved", os.path.join(DIR, "spectral_condition_test.csv"))


if __name__ == "__main__":
    main()
