"""
check_attrition.py
==================
Do children who come back for later visits differ, at their earlier visit,
from children who do not? If the microstate measures predict who returns,
the later visits are a selected sample and age effects could partly reflect
who stayed in rather than development.

Three comparisons (measures from the earlier visit, averaged over the social
and nonsocial recordings of that visit):
  A  5m measures:  seen again at 10m   vs not
  B  5m measures:  seen again at 3y    vs not
  C  10m measures: seen again at 3y    vs not

Per measure (7 maps x coverage %, mean duration ms, occurrences/s; plus age at
the visit, the preprocessing/quality measures, GEV and unlabelled time):
  Cohen's d (returned - not returned, pooled SD), 95% bootstrap CI over
  children (2,000 resamples), Welch t-test, Benjamini-Hochberg FDR within
  each comparison. Sex: chi-square.
Multivariate: can return be predicted from the whole profile? L2 logistic
regression (standardised features), 5-fold cross-validated AUC repeated 10x,
against 200 label permutations. Two feature sets: microstates only (21
measures), and microstates + quality + sex + age.
  AUC near 0.5 and p > .05 = missing visits are not predictable from the
  earlier measures (no evidence of selective attrition on these measures).

Note: the models (brms_models.R) are already valid if dropout depends on
OBSERVED earlier measures (missing at random); this check says whether that
selection exists and how large it is. Dropout that depends on unmeasured
values cannot be tested from the data. Some "not returned" children may not
have reached the later visit by data freeze rather than dropped out.

Usage: (about 5-10 minutes; 16 cores):
  python check_attrition.py
Output: OUTPUT_ROOT/analysis/attrition/
"""

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import chi2_contingency, ttest_ind
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import OUTPUT_ROOT

AN = os.path.join(OUTPUT_ROOT, "analysis")
OUT = os.path.join(AN, "attrition")
NAMES = ["S1", "S2", "S3", "S4", "S5", "Infant", "M7"]
QUALITY = ["var_retained", "n_ics_removed", "n_bad_chans", "pct_asr_removed", "pct_epochs_flagged",
           "gev_total", "unlabeled"]
COMPARISONS = [("A", "5m", "10m"), ("B", "5m", "3y"), ("C", "10m", "3y")]
N_BOOT, N_REP, N_PERM, SEED = 2000, 10, 200, 20261005
N_REP_NULL, N_JOBS = 2, 16     # CV repeats per permutation; parallel jobs
CLASS_COL = {"S1": "#3B6FB6", "S2": "#2A9D8F", "S3": "#7FB8DA", "S4": "#9B72B0",
             "S5": "#E9A23B", "Infant": "#D1495B", "M7": "#8A8A8A"}
pd.set_option("display.width", 220); pd.set_option("display.max_columns", None)


def load():
    w = pd.read_csv(os.path.join(AN, "youth_ms_analysis_wide.csv"))
    w = w.rename(columns={c: c.replace("3y_", "M7_", 1) for c in w.columns if c.startswith("3y_")})
    w["base_id"] = w.base_id.astype(str)
    feats = {}
    for n in NAMES:
        w[f"{n}_coverage"] = 100 * w[f"{n}_timecov"]
        w[f"{n}_duration"] = np.where(w[f"{n}_meandurs"] > 0, 1000 * w[f"{n}_meandurs"], np.nan)
        w[f"{n}_occurrence"] = w[f"{n}_occurrences"]
        for m in ("coverage", "duration", "occurrence"):
            feats[f"{n}_{m}"] = "microstate"
    for q in QUALITY + ["age_months"]:
        if q in w.columns:
            feats[q] = "quality" if q != "age_months" else "age"
    cols = list(feats)
    visit = w.groupby(["base_id", "timepoint"]).agg({**{c: "mean" for c in cols}, "sex": "first"}).reset_index()
    return visit, feats


def boot_d(x, y, rng):
    def d(a, b):
        s = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
        return (a.mean() - b.mean()) / s if s > 0 else np.nan
    est = d(x, y)
    bs = [d(rng.choice(x, len(x)), rng.choice(y, len(y))) for _ in range(N_BOOT)]
    return est, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)


def bh(p):
    p = np.asarray(p, float); n = np.sum(~np.isnan(p)); q = np.full_like(p, np.nan)
    idx = np.where(~np.isnan(p))[0]; o = idx[np.argsort(p[idx])]
    ranked = p[o] * n / np.arange(1, n + 1)
    q[o] = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1)
    return q


def cv_auc(X, y, seed, n_rep=N_REP):
    aucs = []
    for r in range(n_rep):
        pred = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed + r).split(X, y):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
            m.fit(X[tr], y[tr]); pred[te] = m.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, pred))
    return float(np.mean(aucs))


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    visit, feats = load()
    seen = visit.groupby("base_id").timepoint.apply(set)
    uni, multi, summ = [], [], []
    for tag, early, later in COMPARISONS:
        d = visit[visit.timepoint == early].copy()
        d["returned"] = d.base_id.map(lambda b: later in seen[b]).astype(int)
        n1, n0 = int(d.returned.sum()), int((1 - d.returned).sum())
        rows = []
        for f, kind in feats.items():
            x = d.loc[d.returned == 1, f].dropna().values; y = d.loc[d.returned == 0, f].dropna().values
            if len(x) < 10 or len(y) < 10:
                continue
            est, lo, hi = boot_d(x, y, rng)
            rows.append({"comparison": tag, "earlier": early, "later": later, "measure": f, "kind": kind,
                         "mean_returned": x.mean(), "mean_not": y.mean(), "d": est, "d_l95": lo, "d_u95": hi,
                         "p": ttest_ind(x, y, equal_var=False).pvalue})
        r = pd.DataFrame(rows); r["q_fdr"] = bh(r.p); uni.append(r)
        ct = pd.crosstab(d.sex, d.returned)
        sex_p = chi2_contingency(ct)[1] if ct.shape == (2, 2) else np.nan
        pct_male = {k: 100 * (d[d.returned == k].sex == "male").mean() for k in (0, 1)}

        res = {"comparison": tag, "n_returned": n1, "n_not": n0}
        for setname, cols in (("microstates", [f for f, k in feats.items() if k == "microstate"]),
                              ("all (+quality, sex, age)", list(feats) + ["male"])):
            dd = d.assign(male=(d.sex == "male").astype(float))[cols + ["returned"]].dropna()
            X, yy = dd[cols].values, dd.returned.values
            obs = cv_auc(X, yy, SEED)
            perms = [rng.permutation(yy) for _ in range(N_PERM)]
            null = np.array(Parallel(n_jobs=N_JOBS)(delayed(cv_auc)(X, pp, SEED + 1000 + i, N_REP_NULL)
                                                    for i, pp in enumerate(perms)))
            multi.append({"comparison": tag, "features": setname, "n": len(yy), "cv_auc": obs,
                          "null_median": np.median(null), "null_95th": np.percentile(null, 95),
                          "p_perm": (np.sum(null >= obs) + 1) / (len(null) + 1)})
        summ.append({**res, "pct_male_returned": pct_male[1], "pct_male_not": pct_male[0], "sex_p": sex_p,
                     "max_abs_d_microstate": r[r.kind == "microstate"].d.abs().max(),
                     "n_fdr_sig_microstate": int(((r.kind == "microstate") & (r.q_fdr < .05)).sum()),
                     "n_abs_d_ge_0.2_microstate": int(((r.kind == "microstate") & (r.d.abs() >= 0.2)).sum())})
        print(f"[{tag}] {early} -> {later}: returned {n1}, not {n0}", flush=True)

    U = pd.concat(uni, ignore_index=True); M = pd.DataFrame(multi); S = pd.DataFrame(summ)
    U.to_csv(os.path.join(OUT, "attrition_univariate.csv"), index=False)
    M.to_csv(os.path.join(OUT, "attrition_prediction.csv"), index=False)
    S.to_csv(os.path.join(OUT, "attrition_summary.csv"), index=False)

    print("\n1. Summary (d = returned - not returned, in SD units; |d| 0.2 = small)")
    print(S.round(3).to_string(index=False))
    print("\n2. Measures with FDR q < .05 or |d| >= 0.2")
    show = U[(U.q_fdr < .05) | (U.d.abs() >= 0.2)]
    print(show[["comparison", "measure", "mean_returned", "mean_not", "d", "d_l95", "d_u95", "p", "q_fdr"]]
          .round(3).to_string(index=False) if len(show) else "   none")
    print("\n3. Can return be predicted from the earlier profile? (cross-validated AUC vs permutation null)")
    print(M.round(3).to_string(index=False))

    # Figure: d with 95% CI for every microstate measure, one panel per comparison
    ms = U[U.kind == "microstate"].copy()
    ms["cls"] = ms.measure.str.split("_").str[0]; ms["m"] = ms.measure.str.split("_").str[1]
    order = [f"{n}_{m}" for m in ("coverage", "duration", "occurrence") for n in NAMES]
    fig, axes = plt.subplots(1, 3, figsize=(12, 6.5), sharey=True)
    for ax, (tag, early, later) in zip(axes, COMPARISONS):
        t = ms[ms.comparison == tag].set_index("measure").reindex(order)
        ypos = np.arange(len(order))[::-1]
        ax.axvspan(-0.2, 0.2, color="#f0f0f0", zorder=0)
        ax.axvline(0, color="grey", lw=0.8)
        for yv, (mname, rr) in zip(ypos, t.iterrows()):
            if pd.isna(rr.d):
                continue
            col = CLASS_COL[mname.split("_")[0]]
            ax.plot([rr.d_l95, rr.d_u95], [yv, yv], color=col, lw=2, solid_capstyle="round")
            ax.plot(rr.d, yv, "o", color=col, ms=5, mec="white" if rr.q_fdr >= .05 else "black", mew=1)
        for b in (6.5, 13.5):
            ax.axhline(len(order) - 1 - b, color="#cccccc", lw=0.6)
        n1 = int(S.loc[S.comparison == tag, "n_returned"].iloc[0]); n0 = int(S.loc[S.comparison == tag, "n_not"].iloc[0])
        ax.set_title(f"{early} measures: seen at {later}?\n(returned {n1} vs not {n0})", fontweight="bold", fontsize=10)
        ax.set_xlabel("Cohen's d (returned - not)")
        ax.spines[["top", "right"]].set_visible(False)
        lim = max(0.6, float(np.nanmax(np.abs(ms[["d_l95", "d_u95"]].values))) + 0.05)
        ax.set_xlim(-lim, lim)
    axes[0].set_yticks(np.arange(len(order))[::-1]); axes[0].set_yticklabels([o.replace("_", " ") for o in order], fontsize=8)
    fig.suptitle("Do children who return differ at their earlier visit? (grey band = |d| < 0.2; black edge = FDR q < .05)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_attrition.png"), dpi=250, bbox_inches="tight"); plt.close(fig)
    print(f"\nTables and figure: {OUT}")


if __name__ == "__main__":
    main()
