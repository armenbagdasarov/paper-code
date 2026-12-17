"""
check_m7_map.py
===============
Is the 7th map of the 7-map template (labeled "3y" in the backfit, called M7
here) linked to data quality / preprocessing rather than to brain state?
The other six classes serve as the reference throughout: the
question is whether M7 behaves differently from them.

Unit = one recording (participant x visit x condition) from the 7-map backfit.

A. Quality correlations
   Spearman rho between each class's coverage and each quality variable,
   computed within each age x condition cell (6 cells) and averaged, so age
   and condition differences cannot create the association.
   Quality variables: preprocessing log (n bad channels, % data removed by
   ASR, variance retained, ICs removed) and QC2 metrics (max/median channel
   RMSE ratio, max/median GFP ratio, mean GMD, GFP-GMD correlation, GMD at
   GFP peaks, GFP peaks per epoch), plus the unlabeled fraction.

B. Channel analysis
   For every channel marked bad in >= MIN_BAD sessions:
   coverage ~ channel_bad + age + condition + n_other_bad_channels (OLS),
   effect as % of the class's mean coverage, Benjamini-Hochberg FDR across
   channels x classes. Then, across channels: does the effect on M7 follow
   how strongly M7 loads on the channel (|template value|)?

C. Session vs trait
   Correlation of coverage between social and nonsocial in the same visit
   (same cap placement, same session) vs between 5m and 10m visits of the
   same child (different sessions). A brain trait shows some stability
   across visits; a session/cap artifact is consistent within a session but
   not across sessions. Compared with the other classes.

D. Within-session agreement of every measure
   Spearman rho between a child's social and nonsocial recordings at the
   same visit, for the coverage, mean duration and occurrence of every map,
   computed separately by visit.

Usage:
  python check_m7_map.py
Output: OUTPUT_ROOT/backfit/7map/m7_quality_check/
"""

import glob
import os
import pickle
import re

import numpy as np
import pandas as pd
from scipy import stats

from config import OUTPUT_ROOT, PREPROC_SUMMARY_GLOB, qc2_metrics_path

BACKFIT = os.path.join(OUTPUT_ROOT, "backfit", "7map", "backfit_7map.csv")
TEMPLATE = os.path.join(OUTPUT_ROOT, "stage2", "template_7map", "group_modk_k7.pkl")
OUT_DIR = os.path.join(OUTPUT_ROOT, "backfit", "7map", "m7_quality_check")
LOG_GLOB = PREPROC_SUMMARY_GLOB
CLASSES = ["S1", "S2", "S3", "S4", "S5", "Infant", "3y"]
M7 = "3y"
AGES, CONDS = ["5m", "10m", "3y"], ["social", "nonsocial"]
MIN_BAD = 30
QC2_VARS = ["max_median_chan_RMSE_ratio", "max_median_GFP_ratio", "mean_GMD", "GFP_GMD_corr",
            "peak_GMD_mean", "gfp_peak_rate_per_epoch"]
pd.set_option("display.width", 220); pd.set_option("display.max_columns", None)


def bh(p):
    p = np.asarray(p, float); q = np.full_like(p, np.nan); ok = np.isfinite(p)
    if ok.sum():
        pv = p[ok]; o = np.argsort(pv)
        r = np.minimum.accumulate((pv[o] * len(pv) / np.arange(1, len(pv) + 1))[::-1])[::-1]
        tmp = np.empty_like(pv); tmp[o] = np.minimum(r, 1); q[ok] = tmp
    return q


def ols_first(y, X):
    Xd = np.c_[np.ones(len(X)), X]
    ok = np.isfinite(y) & np.all(np.isfinite(Xd), 1)
    y, Xd = y[ok], Xd[ok]
    b, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    res = y - Xd @ b; dof = len(y) - Xd.shape[1]
    se = np.sqrt(res @ res / dof * np.linalg.pinv(Xd.T @ Xd)[1, 1])
    return b[1], 2 * stats.t.sf(abs(b[1] / se), dof)


def count_items(v):
    if pd.isna(v):
        return np.nan
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    return float(len(re.findall(r"[A-Za-z]*\d+", str(v))))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(BACKFIT)
    with open(TEMPLATE, "rb") as f:
        tmpl = pickle.load(f)
    ch = list(tmpl.info["ch_names"])
    T = tmpl.cluster_centers_
    T = (T - T.mean(1, keepdims=True)); T /= np.linalg.norm(T, axis=1, keepdims=True)
    cov = {c: f"{c}_timecov" for c in CLASSES}

    # ---- QC2 metrics -----------------------------------------------------
    q = []
    for tp in AGES:
        for c in CONDS:
            d = pd.read_csv(qc2_metrics_path(tp, c))
            d = d[[x for x in ["participant_id", "max_chan_RMSE_label"] + QC2_VARS if x in d.columns]]
            q.append(d.assign(timepoint=tp, condition=c))
    q = pd.concat(q)
    q["participant_id"] = q.participant_id.astype(str).str.strip()
    df = df.merge(q, on=["participant_id", "timepoint", "condition"], how="left")

    # ---- Preprocessing logs (one row per session) ------------------------
    logs = [pd.read_csv(p, sep=None, engine="python") for p in sorted(glob.glob(LOG_GLOB))]
    if not logs:
        raise SystemExit(f"No preprocessing logs at {LOG_GLOB}")
    log = pd.concat(logs, ignore_index=True)
    log["participant_id"] = log.participant_id.astype(str).str.strip()
    log = log.drop_duplicates("participant_id", keep="last")
    if {"asr_data_removed_s", "raw_data_length_s"} <= set(log.columns):
        log["pct_asr_removed"] = 100 * log.asr_data_removed_s / log.raw_data_length_s
    if "ics_removed" in log.columns:
        log["n_ics_removed"] = log.ics_removed.apply(count_items)
    log_vars = [v for v in ["n_bad_chans", "pct_asr_removed", "var_retained", "n_ics_removed"] if v in log.columns]
    keep = ["participant_id", "bad_chans"] + log_vars
    df = df.merge(log[[k for k in keep if k in log.columns]], on="participant_id", how="left")
    print(f"Recordings: {len(df)}; matched to a preprocessing log: {df.n_bad_chans.notna().sum() if 'n_bad_chans' in df else 0}; "
          f"to QC2: {df[QC2_VARS[0]].notna().sum()}")

    # ---- A. Quality correlations within age x condition ------------------
    qvars = log_vars + [v for v in QC2_VARS if v in df.columns] + ["unlabeled"]
    rows = []
    for v in qvars:
        for c in CLASSES:
            rhos = []
            for tp in AGES:
                for cd in CONDS:
                    d = df[(df.timepoint == tp) & (df.condition == cd)][[cov[c], v]].dropna()
                    if len(d) > 30 and d[v].nunique() > 2:
                        rhos.append(stats.spearmanr(d[cov[c]], d[v])[0])
            rows.append({"variable": v, "class": c, "mean_rho": np.mean(rhos) if rhos else np.nan,
                         "min_rho": np.min(rhos) if rhos else np.nan, "max_rho": np.max(rhos) if rhos else np.nan})
    A = pd.DataFrame(rows)
    A.to_csv(os.path.join(OUT_DIR, "A_quality_correlations.csv"), index=False)
    piv = A.pivot(index="variable", columns="class", values="mean_rho").reindex(index=qvars, columns=CLASSES)
    print("\nA. Spearman rho, coverage vs quality (mean over the 6 age x condition cells)")
    print(piv.round(3).to_string())

    # ---- B. Channel analysis ---------------------------------------------
    B = pd.DataFrame()
    if "bad_chans" in df.columns:
        bad = df.bad_chans.fillna("").astype(str)
        flags = pd.DataFrame({c: bad.str.contains(rf"(?<![A-Za-z0-9]){re.escape(c)}(?![A-Za-z0-9])", regex=True)
                              for c in ch})
        n_bad_parsed = flags.sum(1).values
        age_d = pd.get_dummies(df.timepoint)[["10m", "3y"]].astype(float).values
        cond_d = (df.condition == "social").astype(float).values
        rows = []
        for c in ch:
            fb = flags[c].astype(float).values
            n_sess = int(df.loc[flags[c], ["participant_id"]].drop_duplicates().shape[0])
            if n_sess < MIN_BAD:
                continue
            for k, cls in enumerate(CLASSES):
                y = df[cov[cls]].values.astype(float)
                beta, p = ols_first(y, np.c_[fb, age_d, cond_d, n_bad_parsed - fb])
                rows.append({"channel": c, "class": cls, "n_sessions_bad": n_sess,
                             "pct_cov_change": 100 * beta / np.nanmean(y), "p": p,
                             "abs_template_loading": abs(T[k, ch.index(c)])})
        B = pd.DataFrame(rows)
        if len(B):
            B["q_fdr"] = bh(B.p.values)
            B.to_csv(os.path.join(OUT_DIR, "B_channel_effects.csv"), index=False)
            sig = B[B.q_fdr < 0.05]
            print(f"\nB. Channel effects (channels bad in >= {MIN_BAD} sessions: {B.channel.nunique()})")
            print("   significant (FDR q<.05) channel x class effects per class:")
            print("   " + ", ".join(f"{c} {int((sig['class'] == c).sum())}" for c in CLASSES))
            m7 = B[B["class"] == M7].sort_values("p").head(10)
            print(f"   strongest effects on {M7}:")
            print(m7[["channel", "n_sessions_bad", "pct_cov_change", "q_fdr", "abs_template_loading"]].round(3).to_string(index=False))
            print("   across channels, effect vs |template loading| (Spearman rho):")
            print("   " + ", ".join(
                f"{c} {stats.spearmanr(B[B['class'] == c].abs_template_loading, B[B['class'] == c]['pct_cov_change'])[0]:+.2f}"
                for c in CLASSES))
    else:
        print("\nB. skipped: no bad_chans column in the preprocessing logs")

    # ---- C. Session vs trait ---------------------------------------------
    rows = []
    for c in CLASSES:
        w = df.pivot_table(index=["base_id", "timepoint"], columns="condition", values=cov[c]).dropna()
        within = stats.spearmanr(w["social"], w["nonsocial"])[0]
        v = df.groupby(["base_id", "timepoint"])[cov[c]].mean().unstack("timepoint")
        r_5_10 = stats.spearmanr(*v[["5m", "10m"]].dropna().T.values)[0] if {"5m", "10m"} <= set(v) else np.nan
        r_10_3 = stats.spearmanr(*v[["10m", "3y"]].dropna().T.values)[0] if {"10m", "3y"} <= set(v) else np.nan
        rows.append({"class": c, "within_visit_social_vs_nonsocial": within,
                     "across_visits_5m_vs_10m": r_5_10, "across_visits_10m_vs_3y": r_10_3,
                     "ratio_across_to_within_5m10m": r_5_10 / within if within else np.nan})
    C = pd.DataFrame(rows)
    C.to_csv(os.path.join(OUT_DIR, "C_session_vs_trait.csv"), index=False)
    print("\nC. Coverage stability (Spearman rho): same session vs different visits of the same child")
    print(C.round(3).to_string(index=False))
    # ---- D. Within-session agreement by visit -----------------------------
    measures = {"coverage": "timecov", "duration": "meandurs", "occurrence": "occurrences"}
    rows = []
    for tp in AGES:
        d = df[df.timepoint == tp]
        for m, suf in measures.items():
            for c in CLASSES:
                w = d.pivot_table(index="base_id", columns="condition", values=f"{c}_{suf}").dropna()
                rows.append({"timepoint": tp, "measure": m, "class": c, "n": len(w),
                             "rho": stats.spearmanr(w["social"], w["nonsocial"])[0]})
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT_DIR, "D_within_session_agreement.csv"), index=False)
    print("\nD. Within-session agreement (social vs nonsocial, same visit; Spearman rho)")
    print(D.pivot_table(index="class", columns=["measure", "timepoint"], values="rho").round(2).to_string())
    for m in measures:
        r = D[D.measure == m].rho
        print(f"   {m:10s} range over maps and visits: {r.min():.2f}-{r.max():.2f}")
    print(f"\nTables: {OUT_DIR}")


if __name__ == "__main__":
    main()
