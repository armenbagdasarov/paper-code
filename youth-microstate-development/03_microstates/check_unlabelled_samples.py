"""
check_unlabelled_samples.py
===========================
Are the unlabelled samples in the 7-map backfit a sign of dirty data,
or a consequence of the backfit settings (min_corr 0.50 applied to every
sample, before smoothing)?

Four checks, then a verdict. Uses only saved outputs (no EEG is reloaded).

  1. Real vs surrogate. The surrogates come from the same recordings
     with transient artifacts (blinks, movement bursts, any non-stationary
     junk) scrambled by phase randomisation. If surrogates have a similar
     unlabelled share, the unlabelled samples come from the spectral/spatial
     structure plus the threshold, not from artifacts.
  2. Where unlabelled samples sit in GFP. Each sample's percentile within its
     own recording's GFP distribution. Weak-field troughs (low percentiles) are
     benign: the topography there is mostly noise. Unlabelled samples at HIGH
     GFP would point to artifacts. Also split into edge gaps (touching a run
     boundary) and interior gaps.
  3. Does the unlabelled share track data quality? Spearman rho with the QC2
     metrics (max/median GFP ratio, max/median channel RMSE ratio, GMD, GFP-GMD
     correlation, GFP peak rate), within visit x condition, and with age.
  4. Does it matter for the results? (a) Within visit, rho of the unlabelled
     share with each map's coverage and duration; (b) does the real-minus-
     surrogate difference in mean duration grow with the unlabelled share
     (would dirtier recordings deviate more from their surrogate?); (c) the
     visit means and age changes of every measure in the cleanest vs the
     least clean half of recordings (split at the median within visit x
     condition).

Inputs (all saved earlier):
  backfit/7map/sequences/                 labels, gfp, run_starts (real)
  backfit/7map_surrogate/sequences/       labels, run_starts (surrogate)
  backfit/7map/backfit_7map.csv, backfit/7map_surrogate/surrogate_7map.csv
  04_trimmed/<tp>/qc2_metrics/<tp>_<cond>_qc2_output.csv (preprocessing output)

Usage:
  python check_unlabelled_samples.py
Output: OUTPUT_ROOT/backfit/7map/unlabelled_diagnostics/
"""

import os
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from config import OUTPUT_ROOT, qc2_metrics_path, TOTAL_CORES

REAL_SEQ = os.path.join(OUTPUT_ROOT, "backfit", "7map", "sequences")
SUR_SEQ = os.path.join(OUTPUT_ROOT, "backfit", "7map_surrogate", "sequences")
REAL_CSV = os.path.join(OUTPUT_ROOT, "backfit", "7map", "backfit_7map.csv")
SUR_CSV = os.path.join(OUTPUT_ROOT, "backfit", "7map_surrogate", "surrogate_7map.csv")
OUT = os.path.join(OUTPUT_ROOT, "backfit", "7map", "unlabelled_diagnostics")
NAMES = ["S1", "S2", "S3", "S4", "S5", "Infant", "M7"]
AGES, CONDS = ["5m", "10m", "3y"], ["nonsocial", "social"]
QC_METRICS = ["max_median_GFP_ratio", "max_median_chan_RMSE_ratio", "mean_GMD", "peak_GMD_mean",
              "GFP_GMD_corr", "gfp_peak_rate_per_epoch"]
pd.set_option("display.width", 220); pd.set_option("display.max_columns", None)


# ---------------------------------------------------------------------------
# Per recording, from the saved sequences
# ---------------------------------------------------------------------------
def gaps(lab, run_starts):
    """Unlabelled stretches: (start, end, is_edge) with is_edge = touches a run boundary."""
    bounds = list(run_starts) + [len(lab)]
    out = []
    for s, e in zip(bounds[:-1], bounds[1:]):
        bad = (lab[s:e] < 0).astype(np.int8)
        d = np.diff(np.r_[0, bad, 0])
        for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            out.append((s + a, s + b, a == 0 or b == e - s))
    return out


def process(fname):
    try:
        zr = np.load(os.path.join(REAL_SEQ, fname))
        lab, gfp, starts, sf = zr["labels"].astype(np.int16), zr["gfp"].astype(float), zr["run_starts"], float(zr["sfreq"])
        sur = None
        sp = os.path.join(SUR_SEQ, fname)
        if os.path.exists(sp):
            sur = np.load(sp)["labels"].astype(np.int16)
        pct = (np.argsort(np.argsort(gfp)) + 0.5) / len(gfp) * 100      # within-recording GFP percentile
        un = lab < 0
        g = gaps(lab, starts)
        edge = np.zeros(len(lab), bool)
        for a, b, is_edge in g:
            if is_edge:
                edge[a:b] = True
        interior = un & ~edge
        top10 = pct >= 90
        key = fname[:-4]
        tp_cond, pid = key.split("__", 1)
        tp, cond = tp_cond.split("_", 1)
        glen = np.array([(b - a) / sf * 1000 for a, b, e in g if not e]) if g else np.array([])
        return {
            "key": key, "participant_id": pid, "timepoint": tp, "condition": cond,
            "unl_pct": 100 * un.mean(), "unl_edge_pct": 100 * edge.mean(), "unl_interior_pct": 100 * interior.mean(),
            "unl_pct_sur": 100 * (sur < 0).mean() if sur is not None else np.nan,
            "unl_gfp_pct_median": np.median(pct[un]) if un.any() else np.nan,
            "unl_interior_gfp_pct_median": np.median(pct[interior]) if interior.any() else np.nan,
            "unl_share_in_bottom_quartile": 100 * np.mean(pct[un] < 25) if un.any() else np.nan,
            "unl_share_in_top_decile": 100 * np.mean(pct[un] >= 90) if un.any() else np.nan,
            "top_decile_gfp_unlabelled_pct": 100 * un[top10].mean(),
            "interior_gap_median_ms": np.median(glen) if len(glen) else np.nan,
            "interior_gap_p90_ms": np.percentile(glen, 90) if len(glen) else np.nan,
        }
    except Exception as e:
        return {"key": fname[:-4], "error": repr(e)[:200]}


# ---------------------------------------------------------------------------
def tidy(df):
    df = df.rename(columns={c: c.replace("3y_", "M7_", 1) for c in df.columns if c.startswith("3y_")})
    df["participant_id"] = df.participant_id.astype(str).str.strip()
    df["key"] = df.timepoint + "_" + df.condition + "__" + df.participant_id
    for n in NAMES:
        df[f"{n}_coverage"] = 100 * df[f"{n}_timecov"]
        df[f"{n}_duration"] = 1000 * df[f"{n}_meandurs"]
    return df


def rho(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    return spearmanr(x[ok], y[ok])[0] if ok.sum() > 20 else np.nan


def main():
    os.makedirs(OUT, exist_ok=True)
    files = sorted(f for f in os.listdir(REAL_SEQ) if f.endswith(".npz"))
    with ProcessPoolExecutor(max_workers=TOTAL_CORES) as ex:
        rec = pd.DataFrame(list(ex.map(process, files, chunksize=8)))
    if "error" in rec:
        bad = rec[rec.error.notna()]
        print(f"{len(bad)} files failed; first: {bad.error.iloc[0] if len(bad) else ''}")
        rec = rec[rec.error.isna()].drop(columns="error")
    rec.to_csv(os.path.join(OUT, "unlabelled_by_recording.csv"), index=False)
    by = ["timepoint", "condition"]
    order = lambda d: d.reindex(AGES, level=0)
    verdict = []

    # ---- 1. real vs surrogate ----------------------------------------------
    print("=== 1. Unlabelled share: real vs spectrum-preserving surrogate (% of samples, median) ===")
    t1 = rec.groupby(by)[["unl_pct", "unl_pct_sur", "unl_edge_pct", "unl_interior_pct"]].median()
    t1["sur_over_real"] = t1.unl_pct_sur / t1.unl_pct
    print(order(t1).round(2))
    r_rs = rho(rec.unl_pct.values, rec.unl_pct_sur.values)
    ratio = np.nanmedian(rec.unl_pct_sur / rec.unl_pct)
    print(f"Across recordings: rho(real, surrogate unlabelled share) = {r_rs:.2f}; median surrogate/real = {ratio:.2f}")
    verdict.append(("Surrogates (artifacts scrambled) have a similar unlabelled share",
                    ratio >= 0.8, f"surrogate/real = {ratio:.2f} (>= 0.80 expected if not artifact-driven)"))

    # ---- 2. GFP position ----------------------------------------------------
    print("\n=== 2. Where unlabelled samples sit in each recording's GFP distribution (median over recordings) ===")
    cols2 = ["unl_gfp_pct_median", "unl_interior_gfp_pct_median", "unl_share_in_bottom_quartile",
             "unl_share_in_top_decile", "top_decile_gfp_unlabelled_pct", "interior_gap_median_ms", "interior_gap_p90_ms"]
    print(order(rec.groupby(by)[cols2].median()).round(1))
    print("(GFP percentile 50 = typical; bottom quartile would hold 25% of samples by chance, top decile 10%)")
    gp = np.nanmedian(rec.unl_gfp_pct_median)
    td = np.nanmedian(rec.unl_share_in_top_decile)
    verdict.append(("Unlabelled samples sit at weak-field moments (GFP troughs)",
                    gp < 35 and td < 5, f"median GFP percentile {gp:.0f}; {td:.1f}% of them in the top GFP decile"))

    # ---- 3. data quality ----------------------------------------------------
    print("\n=== 3. Unlabelled share vs QC2 data-quality metrics (Spearman rho within visit x condition) ===")
    qc = []
    for tp in AGES:
        for c in CONDS:
            p = qc2_metrics_path(tp, c)
            if os.path.exists(p):
                q = pd.read_csv(p)
                q["participant_id"] = q.participant_id.astype(str).str.strip()
                q["timepoint"], q["condition"] = tp, c
                qc.append(q[["participant_id", "timepoint", "condition"] + [m for m in QC_METRICS if m in q]])
    worst_qc = np.nan
    if qc:
        q = pd.concat(qc, ignore_index=True)
        m = rec.merge(q, on=["participant_id", "timepoint", "condition"])
        print(f"Recordings matched to QC2 metrics: {len(m)} of {len(rec)}")
        t3 = m.groupby(by).apply(lambda d: pd.Series({k: rho(d.unl_pct.values, d[k].values)
                                                      for k in QC_METRICS if k in d}))
        print(order(t3).round(2))
        worst_qc = np.nanmax(np.abs(t3.values))
    else:
        print("QC2 tables not found; skipped")
    real = tidy(pd.read_csv(REAL_CSV))
    ages = real[["key", "age_months"]] if "age_months" in real else None
    if ages is not None:
        mm = rec.merge(ages, on="key")
        print("\nUnlabelled share vs age within visit (rho):",
              {tp: round(rho(d.unl_pct.values, d.age_months.values), 2) for tp, d in mm.groupby("timepoint")})
    verdict.append(("Unlabelled share does not track data-quality metrics",
                    np.isfinite(worst_qc) and worst_qc < 0.3, f"largest |rho| with a QC2 metric = {worst_qc:.2f} (< .30 expected)"))

    # ---- 4. does it matter? -------------------------------------------------
    meas = [f"{n}_{v}" for n in NAMES for v in ("coverage", "duration")]
    d = real.merge(rec[["key", "unl_pct"]], on="key")
    print("\n=== 4a. Unlabelled share vs each microstate measure within visit (Spearman rho, median over conditions) ===")
    t4 = d.groupby(by).apply(lambda g: pd.Series({k: rho(g.unl_pct.values, g[k].values) for k in meas}))
    t4a = t4.groupby(level=0).median().reindex(AGES).T
    print(t4a.round(2))
    if os.path.exists(SUR_CSV):
        s = tidy(pd.read_csv(SUR_CSV))
        ds = d.merge(s[["key"] + [f"{n}_duration" for n in NAMES]], on="key", suffixes=("", "_sur"))
        diff = np.mean([np.log(ds[f"{n}_duration"] / ds[f"{n}_duration_sur"]) for n in NAMES], axis=0)
        ds["dur_real_minus_sur"] = np.abs(diff)
        r4b = {tp: round(rho(g.unl_pct.values, g.dur_real_minus_sur.values), 2) for tp, g in ds.groupby("timepoint")}
        print("\n=== 4b. Does |real - surrogate| mean duration (log ratio, averaged over maps) grow with the unlabelled share? ===")
        print("rho by visit:", r4b, "(near 0 = cleaner and noisier recordings match their surrogates equally well)")
    d["half"] = d.groupby(by).unl_pct.transform(
        lambda v: np.where(v.rank(method="first") <= len(v) / 2, "cleaner", "noisier"))
    means = d.groupby(["half", "timepoint"])[meas].mean()
    ch = []
    for half in ("cleaner", "noisier"):
        mh = means.loc[half]
        for a, b in (("5m", "10m"), ("10m", "3y")):
            if a in mh.index and b in mh.index:
                ch.append((mh.loc[b] - mh.loc[a]).rename(f"{half} {a}->{b}"))
    ch = pd.DataFrame(ch).T
    print("\n=== 4c. Age changes in each measure: cleaner vs noisier half of recordings (coverage in points, duration in ms) ===")
    print(ch.round(2))
    agree = []
    for a, b in (("5m", "10m"), ("10m", "3y")):
        x, y = ch.get(f"cleaner {a}->{b}"), ch.get(f"noisier {a}->{b}")
        if x is not None and y is not None:
            agree.append(np.corrcoef(x, y)[0, 1])
            same_sign = np.mean(np.sign(x) == np.sign(y))
            print(f"  {a}->{b}: correlation of changes across measures, cleaner vs noisier = {agree[-1]:.2f}; same sign for {100 * same_sign:.0f}% of measures")
    verdict.append(("Age effects are the same in cleaner and noisier recordings",
                    len(agree) > 0 and min(agree) > 0.8, f"agreement r = {', '.join(f'{v:.2f}' for v in agree)} (> .80 expected)"))
    max4a = np.nanmax(np.abs(t4a.values))
    verdict.append(("Unlabelled share is not strongly tied to microstate measures",
                    max4a < 0.3, f"largest |rho| = {max4a:.2f} (< .30 expected)"))

    # ---- verdict ------------------------------------------------------------
    print("\n=== VERDICT ===")
    for name, ok, detail in verdict:
        print(f"  [{'PASS' if ok else 'CHECK'}] {name}: {detail}")
    n_ok = sum(ok for _, ok, _ in verdict)
    if n_ok == len(verdict):
        print("\nAll checks pass: the unlabelled share reflects the min_corr threshold at weak-field moments,\n"
              "not dirty data. Re-preprocessing is not indicated.")
    else:
        print(f"\n{len(verdict) - n_ok} check(s) flagged: look at those before deciding; a flag in 1 or 2 points to\n"
              "artifacts, a flag in 3 or 4 to data quality affecting results.")
    t1.to_csv(os.path.join(OUT, "real_vs_surrogate.csv"))
    print("\nSaved to", OUT)


if __name__ == "__main__":
    main()
