"""
brain_age_surrogate_gap.py
==========================
Is the child-level microstate component that survives the spectral, regional
and eigenmode adjustments still spectral? (Supplementary Methods S16.)
Run after eigenmodes.py.

The spectrum-preserving surrogate of each recording
(backfit/7map_surrogate/surrogate_7map.csv) has the recording's
cross-spectrum and nothing else, so its microstate measures contain every
spectral (including fine spatial) contribution to the real measures.

The same 10 child-grouped folds are used throughout; all models are learned
in the training folds and residuals are cross-fitted (ridge per visit x
condition, trained on training children, applied to held-out children).

T1  Beyond the surrogate. The real microstate gap remaining after the
    spectral gap, the 5 whole-scalp and 20 regional spectral measures and the
    eigenmode power is further residualised on the surrogate microstate
    information: the surrogate gap (the real microstate model applied to the
    surrogate's features) and the surrogate's 14 microstate features.
T2  The surrogate's own remainder. The same chain applied to the surrogate
    data (surrogate microstate model and gap, residualised on the same
    spectral, regional and eigenmode information, which is identical for a
    recording and its surrogate). Its stability shows how stable a purely
    spectral remainder is.
Stability: Spearman across conditions and visits, 2,000 child bootstrap
resamples.

Output: OUTPUT_ROOT/eigenmodes/paper/

Usage:
  python brain_age_surrogate_gap.py
"""
import os, time, warnings
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from scipy.stats import spearmanr, pearsonr
from sklearn.model_selection import GroupKFold
import eigenmodes as P

N_BOOT, SEED = 2000, 20261124
SUR = os.path.join(P.OUTPUT_ROOT, "backfit", "7map_surrogate", "surrogate_7map.csv")
SP = ["cog", "peak_height", "rel_slow", "rel_theta", "rel_alpha"]


def ms_features(df):
    df = df.rename(columns=lambda c: "M7_" + c[3:] if c.startswith("3y_") else c)   # surrogate file names M7 "3y"
    out = pd.DataFrame({"participant_id": df.participant_id.astype(str).str.strip(), "condition": df.condition})
    for m in P.MAPS:
        out[f"{m}_cov"] = 100 * df[f"{m}_timecov"].values; d = 1000 * df[f"{m}_meandurs"].values
        d = np.where((df[f"{m}_timecov"].values == 0) | np.isnan(d), np.nan, d)
        s = pd.Series(d); out[f"{m}_dur"] = s.fillna(s.groupby(df.timepoint.values).transform("median")).values
    return out


def crossfit_resid(target, Z, vc, folds, groups):
    res = np.full(len(target), np.nan)
    for v in np.unique(vc):
        iv = np.where(vc == v)[0]
        for tr, te in folds:
            a, b = np.intersect1d(tr, iv), np.intersect1d(te, iv)
            if len(b): res[b] = target[b] - P.fit_predict(Z[a], target[a], groups[a], Z[b])
    return res


def main():
    t0 = time.time(); os.makedirs(P.OUT, exist_ok=True)
    gp = pd.read_csv(P.GAPS); gp["participant_id"] = gp.participant_id.astype(str).str.strip()
    real = ms_features(pd.read_csv(P.MS_PATH)); sur = ms_features(pd.read_csv(SUR))
    msv = [c for c in real if c.endswith(("_cov", "_dur"))]
    sp = pd.read_csv(P.SPEC_PATH); sp["rel_alpha"] = sp.rel_low_alpha + sp.rel_high_alpha
    sp["participant_id"] = sp.participant_id.astype(str).str.strip()
    wide = sp.pivot_table(index=["participant_id", "condition"], columns="region", values=SP)
    wide.columns = [f"sp_{a}_{b}" for a, b in wide.columns]; wide = wide.reset_index()
    rec = (gp.merge(real.rename(columns={c: f"real_{c}" for c in msv}), on=["participant_id", "condition"])
             .merge(sur.rename(columns={c: f"sur_{c}" for c in msv}), on=["participant_id", "condition"])
             .merge(wide, on=["participant_id", "condition"]))
    rec["key"] = rec.timepoint + "_" + rec.condition + "__" + rec.participant_id + "_" + rec.condition + "_trimmed120"
    rec = rec[[os.path.exists(f"{P.CACHE}/{k}.npz") for k in rec.key]]
    rec = rec.dropna(subset=["gap_MS", "gap_SPEC", "gap_MSbeyond_regional"] + [c for c in rec if c.startswith(("real_", "sur_", "sp_"))]).reset_index(drop=True)
    print(f"{len(rec)} recordings, {rec.child.nunique()} children", flush=True)

    Sb = np.empty((len(rec), len(P.BANDS), 32, 32))
    for i, k in enumerate(rec.key):
        S = np.real(np.load(f"{P.CACHE}/{k}.npz")["C"].astype(complex)); S = S / np.trace(S, axis1=1, axis2=2).sum()
        Sb[i] = np.stack([S[(P.F >= lo) & (P.F <= hi)].sum(0) for lo, hi in P.BANDS.values()])
    print(f"cross-spectra loaded [{(time.time()-t0)/60:.1f} min]", flush=True)

    y = np.log(rec.age_months.values); groups = rec.child.values; vc = (rec.timepoint + "_" + rec.condition).values
    XR = rec[[f"real_{c}" for c in msv]].values; XS = rec[[f"sur_{c}" for c in msv]].values
    SPALL = rec[[c for c in rec if c.startswith("sp_")]].values           # 5 whole-scalp + 20 regional
    folds = list(GroupKFold(10).split(rec, y, groups))
    pR, pRonS, pS, pE = (np.full(len(rec), np.nan) for _ in range(4)); EF = np.full((len(rec), len(P.BANDS) * P.K), np.nan)
    for f, (tr, te) in enumerate(folds):
        E = P.eig_features(Sb, P.basis_from(Sb[tr].mean(0))); EF[te] = E[te]
        pE[te] = P.fit_predict(E[tr], y[tr], groups[tr], E[te])
        mu, sd = XR[tr].mean(0), XR[tr].std(0) + 1e-12            # real model, applied to real and surrogate
        from sklearn.linear_model import RidgeCV
        m = RidgeCV(alphas=P.ALPHAS, cv=list(GroupKFold(5).split(XR[tr], y[tr], groups[tr]))).fit((XR[tr] - mu) / sd, y[tr])
        pR[te] = m.predict((XR[te] - mu) / sd); pRonS[te] = m.predict((XS[te] - mu) / sd)
        pS[te] = P.fit_predict(XS[tr], y[tr], groups[tr], XS[te])
        print(f"  fold {f+1}/10 [{(time.time()-t0)/60:.1f} min]", flush=True)
    bc = lambda p: P.bias_correct(p - y, y, vc)
    gR, gRonS, gS, gE = bc(pR), bc(pRonS), bc(pS), bc(pE)
    print(f"\nAge prediction r: real MS model {pearsonr(y, pR)[0]:.3f}; same model on surrogates {pearsonr(y, pRonS)[0]:.3f}; "
          f"surrogate-trained model {pearsonr(y, pS)[0]:.3f}")
    print(f"Real vs surrogate gap (same real model), Spearman: {spearmanr(gR, gRonS)[0]:.2f}")

    spec_eig = np.column_stack([rec.gap_SPEC.values, SPALL, gE, EF])
    # T1: Table S3 chain, then beyond the surrogate
    base = rec.gap_MSbeyond_regional.values
    t1_eig = crossfit_resid(base, np.column_stack([gE, EF]), vc, folds, groups)
    t1_sur = crossfit_resid(t1_eig, np.column_stack([gRonS, XS]), vc, folds, groups)
    t1_suronly = crossfit_resid(rec.gap_MS.values, np.column_stack([gRonS, XS]), vc, folds, groups)
    # T2: same chain on the real gap and on the surrogate (own model and gap), same spectral/eigenmode information
    t2_real = crossfit_resid(gR, spec_eig, vc, folds, groups)
    t2_sur = crossfit_resid(gS, spec_eig, vc, folds, groups)
    rec["gap_MS_paper"] = rec.gap_MS; rec["T1_regional"] = base; rec["T1_plus_eig"] = t1_eig; rec["T1_plus_eig_plus_surrogate"] = t1_sur
    rec["T1_MS_beyond_surrogate_only"] = t1_suronly; rec["T2_real_leftover"] = t2_real; rec["T2_surrogate_leftover"] = t2_sur
    rec["gap_MS_surrogate"] = gS
    v0 = np.var(rec.gap_MS)
    for c in ["T1_regional", "T1_plus_eig", "T1_plus_eig_plus_surrogate", "T1_MS_beyond_surrogate_only"]:
        print(f"  share of the microstate gap removed, {c}: {1 - np.var(rec[c]) / v0:.2f}")
    print(f"  T2 share removed: real {1 - np.var(t2_real)/np.var(gR):.2f}, surrogate {1 - np.var(t2_sur)/np.var(gS):.2f}")

    G = ["gap_MS_paper", "gap_MS_surrogate", "T1_regional", "T1_plus_eig", "T1_plus_eig_plus_surrogate",
         "T1_MS_beyond_surrogate_only", "T2_real_leftover", "T2_surrogate_leftover"]
    cv = rec.pivot_table(index=["child", "timepoint"], columns="condition", values=G).dropna()
    cvis = rec.groupby(["child", "timepoint"])[G].mean().unstack("timepoint")
    out = []; rng = np.random.default_rng(SEED)
    for g in G:
        row = {"gap": g}
        a_, b_ = cv[(g, "social")].values, cv[(g, "nonsocial")].values; ck = cv.index.get_level_values(0).values; uk = np.unique(ck); bs = []
        for _ in range(N_BOOT):
            mm = np.isin(ck, rng.choice(uk, len(uk))); bs.append(spearmanr(a_[mm], b_[mm])[0])
        row["soc_vs_nonsoc"] = f"{spearmanr(a_, b_)[0]:.2f} [{np.percentile(bs, 2.5):.2f}, {np.percentile(bs, 97.5):.2f}]"
        for v1, v2 in [("5m", "10m"), ("10m", "3y"), ("5m", "3y")]:
            d = cvis[[(g, v1), (g, v2)]].dropna().values; bs = []
            for _ in range(N_BOOT):
                i = rng.integers(0, len(d), len(d)); bs.append(spearmanr(d[i, 0], d[i, 1])[0])
            row[f"{v1}-{v2} (n={len(d)})"] = f"{spearmanr(d[:, 0], d[:, 1])[0]:.2f} [{np.percentile(bs, 2.5):.2f}, {np.percentile(bs, 97.5):.2f}]"
        out.append(row)
    O = pd.DataFrame(out); O.to_csv(f"{P.OUT}/surrogate_gap_stability.csv", index=False)
    print("\nStability (Spearman rho [95% CI, 2,000 child bootstrap resamples])"); print(O.to_string(index=False))
    rec[["participant_id", "child", "timepoint", "condition", "age_months"] + G].to_csv(f"{P.OUT}/surrogate_gaps_by_recording.csv", index=False)
    print(f"\nTotal {(time.time()-t0)/60:.1f} min. Output: {P.OUT}")


if __name__ == "__main__":
    main()
