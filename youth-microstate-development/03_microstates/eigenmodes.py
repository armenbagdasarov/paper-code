"""
eigenmodes.py
=============
Cross-spectral eigenmodes, eigenmode brain age and the stability of the
remaining microstate component (Supplementary Methods S16, Supplementary
Fig. S4, Supplementary Table S3).

Cross-spectra come from cross_spectra.py. Their real part is normalised to
the recording's total power and summed within the spectral bands of S8:
  slow 2-4, theta 4-6, low alpha 6-9, high alpha 9-12, beta 12-18 Hz
  (1-Hz bins 2-3, 4-5, 6-8, 9-11, 12-18).

A  Eigenmodes vs maps (all recordings): top 7 eigenvectors of the average
   cross-spectrum per band, best-matching map (|r|) and share of power;
   Supplementary Fig. S4.
B  Eigenmode power as a brain-age predictor (10 folds grouped by child; the
   eigenvector basis and the ridge models are learned in the training folds).
   Features = log share of power along each of the 7 eigenvectors in each
   band (35). Sets: EIG, MS, SPEC, SPEC+EIG, SPEC+EIG+MS.
C  Does eigenmode power explain the stable microstate component? The
   microstate gap residualised on the spectral gap and the 5 whole-scalp and
   20 regional spectral measures (gap_MSbeyond_regional, brain_age.R)
   is further residualised on the eigenmode gap and the 35 eigenmode
   features: cross-fitted (ridge per visit x condition, trained on training
   children, applied to held-out children) and in sample (OLS). Stability
   across conditions and visits: Spearman, 2,000 child bootstrap resamples.

Input:  OUTPUT_ROOT/eigenmodes/csd/, OUTPUT_ROOT/analysis/maturity_index/,
        OUTPUT_ROOT/analysis/youth_ms_analysis_wide.csv,
        OUTPUT_ROOT/spectral/spectral_measures.csv,
        OUTPUT_ROOT/stage2/template_7map/export/template_7map_maps.csv
Output: OUTPUT_ROOT/eigenmodes/paper/, OUTPUT_ROOT/figures/figS4_eigenmodes_vs_maps

Usage:
  python eigenmodes.py
"""
import os, time, warnings
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from scipy.stats import spearmanr, pearsonr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold

from config import OUTPUT_ROOT

CACHE = os.path.join(OUTPUT_ROOT, "eigenmodes", "csd")
OUT = os.path.join(OUTPUT_ROOT, "eigenmodes", "paper")
FIG_DIR = os.path.join(OUTPUT_ROOT, "figures")
GAPS = os.path.join(OUTPUT_ROOT, "analysis", "maturity_index", "maturity_gaps_by_recording.csv")
MS_PATH = os.path.join(OUTPUT_ROOT, "analysis", "youth_ms_analysis_wide.csv")
SPEC_PATH = os.path.join(OUTPUT_ROOT, "spectral", "spectral_measures.csv")
TPL = os.path.join(OUTPUT_ROOT, "stage2", "template_7map", "export", "template_7map_maps.csv")
N_BOOT, SEED, K = 2000, 20261124, 7
MAPS = ["S1", "S2", "S3", "S4", "S5", "Infant", "M7"]; F = np.arange(1, 21)
BANDS = {"slow (2-4 Hz)": (2, 3), "theta (4-6 Hz)": (4, 5), "low alpha (6-9 Hz)": (6, 8),
         "high alpha (9-12 Hz)": (9, 11), "beta (12-18 Hz)": (12, 18)}
ALPHAS = np.logspace(-3, 4, 30)
COL = {"S1": "#3B6FB6", "S2": "#2A9D8F", "S3": "#7FB8DA", "S4": "#9B72B0", "S5": "#E9A23B", "Infant": "#D1495B", "M7": "#8A8A8A"}
pd.set_option("display.width", 220); pd.set_option("display.max_columns", None)


def fit_predict(Xtr, ytr, gtr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12
    m = RidgeCV(alphas=ALPHAS, cv=list(GroupKFold(5).split(Xtr, ytr, gtr))).fit((Xtr - mu) / sd, ytr)
    return m.predict((Xte - mu) / sd)


def basis_from(Sb_mean):
    out = []
    for j in range(len(BANDS)):
        w, V = np.linalg.eigh(Sb_mean[j]); out.append((w[::-1], V[:, ::-1][:, :K]))
    return out


def eig_features(Sb, basis):
    return np.hstack([np.log(np.einsum("ik,rij,jk->rk", V, Sb[:, j], V)) for j, (_, V) in enumerate(basis)])


def bias_correct(g, y, vc):
    out = np.empty_like(g)
    for v in np.unique(vc):
        i = vc == v; b = np.polyfit(y[i], g[i], 1); out[i] = g[i] - np.polyval(b, y[i])
    return out


def main():
    t0 = time.time(); os.makedirs(OUT, exist_ok=True); os.makedirs(FIG_DIR, exist_ok=True)
    gp = pd.read_csv(GAPS); gp["participant_id"] = gp.participant_id.astype(str).str.strip()
    ms = pd.read_csv(MS_PATH); ms["participant_id"] = ms.participant_id.astype(str).str.strip()
    rec = gp.merge(ms[["participant_id", "condition", "base_id"] + [f"{m}_timecov" for m in MAPS] + [f"{m}_meandurs" for m in MAPS]],
                   on=["participant_id", "condition"])
    for m in MAPS:
        rec[f"ms_{m}_cov"] = 100 * rec[f"{m}_timecov"]; d = 1000 * rec[f"{m}_meandurs"]
        d[(rec[f"{m}_timecov"] == 0) | d.isna()] = np.nan
        rec[f"ms_{m}_dur"] = d.fillna(d.groupby(rec.timepoint).transform("median"))
    sp = pd.read_csv(SPEC_PATH); sp = sp[sp.region == "all"].copy(); sp["rel_alpha"] = sp.rel_low_alpha + sp.rel_high_alpha
    SP = ["cog", "peak_height", "rel_slow", "rel_theta", "rel_alpha"]
    sp["participant_id"] = sp.participant_id.astype(str).str.strip()
    rec = rec.merge(sp[["participant_id", "condition"] + SP].rename(columns={c: f"spec_{c}" for c in SP}), on=["participant_id", "condition"])
    rec["key"] = rec.timepoint + "_" + rec.condition + "__" + rec.participant_id + "_" + rec.condition + "_trimmed120"
    rec = rec[[os.path.exists(f"{CACHE}/{k}.npz") for k in rec.key]].dropna(subset=["gap_MS", "gap_MSbeyond_regional"]).reset_index(drop=True)
    print(f"{len(rec)} recordings, {rec.child.nunique()} children", flush=True)

    Sb = np.empty((len(rec), len(BANDS), 32, 32)); ch = None
    for i, k in enumerate(rec.key):
        z = np.load(f"{CACHE}/{k}.npz"); ch = list(z["ch"]) if ch is None else ch; assert list(z["ch"]) == ch
        S = np.real(z["C"].astype(complex)); S = S / np.trace(S, axis1=1, axis2=2).sum()
        Sb[i] = np.stack([S[(F >= lo) & (F <= hi)].sum(0) for lo, hi in BANDS.values()])
    print(f"cross-spectra loaded [{(time.time()-t0)/60:.1f} min]", flush=True)
    T = pd.read_csv(TPL, index_col=0).rename(index={"3y": "M7"}); Tm = T.loc[MAPS, ch].values
    Tm = Tm - Tm.mean(1, keepdims=True); Tm /= np.linalg.norm(Tm, axis=1, keepdims=True)

    # ---------------- A
    full = basis_from(Sb.mean(0)); rows = []
    print("\nA) Top 7 eigenmodes per band (all recordings): share of power, best-matching map |r|")
    for j, b in enumerate(BANDS):
        w, V = full[j]; sh = w / w.sum()
        for k in range(K):
            v = V[:, k] - V[:, k].mean(); v /= np.linalg.norm(v); r = Tm @ v; bi = int(np.argmax(abs(r)))
            rows.append({"band": b, "mode": k + 1, "power_share": sh[k], "best_map": MAPS[bi], "abs_r": abs(r[bi])})
        print(f"  {b}: top 7 = {sh[:K].sum():.1%} of power; " + "; ".join(
            f"m{r_['mode']} {r_['power_share']:.0%} {r_['best_map']} {r_['abs_r']:.2f}" for r_ in rows[-K:]))
    A = pd.DataFrame(rows); A.to_csv(f"{OUT}/eigenmodes_vs_maps.csv", index=False)
    pm = []
    for i, m in enumerate(MAPS):
        bb = (0, None, None)
        for j, b in enumerate(BANDS):
            V = full[j][1]
            for k in range(K):
                v = V[:, k] - V[:, k].mean(); v /= np.linalg.norm(v); r = abs(Tm[i] @ v)
                if r > bb[0]: bb = (r, b, k + 1)
        pm.append({"map": m, "best_single_mode_r": bb[0], "band": bb[1], "mode": bb[2]})
    for i, m in enumerate(MAPS):   # share of each map inside the top-3 modes of its best band
        pm[i]["share_in_top3_best_band"] = max(np.linalg.norm(np.linalg.qr(full[j][1][:, :3] - full[j][1][:, :3].mean(0))[0].T @ Tm[i]) ** 2
                                               for j in range(len(BANDS)))
    PM = pd.DataFrame(pm); PM.to_csv(f"{OUT}/map_best_eigenmode.csv", index=False)
    print("  Per map: best single eigenmode and share of the map inside the top 3 eigenmodes (best band):\n" + PM.round(3).to_string(index=False))
    try:
        import mne, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        info = mne.create_info(ch, 256, "eeg"); info.set_montage("standard_1020")
        fig, ax = plt.subplots(len(BANDS) + 1, K, figsize=(15, 15))
        for i, m in enumerate(MAPS):
            mne.viz.plot_topomap(Tm[i], info, axes=ax[0, i], show=False, cmap="RdBu_r", contours=0, sensors=False)
            ax[0, i].set_title(m, color=COL[m], fontsize=15, weight="bold")
        ax[0, 0].text(-0.45, 0.5, "Microstate\nmaps", transform=ax[0, 0].transAxes, ha="right", va="center", fontsize=13, weight="bold")
        for j, b in enumerate(BANDS):
            w, V = full[j]; sh = w / w.sum()
            for k in range(K):
                v = V[:, k] - V[:, k].mean(); v /= np.linalg.norm(v); r = Tm @ v; bi = int(np.argmax(abs(r))); v = v * np.sign(r[bi])
                a = ax[j + 1, k]; mne.viz.plot_topomap(v, info, axes=a, show=False, cmap="RdBu_r", contours=0, sensors=False)
                good = abs(r[bi]) >= 0.80
                a.set_xlabel(f"mode {k+1} ({sh[k]:.0%})\n" + (f"≈ {MAPS[bi]}  |r| = {abs(r[bi]):.2f}" if good else "no match"),
                             fontsize=10, color=COL[MAPS[bi]] if good else "#777777", weight="bold" if good else "normal")
            ax[j + 1, 0].text(-0.45, 0.5, b.replace(" (", "\n("), transform=ax[j + 1, 0].transAxes, ha="right", va="center", fontsize=12, weight="bold")
        plt.tight_layout(rect=(0.06, 0, 1, 1)); fig.savefig(f"{FIG_DIR}/figS4_eigenmodes_vs_maps.png", dpi=300); fig.savefig(f"{FIG_DIR}/figS4_eigenmodes_vs_maps.pdf")
        print("  figure saved", flush=True)
    except Exception as e:
        print("  figure failed:", e)

    # ---------------- B
    y = np.log(rec.age_months.values); groups = rec.child.values; vc = (rec.timepoint + "_" + rec.condition).values
    tp = rec.timepoint.values
    MSX = rec[[c for c in rec if c.startswith("ms_")]].values; SPX = rec[[c for c in rec if c.startswith("spec_")]].values
    folds = list(GroupKFold(10).split(rec, y, groups))
    SETS = {"EIG": ("E",), "MS": ("M",), "SPEC": ("S",), "SPEC+EIG": ("S", "E"), "SPEC+EIG+MS": ("S", "E", "M")}
    pred = {s: np.full(len(rec), np.nan) for s in SETS}; EF = np.full((len(rec), len(BANDS) * K), np.nan)
    for f, (tr, te) in enumerate(folds):
        E = eig_features(Sb, basis_from(Sb[tr].mean(0))); EF[te] = E[te]
        blk = {"E": E, "M": MSX, "S": SPX}
        for s, parts in SETS.items():
            X = np.hstack([blk[p] for p in parts]); pred[s][te] = fit_predict(X[tr], y[tr], groups[tr], X[te])
        print(f"  fold {f+1}/10 [{(time.time()-t0)/60:.1f} min]", flush=True)
    rows = []
    for s in SETS:
        r_vis = {v: pearsonr(y[tp == v], pred[s][tp == v])[0] for v in ["5m", "10m", "3y"]}
        rows.append({"set": s, "r_overall": pearsonr(y, pred[s])[0], "MAE_months": np.median(np.abs(np.exp(pred[s]) - rec.age_months)),
                     **{f"r_{v}": r_vis[v] for v in r_vis}})
    B = pd.DataFrame(rows); B.to_csv(f"{OUT}/brain_age_accuracy.csv", index=False)
    print("\nB) Age prediction (out of fold; r within each visit, conditions pooled)"); print(B.round(3).to_string(index=False))
    kids = {k: np.array(v) for k, v in rec.groupby("child").indices.items()}; kk = list(kids)
    def within(s, idx): return np.mean([pearsonr(y[idx][tp[idx] == v], pred[s][idx][tp[idx] == v])[0] for v in ["5m", "10m", "3y"]])
    rng = np.random.default_rng(SEED); alli = np.arange(len(rec))
    for a, b in [("SPEC+EIG", "SPEC+EIG+MS"), ("MS", "EIG"), ("SPEC", "SPEC+EIG")]:
        bs = []
        for _ in range(500):
            idx = np.concatenate([kids[kk[i]] for i in rng.choice(len(kk), len(kk))]); bs.append(within(b, idx) - within(a, idx))
        print(f"  mean within-visit r, {b} minus {a}: {within(b, alli) - within(a, alli):+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
    gapE = bias_correct(pred["EIG"] - y, y, vc)

    # ---------------- C
    Z = np.column_stack([gapE, EF]); base = rec.gap_MSbeyond_regional.values
    cross = np.full(len(rec), np.nan); ins = np.full(len(rec), np.nan)
    for v in np.unique(vc):
        iv = np.where(vc == v)[0]
        for tr, te in folds:
            a, b = np.intersect1d(tr, iv), np.intersect1d(te, iv)
            if len(b): cross[b] = base[b] - fit_predict(Z[a], base[a], groups[a], Z[b])
        A1 = np.column_stack([np.ones(len(iv)), Z[iv]]); ins[iv] = base[iv] - A1 @ np.linalg.lstsq(A1, base[iv], rcond=None)[0]
    rec["gap_EIG"] = gapE; rec["gap_MSbeyond_eig_crossfit"] = cross; rec["gap_MSbeyond_eig_insample"] = ins
    gms = rec.gap_MS.values
    for lab, g in [("regional (Table S3)", base), ("+ eigenmodes, cross-fitted", cross), ("+ eigenmodes, in sample", ins)]:
        print(f"  share of the microstate gap removed, {lab}: {1 - np.var(g) / np.var(gms):.2f}")
    G = ["gap_SPEC", "gap_MS", "gap_EIG", "gap_MSbeyond_regional", "gap_MSbeyond_eig_crossfit", "gap_MSbeyond_eig_insample"]
    cv = rec.pivot_table(index=["child", "timepoint"], columns="condition", values=G).dropna()
    cvis = rec.groupby(["child", "timepoint"])[G].mean().unstack("timepoint")
    out = []; rng = np.random.default_rng(SEED)
    for g in G:
        row = {"gap": g}
        a_, b_ = cv[(g, "social")].values, cv[(g, "nonsocial")].values; ck = cv.index.get_level_values(0).values; uk = np.unique(ck); bs = []
        for _ in range(N_BOOT):
            m = np.isin(ck, rng.choice(uk, len(uk))); bs.append(spearmanr(a_[m], b_[m])[0])
        row["soc_vs_nonsoc"] = f"{spearmanr(a_, b_)[0]:.2f} [{np.percentile(bs, 2.5):.2f}, {np.percentile(bs, 97.5):.2f}]"
        for v1, v2 in [("5m", "10m"), ("10m", "3y"), ("5m", "3y")]:
            d = cvis[[(g, v1), (g, v2)]].dropna().values; bs = []
            for _ in range(N_BOOT):
                i = rng.integers(0, len(d), len(d)); bs.append(spearmanr(d[i, 0], d[i, 1])[0])
            row[f"{v1}-{v2} (n={len(d)})"] = f"{spearmanr(d[:, 0], d[:, 1])[0]:.2f} [{np.percentile(bs, 2.5):.2f}, {np.percentile(bs, 97.5):.2f}]"
        out.append(row)
    C = pd.DataFrame(out); C.to_csv(f"{OUT}/gap_stability.csv", index=False)
    print("\nC) Stability (Spearman rho [95% CI, 2,000 child bootstrap resamples])"); print(C.to_string(index=False))
    rec[["participant_id", "child", "timepoint", "condition", "age_months"] + G].to_csv(f"{OUT}/gaps_by_recording.csv", index=False)
    print(f"\nTotal {(time.time()-t0)/60:.1f} min. Output: {OUT}")


if __name__ == "__main__":
    main()
