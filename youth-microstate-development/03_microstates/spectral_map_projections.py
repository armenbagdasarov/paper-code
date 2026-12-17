"""
spectral_map_projections.py
===========================
Which frequencies carry each microstate
topography? The 7 template maps are used as spatial filters on the EEG.

For every recording the full cross-spectral matrix S(f) (32 x 32, 2-18 Hz,
0.5 Hz) is estimated once (multitaper, 3 Slepian tapers per 2-s window, same
continuous runs and preprocessed data as spectral_measures.py). The spectrum of any
spatial projection W then follows exactly as diag(W S(f) W^H), so every
analysis below is exact and cheap.

  1. Subspace removal (as in orthogonal-subspace-projection analyses):
     share of whole-head power removed at each frequency when the data are
     projected onto the orthogonal complement of
       maps7    the span of the 7 template maps
       pca7     the recording's own top 7 principal components (time-domain
                covariance): the most variance any 7-dim subspace can remove
       rand7    50 random 7-dim subspaces (average-reference space): chance
     The informative question is not whether the maps remove much power (7
     maps explain ~60-70% of variance by construction) but whether they remove
     MORE power at the dominant frequencies, relative to broadband, than
     variance-matched subspaces do.
  2. Single-map removal: share of power in each band carried by each map's
     direction (t_k' S t_k / trace S), against 200 random single directions;
     and each map's frequency profile (its band shares).
  3. Map-projected spectra: each map's unique time course (least-squares
     unmixing with all 7 maps, pinv(T) x), its relative band power, dominant
     frequency (centre of gravity of above-trend power, 4-12 Hz) and peak
     height. Which rhythms carry which topography, and how this changes from
     5 months to 3 years.

Bands: slow 2-4, theta 4-6, low alpha 6-9, high alpha 9-12, beta 12-18 Hz,
and each recording's dominant band (stage 1 centre of gravity +/- 2 Hz).
Summaries: medians across children by age with 95% bootstrap CIs (children
resampled); 0.02 (2 percentage points of power share) or 5% as the size that
matters.

Usage: (after spectral_measures.py):
  python spectral_map_projections.py
  python spectral_map_projections.py summarise
Output: OUTPUT_ROOT/spectral/map_projections/
"""

import os
import sys
import time
import hashlib
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ARGS = sys.argv[1:]
sys.argv = [sys.argv[0], "7map"]
import backfit as bf

import mne
from scipy.signal import savgol_filter
from scipy.signal.windows import dpss

from config import OUTPUT_ROOT

OUT = os.path.join(OUTPUT_ROOT, "spectral", "map_projections")
SPEC_CSV = os.path.join(OUTPUT_ROOT, "spectral", "spectral_measures.csv")
WIN_S, NW, K = 2.0, 2.0, 3
RANGE = (2.0, 18.0)
BANDS = {"slow": (2, 4), "theta": (4, 6), "low_alpha": (6, 9), "high_alpha": (9, 12), "beta": (12, 18)}
N_RAND7, N_RAND1 = 50, 200
NAMES = ["S1", "S2", "S3", "S4", "S5", "Infant", "M7"]
AGES = ["5m", "10m", "3y"]
AGE_LABEL = {"5m": "5 months", "10m": "10 months", "3y": "3 years"}
CLASS_COL = {"S1": "#3B6FB6", "S2": "#2A9D8F", "S3": "#7FB8DA", "S4": "#9B72B0",
             "S5": "#E9A23B", "Infant": "#D1495B", "M7": "#8A8A8A"}
METH_COL = {"maps7": "#D1495B", "pca7": "#222222", "rand7": "#9AA5B1"}
N_BOOT, SEED = 2000, 20261008
pd.set_option("display.width", 220); pd.set_option("display.max_columns", None)


def nrows(A):
    A = A - A.mean(1, keepdims=True)
    return A / np.linalg.norm(A, axis=1, keepdims=True)


def template(ch_names):
    M = bf.load_template()
    T = M.cluster_centers_
    tch = list(M.info["ch_names"])
    if tch != list(ch_names):
        T = T[:, [tch.index(c) for c in ch_names]]
    return nrows(T)


def cross_spectra(t):
    ep = mne.io.read_epochs_eeglab(t["set_path"], verbose="ERROR"); ep.pick("eeg")
    if len(t["orig_indices"]) != len(ep):
        raise RuntimeError("continuity length mismatch")
    X, sf = ep.get_data(), ep.info["sfreq"]
    n = int(round(WIN_S * sf))
    tap = dpss(n, NW, K)                                   # K x n
    freqs = np.fft.rfftfreq(n, 1 / sf)
    fm = (freqs >= RANGE[0]) & (freqs <= RANGE[1])
    S = np.zeros((fm.sum(), X.shape[1], X.shape[1]), complex)
    C = np.zeros((X.shape[1], X.shape[1])); nw = 0
    for a, b in bf.find_continuous_runs(t["orig_indices"], t["seg_numbers"]):
        run = X[a:b].transpose(1, 0, 2).reshape(X.shape[1], -1)
        for s in range(0, run.shape[1] - n + 1, n):
            w = run[:, s:s + n]; w = w - w.mean(1, keepdims=True)
            F = np.fft.rfft(w[None] * tap[:, None, :], axis=-1)[:, :, fm]     # K x ch x f
            S += np.einsum("kcf,kdf->fcd", F, F.conj())
            C += w @ w.T; nw += 1
    if nw < 2:
        raise RuntimeError("fewer than 2 windows")
    return S / (nw * K), C / nw, freqs[fm], ep.ch_names, nw


def band_mask(f, lo, hi):
    """Half-open [lo, hi) so adjacent bands do not share a bin; the top of the range is included."""
    return (f >= lo) & ((f < hi) | (hi >= RANGE[1]) & (f <= hi))


def peak_measures(f, p):
    lf, lp = np.log10(f), np.log10(np.maximum(p, 1e-30))
    det = savgol_filter(lp - np.polyval(np.polyfit(lf, lp, 1), lf), 5, 2)
    m = band_mask(f, 4, 12)
    pos = np.clip(det[m], 0, None)
    i = np.argmax(det[m])
    return (float((f[m] * pos).sum() / pos.sum()) if pos.sum() > 0 else np.nan,
            float(det[m][i] - max(det[m][:i + 1].min(), det[m][i:].min())))


def rand_subspace(rng, n_ch, k):
    R = rng.standard_normal((n_ch, k)); R -= R.mean(0, keepdims=True)
    Q, _ = np.linalg.qr(R)
    return Q


def process(t, cog):
    try:
        S, C, f, chans, nw = cross_spectra(t)
        T = template(chans)                                     # 7 x ch, avg-ref, unit norm
        n_ch = len(chans)
        tot = np.real(np.einsum("fcc->f", S))
        rng = np.random.default_rng(int(hashlib.sha256((t["participant_id"] + t["condition"]).encode()).hexdigest()[:12], 16))
        bands = dict(BANDS)
        if np.isfinite(cog):
            bands["dominant"] = (cog - 2, cog + 2)

        def removed(P):                                         # share of power in span(P), per freq
            return np.real(np.einsum("cd,fdc->f", P, S)) / tot

        def summarise_curve(r, prefix, row):
            for bn, (lo, hi) in bands.items():
                m = band_mask(f, lo, hi)
                row[f"{prefix}_{bn}"] = float((r[m] * tot[m]).sum() / tot[m].sum())
            row[f"{prefix}_total"] = float((r * tot).sum() / tot.sum())

        base = {"participant_id": t["participant_id"], "base_id": t["base_id"], "timepoint": t["timepoint"],
                "condition": t["condition"], "n_windows": nw, "cog": cog}
        rows = []
        # 1. subspace removal
        Pm = T.T @ np.linalg.solve(T @ T.T, T)
        ev, V = np.linalg.eigh(C); Vp = V[:, ::-1][:, :7]
        Pp = Vp @ Vp.T
        rr = np.array([removed(Q @ Q.T) for Q in (rand_subspace(rng, n_ch, 7) for _ in range(N_RAND7))])
        for meth, r in (("maps7", removed(Pm)), ("pca7", removed(Pp)), ("rand7", rr.mean(0)),
                        ("rand7_p95", np.percentile(rr, 95, 0))):
            row = {**base, "analysis": "subspace", "item": meth}
            summarise_curve(r, "removed", row)
            row.update({f"f{fq:g}": v for fq, v in zip(f, r)})
            rows.append(row)
        # 2. single-map removal
        r1 = np.array([removed(np.outer(q, q)) for q in (rand_subspace(rng, n_ch, 1)[:, 0] for _ in range(N_RAND1))])
        for k, nm in enumerate(NAMES):
            row = {**base, "analysis": "single", "item": nm}
            summarise_curve(removed(np.outer(T[k], T[k])), "removed", row)
            rows.append(row)
        for nm, r in (("random_mean", r1.mean(0)), ("random_p95", np.percentile(r1, 95, 0))):
            row = {**base, "analysis": "single", "item": nm}
            summarise_curve(r, "removed", row)
            rows.append(row)
        # 3. map-projected (least-squares unmixed) spectra
        A = np.linalg.pinv(T.T)                                 # 7 x ch
        P = np.real(np.einsum("kc,fcd,kd->kf", A, S, A))
        for k, nm in enumerate(NAMES):
            p = P[k]; tp = p.sum()
            row = {**base, "analysis": "projected", "item": nm, "abs_total": float(np.log10(np.mean(p)))}
            for bn, (lo, hi) in bands.items():
                row[f"rel_{bn}"] = float(p[band_mask(f, lo, hi)].sum() / tp)
            row["proj_cog"], row["proj_peak_height"] = peak_measures(f, p)
            row.update({f"f{fq:g}": v for fq, v in zip(f, p / tp)})
            rows.append(row)
        return rows, None
    except Exception as e:
        return None, f"{e}\n{traceback.format_exc()}"


def run_all():
    os.makedirs(OUT, exist_ok=True)
    roster = pd.read_csv(bf.ROSTER_PATH, dtype=str)
    for c in roster.columns:
        roster[c] = roster[c].str.strip()
    tasks = bf.build_tasks(roster, bf.load_continuity())
    sp = pd.read_csv(SPEC_CSV, dtype={"participant_id": str})
    sp = sp[sp.region == "all"].set_index(["participant_id", "condition"]).cog
    print(f"Recordings: {len(tasks)}; {bf.N_WORKERS} workers; output {OUT}", flush=True)
    rows, fails, t0 = [], 0, time.time()
    with ProcessPoolExecutor(max_workers=bf.N_WORKERS) as ex:
        futs = {ex.submit(process, t, float(sp.get((t["participant_id"], t["condition"]), np.nan))): t for t in tasks}
        for i, fu in enumerate(as_completed(futs), 1):
            r, err = fu.result()
            if err:
                fails += 1; print(f"[FAILED] {futs[fu]['participant_id']} {futs[fu]['condition']}: {err.splitlines()[0]}", flush=True)
            else:
                rows += r
            if i % 500 == 0:
                print(f"({i}/{len(tasks)}) {(time.time() - t0) / 60:.1f} min", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "map_projections.csv"), index=False)
    print(f"Done: {len(tasks) - fails} recordings, {fails} failed; {(time.time() - t0) / 60:.1f} min", flush=True)


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------
def boot(v, rng):
    v = v[np.isfinite(v)]
    if len(v) < 5:
        return np.nan, np.nan, np.nan
    b = np.median(v[rng.integers(0, len(v), (N_BOOT, len(v)))], axis=1)
    return np.median(v), np.percentile(b, 2.5), np.percentile(b, 97.5)


def child_vals(d, col):
    return d.groupby("base_id")[col].mean().values


def fmtc(e, l, u, pct=True):
    s = 100 if pct else 1
    return f"{s * e:.1f} [{s * l:.1f},{s * u:.1f}]"


def summarise():
    rng = np.random.default_rng(SEED)
    D = pd.read_csv(os.path.join(OUT, "map_projections.csv"))
    bcols = list(BANDS) + ["dominant", "total"]

    print("\n1. Subspace removal: % of whole-head power removed (median across children, 95% CI)")
    Sb = D[D.analysis == "subspace"]
    rows = []
    for a in AGES:
        for meth in ("maps7", "pca7", "rand7"):
            d = Sb[(Sb.timepoint == a) & (Sb.item == meth)]
            for b in bcols:
                e, l, u = boot(child_vals(d, f"removed_{b}"), rng)
                rows.append({"timepoint": a, "method": meth, "band": b, "median": e, "l95": l, "u95": u})
    R1 = pd.DataFrame(rows); R1.to_csv(os.path.join(OUT, "subspace_removal_summary.csv"), index=False)
    R1["cell"] = [fmtc(e, l, u) for e, l, u in zip(R1["median"], R1.l95, R1.u95)]
    for a in AGES:
        print(f"\n  {AGE_LABEL[a]}")
        print(R1[R1.timepoint == a].pivot(index="method", columns="band", values="cell")[bcols].to_string())
    # specificity: dominant-band removal relative to broadband removal, maps vs pca vs random
    print("\n   Dominant-band specificity = removed(dominant) - removed(total), percentage points:")
    W = Sb.pivot_table(index=["participant_id", "base_id", "condition", "timepoint"], columns="item",
                       values=["removed_dominant", "removed_total"]).dropna()
    for a in AGES:
        x = W.xs(a, level="timepoint")
        out = []
        for meth in ("maps7", "pca7", "rand7"):
            spec = (x[("removed_dominant", meth)] - x[("removed_total", meth)]).groupby(level="base_id").mean().values
            e, l, u = boot(spec, rng); out.append(f"{meth} {fmtc(e, l, u)}")
        beat = 100 * np.mean(x[("removed_total", "maps7")] > x[("removed_total", "rand7_p95")])
        frac_pca = np.median(x[("removed_total", "maps7")] / x[("removed_total", "pca7")])
        print(f"     {a:4s} " + "   ".join(out) + f"   | maps7 > random 95th pct in {beat:.0f}% of recordings;"
              f" maps7 removes {100 * frac_pca:.0f}% of what pca7 removes")

    print("\n2. Single-map removal: % of power in each band carried by each map's direction")
    S1 = D[D.analysis == "single"]
    rows = []
    for a in AGES:
        for it in NAMES + ["random_mean", "random_p95"]:
            d = S1[(S1.timepoint == a) & (S1.item == it)]
            for b in bcols:
                e, l, u = boot(child_vals(d, f"removed_{b}"), rng)
                rows.append({"timepoint": a, "item": it, "band": b, "median": e, "l95": l, "u95": u})
    R2 = pd.DataFrame(rows); R2.to_csv(os.path.join(OUT, "single_map_removal_summary.csv"), index=False)
    for a in AGES:
        print(f"\n  {AGE_LABEL[a]} (median %)")
        print((100 * R2[R2.timepoint == a].pivot(index="item", columns="band", values="median")[bcols])
              .reindex(NAMES + ["random_mean", "random_p95"]).round(1).to_string())
    print("\n   Frequency profile of each map (band share of the power it carries) relative to its own total; "
          "ratio > 1 = the map carries this band preferentially:")
    for a in AGES:
        t = R2[(R2.timepoint == a)].pivot(index="item", columns="band", values="median")
        prof = t[list(BANDS) + ["dominant"]].div(t["total"], axis=0)
        print(f"\n  {AGE_LABEL[a]}")
        print(prof.reindex(NAMES + ["random_mean"]).round(2).to_string())

    print("\n3. Map-projected (unmixed) time courses: relative band power, dominant frequency, peak height")
    P = D[D.analysis == "projected"]
    rows = []
    for a in AGES:
        for nm in NAMES:
            d = P[(P.timepoint == a) & (P.item == nm)]
            r = {"timepoint": a, "map": nm}
            for c in [f"rel_{b}" for b in list(BANDS) + ["dominant"]] + ["proj_cog", "proj_peak_height"]:
                e, l, u = boot(child_vals(d, c), rng)
                r[c] = e; r[f"{c}_l95"] = l; r[f"{c}_u95"] = u
            rows.append(r)
    R3 = pd.DataFrame(rows); R3.to_csv(os.path.join(OUT, "projected_spectra_summary.csv"), index=False)
    cols = [f"rel_{b}" for b in list(BANDS) + ["dominant"]] + ["proj_cog", "proj_peak_height"]
    for a in AGES:
        print(f"\n  {AGE_LABEL[a]}")
        print(R3[R3.timepoint == a].set_index("map")[cols].round(3).to_string())
    print("\n   Whole-head spectrum for comparison (stage 1 medians): see the output of spectral_measures.py, section C.")
    figures(D)
    print(f"\nTables and figures: {OUT}")


def figures(D):
    fc = [c for c in D.columns if c.startswith("f") and c[1:].replace(".", "").isdigit()]
    f = np.array([float(c[1:]) for c in fc])
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for ai, a in enumerate(AGES):
        ax = axes[0, ai]
        for meth in ("maps7", "pca7", "rand7"):
            d = D[(D.analysis == "subspace") & (D.item == meth) & (D.timepoint == a)]
            ax.plot(f, 100 * d[fc].median().values, color=METH_COL[meth], lw=2,
                    label={"maps7": "7 microstate maps", "pca7": "top 7 principal components", "rand7": "random 7-dim"}[meth])
        ax.set_ylim(0, 100); ax.set_title(AGE_LABEL[a], fontweight="bold")
        ax.set_xlabel("Frequency (Hz)")
        if ai == 0:
            ax.set_ylabel("% of power removed\nby projecting out the subspace")
            ax.legend(frameon=False, fontsize=8)
        ax = axes[1, ai]
        for nm in NAMES:
            d = D[(D.analysis == "projected") & (D.item == nm) & (D.timepoint == a)]
            ax.plot(f, np.log10(d[fc].median().values), color=CLASS_COL[nm], lw=2.2 if nm == "Infant" else 1.4, label=nm)
        ax.set_xlabel("Frequency (Hz)")
        if ai == 0:
            ax.set_ylabel("map time course:\nlog10 share of its 2-18 Hz power")
        if ai == 2:
            ax.legend(frameon=False, fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
    for ax in axes.ravel():
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Which frequencies carry the microstate topographies? (top: subspace removal vs variance-matched "
                 "subspaces; bottom: spectra of each map's unmixed time course)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_map_projections.png"), dpi=250, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if "summarise" not in ARGS:
        run_all()
    summarise()
