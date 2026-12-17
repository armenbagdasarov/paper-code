"""
surrogate_dynamics.py
=====================
What, if anything, in microstate time structure goes beyond the
multichannel cross-spectrum? Uses the identical surrogates as surrogates.py
(regenerated with the same per-recording seed, so they are the same data).

1. Duration distributions, real vs surrogate
   surrogates.py compared mean durations. Heavy-tailed, long-lasting microstates are
   often read as attractor dynamics; if the surrogates (no dynamics beyond the
   stationary cross-spectrum) show the same tails, the tails follow from the
   spectrum plus temporal smoothing. Per recording and map: segment durations
   (labelled segments inside continuous runs; edge segments are already
   rejected by the backfit), their quantiles (median, 90th, 99th), the share
   of segments > 200 ms and > 500 ms, and the survival function on a fixed
   log-spaced grid (32-2000 ms).
2. Transition structure, real vs surrogate
   Transition probabilities between maps (consecutive labelled segments within
   a run; unlabelled gaps up to 7 samples (27.3 ms) bridged, longer gaps break the chain).
   Per recording: correlation of the real and surrogate 7 x 7 matrices, and
   mean absolute difference. If surrogates reproduce the transitions, the
   sequence structure is spectral too.
3. Orthogonal subspace projection (OSP) on real vs surrogate data
   Share of power removed per band by projecting out the 7 maps (and each map
   alone) is computed from each recording's multitaper cross-spectral matrix,
   for the real EEG and for its surrogate. OSP results depend only on the
   cross-spectrum, so they should be essentially identical: OSP measures the
   spatial structure of the spectrum and cannot test microstate dynamics.

The surrogate label sequences are saved (backfit/7map_surrogate/sequences/,
same format as backfit/7map/sequences/) for any later sequence analysis.

Usage: (after surrogates.py, backfit_sequences.py
and spectral_measures.py; time about that of the original backfit):
  python surrogate_dynamics.py
  python surrogate_dynamics.py summarise
Output: OUTPUT_ROOT/backfit/7map_surrogate/dynamics/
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
import surrogates as s4      # same surrogate generator, seeds and backfit module
bf = s4.bf

import mne
from scipy.signal.windows import dpss
from microstate_utils import apply_spatial_filter_fixed

OUT = os.path.join(s4.OUT, "dynamics")
SUR_SEQ = os.path.join(s4.OUT, "sequences")
REAL_SEQ = os.path.join(bf.OUT_DIR, "sequences")
NAMES = ["S1", "S2", "S3", "S4", "S5", "Infant", "M7"]
AGES = ["5m", "10m", "3y"]
AGE_LABEL = {"5m": "5 months", "10m": "10 months", "3y": "3 years"}
GRID_MS = np.unique(np.round(np.geomspace(32, 2000, 24)))
MAX_GAP = 7                                         # samples (27.3 ms at 256 Hz) bridged in transitions (= minimum segment)
BANDS = {"slow": (2, 4), "theta": (4, 6), "low_alpha": (6, 9), "high_alpha": (9, 12), "beta": (12, 18)}
N_BOOT, SEED = 2000, 20261009
CLASS_COL = {"S1": "#3B6FB6", "S2": "#2A9D8F", "S3": "#7FB8DA", "S4": "#9B72B0",
             "S5": "#E9A23B", "Infant": "#D1495B", "M7": "#8A8A8A"}
pd.set_option("display.width", 220); pd.set_option("display.max_columns", None)


# ---------------------------------------------------------------------------
# Per recording
# ---------------------------------------------------------------------------
def segments(labels, starts, n_total):
    """List of (label, length) per run, in order, with -1 gaps kept (for transitions)."""
    bounds = list(starts) + [n_total]
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        lab = labels[a:b]
        if not len(lab):
            continue
        ch = np.flatnonzero(np.diff(lab)) + 1
        st = np.r_[0, ch]; en = np.r_[ch, len(lab)]
        out.append([(int(lab[s]), int(e - s)) for s, e in zip(st, en)])
    return out


def duration_stats(runs, sf):
    rows = {}
    for k, n in enumerate(NAMES):
        d = np.array([ln for run in runs for lab, ln in run if lab == k], float) * 1000 / sf
        if len(d) < 10:
            continue
        r = {"n_seg": len(d), "mean": d.mean(), "median": np.median(d), "p90": np.percentile(d, 90),
             "p99": np.percentile(d, 99), "gt200": np.mean(d > 200), "gt500": np.mean(d > 500)}
        r.update({f"ccdf_{g:g}": np.mean(d >= g) for g in GRID_MS})
        rows[n] = r
    return rows


def transitions(runs):
    C = np.zeros((7, 7))
    for run in runs:
        prev = None; gap = 0
        for lab, ln in run:
            if lab < 0:
                gap += ln
                if gap > MAX_GAP:
                    prev = None
                continue
            if prev is not None and lab != prev:
                C[prev, lab] += 1
            prev, gap = lab, 0
    P = C / np.maximum(C.sum(1, keepdims=True), 1)
    return P, C.sum()


def cross_spectra(X, runs_idx, sf):
    n = int(round(2.0 * sf)); tap = dpss(n, 2.0, 3)
    f = np.fft.rfftfreq(n, 1 / sf); fm = (f >= 2) & (f <= 18)
    S = np.zeros((fm.sum(), X.shape[1], X.shape[1]), complex); nw = 0
    for a, b in runs_idx:
        run = X[a:b].transpose(1, 0, 2).reshape(X.shape[1], -1)
        for s in range(0, run.shape[1] - n + 1, n):
            w = run[:, s:s + n]; w = w - w.mean(1, keepdims=True)
            F = np.fft.rfft(w[None] * tap[:, None, :], axis=-1)[:, :, fm]
            S += np.einsum("kcf,kdf->fcd", F, F.conj()); nw += 1
    return S / max(nw, 1), f[fm]


def osp(S, f, T):
    tot = np.real(np.einsum("fcc->f", S))
    def rem(P):
        r = np.real(np.einsum("cd,fdc->f", P, S))
        out = {b: float(r[(f >= lo) & (f < hi if hi < 18 else f <= hi)].sum() /
                        tot[(f >= lo) & (f < hi if hi < 18 else f <= hi)].sum()) for b, (lo, hi) in BANDS.items()}
        out["total"] = float(r.sum() / tot.sum())
        return out
    res = {"maps7": rem(T.T @ np.linalg.solve(T @ T.T, T))}
    for k, n in enumerate(NAMES):
        res[n] = rem(np.outer(T[k], T[k]))
    return res


def process(t, adjacency):
    key = s4.key_of(t)
    try:
        ModK = bf.load_template()
        ep = mne.io.read_epochs_eeglab(t["set_path"], verbose="ERROR"); ep.pick("eeg")
        if len(t["orig_indices"]) != len(ep):
            return None, "continuity length mismatch"
        X = ep.get_data(); sf = ep.info["sfreq"]
        runs_idx = bf.find_continuous_runs(t["orig_indices"], t["seg_numbers"])
        # identical surrogate to surrogates.py (same seed, same run order)
        rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:12], 16))
        Sx = np.empty_like(X)
        for a, b in runs_idx:
            n_ep, n_ch, n_t = X[a:b].shape
            run = X[a:b].transpose(1, 0, 2).reshape(n_ch, n_ep * n_t)
            Sx[a:b] = s4.phase_randomise(run, rng).reshape(n_ch, n_ep, n_t).transpose(1, 0, 2)
        # surrogate labels (identical pipeline to backfit_sequences.py)
        sp = os.path.join(SUR_SEQ, f"{key}.npz")
        if os.path.exists(sp):
            z = np.load(sp); slab, sstarts = z["labels"], z["run_starts"]
        else:
            sur = mne.EpochsArray(Sx.copy(), ep.info, verbose="ERROR")   # copy: the spatial filter works in place
            apply_spatial_filter_fixed(sur, adjacency=adjacency, n_jobs=1)
            norm, _ = bf.normalize_by_median_gfp(sur)
            hw = int(round(bf.HALF_WINDOW_MS / 1000 * sf)); ms = int(round(bf.MIN_SEGMENT_MS / 1000 * sf))
            L, st, pos = [], [], 0
            for a, b in runs_idx:
                raw = bf.build_raw_from_run(norm, a, b)
                seg = ModK.predict(raw, factor=bf.BESAG_FACTOR, half_window_size=hw, min_segment_length=ms,
                                   reject_edges=True, min_corr=bf.MIN_CORR)
                L.append(np.asarray(seg.labels).astype(np.int8)); st.append(pos); pos += raw.n_times
            slab, sstarts = np.concatenate(L), np.array(st, np.int32)
            tmp = sp + f".{os.getpid()}.tmp.npz"
            np.savez_compressed(tmp, labels=slab, run_starts=sstarts, sfreq=sf)
            os.replace(tmp, sp)
        z = np.load(os.path.join(REAL_SEQ, f"{key}.npz"))
        rlab, rstarts = z["labels"], z["run_starts"]
        base = {"participant_id": t["participant_id"], "base_id": t["base_id"], "timepoint": t["timepoint"],
                "condition": t["condition"]}
        rows = []
        dr = duration_stats(segments(rlab, rstarts, len(rlab)), sf)
        ds = duration_stats(segments(slab, sstarts, len(slab)), sf)
        for n in NAMES:
            if n in dr and n in ds:
                rows.append({**base, "analysis": "duration", "item": n,
                             **{f"real_{k}": v for k, v in dr[n].items()}, **{f"sur_{k}": v for k, v in ds[n].items()}})
        Pr, nr = transitions(segments(rlab, rstarts, len(rlab)))
        Ps, ns_ = transitions(segments(slab, sstarts, len(slab)))
        off = ~np.eye(7, dtype=bool)
        rows.append({**base, "analysis": "transition", "item": "all", "n_trans_real": nr, "n_trans_sur": ns_,
                     "r_real_sur": float(np.corrcoef(Pr[off], Ps[off])[0, 1]),
                     "mad_real_sur": float(np.abs(Pr[off] - Ps[off]).mean()),
                     **{f"real_{NAMES[i]}>{NAMES[j]}": Pr[i, j] for i in range(7) for j in range(7) if i != j},
                     **{f"sur_{NAMES[i]}>{NAMES[j]}": Ps[i, j] for i in range(7) for j in range(7) if i != j}})
        tch = list(ModK.info["ch_names"])
        T = ModK.cluster_centers_[:, [tch.index(c) for c in ep.ch_names]] if tch != ep.ch_names else ModK.cluster_centers_
        T = T - T.mean(1, keepdims=True); T = T / np.linalg.norm(T, axis=1, keepdims=True)
        o_r = osp(*cross_spectra(X, runs_idx, sf), T)
        o_s = osp(*cross_spectra(Sx, runs_idx, sf), T)
        for item in o_r:
            rows.append({**base, "analysis": "osp", "item": item,
                         **{f"real_{b}": v for b, v in o_r[item].items()}, **{f"sur_{b}": v for b, v in o_s[item].items()}})
        return rows, None
    except Exception as e:
        return None, f"{e}\n{traceback.format_exc()}"


def run_all():
    os.makedirs(OUT, exist_ok=True); os.makedirs(SUR_SEQ, exist_ok=True)
    roster = pd.read_csv(bf.ROSTER_PATH, dtype=str)
    for c in roster.columns:
        roster[c] = roster[c].str.strip()
    tasks = bf.build_tasks(roster, bf.load_continuity())
    ref = sorted(tasks, key=lambda t: (f"eeg_{t['timepoint']}_{t['condition']}", os.path.basename(t["set_path"])))[0]
    adjacency = bf.compute_reference_adjacency(ref["set_path"])
    print(f"Recordings: {len(tasks)}; {bf.N_WORKERS} workers; output {OUT}", flush=True)
    rows, fails, t0 = [], 0, time.time()
    with ProcessPoolExecutor(max_workers=bf.N_WORKERS) as ex:
        futs = {ex.submit(process, t, adjacency): t for t in tasks}
        for i, fu in enumerate(as_completed(futs), 1):
            r, err = fu.result()
            if err:
                fails += 1; print(f"[FAILED] {s4.key_of(futs[fu])}: {err.splitlines()[0]}", flush=True)
            else:
                rows += r
            if i % 500 == 0:
                print(f"({i}/{len(tasks)}) {(time.time() - t0) / 60:.1f} min", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "surrogate_dynamics.csv"), index=False)
    print(f"Done: {len(tasks) - fails} recordings, {fails} failed; {(time.time() - t0) / 60:.1f} min", flush=True)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def boot_ci(v, rng, stat=np.median):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) < 5:
        return np.nan, np.nan, np.nan
    b = stat(v[rng.integers(0, len(v), (N_BOOT, len(v)))], axis=1)
    return stat(v), np.percentile(b, 2.5), np.percentile(b, 97.5)


def summarise():
    rng = np.random.default_rng(SEED)
    D = pd.read_csv(os.path.join(OUT, "surrogate_dynamics.csv"))

    print("\n1. Duration distributions, real vs surrogate (medians across children; ratio = surrogate / real)")
    Du = D[D.analysis == "duration"]
    rows = []
    for a in AGES:
        for n in NAMES:
            d = Du[(Du.timepoint == a) & (Du.item == n)].groupby("base_id").mean(numeric_only=True)
            r = {"timepoint": a, "map": n}
            for m in ("median", "p90", "p99", "gt200", "gt500"):
                r[f"real_{m}"] = d[f"real_{m}"].median(); r[f"sur_{m}"] = d[f"sur_{m}"].median()
                e, l, u = boot_ci((d[f"sur_{m}"] - d[f"real_{m}"]).values, rng)
                r[f"diff_{m}"], r[f"diff_{m}_l95"], r[f"diff_{m}_u95"] = e, l, u
            rows.append(r)
    R1 = pd.DataFrame(rows); R1.to_csv(os.path.join(OUT, "durations_real_vs_surrogate.csv"), index=False)
    for m, lab, sc in (("median", "median duration (ms)", 1), ("p90", "90th percentile (ms)", 1),
                       ("p99", "99th percentile (ms)", 1), ("gt200", "% segments > 200 ms", 100),
                       ("gt500", "% segments > 500 ms", 100)):
        t = R1.assign(cell=[f"{sc * r:.2f} / {sc * s:.2f} ({sc * d:+.2f} [{sc * l:+.2f},{sc * u:+.2f}])"
                            for r, s, d, l, u in zip(R1[f"real_{m}"], R1[f"sur_{m}"], R1[f"diff_{m}"],
                                                     R1[f"diff_{m}_l95"], R1[f"diff_{m}_u95"])])
        print(f"\n  {lab}: real / surrogate (surrogate - real, paired, 95% CI)")
        print(t.pivot(index="map", columns="timepoint", values="cell").reindex(index=NAMES, columns=AGES).to_string())

    print("\n2. Transition structure: correlation of real and surrogate transition matrices per recording")
    Tr = D[D.analysis == "transition"]
    for a in AGES:
        d = Tr[Tr.timepoint == a].groupby("base_id").mean(numeric_only=True)
        e, l, u = boot_ci(d.r_real_sur.values, rng); m, ml, mu = boot_ci(d.mad_real_sur.values, rng)
        print(f"   {AGE_LABEL[a]:9s} r = {e:.3f} [{l:.3f},{u:.3f}]   mean |difference| = {m:.4f} [{ml:.4f},{mu:.4f}]"
              f"   (n = {len(d)} children)")
    pairs = [c[5:] for c in Tr.columns if c.startswith("real_") and ">" in c]
    print("\n   Largest group-level differences in transition probability (surrogate - real, median over recordings):")
    for a in AGES:
        d = Tr[Tr.timepoint == a]
        diff = pd.Series({p: np.median(d[f"sur_{p}"] - d[f"real_{p}"]) for p in pairs})
        top = diff.abs().sort_values(ascending=False).head(5).index
        print(f"   {a}: " + ", ".join(f"{p} {diff[p]:+.3f}" for p in top))

    print("\n3. Orthogonal subspace projection: % of power removed, real vs surrogate (median across children)")
    Os = D[D.analysis == "osp"]
    bands = list(BANDS) + ["total"]
    for item in ["maps7"] + NAMES:
        line = []
        for a in AGES:
            d = Os[(Os.timepoint == a) & (Os.item == item)]
            r = d[[f"real_{b}" for b in bands]].median().values; s = d[[f"sur_{b}" for b in bands]].median().values
            rho = np.corrcoef(d.real_total, d.sur_total)[0, 1]
            line.append(f"{a}: total {100 * r[-1]:.1f} vs {100 * s[-1]:.1f} (r = {rho:.3f}); "
                        f"max band |diff| {100 * np.max(np.abs(r - s)):.2f} pts")
        print(f"   {item:7s} " + " | ".join(line))
    figures(R1, Du)
    print(f"\nTables and figure: {OUT}")


def figures(R1, Du):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, a in zip(axes, AGES):
        for n in NAMES:
            d = Du[(Du.timepoint == a) & (Du.item == n)]
            ax.loglog(GRID_MS, [d[f"real_ccdf_{g:g}"].median() for g in GRID_MS], "-", color=CLASS_COL[n], lw=1.8,
                      label=f"{n} real")
            ax.loglog(GRID_MS, [d[f"sur_ccdf_{g:g}"].median() for g in GRID_MS], "--", color=CLASS_COL[n], lw=1.2)
        ax.set_title(AGE_LABEL[a], fontweight="bold"); ax.set_xlabel("segment duration (ms)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("share of segments lasting at least this long")
    axes[-1].legend(frameon=False, fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.suptitle("Microstate duration distributions: real (solid) vs spectrum-preserving surrogate (dashed)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_duration_distributions.png"), dpi=250, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if "summarise" not in ARGS:
        run_all()
    summarise()
