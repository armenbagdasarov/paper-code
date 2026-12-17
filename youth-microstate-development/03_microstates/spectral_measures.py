"""
spectral_measures.py
====================
Stage 1 of the spectral analysis: band power and dominant-rhythm frequency for
every recording on the microstate roster, from the same epochs the microstate
analysis used. No spectral parameterisation (aperiodic/periodic separation is
not attempted: over the 1-20 Hz band-pass it is not reliable enough).

Spectra
  - Preprocessed EEGLAB epochs (1-20 Hz band-pass, pop_eegfiltnew defaults:
    flat pass band 1-20 Hz), average reference, all 32 channels; no spatial
    filter (a microstate-specific step).
  - Epochs joined only where they were continuous in the original recording
    (same continuity information as the backfit), cut into non-overlapping
    2-s windows (0.5 Hz resolution); leftover < 2 s dropped.
  - Multitaper PSD per window (full bandwidth 2 Hz -> 3 Slepian tapers),
    averaged over all windows, and separately over odd and even windows
    (for split-half reliability). Averaged over all channels ("all") and four
    regions (frontal, central, temporal, posterior).
  - Analysis range 2-18 Hz: inside the flat pass band and >= 1 Hz (the taper
    half-bandwidth) from both filter edges.

Measures (per recording x region)
  Band power, five bands covering 2-18 Hz: slow 2-4, theta 4-6, low alpha 6-9,
  high alpha 9-12, beta 12-18 Hz
    rel_<band>   share of total 2-18 Hz power (PRIMARY: amplitude-free, as
                 microstates are; recordings were GFP-normalised and maps are
                 scale-free, so only the distribution of power over
                 frequencies can shape them)
    abs_<band>   log10 mean power (secondary, descriptive: absolute power also
                 changes with skull and head growth)
    abs_total    log10 mean power 2-18 Hz
  Dominant rhythm (4-12 Hz)
    ipf          individual peak frequency (PRIMARY method): the log-log
                 spectrum is detrended by a least-squares line over 2-18 Hz,
                 lightly smoothed (Savitzky-Golay, 5 bins = 2 Hz, order 2), and
                 the maximum in 4-12 Hz is refined by parabolic interpolation.
                 The line only removes the overall tilt so the peak position is
                 not pulled toward low frequencies; it is not interpreted.
    cog          centre of gravity of the above-trend power in 4-12 Hz
                 (secondary method, robustness check of ipf)
    peak_height  height of the detrended maximum above the larger of the two
                 neighbouring minima within 4-12 Hz (log10 units): strength of
                 the dominant rhythm relative to its surroundings
    peak_clear   peak_height >= 0.05 log10 (~12% above surroundings) and the
                 maximum not at the 4 or 12 Hz edge. Pre-specified: ipf-based
                 measures are analysed only where the peak is clear
    rel_peakband share of 2-18 Hz power within ipf +/- 2 Hz
    abs_peakband log10 mean power within ipf +/- 2 Hz
  Data: n_windows. Odd/even-window versions of every measure (suffix _odd,
  _even) are kept for split-half reliability.
Per-channel PSDs are saved (psd/*.npz) for topographies and the map-specific
spectra in spectral_map_segments.py.

Printed summary
  A  data per recording (windows) by age
  B  dominant rhythm: % clear peak, ipf by age x condition and region,
     agreement of ipf with cog
  C  relative and absolute band power by age x condition
  D  reliability: split-half within recording (Spearman-Brown), social vs
     nonsocial in the same session, same child across visits
Figures in spectral/.

Usage:
  python spectral_measures.py
  python spectral_measures.py summarise    # tables/figures only
Output: OUTPUT_ROOT/spectral/
"""

import os
import sys
import time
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
sys.argv = [sys.argv[0], "7map"]           # the backfit module reads its template from argv
import backfit as bf   # same roster, files and continuity information

import mne
from scipy.signal import savgol_filter
from scipy.stats import spearmanr

from config import OUTPUT_ROOT

_trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy 2 renamed trapz

OUT = os.path.join(OUTPUT_ROOT, "spectral")
PSD_DIR = os.path.join(OUT, "psd")
WIN_S = 2.0
MT_BANDWIDTH = 2.0                       # Hz (full); with 2-s windows -> 3 tapers
PSD_RANGE = (1.0, 25.0)                  # range saved to disk
RANGE = (2.0, 18.0)                      # analysis range
BANDS = {"slow": (2, 4), "theta": (4, 6), "low_alpha": (6, 9), "high_alpha": (9, 12), "beta": (12, 18)}
PEAK_RANGE = (4.0, 12.0)
PEAK_HALF_WIDTH = 2.0
CLEAR_PEAK = 0.05                        # log10 units
REGIONS = {
    "frontal":   ["Fp1", "Fp2", "AF3", "AF4", "F3", "F4", "Fz", "F7", "F8"],
    "central":   ["FC1", "FC2", "C3", "C4", "Cz", "CP1", "CP2"],
    "temporal":  ["T7", "T8", "FC5", "FC6", "CP5", "CP6"],
    "posterior": ["P3", "P4", "Pz", "P7", "P8", "PO3", "PO4", "O1", "O2", "Oz"],
}
AGES = ["5m", "10m", "3y"]
AGE_COL = {"5m": "#3B0F70", "10m": "#2A9D8F", "3y": "#E9C46A"}
BAND_COL = {"slow": "#5E3C99", "theta": "#3B6FB6", "low_alpha": "#2A9D8F", "high_alpha": "#E9A23B", "beta": "#D1495B"}
pd.set_option("display.width", 220); pd.set_option("display.max_columns", None)


def age_label(a):
    return {"5m": "5 months", "10m": "10 months", "3y": "3 years"}[a]


# ---------------------------------------------------------------------------
# Spectra
# ---------------------------------------------------------------------------
def psd_path(t):
    return os.path.join(PSD_DIR, f"{t['timepoint']}_{t['condition']}__{t['participant_id']}.npz")


def compute_psd(t):
    epochs = mne.io.read_epochs_eeglab(t["set_path"], verbose="ERROR")
    epochs.pick("eeg")
    if len(t["orig_indices"]) != len(epochs):
        raise RuntimeError("continuity length mismatch")
    sf = epochs.info["sfreq"]; nwin = int(round(WIN_S * sf))
    X = epochs.get_data()
    wins = []
    for a, b in bf.find_continuous_runs(t["orig_indices"], t["seg_numbers"]):
        run = X[a:b].transpose(1, 0, 2).reshape(X.shape[1], -1)
        for s in range(0, run.shape[1] - nwin + 1, nwin):
            wins.append(run[:, s:s + nwin])
    if len(wins) < 2:
        raise RuntimeError(f"only {len(wins)} 2-s window(s)")
    psd, freqs = mne.time_frequency.psd_array_multitaper(
        np.stack(wins), sf, fmin=PSD_RANGE[0], fmax=PSD_RANGE[1], bandwidth=MT_BANDWIDTH, adaptive=False,
        low_bias=True, normalization="full", verbose="ERROR")
    return {"psd": psd.mean(0), "psd_odd": psd[0::2].mean(0), "psd_even": psd[1::2].mean(0),
            "freqs": freqs, "ch_names": np.array(epochs.ch_names), "n_windows": len(wins)}


def measures(freqs, spec):
    """spec: linear power averaged over channels. Returns a dict of measures."""
    m = (freqs >= RANGE[0]) & (freqs <= RANGE[1])
    f, p = freqs[m], spec[m]
    out = {"abs_total": np.log10(p.mean())}
    tot = _trapz(p, f)
    for name, (lo, hi) in BANDS.items():
        b = (f >= lo) & (f <= hi)
        out[f"rel_{name}"] = _trapz(p[b], f[b]) / tot
        out[f"abs_{name}"] = np.log10(p[b].mean())
    # dominant rhythm: detrend log-log, smooth, maximum in 4-12 Hz
    lf, lp = np.log10(f), np.log10(p)
    det = lp - np.polyval(np.polyfit(lf, lp, 1), lf)
    sm = savgol_filter(det, 5, 2)
    idx = np.where((f >= PEAK_RANGE[0]) & (f <= PEAK_RANGE[1]))[0]
    i = idx[np.argmax(sm[idx])]
    edge = i in (idx[0], idx[-1])
    if not edge:
        y0, y1, y2 = sm[i - 1], sm[i], sm[i + 1]
        den = y0 - 2 * y1 + y2
        ipf = f[i] + (np.clip(0.5 * (y0 - y2) / den, -1, 1) if den != 0 else 0) * (f[1] - f[0])
    else:
        ipf = f[i]
    left, right = sm[idx[0]:i + 1].min(), sm[i:idx[-1] + 1].min()
    height = sm[i] - max(left, right)
    pos = np.clip(sm[idx], 0, None)
    out.update({"ipf": ipf, "peak_height": height, "peak_at_edge": edge,
                "peak_clear": bool((height >= CLEAR_PEAK) and not edge),
                "cog": float((f[idx] * pos).sum() / pos.sum()) if pos.sum() > 0 else np.nan})
    pb = (f >= ipf - PEAK_HALF_WIDTH) & (f <= ipf + PEAK_HALF_WIDTH)
    out["rel_peakband"] = _trapz(p[pb], f[pb]) / tot
    out["abs_peakband"] = np.log10(p[pb].mean())
    return out


def process(t):
    p = psd_path(t)
    try:
        if os.path.exists(p):
            z = dict(np.load(p, allow_pickle=True))
        else:
            z = compute_psd(t)
            tmp = p + f".{os.getpid()}.tmp.npz"
            np.savez_compressed(tmp, **{k: (v.astype(np.float32) if k.startswith("psd") else v) for k, v in z.items()})
            os.replace(tmp, p)
        chans = list(z["ch_names"]); freqs = z["freqs"]
        regions = {"all": chans, **{r: [c for c in cs if c in chans] for r, cs in REGIONS.items()}}
        rows = []
        for reg, cs in regions.items():
            if not cs:
                continue
            ci = [chans.index(c) for c in cs]
            row = {"participant_id": t["participant_id"], "base_id": t["base_id"], "timepoint": t["timepoint"],
                   "condition": t["condition"], "region": reg, "n_channels": len(cs), "n_windows": int(z["n_windows"])}
            row.update(measures(freqs, z["psd"][ci].mean(0)))
            for half in ("odd", "even"):
                row.update({f"{k}_{half}": v for k, v in measures(freqs, z[f"psd_{half}"][ci].mean(0)).items()})
            rows.append(row)
        return rows, None
    except Exception as e:
        return [], f"{os.path.basename(p)}: {e}\n{traceback.format_exc()}"


def run_all():
    os.makedirs(PSD_DIR, exist_ok=True)
    roster = pd.read_csv(bf.ROSTER_PATH, dtype=str)
    for c in roster.columns:
        roster[c] = roster[c].str.strip()
    tasks = bf.build_tasks(roster, bf.load_continuity())
    print(f"Recordings: {len(tasks)}; {bf.N_WORKERS} workers; output {OUT}", flush=True)
    rows, fails, t0 = [], [], time.time()
    with ProcessPoolExecutor(max_workers=bf.N_WORKERS) as ex:
        futs = [ex.submit(process, t) for t in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            r, err = f.result(); rows += r
            if err:
                fails.append(err); print("[FAILED]", err.splitlines()[0], flush=True)
            if i % 500 == 0:
                print(f"({i}/{len(tasks)}) {(time.time() - t0) / 60:.1f} min", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "spectral_measures.csv"), index=False)
    print(f"Done: {len(tasks) - len(fails)} recordings, {len(fails)} failed; {(time.time() - t0) / 60:.1f} min", flush=True)


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------
REL = [f"rel_{b}" for b in BANDS]
ABS = [f"abs_{b}" for b in BANDS] + ["abs_total"]
PEAK = ["ipf", "cog", "peak_height", "rel_peakband", "abs_peakband"]
PEAK_DEP = ["ipf", "cog", "rel_peakband", "abs_peakband"]     # defined only for clear peaks


def sb(r):
    return 2 * r / (1 + r)


def summarise():
    D = pd.read_csv(os.path.join(OUT, "spectral_measures.csv"))
    D["timepoint"] = pd.Categorical(D.timepoint, AGES)
    for c in [c for c in D.columns if c.startswith("peak_clear") or c.startswith("peak_at_edge")]:
        D[c] = D[c].astype(str).str.lower().eq("true")
    W = D[D.region == "all"].copy()
    Wc = W.copy()
    Wc.loc[~Wc.peak_clear, PEAK_DEP] = np.nan        # pre-specified: peak measures only where clear

    print("\nA. Data per recording: 2-s windows")
    print(W.groupby(["timepoint", "condition"], observed=True).n_windows.describe()[["count", "min", "25%", "50%", "max"]]
          .round(0).to_string())

    print("\nB. Dominant rhythm (4-12 Hz), whole head")
    b = W.groupby(["timepoint", "condition"], observed=True).agg(
        pct_clear_peak=("peak_clear", lambda x: 100 * x.mean()),
        pct_max_at_edge=("peak_at_edge", lambda x: 100 * x.mean()),
        peak_height_median=("peak_height", "median"))
    b = b.join(Wc.groupby(["timepoint", "condition"], observed=True).agg(
        ipf_median=("ipf", "median"), ipf_q25=("ipf", lambda x: x.quantile(.25)), ipf_q75=("ipf", lambda x: x.quantile(.75)),
        cog_median=("cog", "median")))
    print(b.round(2).to_string())
    print("\n   ipf vs cog agreement (Spearman, clear peaks):")
    for a in AGES:
        d = Wc[Wc.timepoint == a][["ipf", "cog"]].dropna()
        print(f"     {a}: rho = {spearmanr(d.ipf, d.cog).statistic:.2f} (n = {len(d)})")
    Dc = D.copy(); Dc.loc[~Dc.peak_clear, "ipf"] = np.nan
    print("\n   Median ipf by region (clear peaks) and % clear peaks:")
    print(pd.concat([Dc.pivot_table(index="timepoint", columns="region", values="ipf", aggfunc="median", observed=True).round(2),
                     D.pivot_table(index="timepoint", columns="region", values="peak_clear",
                                   aggfunc=lambda x: 100 * x.mean(), observed=True).round(0).add_prefix("%clear_")],
                    axis=1).to_string())

    print("\nC. Band power by age x condition, whole head (medians)")
    print("   relative (share of 2-18 Hz power):")
    print(W.groupby(["timepoint", "condition"], observed=True)[REL].median().round(3).to_string())
    print("   absolute (log10 power):")
    print(W.groupby(["timepoint", "condition"], observed=True)[ABS].median().round(3).to_string())

    print("\nD. Reliability (Spearman rho; split-half = odd vs even windows, Spearman-Brown corrected)")
    rel, KEY = [], REL + ["abs_total"] + PEAK
    for a in AGES:
        d = W[W.timepoint == a]
        for k in KEY:
            dd = d[d.peak_clear_odd & d.peak_clear_even] if k in PEAK_DEP else d
            x = dd[[f"{k}_odd", f"{k}_even"]].dropna()
            rel.append({"measure": k, "comparison": f"split-half {a}", "n": len(x),
                        "rho": sb(spearmanr(x.iloc[:, 0], x.iloc[:, 1]).statistic) if len(x) > 10 else np.nan})
        x = Wc[Wc.timepoint == a].pivot_table(index="base_id", columns="condition", values=KEY)
        for k in KEY:
            dd = x[k].dropna()
            rel.append({"measure": k, "comparison": f"social vs nonsocial {a}", "n": len(dd),
                        "rho": spearmanr(dd["social"], dd["nonsocial"]).statistic if len(dd) > 10 else np.nan})
    v = Wc.groupby(["base_id", "timepoint"], observed=True)[KEY].mean().reset_index()
    for a, c in (("5m", "10m"), ("10m", "3y"), ("5m", "3y")):
        x = v[v.timepoint == a].merge(v[v.timepoint == c], on="base_id", suffixes=("_a", "_b"))
        for k in KEY:
            dd = x[[f"{k}_a", f"{k}_b"]].dropna()
            rel.append({"measure": k, "comparison": f"{a} vs {c}", "n": len(dd),
                        "rho": spearmanr(dd.iloc[:, 0], dd.iloc[:, 1]).statistic if len(dd) > 10 else np.nan})
    R = pd.DataFrame(rel); R.to_csv(os.path.join(OUT, "spectral_reliability.csv"), index=False)
    order = [f"split-half {a}" for a in AGES] + [f"social vs nonsocial {a}" for a in AGES] + ["5m vs 10m", "10m vs 3y", "5m vs 3y"]
    print(R.pivot(index="measure", columns="comparison", values="rho").reindex(index=KEY, columns=order).round(2).to_string())
    figures(W, Wc)
    print(f"\nTables and figures: {OUT}")


def figures(W, Wc):
    spec, freqs = {}, None
    for fn in sorted(os.listdir(PSD_DIR)):
        if not fn.endswith(".npz"):
            continue
        z = np.load(os.path.join(PSD_DIR, fn), allow_pickle=True)
        freqs = z["freqs"]; s = z["psd"].mean(0)
        m = (freqs >= RANGE[0]) & (freqs <= RANGE[1])
        spec.setdefault(fn.split("_")[0], []).append(s[m] / _trapz(s[m], freqs[m]))
    fm = freqs[(freqs >= RANGE[0]) & (freqs <= RANGE[1])]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    ax = axes[0]
    for a in AGES:
        if a in spec:
            M = np.log10(np.array(spec[a]))
            ax.plot(fm, np.median(M, 0), color=AGE_COL[a], lw=2, label=f"{age_label(a)} (n = {len(M)})")
            ax.fill_between(fm, np.percentile(M, 25, 0), np.percentile(M, 75, 0), color=AGE_COL[a], alpha=0.15)
    for lo, _ in BANDS.values():
        ax.axvline(lo, color="#ddd", lw=0.8, zorder=0)
    ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("log10 relative power")
    ax.set_title("Normalised spectra (median, IQR)", fontsize=10); ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    for a in AGES:
        d = Wc[Wc.timepoint == a].ipf.dropna()
        ax.hist(d, bins=np.arange(4, 12.25, 0.25), color=AGE_COL[a], alpha=0.55, density=True,
                label=f"{age_label(a)} (median {d.median():.1f} Hz)")
    ax.set_xlabel("Dominant peak frequency (Hz)"); ax.set_ylabel("density")
    ax.set_title("Individual peak frequency (clear peaks)", fontsize=10); ax.legend(frameon=False, fontsize=8)
    ax = axes[2]
    cells = [(a, c) for a in AGES for c in ("nonsocial", "social")]
    bottom = np.zeros(len(cells))
    for bnd in BANDS:
        vals = np.array([W[(W.timepoint == a) & (W.condition == c)][f"rel_{bnd}"].median() for a, c in cells])
        ax.bar(range(len(cells)), vals, bottom=bottom, color=BAND_COL[bnd],
               label=f"{bnd.replace('_', ' ')} {BANDS[bnd][0]}-{BANDS[bnd][1]} Hz")
        bottom += vals
    ax.set_xticks(range(len(cells))); ax.set_xticklabels([f"{a}\n{c[:3]}" for a, c in cells], fontsize=8)
    ax.set_ylabel("share of 2-18 Hz power (median)"); ax.set_title("Relative band power", fontsize=10)
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1, 1))
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Spectral development (whole head, 2-18 Hz)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_spectra_by_age.png"), dpi=250, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if "summarise" not in ARGS:
        run_all()
    summarise()
