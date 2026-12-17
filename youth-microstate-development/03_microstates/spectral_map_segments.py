"""
spectral_map_segments.py
========================
What is the spectral context of each
microstate map? For every recording, time-resolved power is averaged over the
samples labelled with each map, and compared with (a) the recording as a whole
and (b) samples of the other maps matched on global field power (GFP).

Why the GFP-matched comparison: maps differ in GFP (the Infant map occurs at
low GFP), and low-GFP moments differ spectrally from high-GFP moments whatever
the map. Matching on GFP isolates what is specific to the map.

Method
  - Same EEG as stage 1 (preprocessed epochs, average reference, 32 channels,
    no spatial filter), joined into the same continuous runs as the backfit,
    so samples line up one-to-one with the saved labels
    (backfit/7map/sequences/*.npz; checked per recording).
  - Morlet wavelets, 2-18 Hz in 1 Hz steps, 3 cycles (time window ~1.5 s at
    2 Hz, 0.5 s at 6 Hz, 0.17 s at 18 Hz); power averaged over channels.
    Microstate segments (~50-80 ms) are shorter than any wavelet, so this is
    the spectral CONTEXT in which a map occurs (the surrounding few hundred
    ms), not the spectrum inside one segment. Samples within 0.75 s of a run
    edge are dropped (edge effects); runs shorter than 2 s or than the
    longest wavelet (2 Hz, ~2.4 s) are skipped.
  - Per recording and class (S1-S5, Infant, M7, and unlabelled samples):
      abs_*   log10 ratio of the class's mean spectrum to the comparison
              spectrum (absolute: includes overall power differences)
      shape_* the same after normalising each spectrum to its total 2-18 Hz
              power (shape only: which frequencies dominate, amplitude-free)
    against two comparisons: all retained samples of the recording ("all")
    and GFP-matched samples of the other labelled classes ("gfp"; GFP deciles
    within the recording, other-class spectra weighted to the class's decile
    distribution).
  - Band summaries of the shape ratios: slow 2-4, theta 4-6, alpha 6-12,
    beta 12-18 Hz, and the recording's own dominant band (stage 1 centre of
    gravity +/- 2 Hz).
Summaries: medians across children by age (each child's recordings at that
age averaged), with 95% bootstrap intervals resampling children; differences of at least 0.02 log10
(~5%) treated as large enough to matter. Pre-specified key test: is the
dominant-band share lower in Infant-map moments than in GFP-matched other
moments, and does that change with age?

Usage: (after backfit_sequences.py and
spectral_measures.py):
  python spectral_map_segments.py
  python spectral_map_segments.py summarise
Output: OUTPUT_ROOT/spectral/map_spectra/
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
sys.argv = [sys.argv[0], "7map"]
import backfit as bf

import mne
from mne.time_frequency import morlet, tfr_array_morlet

from config import OUTPUT_ROOT

OUT = os.path.join(OUTPUT_ROOT, "spectral", "map_spectra")
SEQ_DIR = os.path.join(bf.OUT_DIR, "sequences")
SPEC_CSV = os.path.join(OUTPUT_ROOT, "spectral", "spectral_measures.csv")
FREQS = np.arange(2.0, 18.01, 1.0)
N_CYCLES = 3.0
EDGE_S = 0.75
MIN_RUN_S = 2.0
N_GFP_BINS = 10
BANDS = {"slow": (2, 4), "theta": (4, 6), "alpha": (6, 12), "beta": (12, 18)}
NAMES = ["S1", "S2", "S3", "S4", "S5", "Infant", "M7"]
CLASSES = NAMES + ["unlabelled"]
AGES = ["5m", "10m", "3y"]
MATTER = 0.02          # log10 (~5%)
N_BOOT, SEED = 2000, 20261006
CLASS_COL = {"S1": "#3B6FB6", "S2": "#2A9D8F", "S3": "#7FB8DA", "S4": "#9B72B0",
             "S5": "#E9A23B", "Infant": "#D1495B", "M7": "#8A8A8A", "unlabelled": "#000000"}
AGE_LABEL = {"5m": "5 months", "10m": "10 months", "3y": "3 years"}
pd.set_option("display.width", 220); pd.set_option("display.max_columns", None)


def seq_path(t):
    return os.path.join(SEQ_DIR, f"{t['timepoint']}_{t['condition']}__{t['participant_id']}.npz")


def band_mask(lo, hi):
    return (FREQS >= lo) & (FREQS <= hi)


def process(t, cog):
    try:
        z = np.load(seq_path(t))
        labels, gfp, starts = z["labels"], z["gfp"], z["run_starts"]
        ep = mne.io.read_epochs_eeglab(t["set_path"], verbose="ERROR"); ep.pick("eeg")
        X = ep.get_data(); sf = ep.info["sfreq"]
        runs = bf.find_continuous_runs(t["orig_indices"], t["seg_numbers"])
        lens = [(b - a) * X.shape[2] for a, b in runs]
        if sum(lens) != len(labels) or not np.array_equal(np.cumsum([0] + lens[:-1]), starts):
            return None, "samples do not line up with the saved labels"
        wav_len = len(morlet(sf, [FREQS.min()], n_cycles=N_CYCLES)[0])   # longest wavelet (samples)
        edge, minrun = int(EDGE_S * sf), max(int(MIN_RUN_S * sf), wav_len + 1)
        P, L, G = [], [], []
        for (a, b), s0 in zip(runs, starts):
            run = X[a:b].transpose(1, 0, 2).reshape(X.shape[1], -1)
            if run.shape[1] < minrun:
                continue
            pw = tfr_array_morlet(run[None], sf, FREQS, n_cycles=N_CYCLES, output="power", verbose="ERROR")[0].mean(0)
            keep = slice(edge, run.shape[1] - edge)
            P.append(pw[:, keep]); L.append(labels[s0:s0 + run.shape[1]][keep]); G.append(gfp[s0:s0 + run.shape[1]][keep])
        if not P:
            return None, "no usable run"
        P, L, G = np.concatenate(P, 1), np.concatenate(L), np.concatenate(G)
        dec = np.minimum((np.argsort(np.argsort(G)) * N_GFP_BINS) // len(G), N_GFP_BINS - 1)
        allspec = P.mean(1)
        dom = band_mask(cog - 2, cog + 2) if np.isfinite(cog) else None
        rows = []
        for k, name in enumerate(CLASSES):
            code = -1 if name == "unlabelled" else k
            m = L == code
            if m.sum() < 50:
                continue
            spec = P[:, m].mean(1)
            comps = {"all": allspec}
            if code >= 0:                       # GFP-matched other labelled classes
                other = (L >= 0) & (L != code)
                w = np.bincount(dec[m], minlength=N_GFP_BINS) / m.sum()
                base, ok = np.zeros(len(FREQS)), 0.0
                for d in range(N_GFP_BINS):
                    od = other & (dec == d)
                    if w[d] > 0 and od.sum() >= 20:
                        base += w[d] * P[:, od].mean(1); ok += w[d]
                if ok >= 0.9:
                    comps["gfp"] = base / ok
            for cname, ref in comps.items():
                absr = np.log10(spec / ref)
                shp = np.log10((spec / spec.sum()) / (ref / ref.sum()))
                row = {"participant_id": t["participant_id"], "base_id": t["base_id"], "timepoint": t["timepoint"],
                       "condition": t["condition"], "class": name, "comparison": cname, "n_samples": int(m.sum()),
                       "pct_samples": 100 * m.mean(), "abs_mean": absr.mean()}
                row.update({f"abs_{f:g}": v for f, v in zip(FREQS, absr)})
                row.update({f"shape_{f:g}": v for f, v in zip(FREQS, shp)})
                for bn, (lo, hi) in BANDS.items():
                    bm = band_mask(lo, hi)
                    row[f"shape_{bn}"] = np.log10((spec[bm].sum() / spec.sum()) / (ref[bm].sum() / ref.sum()))
                if dom is not None and dom.any():
                    row["shape_dominant"] = np.log10((spec[dom].sum() / spec.sum()) / (ref[dom].sum() / ref.sum()))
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
        for i, f in enumerate(as_completed(futs), 1):
            r, err = f.result()
            if err:
                fails += 1
                print(f"[FAILED] {os.path.basename(seq_path(futs[f]))}: {err.splitlines()[0]}", flush=True)
            else:
                rows += r
            if i % 500 == 0:
                print(f"({i}/{len(tasks)}) {(time.time() - t0) / 60:.1f} min", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "map_spectra.csv"), index=False)
    print(f"Done: {len(tasks) - fails} recordings, {fails} failed; {(time.time() - t0) / 60:.1f} min", flush=True)


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------
def boot_median(d, col, rng):
    """Median over children (each child's recordings at that age averaged), 95% CI resampling children."""
    v = d.groupby("base_id")[col].mean().dropna().values
    if len(v) < 5:
        return np.nan, np.nan, np.nan
    bs = np.median(v[rng.integers(0, len(v), (N_BOOT, len(v)))], axis=1)
    return np.median(v), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def fmt(e, l, u):
    flag = "**" if (l > 0 or u < 0) and abs(e) >= MATTER else ("*" if (l > 0 or u < 0) else "")
    return f"{e:+.3f} [{l:+.3f},{u:+.3f}]{flag}"


def summarise():
    rng = np.random.default_rng(SEED)
    D = pd.read_csv(os.path.join(OUT, "map_spectra.csv"))
    print("\nA. Samples per class (median % of retained samples) by age")
    print(D[D.comparison == "all"].pivot_table(index="class", columns="timepoint", values="pct_samples",
                                               aggfunc="median").reindex(index=CLASSES, columns=AGES).round(1).to_string())
    rows = []
    for comp in ("gfp", "all"):
        for a in AGES:
            for c in CLASSES:
                d = D[(D.comparison == comp) & (D.timepoint == a) & (D["class"] == c)]
                if len(d) < 20:
                    continue
                for col in ["abs_mean", "shape_slow", "shape_theta", "shape_alpha", "shape_beta", "shape_dominant"]:
                    if col in d:
                        e, l, u = boot_median(d.dropna(subset=[col]), col, rng)
                        rows.append({"comparison": comp, "timepoint": a, "class": c, "measure": col, "median": e,
                                     "l95": l, "u95": u, "n": d[col].notna().sum()})
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(OUT, "map_spectra_summary.csv"), index=False)
    S["cell"] = [fmt(e, l, u) for e, l, u in zip(S["median"], S.l95, S.u95)]
    for comp, title in (("gfp", "B. Map vs GFP-MATCHED moments of the other maps (map-specific spectral context)"),
                        ("all", "C. Map vs the recording as a whole (includes GFP differences)")):
        print(f"\n{title}\n   log10 ratio; shape_* = share of 2-18 Hz power (amplitude-free); abs_mean = overall power;\n"
              f"   * = 95% CI excludes 0, ** = also |ratio| >= {MATTER} (~5%)")
        for meas in ["shape_dominant", "shape_slow", "shape_theta", "shape_alpha", "shape_beta", "abs_mean"]:
            t = S[(S.comparison == comp) & (S.measure == meas)]
            if not len(t):
                continue
            print(f"\n  {meas}")
            print(t.pivot(index="class", columns="timepoint", values="cell").reindex(
                index=[c for c in CLASSES if c in t["class"].values], columns=AGES).to_string())
    # pre-specified key test: Infant vs GFP-matched others, dominant band, change with age
    k = D[(D.comparison == "gfp") & (D["class"] == "Infant")].dropna(subset=["shape_dominant"])
    print("\nD. Key test: dominant-rhythm share in Infant-map moments vs GFP-matched other moments")
    for a in AGES:
        e, l, u = boot_median(k[k.timepoint == a], "shape_dominant", rng)
        print(f"   {AGE_LABEL[a]:9s} {fmt(e, l, u)}   (n = {(k.timepoint == a).sum()}; ratio {10 ** e:.3f})")
    for c in ("social", "nonsocial"):
        print(f"   by condition, {c}: " + "  ".join(
            f"{a} {np.median(k[(k.timepoint == a) & (k.condition == c)].shape_dominant):+.3f}" for a in AGES))
    figures(D)
    print(f"\nTables and figures: {OUT}")


def figures(D):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for ri, comp in enumerate(("gfp", "all")):
        for ai, a in enumerate(AGES):
            ax = axes[ri, ai]
            d = D[(D.comparison == comp) & (D.timepoint == a)]
            for c in CLASSES:
                dc = d[d["class"] == c]
                if not len(dc):
                    continue
                y = np.array([dc[f"shape_{f:g}"].median() for f in FREQS])
                ax.plot(FREQS, y, color=CLASS_COL[c], lw=2.2 if c == "Infant" else 1.4,
                        ls="--" if c == "unlabelled" else "-", label=c)
            ax.axhline(0, color="#999", lw=0.8)
            ax.axhspan(-MATTER, MATTER, color="#f2f2f2", zorder=0)
            if ri == 0:
                ax.set_title(AGE_LABEL[a], fontweight="bold")
            if ai == 0:
                ax.set_ylabel("vs GFP-matched other maps\n(log10 ratio of spectral shape)" if comp == "gfp"
                              else "vs whole recording\n(log10 ratio of spectral shape)")
            if ri == 1:
                ax.set_xlabel("Frequency (Hz)")
            ax.spines[["top", "right"]].set_visible(False)
    h, l = axes[1, -1].get_legend_handles_labels()
    axes[0, -1].legend(h, l, frameon=False, fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.suptitle("Spectral context of each microstate map (median over recordings; shape = share of 2-18 Hz power; "
                 "grey band = +/-5%)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_map_spectra.png"), dpi=250, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if "summarise" not in ARGS:
        run_all()
    summarise()
