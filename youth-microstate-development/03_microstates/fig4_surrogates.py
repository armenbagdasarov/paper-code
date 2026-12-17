"""
fig4_surrogates.py
==================
Figure 4: spectrum-preserving surrogates.

  Example recording
  a  Real EEG (6 channels, 4 s) with its microstate sequence
  b  Its surrogate over the same 4 s with its microstate sequence
  c  Power spectra, real vs surrogate
  d  Coherence between electrode pairs, real vs surrogate
  Whole sample
  e  Credible age and condition effects on coverage, real vs surrogate (95% CIs)
  f  The same for duration
  g  Segment-duration distributions at 5 months, real vs surrogate

The example is the 10-month nonsocial recording whose longest continuous run
is closest to the median length. Its surrogate is regenerated exactly as in
surrogates.py (seed from the recording name, phase
randomization within each continuous run), and real and surrogate data are
labeled with the backfitting settings of backfit.py. The
example arrays are saved to figures/fig4_example_data.npz and reused on later
runs (delete the file to recompute). A different recording can be given as
arguments.

Inputs:  OUTPUT_ROOT/backfit/7map_surrogate/effects_real_vs_surrogate.csv
         OUTPUT_ROOT/backfit/7map_surrogate/dynamics/surrogate_dynamics.csv
         the example recording (roster, trimmed EEG, 7-map template)
Output:  OUTPUT_ROOT/figures/fig4_surrogates.png / .pdf

Usage:  python fig4_surrogates.py
        python fig4_surrogates.py <participant_id> [social|nonsocial]
"""

import hashlib
import os
import sys

import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.signal import coherence, welch

from config import OUTPUT_ROOT
from figure_style import CLASS_COL, DASH, FIG_DIR, MM, NAMES, letter, map_name, save

SUR = os.path.join(OUTPUT_ROOT, "backfit", "7map_surrogate")
EFFECTS = os.path.join(SUR, "effects_real_vs_surrogate.csv")
DYN = os.path.join(SUR, "dynamics", "surrogate_dynamics.csv")
CACHE = os.path.join(FIG_DIR, "fig4_example_data.npz")

TRACE_CH = ["Fz", "Cz", "Pz", "Oz", "T7", "T8"]
SPEC_CH = ["Fz", "Oz", "T8"]
COH_PAIRS = [("Fz", "Oz"), ("T7", "T8"), ("O1", "O2")]
LINE_COL = ["#3B6FB6", "#2A9D8F", "#E9A23B"]
REAL_COL, SUR_COL = "#222222", "#D1495B"
WIN_S, OFFSET_S = 4.0, 10.0


# ---------------------------------------------------------------------------
# Example recording
# ---------------------------------------------------------------------------
def compute_example(pid=None, cond="nonsocial"):
    # the backfit and surrogate modules read the template name from sys.argv at import
    sys.argv = [sys.argv[0], "7map"]
    import mne
    import backfit as bf
    import surrogates as s4
    from microstate_utils import apply_spatial_filter_fixed, compute_reference_adjacency

    roster = pd.read_csv(bf.ROSTER_PATH, dtype=str)
    for c in roster.columns:
        roster[c] = roster[c].str.strip()
    tasks = bf.build_tasks(roster, bf.load_continuity())
    # same adjacency reference as Stage 1 and backfitting
    ref = sorted(tasks, key=lambda t: (f"eeg_{t['timepoint']}_{t['condition']}", os.path.basename(t["set_path"])))[0]
    adjacency = compute_reference_adjacency(ref["set_path"])

    if pid is None:
        cand = [t for t in tasks if t["timepoint"] == "10m" and t["condition"] == cond]
        longest = np.array([max(b - a for a, b in bf.find_continuous_runs(t["orig_indices"], t["seg_numbers"]))
                            for t in cand])
        t = cand[int(np.argmin(np.abs(longest - np.median(longest))))]
    else:
        hits = [x for x in tasks if x["participant_id"] == pid and x["condition"] == cond]
        if not hits:
            raise SystemExit(f"No roster recording '{pid}' ({cond}).")
        t = hits[0]
    key = s4.key_of(t)
    print(f"Example recording: {key}")

    rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:12], 16))
    ep = mne.io.read_epochs_eeglab(t["set_path"], verbose="ERROR"); ep.pick("eeg")
    X = ep.get_data(); S = np.empty_like(X)
    runs = bf.find_continuous_runs(t["orig_indices"], t["seg_numbers"])
    for a, b in runs:
        n_ep, n_ch, n_t = X[a:b].shape
        run = X[a:b].transpose(1, 0, 2).reshape(n_ch, n_ep * n_t)
        S[a:b] = s4.phase_randomise(run, rng).reshape(n_ch, n_ep, n_t).transpose(1, 0, 2)
    sfreq = ep.info["sfreq"]; ch = ep.ch_names

    real_f = mne.EpochsArray(X.copy(), ep.info, verbose="ERROR")
    sur_f = mne.EpochsArray(S.copy(), ep.info, verbose="ERROR")
    for e in (real_f, sur_f):
        apply_spatial_filter_fixed(e, adjacency=adjacency, n_jobs=1)

    ModK = bf.load_template()
    names = [map_name(n) for n in ModK.cluster_names]
    a, b = max(runs, key=lambda r: r[1] - r[0])          # longest continuous run
    hw = int(round(bf.HALF_WINDOW_MS / 1000 * sfreq)); ms = int(round(bf.MIN_SEGMENT_MS / 1000 * sfreq))

    def labels_of(epochs):
        norm, _ = bf.normalize_by_median_gfp(epochs)
        raw = bf.build_raw_from_run(norm, a, b)
        seg = ModK.predict(raw, factor=bf.BESAG_FACTOR, half_window_size=hw, min_segment_length=ms,
                           reject_edges=True, min_corr=bf.MIN_CORR)
        return np.asarray(seg.labels)

    lab_r, lab_s = labels_of(real_f), labels_of(sur_f)

    # unfiltered run for traces, spectra and coherence
    run_r = X[a:b].transpose(1, 0, 2).reshape(len(ch), -1)
    run_s = S[a:b].transpose(1, 0, 2).reshape(len(ch), -1)
    nper = int(2 * sfreq)
    f, p_r = welch(run_r, sfreq, nperseg=nper); _, p_s = welch(run_s, sfreq, nperseg=nper)
    coh_r, coh_s = [], []
    for c1, c2 in COH_PAIRS:
        i, j = ch.index(c1), ch.index(c2)
        coh_r.append(coherence(run_r[i], run_r[j], sfreq, nperseg=nper)[1])
        coh_s.append(coherence(run_s[i], run_s[j], sfreq, nperseg=nper)[1])

    d = dict(key=key, sfreq=sfreq, ch=np.array(ch), names=np.array(names), run_r=run_r, run_s=run_s,
             lab_r=lab_r, lab_s=lab_s, f=f, p_r=p_r, p_s=p_s, coh_r=np.array(coh_r), coh_s=np.array(coh_s))
    os.makedirs(FIG_DIR, exist_ok=True)
    np.savez(CACHE, **d)
    return d


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------
def traces(fig, spec, d, data, lab, title, col, tag):
    sf = float(d["sfreq"]); ch = list(d["ch"]); names = [map_name(n) for n in d["names"]]
    i0 = int(OFFSET_S * sf); i1 = min(i0 + int(WIN_S * sf), data.shape[1]); tt = np.arange(i1 - i0) / sf
    cmap = ListedColormap(["#EEEEEE"] + [CLASS_COL[n] for n in names])
    sub = spec.subgridspec(2, 1, height_ratios=[6, 0.7], hspace=0.08)
    ax = fig.add_subplot(sub[0]); axl = fig.add_subplot(sub[1], sharex=ax)
    seg = data[:, i0:i1] * 1e6
    step = np.percentile(np.abs(seg[[ch.index(c) for c in TRACE_CH]]), 99) * 2.2
    for k, c in enumerate(TRACE_CH):
        ax.plot(tt, seg[ch.index(c)] - k * step, color=col, lw=0.45)
    ax.set_yticks([-k * step for k in range(len(TRACE_CH))]); ax.set_yticklabels(TRACE_CH)
    ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", length=0, labelbottom=False)
    y0 = -(len(TRACE_CH) - 1) * step
    bar = 50 if step > 40 else 20                     # scale bar comparable to the trace spacing
    ax.plot([tt[-1] + 0.06] * 2, [y0, y0 + bar], color="k", lw=0.9, clip_on=False)
    ax.text(tt[-1] + 0.1, y0 + bar / 2, f"{bar} µV", va="center", fontsize=6)
    ax.set_title(title, loc="left", pad=3)
    letter(ax, tag, x=-0.1, y=1.06)
    axl.imshow((lab[i0:i1] + 1)[None, :], aspect="auto", cmap=cmap, vmin=0, vmax=len(names),
               extent=[0, tt[-1], 0, 1], interpolation="nearest")
    axl.set_yticks([]); axl.set_xlabel("Time (s)", labelpad=1)
    for s in ("left", "right", "top"):
        axl.spines[s].set_visible(False)
    axl.set_ylabel("Maps", rotation=0, ha="right", va="center", fontsize=6.5)


def spectra(ax, d):
    ch = list(d["ch"]); f = d["f"]; m = (f >= 1) & (f <= 20)
    for k, c in enumerate(SPEC_CH):
        i = ch.index(c)
        ax.semilogy(f[m], d["p_r"][i, m] * 1e12, color=LINE_COL[k], lw=1.2)
        ax.semilogy(f[m], d["p_s"][i, m] * 1e12, color="black", lw=0.6, ls=DASH)
    ax.set_xlabel("Frequency (Hz)", labelpad=1); ax.set_ylabel("Power (µV²/Hz)")
    ax.set_title("Power at each electrode", loc="left", pad=3)
    h = [Line2D([], [], color=LINE_COL[k], lw=1.2, label=c) for k, c in enumerate(SPEC_CH)]
    h += [Line2D([], [], color="black", lw=0.6, ls=DASH, label="Surrogate")]
    ax.legend(handles=h, fontsize=6, loc="upper right", handlelength=1.6, labelspacing=0.25)


def coherence_panel(ax, d):
    f = d["f"]; m = (f >= 1) & (f <= 20)
    for k in range(len(COH_PAIRS)):
        ax.plot(f[m], d["coh_r"][k][m], color=LINE_COL[k], lw=1.2)
        ax.plot(f[m], d["coh_s"][k][m], color="black", lw=0.6, ls=DASH)
    ax.set_ylim(0, 1.22); ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xlabel("Frequency (Hz)", labelpad=1); ax.set_ylabel("Coherence")
    ax.set_title("Coupling between electrodes", loc="left", pad=3)
    h = [Line2D([], [], color=LINE_COL[k], lw=1.2, label=f"{a}-{b}") for k, (a, b) in enumerate(COH_PAIRS)]
    ax.legend(handles=h, fontsize=6, loc="upper center", ncol=3, handlelength=1.4, columnspacing=0.9,
              borderaxespad=0.1)


def effects_panel(ax, E, meas, unit, title):
    d = E[(E.measure == meas) & E.real_credible]
    for _, r in d.iterrows():
        mk = "o" if str(r.effect).startswith("age") else "s"
        c = CLASS_COL.get(map_name(r["map"]), "#555")
        ax.errorbar(r.real, r.surrogate, xerr=[[r.real - r.real_l95], [r.real_u95 - r.real]],
                    yerr=[[r.surrogate - r.sur_l95], [r.sur_u95 - r.surrogate]], fmt=mk, ms=3,
                    color=c, ecolor=c, elinewidth=0.4, alpha=0.9, mec="white", mew=0.3)
    lim = np.nanmax(np.abs(np.r_[d.real_l95, d.real_u95, d.sur_l95, d.sur_u95])) * 1.08
    ax.plot([-lim, lim], [-lim, lim], color="#999", lw=0.6, ls=DASH, zorder=0)
    ax.axhline(0, color="#e2e2e2", lw=0.5, zorder=0); ax.axvline(0, color="#e2e2e2", lw=0.5, zorder=0)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal", adjustable="box")
    med = np.nanmedian(d.pct_reproduced)
    ax.text(0.04, 0.96, f"Median {med:.0f}% reproduced", transform=ax.transAxes, va="top", fontsize=6.3)
    ax.set_xlabel(f"Real effect ({unit})", labelpad=1); ax.set_ylabel(f"Surrogate effect ({unit})")
    ax.set_title(title, loc="left", pad=3)


def ccdf_panel(ax, Dd, age="5m"):
    du = Dd[Dd.analysis == "duration"]
    grid = sorted({float(c.split("_")[-1]) for c in du.columns if c.startswith("real_ccdf_")})
    for n in NAMES:
        d = du[(du.timepoint == age) & (du.item.map(map_name) == n)]
        if not len(d):
            continue
        yr = np.array([d[f"real_ccdf_{g:g}"].mean() for g in grid], float)
        ys = np.array([d[f"sur_ccdf_{g:g}"].mean() for g in grid], float)
        yr[yr <= 0] = np.nan; ys[ys <= 0] = np.nan          # end each line where the share reaches 0 (log axis)
        ax.loglog(grid, yr, "-", color=CLASS_COL[n], lw=1.1)
        ax.loglog(grid, ys, color=CLASS_COL[n], lw=0.6, ls=DASH)
    ax.set_ylim(5e-4, 1.2); ax.set_xlim(30, 500)
    ax.set_xticks([50, 100, 200, 400]); ax.set_xticks([], minor=True)
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Segment duration (ms)", labelpad=1); ax.set_ylabel("Share of segments ≥ duration")
    ax.set_title("Segment durations, 5 months", loc="left", pad=3)
    ax.set_box_aspect(1)
    ax.legend(handles=[Line2D([], [], color="#444", lw=1.1, label="Real"),
                       Line2D([], [], color="#444", lw=0.6, ls=DASH, label="Surrogate")],
              fontsize=6, loc="lower left", handlelength=1.6)


# ---------------------------------------------------------------------------
def main():
    args = sys.argv[1:]
    if os.path.exists(CACHE) and not args:
        d = dict(np.load(CACHE, allow_pickle=True))
        print(f"Example recording: {d['key']} (saved arrays)")
    else:
        d = compute_example(args[0] if args else None, args[1] if len(args) > 1 else "nonsocial")
    E = pd.read_csv(EFFECTS)
    E["real_credible"] = E.real_credible.astype(str).str.lower().eq("true")
    Dd = pd.read_csv(DYN)

    fig = plt.figure(figsize=(180 * MM, 140 * MM))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.25, 1], hspace=0.38)
    top = outer[0].subgridspec(2, 2, width_ratios=[1.55, 1], hspace=0.62, wspace=0.5)
    traces(fig, top[0, 0], d, d["run_r"], d["lab_r"], "Real EEG and its microstate sequence", REAL_COL, "a")
    traces(fig, top[1, 0], d, d["run_s"], d["lab_s"], "Its surrogate: phases randomized", SUR_COL, "b")
    ax_c = fig.add_subplot(top[0, 1]); spectra(ax_c, d); letter(ax_c, "c", x=-0.24, y=1.06)
    ax_d = fig.add_subplot(top[1, 1]); coherence_panel(ax_d, d); letter(ax_d, "d", x=-0.24, y=1.06)

    bot = outer[1].subgridspec(1, 3, wspace=0.55)
    ax_e = fig.add_subplot(bot[0, 0]); effects_panel(ax_e, E, "coverage", "pp", "Coverage effects")
    letter(ax_e, "e", x=-0.32, y=1.06)
    ax_f = fig.add_subplot(bot[0, 1]); effects_panel(ax_f, E, "duration", "%", "Duration effects")
    letter(ax_f, "f", x=-0.32, y=1.06)
    ax_g = fig.add_subplot(bot[0, 2]); ccdf_panel(ax_g, Dd); letter(ax_g, "g", x=-0.32, y=1.06)

    handles = [Patch(color=CLASS_COL[n], label=n) for n in NAMES] + [Patch(color="#EEEEEE", label="Unlabeled")]
    handles += [Line2D([], [], marker="o", ls="", color="#555", ms=3, label="Age change"),
                Line2D([], [], marker="s", ls="", color="#555", ms=3, label="Social minus nonsocial")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=10, fontsize=6.3,
               handlelength=1.1, columnspacing=1.0)
    save(fig, "fig4_surrogates")


if __name__ == "__main__":
    main()
