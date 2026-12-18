"""
fig3_spectrum.py
================
Figure 3: the developing EEG spectrum.

  a  Normalized power spectra by visit (median and interquartile range)
  b  Dominant peak frequency in recordings with a clear peak, by visit and
     condition (black lines = medians); shading marks the adult theta and
     alpha ranges
  c  Median relative band power by visit and condition

Inputs:  OUTPUT_ROOT/spectral/spectral_measures.csv, spectral/psd/*.npz
Output:  OUTPUT_ROOT/figures/fig3_spectrum.png / .pdf

Usage:  python fig3_spectrum.py
"""

import os

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from config import OUTPUT_ROOT
from figure_style import AGES, AGE_COL, AGE_LABEL, AGE_SHORT, MM, letter, save

SPEC = os.path.join(OUTPUT_ROOT, "spectral")
BANDS = [("slow", "2-4"), ("theta", "4-6"), ("low_alpha", "6-9"), ("high_alpha", "9-12"), ("beta", "12-18")]
BAND_COL = {"slow": "#5E3C99", "theta": "#3B6FB6", "low_alpha": "#2A9D8F", "high_alpha": "#E9A23B", "beta": "#D1495B"}


def load_spectra():
    """Normalized spectrum (share of 2-18 Hz power) of every recording, by visit."""
    pdir = os.path.join(SPEC, "psd")
    spec, freqs = {a: [] for a in AGES}, None
    for fn in sorted(os.listdir(pdir)):
        a = fn.split("_")[0]
        if fn.endswith(".npz") and a in spec:
            z = np.load(os.path.join(pdir, fn), allow_pickle=True)
            f = z["freqs"]; m = (f >= 2) & (f <= 18); s = z["psd"].mean(0)[m]
            freqs = f[m]; spec[a].append(s / s.sum())
    return freqs, spec


def main():
    D = pd.read_csv(os.path.join(SPEC, "spectral_measures.csv"))
    D["peak_clear"] = D.peak_clear.astype(str).str.lower().eq("true")
    W = D[D.region == "all"]
    freqs, spec = load_spectra()

    fig, axes = plt.subplots(1, 3, figsize=(180 * MM, 62 * MM),
                             gridspec_kw={"wspace": 0.45, "width_ratios": [1.1, 1, 1.05]})

    ax = axes[0]
    for x in (4, 6, 9, 12):
        ax.axvline(x, color="#e6e6e6", lw=0.5, zorder=0)
    for a in AGES:
        if spec[a]:
            M = np.log10(np.array(spec[a]))
            ax.plot(freqs, np.median(M, 0), color=AGE_COL[a], lw=1.3, label=AGE_LABEL[a])
            ax.fill_between(freqs, np.percentile(M, 25, 0), np.percentile(M, 75, 0),
                            color=AGE_COL[a], alpha=0.15, lw=0)
    ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel(r"log$_{10}$ share of 2-18 Hz power")
    ax.set_xticks([2, 4, 6, 9, 12, 18])
    ax.set_title("Normalized spectra", loc="left", pad=3)
    ax.legend(fontsize=6.3, loc="lower left", handlelength=1.4)
    letter(ax, "a", x=-0.22)

    ax = axes[1]
    clear = W[W.peak_clear]
    ax.axhspan(4, 8, color="#3B6FB6", alpha=0.07, lw=0, zorder=0)
    ax.axhspan(8, 12, color="#E9A23B", alpha=0.08, lw=0, zorder=0)
    for i, a in enumerate(AGES):
        for c, off, alpha in (("nonsocial", -0.17, 0.35), ("social", 0.17, 0.75)):
            v = clear[(clear.timepoint == a) & (clear.condition == c)].ipf.dropna().values
            if not len(v):
                continue
            parts = ax.violinplot(v, positions=[i + off], widths=0.3, showextrema=False)
            for pc in parts["bodies"]:
                pc.set_facecolor(AGE_COL[a]); pc.set_alpha(alpha); pc.set_edgecolor("none")
            ax.plot([i + off - 0.08, i + off + 0.08], [np.median(v)] * 2, color="black", lw=1.1)
    ax.set_xticks(range(3)); ax.set_xticklabels([AGE_SHORT[a] for a in AGES])
    ax.set_ylim(3.6, 12.4); ax.set_ylabel("Dominant peak frequency (Hz)")
    ax.text(2.55, 6, "adult\ntheta", fontsize=6, color="#3B6FB6", va="center", ha="left")
    ax.text(2.55, 10, "adult\nalpha", fontsize=6, color="#B5791A", va="center", ha="left")
    ax.set_xlim(-0.5, 2.95)
    ax.set_title("Dominant peak frequency", loc="left", pad=3)
    ax.legend(handles=[Patch(color="#777", alpha=0.35, label="Nonsocial"),
                       Patch(color="#777", alpha=0.75, label="Social")],
              fontsize=6.3, loc="upper left", handlelength=1.0)
    letter(ax, "b", x=-0.22)

    ax = axes[2]
    cells = [(a, c) for a in AGES for c in ("nonsocial", "social")]
    x = np.array([0, 0.75, 2.0, 2.75, 4.0, 4.75]); bottom = np.zeros(len(cells))
    med = {b: np.array([W[(W.timepoint == a) & (W.condition == c)][f"rel_{b}"].median() for a, c in cells])
           for b, _ in BANDS}
    tot = np.nansum([med[b] for b, _ in BANDS], axis=0)       # medians of shares rescaled to sum to 1
    for b, rng in BANDS:
        v = med[b] / tot
        ax.bar(x, v, bottom=bottom, width=0.65, color=BAND_COL[b], edgecolor="white", lw=0.4,
               label=f"{b.replace('_', ' ').capitalize()} {rng} Hz")
        bottom += v
    ax.set_xticks(x); ax.set_xticklabels(["N", "S"] * 3, fontsize=6.3)
    for i, a in enumerate(AGES):
        ax.text(x[2 * i] + 0.375, -0.13, AGE_SHORT[a], transform=ax.get_xaxis_transform(), ha="center", fontsize=6.8)
    ax.set_ylabel("Share of 2-18 Hz power"); ax.set_ylim(0, 1)
    ax.set_xlim(-0.5, 5.25)
    ax.set_title("Relative band power", loc="left", pad=3)
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h[::-1], lab[::-1], fontsize=6, loc="upper left", bbox_to_anchor=(1.0, 1.0), handlelength=1.0,
              labelspacing=0.35)
    letter(ax, "c", x=-0.22)
    save(fig, "fig3_spectrum")


if __name__ == "__main__":
    main()
