"""
graphical_abstract.py
=====================
Graphical abstract (landscape, 13 x 6 cm).

  1  The seven-map template; the Infant map is ringed
  2  Median normalized spectra at 5 mo, 10 mo and 3 y, with the median
     dominant peak frequency marked
  3  Credible age effects on coverage, real vs spectrum-preserving surrogate
  Bottom band: summary, with the upper limit on discrete switching

Inputs:  OUTPUT_ROOT/stage2/template_7map/group_modk_k7.pkl
         OUTPUT_ROOT/spectral/psd/*.npz, spectral/spectral_measures.csv
         OUTPUT_ROOT/backfit/7map_surrogate/effects_real_vs_surrogate.csv
         OUTPUT_ROOT/spectral/positive_control/implied_switching_share.csv
         OUTPUT_ROOT/analysis/youth_ms_analysis_long.csv
Output:  OUTPUT_ROOT/figures/graphical_abstract.tiff / .pdf / .png

Usage:  python graphical_abstract.py
"""

import os

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon
import numpy as np
import pandas as pd
from mne.viz import plot_topomap

from config import OUTPUT_ROOT
from figure_style import AGES, AGE_COL, AGE_SHORT, CLASS_COL, FIG_DIR, NAMES, map_name
from fig1_maps import load_template
from fig3_spectrum import load_spectra

SPEC = os.path.join(OUTPUT_ROOT, "spectral")
EFFECTS = os.path.join(OUTPUT_ROOT, "backfit", "7map_surrogate", "effects_real_vs_surrogate.csv")
IMPLIED = os.path.join(SPEC, "positive_control", "implied_switching_share.csv")
LONG = os.path.join(OUTPUT_ROOT, "analysis", "youth_ms_analysis_long.csv")
INK, MUTED, CARD, BAND = "#1E2430", "#6B7280", "#F4F5F7", "#253047"

CM = 1 / 2.54
plt.rcParams.update({
    "font.size": 6.5, "axes.labelsize": 6, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5,
    "axes.linewidth": 0.5, "axes.edgecolor": "#444444", "xtick.color": "#444444", "ytick.color": "#444444",
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
    "axes.facecolor": "none",
})


def peak_frequencies():
    """Median dominant peak frequency per visit (recordings with a clear peak)."""
    D = pd.read_csv(os.path.join(SPEC, "spectral_measures.csv"))
    D = D[(D.region == "all") & D.peak_clear.astype(str).str.lower().eq("true")]
    return D.groupby("timepoint").ipf.median().to_dict()


def n_children():
    L = pd.read_csv(LONG, usecols=lambda c: c in ("base_id", "participant_id"))
    col = "base_id" if "base_id" in L.columns else "participant_id"
    return L[col].nunique()


def switching_limit():
    """Largest upper 95% limit on the switching share over simulation settings (%)."""
    I = pd.read_csv(IMPLIED)
    return 100 * np.nanmax(I[["dGEV_w_upper", "dCorr_w_upper"]].values)


# --- drawing helpers ----------------------------------------------------------
def card(fig, x, y, w, h, num, title):
    fig.add_artist(FancyBboxPatch((x, y), w, h, transform=fig.transFigure, fc=CARD, ec="none", zorder=-5,
                                  boxstyle="round,pad=0,rounding_size=0.012"))
    fig.text(x + 0.024, y + h - 0.075, num, color="white", fontsize=6.2, fontweight="bold",
             ha="center", va="center", bbox=dict(boxstyle="circle,pad=0.25", fc=INK, ec="none"))
    fig.text(x + 0.048, y + h - 0.075, title, color=INK, fontsize=6.5, fontweight="bold", va="center")


def chevron(fig, x, y):
    fig.add_artist(Polygon([(x, y + 0.035), (x + 0.012, y), (x, y - 0.035)], closed=True,
                           transform=fig.transFigure, fc="#B8BEC8", ec="none", zorder=-4))


def main():
    T, info = load_template()
    freqs, spec = load_spectra()
    spec = {a: np.median(np.log10(np.array(v)), 0) for a, v in spec.items() if v}
    peak = peak_frequencies()
    E = pd.read_csv(EFFECTS)
    E["real_credible"] = E.real_credible.astype(str).str.lower().eq("true")
    E = E[(E.measure == "coverage") & E.real_credible & E.effect.astype(str).str.startswith("age")]

    fig = plt.figure(figsize=(13 * CM, 6 * CM), facecolor="white")
    y0, h0 = 0.25, 0.71

    # 1  maps ---------------------------------------------------------------
    card(fig, 0.010, y0, 0.355, h0, "1", f"Seven maps in {n_children():,} children")
    fig.text(0.058, y0 + h0 - 0.135, "5 months to 3 years", color=MUTED, fontsize=6, va="center")
    rows = [(["S1", "S2", "S3", "S4"], 0.545, 0.030), (["S5", "M7", "Infant"], 0.300, 0.024)]
    for names, y, x0 in rows:
        for j, n in enumerate(names):
            ax = fig.add_axes([x0 + j * 0.082, y, 0.072, 0.155])
            i = NAMES.index(n)
            v = np.max(np.abs(T[i]))
            plot_topomap(T[i], info, axes=ax, show=False, cmap="RdBu_r", vlim=(-v, v), contours=0,
                         sensors=False, outlines="head", sphere="auto")
            ax.text(0.5, 1.10, n, transform=ax.transAxes, ha="center", va="bottom", fontsize=6.3,
                    fontweight="bold", color=CLASS_COL[n])
            if n == "Infant":
                ax.add_patch(Circle((0.5, 0.47), 0.56, transform=ax.transAxes, fill=False,
                                    ec=CLASS_COL["Infant"], lw=1.1, clip_on=False))
    fig.text(0.281, 0.375, "Infant map\nfades after\n10 months", color=CLASS_COL["Infant"], fontsize=5.8,
             va="center", linespacing=1.15, fontweight="bold")
    chevron(fig, 0.370, 0.60)

    # 2  spectrum -----------------------------------------------------------
    card(fig, 0.387, y0, 0.305, h0, "2", "Dominant rhythm speeds up")
    ax = fig.add_axes([0.420, 0.355, 0.240, 0.385])
    for a in AGES:
        if a not in spec:
            continue
        ax.plot(freqs, spec[a], color=AGE_COL[a], lw=1.3)
        fx = peak[a]; fy = np.interp(fx, freqs, spec[a])          # median individual peak frequency
        ax.plot(fx, fy, "o", ms=3.2, color=AGE_COL[a], mec="white", mew=0.5, zorder=4)
        ax.text(0.99, 0.97 - 0.12 * AGES.index(a), f"{AGE_SHORT[a]}  {fx:.1f} Hz", transform=ax.transAxes,
                color=AGE_COL[a], fontsize=5.8, ha="right", va="top", fontweight="bold")
    ax.set_xlim(3, 14); ax.set_xticks([4, 6, 8, 10, 12, 14]); ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Frequency (Hz)", labelpad=1)
    m = (freqs >= 3) & (freqs <= 14)
    vals = np.concatenate([v[m] for v in spec.values()])
    lo, hi = vals.min(), vals.max(); ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.10 * (hi - lo))
    ax.text(0.0, 1.02, "Relative power (log)", transform=ax.transAxes, fontsize=5.6, color=MUTED, va="bottom")
    chevron(fig, 0.697, 0.60)

    # 3  surrogates ---------------------------------------------------------
    card(fig, 0.714, y0, 0.276, h0, "3", "Spectrum-only surrogates")
    fig.text(0.762, y0 + h0 - 0.135, "reproduce development", color=MUTED, fontsize=6,
             va="center")
    ax = fig.add_axes([0.772, 0.365, 0.20, 0.30])
    lim = np.nanmax(np.abs(np.r_[E.real, E.surrogate])) * 1.12
    ax.plot([-lim, lim], [-lim, lim], color="#AEB4BD", lw=0.6, ls=(0, (3, 1.5)), zorder=0)
    for _, r in E.iterrows():
        n = map_name(r["map"])
        ax.plot(r.real, r.surrogate, "o", ms=3.4, color=CLASS_COL.get(n, "#555"), mec="white", mew=0.4)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal", adjustable="box")
    tick = np.floor(lim)
    ax.set_xticks([-tick, 0, tick]); ax.set_yticks([-tick, 0, tick])
    ax.set_xlabel("Real (pp)", labelpad=1); ax.set_ylabel("Surrogate (pp)", labelpad=1)
    ax.text(0.97, 0.05, f"{np.nanmedian(E.pct_reproduced):.0f}%\nreproduced", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6, fontweight="bold", color=INK, linespacing=1.05)
    ax.text(0.0, 1.03, "Age effects on coverage", transform=ax.transAxes, fontsize=5.6, color=MUTED,
            va="bottom")

    # take-home band --------------------------------------------------------
    fig.add_artist(FancyBboxPatch((0.010, 0.035), 0.980, 0.170, transform=fig.transFigure, fc=BAND,
                                  ec="none", zorder=-5, boxstyle="round,pad=0,rounding_size=0.012"))
    fig.text(0.5, 0.135, "Microstate development in early childhood follows the maturing brain rhythm",
             color="white", fontsize=7.2, fontweight="bold", ha="center", va="center")
    fig.text(0.5, 0.072, f"No evidence of discrete brain states: at most about {switching_limit():.0f}% of the signal",
             color="#C9D2E3", fontsize=6.2, ha="center", va="center")

    os.makedirs(FIG_DIR, exist_ok=True)                      # exact 13 x 6 cm canvas (no tight bounding box)
    out = os.path.join(FIG_DIR, "graphical_abstract")
    fig.savefig(out + ".pdf", facecolor="white")
    fig.savefig(out + ".png", dpi=600, facecolor="white")
    fig.savefig(out + ".tiff", dpi=600, facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print("Wrote figures/graphical_abstract.pdf/.png/.tiff")


if __name__ == "__main__":
    main()
