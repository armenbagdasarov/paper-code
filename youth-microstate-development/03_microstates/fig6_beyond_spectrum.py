"""
fig6_beyond_spectrum.py
=======================
Figure 6: microstate organization beyond the stationary spectrum.

  a  Real-to-surrogate variance of windowed coverage (median, 95% CI) by
     window length at 5m, 10m and 3y, as measured (filled, solid) and after
     removing band-power fluctuations (open, dashed); circles nonsocial,
     squares social
  b  Within-visit age prediction (Spearman r) by feature set
  c  Across-visit stability of the brain-age gap (Spearman rho, 95% CI);
     shaded rows = spectrally adjusted microstate gaps

Inputs:  OUTPUT_ROOT/backfit/7map_surrogate/clustering/power/power_partial_by_age_condition.csv
         OUTPUT_ROOT/analysis/maturity_index/maturity_accuracy.csv, maturity_gap_stability.csv
Output:  OUTPUT_ROOT/figures/fig6_beyond_spectrum.png / .pdf

Usage:  python fig6_beyond_spectrum.py
"""

import os

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from config import OUTPUT_ROOT
from figure_style import AGES, AGE_COL, AGE_LABEL, AGE_SHORT, DASH, MM, save

CLUST = os.path.join(OUTPUT_ROOT, "backfit", "7map_surrogate", "clustering", "power",
                     "power_partial_by_age_condition.csv")
MATUR = os.path.join(OUTPUT_ROOT, "analysis", "maturity_index")
ACC = os.path.join(MATUR, "maturity_accuracy.csv")
STAB = os.path.join(MATUR, "maturity_gap_stability.csv")

WINDOWS = [1, 2, 4]
SET_COL = {"SPEC": "#3B6FB6", "MS": "#9B72B0", "BOTH": "#8A8A8A"}
SET_LAB = {"SPEC": "Spectral", "MS": "Microstate", "BOTH": "Both"}
GAPS = [("gap_SPEC", "Spectral gap"),
        ("gap_MS", "Microstate gap"),
        ("gap_MSbeyond", "Microstate gap,\nspectral gap removed"),
        ("gap_MSbeyond_strict", "+ 5 spectral\nmeasures removed"),
        ("gap_MSbeyond_regional", "+ 20 regional\nmeasures removed")]
PAIRS = [("5m vs 10m", "5 → 10 mo", "#2A9D8F"), ("10m vs 3y", "10 mo → 3 y", "#D4A017"),
         ("5m vs 3y", "5 mo → 3 y", "#3B0F70")]


def panel_clustering(axes):
    T = pd.read_csv(CLUST)
    for c in ("before", "after"):
        for s in ("", "_lo", "_hi"):
            T[f"vr_{c}{s}"] = np.exp(T[f"excess_{c}{s}"])
    ymax = np.nanmax(T[["vr_before_hi", "vr_after_hi"]].values) + 0.01
    for k, (ax, a) in enumerate(zip(axes, AGES)):
        for cond, dx, mk in (("nonsocial", -0.07, "o"), ("social", 0.07, "s")):
            d = T[(T.timepoint == a) & (T.condition == cond)].sort_values("W")
            x = np.log2(d.W.values) + dx
            ax.errorbar(x, d.vr_before, yerr=[d.vr_before - d.vr_before_lo, d.vr_before_hi - d.vr_before],
                        color=AGE_COL[a], marker=mk, ms=3, lw=1.0, elinewidth=0.6, capsize=0)
            ax.errorbar(x + 0.035, d.vr_after, yerr=[d.vr_after - d.vr_after_lo, d.vr_after_hi - d.vr_after],
                        color=AGE_COL[a], marker=mk, ms=3, lw=0.8, ls=DASH, mfc="white", mew=0.7,
                        elinewidth=0.6, capsize=0, alpha=0.9)
        ax.axhline(1, color="#9a9a9a", lw=0.6, zorder=0)
        ax.set_xticks(np.log2(WINDOWS)); ax.set_xticklabels([f"{w}" for w in WINDOWS])
        ax.set_xlim(-0.35, 2.35); ax.set_ylim(0.98, ymax)
        ax.set_xlabel("Window (s)")
        ax.set_title(AGE_LABEL[a], pad=2, color=AGE_COL[a], fontweight="bold")
        if k == 0:
            ax.set_ylabel("Variance of windowed coverage,\nreal / surrogate")
        else:
            ax.set_yticklabels([])
    handles = [Line2D([], [], color="#444", marker="o", ms=3, lw=1.0, label="As measured"),
               Line2D([], [], color="#444", marker="o", ms=3, lw=0.8, ls=DASH, mfc="white",
                      label="Band power removed"),
               Line2D([], [], color="#444", marker="o", ms=3, lw=0, label="Nonsocial"),
               Line2D([], [], color="#444", marker="s", ms=3, lw=0, label="Social")]
    axes[-1].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.04, 1.0), fontsize=6.3,
                    handlelength=2.2, labelspacing=0.4)


def panel_accuracy(ax):
    A = pd.read_csv(ACC)
    w = A[A.scope.str.startswith("within")].copy()
    w["visit"] = w.scope.str.replace("within ", "")
    for j, s in enumerate(["SPEC", "MS", "BOTH"]):
        d = w[w.set == s].set_index("visit").reindex(AGES)
        ax.bar(np.arange(3) + (j - 1) * 0.26, d.r, width=0.25, color=SET_COL[s], label=SET_LAB[s])
    ax.axhline(0, color="#9a9a9a", lw=0.6)
    ax.set_xticks(range(3)); ax.set_xticklabels([AGE_SHORT[a] for a in AGES])
    ax.set_ylabel("Predicted vs actual age\n(Spearman r, within visit)")
    ax.set_ylim(0, max(0.05, np.nanmax(w.r)) * 1.35)
    ax.legend(loc="upper left", fontsize=6.3, handlelength=1.2, ncol=3, columnspacing=0.8)


def panel_stability(ax):
    S = pd.read_csv(STAB)
    gaps = [(g, l) for g, l in GAPS if g in set(S.gap)]
    for j, (cmp_, lab, col) in enumerate(PAIRS):
        for i, (g, _) in enumerate(gaps):
            r = S[(S.gap == g) & (S.comparison == cmp_)]
            if not len(r):
                continue
            r = r.iloc[0]
            y = i + (j - 1) * 0.22
            ax.errorbar(r.rho, y, xerr=[[r.rho - r.lo], [r.hi - r.rho]], color=col, marker="o", ms=3,
                        lw=0.9, capsize=0, label=lab if i == 0 else None)
    ax.axvline(0, color="#9a9a9a", lw=0.6)
    ax.axhspan(1.5, len(gaps) - 0.5, color="#F3EEF7", zorder=0, lw=0)
    ax.set_yticks(range(len(gaps))); ax.set_yticklabels([l for _, l in gaps], fontsize=6.3)
    ax.invert_yaxis()
    ax.set_xlabel("Stability of the child's gap across visits (Spearman ρ, 95% CI)")
    ax.set_xlim(min(-0.05, S.lo.min() - 0.03), max(0.7, S.hi.max() + 0.03))
    ax.legend(loc="lower right", fontsize=6.3, handlelength=1.2)


def main():
    fig = plt.figure(figsize=(180 * MM, 112 * MM))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1], hspace=0.62)
    gs_a = gs[0].subgridspec(1, 4, width_ratios=[1, 1, 1, 0.75], wspace=0.12)
    axes_a = [fig.add_subplot(gs_a[0, j]) for j in range(3)]
    panel_clustering(axes_a)
    gs_b = gs[1].subgridspec(1, 2, width_ratios=[0.8, 1.35], wspace=0.9)
    ax_b, ax_c = fig.add_subplot(gs_b[0, 0]), fig.add_subplot(gs_b[0, 1])
    panel_accuracy(ax_b)
    panel_stability(ax_c)

    axes_a[0].text(-0.42, 1.14, "a", transform=axes_a[0].transAxes, fontsize=10, fontweight="bold", va="bottom")
    axes_a[0].text(-0.28, 1.14, "Clustering of maps over seconds",
                   transform=axes_a[0].transAxes, fontsize=7.5, fontweight="bold", va="bottom")
    ax_b.text(-0.38, 1.08, "b", transform=ax_b.transAxes, fontsize=10, fontweight="bold", va="bottom")
    ax_b.text(-0.2, 1.08, "Age prediction within visits",
              transform=ax_b.transAxes, fontsize=7.5, fontweight="bold", va="bottom")
    ax_c.text(-0.36, 1.08, "c", transform=ax_c.transAxes, fontsize=10, fontweight="bold", va="bottom")
    ax_c.text(-0.28, 1.08, "Stability of the brain-age gap across visits",
              transform=ax_c.transAxes, fontsize=7.5, fontweight="bold", va="bottom")

    save(fig, "fig6_beyond_spectrum")


if __name__ == "__main__":
    main()
