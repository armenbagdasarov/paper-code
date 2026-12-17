"""
fig5_positive_control.py
========================
Figure 5: sensitivity of the surrogate test to discrete states.

  a  Data-minus-surrogate explained variance (GEV) against the simulated
     switching share w, by dwell time and transition type; inset w <= 0.2;
     orange band = real data (95% CI)
  b  Detectable switching share per simulation setting (blue; bar = median)
     and the share allowed by the real data (orange; filled = upper 95%
     limit, open = estimate)
  c  Duration effect of discrete states in simulated data and their surrogates

Inputs:  OUTPUT_ROOT/spectral/positive_control/sensitivity.csv,
         observed_real_vs_surrogate.csv, bound.csv, implied_switching_share.csv,
         effects.csv
Output:  OUTPUT_ROOT/figures/fig5_positive_control.png / .pdf

Usage:  python fig5_positive_control.py
"""

import os

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from config import OUTPUT_ROOT
from figure_style import AGES, AGE_SHORT, DASH, MM, letter, save

PC = os.path.join(OUTPUT_ROOT, "spectral", "positive_control")
DWELLS = (60, 100, 150)
DWELL_COL = {60: "#9CC3E4", 100: "#3B6FB6", 150: "#1B2F5E"}
REAL_COL = "#E9A23B"


def sensitivity_lines(ax, S, wmax=None, lw=0.9, ms=1.8):
    for dw in DWELLS:
        for tr, ls in (("sharp", "-"), ("smooth", DASH)):
            d = S[(S.dwell == dw) & (S.trans == tr)]
            if wmax is not None:
                d = d[d.w <= wmax]
            g = d.groupby("w")[["dGEV"]].mean().reset_index()      # mean over visits
            ax.plot(g.w, g.dGEV, ls=ls, color=DWELL_COL[dw], lw=lw, marker="o", ms=ms)


def main():
    S, O, B, I, E = (pd.read_csv(os.path.join(PC, f)) for f in
                     ("sensitivity.csv", "observed_real_vs_surrogate.csv", "bound.csv",
                      "implied_switching_share.csv", "effects.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(180 * MM, 64 * MM),
                             gridspec_kw={"wspace": 0.55, "width_ratios": [1.1, 1, 1]})
    sqrt_scale = dict(functions=(lambda v: np.sqrt(np.clip(v, 0, None)), np.square))
    wt = [0, 0.1, 0.25, 0.5, 1]
    o = O[O.metric == "dGEV"]
    band = (o.obs_l95.min(), o.obs_u95.max())

    ax = axes[0]
    ax.axhspan(*band, color=REAL_COL, alpha=0.35, lw=0, zorder=0)
    sensitivity_lines(ax, S)
    ax.axhline(0, color="#999", lw=0.5, zorder=0)
    ins = ax.inset_axes([0.24, 0.53, 0.38, 0.35])
    ins.axhspan(*band, color=REAL_COL, alpha=0.35, lw=0, zorder=0)
    sensitivity_lines(ins, S, wmax=0.2, lw=0.7, ms=1.2)
    ins.axhline(0, color="#999", lw=0.4, zorder=0)
    ins.set_xlim(0, 0.205); ins.set_xticks([0, 0.1, 0.2]); ins.tick_params(labelsize=5.5, length=2, width=0.4)
    ins.set_title("w ≤ 0.2", fontsize=6, loc="left", pad=1, fontweight="normal")
    for sp in ins.spines.values():
        sp.set_linewidth(0.4)
    ins.spines[["top", "right"]].set_visible(False)
    ax.set_xscale("function", **sqrt_scale); ax.set_xticks(wt); ax.set_xticklabels([f"{v:g}" for v in wt])
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Switching share of variance (w)"); ax.set_ylabel("Explained variance, data minus surrogate")
    ax.set_title("Sensitivity", loc="left", pad=3)
    ax.legend(handles=[Line2D([], [], color=DWELL_COL[d], lw=1.2, label=f"Dwell {d} ms") for d in DWELLS]
              + [Line2D([], [], color="#555", lw=0.9, label="Sharp"),
                 Line2D([], [], color="#555", lw=0.9, ls=DASH, label="10-ms cross-fade"),
                 Patch(color=REAL_COL, alpha=0.35, label="Real data (95% CI)")],
              fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, handlelength=1.6,
              labelspacing=0.3, columnspacing=0.8)
    letter(ax, "a", x=-0.22)

    ax = axes[1]
    xmax = 0.0
    for i, a in enumerate(AGES):
        b = B[B.age == a].bound.values
        up = np.nanmax(I[I.age == a][["dGEV_w_upper", "dCorr_w_upper"]].values, axis=1)
        im = np.nanmax(I[I.age == a][["dGEV_w", "dCorr_w"]].values, axis=1)
        ax.scatter(b, i - 0.17 + np.linspace(-0.1, 0.1, len(b)), s=6, color="#3B6FB6", alpha=0.85, lw=0)
        ax.plot([np.nanmedian(b)] * 2, [i - 0.32, i - 0.02], color="#1B2F5E", lw=1.2)
        jit = np.linspace(-0.1, 0.1, len(up))
        ax.scatter(up, i + 0.17 + jit, s=6, color=REAL_COL, alpha=0.9, lw=0)
        ax.scatter(im, i + 0.17 + jit, s=5, facecolor="white", edgecolor="#B5651D", lw=0.5)
        xmax = np.nanmax([xmax, np.nanmax(b), np.nanmax(up)])
    ax.set_yticks(range(3)); ax.set_yticklabels([AGE_SHORT[a] for a in AGES]); ax.invert_yaxis()
    ax.set_xlabel("Switching share of variance (w)"); ax.set_xlim(-0.005, xmax * 1.1)
    ax.set_title("Detectable vs allowed", loc="left", pad=3)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color="#3B6FB6", ms=2.5, label="Detectable (bar: median)"),
                       Line2D([], [], marker="o", ls="", color=REAL_COL, ms=2.5, label="Real data, upper 95% limit"),
                       Line2D([], [], marker="o", ls="", mfc="white", mec="#B5651D", ms=2.5, label="Real data, estimate")],
              fontsize=6, loc="upper center", bbox_to_anchor=(0.45, -0.24), handlelength=0.8, labelspacing=0.3)
    letter(ax, "b", x=-0.2)

    ax = axes[2]
    e = E[E.w > 0]
    ax.plot(e.w, e.dwell_data, "-o", color="#3B6FB6", lw=1.0, ms=2.2, label="Simulated data")
    ax.plot(e.w, e.dwell_sur, ls=DASH, marker="o", color=REAL_COL, lw=1.0, ms=2.2, label="Its surrogate")
    ax.axhline(0, color="#999", lw=0.5)
    ax.set_xlabel("Switching share of variance (w)"); ax.set_ylabel("Effect of longer dwell on duration (%)")
    ax.set_title("Duration effect", loc="left", pad=3)
    ax.legend(fontsize=6, loc="upper left", handlelength=1.6)
    letter(ax, "c", x=-0.22)
    save(fig, "fig5_positive_control")


if __name__ == "__main__":
    main()
