"""
fig1_maps.py
============
Figure 1: microstate maps across early childhood.

  a  Split-half replicability: percentage of half-sample templates that
     recover each map, by k, at 5m, 10m and 3y (grey band = k not replicable
     at that visit; dashed line = 90% criterion)
  b  The seven-map template with its closest canonical adult map
     (Custo et al., 2017) and the spatial correlation

Inputs:  OUTPUT_ROOT/stage2/number_of_maps/presence.csv, replicability.csv
         OUTPUT_ROOT/stage2/template_7map/group_modk_k7.pkl
Output:  OUTPUT_ROOT/figures/fig1_maps.png / .pdf

Usage:  python fig1_maps.py
"""

import os
import pickle

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from mne.viz import plot_topomap

from config import OUTPUT_ROOT
from figure_style import AGES, AGE_LABEL, CLASS_COL, MM, NAMES, map_name, save

NMAPS = os.path.join(OUTPUT_ROOT, "stage2", "number_of_maps")
TEMPLATE = os.path.join(OUTPUT_ROOT, "stage2", "template_7map", "group_modk_k7.pkl")
KS = [4, 5, 6, 7]
RATE = 90
# Closest of the seven adult maps of Custo et al. (2017) and the spatial
# correlation (square root of shared variance), from the Microstate Template
# Explorer applied to the exported template (stage2/template_7map/export/).
CANON = {"S1": ("F", 0.95), "S2": ("B", 0.95), "S3": ("A", 0.99), "S4": ("D", 0.71),
         "S5": ("C", 0.98), "Infant": (None, 0.23), "M7": ("G", 0.96)}
NO_REP = "#EDEDED"


def load_template():
    """Template maps, average-referenced, unit norm, largest absolute value positive."""
    with open(TEMPLATE, "rb") as f:
        modk = pickle.load(f)
    T = modk.cluster_centers_.astype(float).copy()
    T -= T.mean(axis=1, keepdims=True)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    for i in range(len(T)):
        T[i] *= np.sign(T[i][np.argmax(np.abs(T[i]))]) or 1
    order = [[map_name(n) for n in modk.cluster_names].index(n) for n in NAMES]
    return T[order], modk.info


def panel_replicability(axes, P, R):
    for j, (ax, tp) in enumerate(zip(axes, AGES)):
        rr = R[R.timepoint == tp].set_index("k")
        for k in KS:
            if k in rr.index and not bool(rr.loc[k, "replicable"]):
                ax.axvspan(k - 0.5, k + 0.5, color=NO_REP, lw=0, zorder=0)
        ax.axhline(RATE, color="#777", ls=(0, (3, 2)), lw=0.6, zorder=1)
        for i, n in enumerate(NAMES):
            t = P[(P.timepoint == tp) & (P["class"] == n)].sort_values("k")
            dodge = (i - (len(NAMES) - 1) / 2) * 0.045        # horizontal offset so overlapping lines stay visible
            ax.plot(t.k + dodge, t.pct_recovered, "-o", color=CLASS_COL[n], lw=1.1, ms=2.6,
                    mec="white", mew=0.3, zorder=3, clip_on=False)
        ax.set_xlim(3.5, 7.5); ax.set_ylim(0, 100)
        ax.set_xticks(KS); ax.set_yticks([0, 50, 90, 100])
        ax.set_xlabel("Number of maps (k)")
        ax.set_title(AGE_LABEL[tp], pad=3, fontweight="normal")
        if j == 0:
            ax.set_ylabel("Half-sample templates\nrecovering the map (%)")
        else:
            ax.set_yticklabels([])
    handles = [Line2D([], [], color=CLASS_COL[n], marker="o", ms=2.6, lw=1.1, label=n) for n in NAMES]
    handles += [plt.Rectangle((0, 0), 1, 1, color=NO_REP, label="k not replicable"),
                Line2D([], [], color="#777", ls=(0, (3, 2)), lw=0.6, label="90% criterion")]
    axes[-1].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.03, 1.02), fontsize=6.3,
                    handlelength=1.6, borderaxespad=0, labelspacing=0.35)


def panel_template(axes, T, info):
    for i, (ax, n) in enumerate(zip(axes, NAMES)):
        v = np.max(np.abs(T[i]))
        plot_topomap(T[i], info, axes=ax, show=False, cmap="RdBu_r", vlim=(-v, v), contours=5,
                     sensors=False, outlines="head", sphere="auto")
        ax.set_title(n, color=CLASS_COL[n], fontsize=8, fontweight="bold", pad=2)
        canon, r = CANON[n]
        txt = f"≈ {canon}  (r = {r:.2f})" if canon else f"no adult map\n(r ≤ {r:.2f})"
        ax.text(0.5, -0.08, txt, transform=ax.transAxes, ha="center", va="top", fontsize=6.3,
                color="#333" if canon and r >= 0.9 else "#8a1c2b" if canon is None else "#555")


def main():
    P = pd.read_csv(os.path.join(NMAPS, "presence.csv"))
    R = pd.read_csv(os.path.join(NMAPS, "replicability.csv"))
    P["class"] = P["class"].map(map_name)
    T, info = load_template()

    fig = plt.figure(figsize=(180 * MM, 100 * MM))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.3, 1], hspace=0.42)
    gs_a = gs[0].subgridspec(1, 4, width_ratios=[1, 1, 1, 0.42], wspace=0.12)
    axes_a = [fig.add_subplot(gs_a[0, j]) for j in range(3)]
    panel_replicability(axes_a, P, R)
    gs_b = gs[1].subgridspec(1, 7, wspace=0.15)
    axes_b = [fig.add_subplot(gs_b[0, j]) for j in range(7)]
    panel_template(axes_b, T, info)

    axes_a[0].text(-0.38, 1.13, "a", transform=axes_a[0].transAxes, fontsize=10, fontweight="bold", va="bottom")
    axes_a[0].text(-0.26, 1.13, "Split-half replicability of each map", transform=axes_a[0].transAxes,
                   fontsize=7.5, fontweight="bold", va="bottom")
    axes_b[0].text(-0.78, 1.32, "b", transform=axes_b[0].transAxes, fontsize=10, fontweight="bold", va="bottom")
    axes_b[0].text(-0.58, 1.32, "Seven-map template and closest canonical adult map (Custo et al., 2017)",
                   transform=axes_b[0].transAxes, fontsize=7.5, fontweight="bold", va="bottom")
    save(fig, "fig1_maps")


if __name__ == "__main__":
    main()
