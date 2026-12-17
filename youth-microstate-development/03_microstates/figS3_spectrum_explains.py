"""
figS3_spectrum_explains.py
==========================
Supplementary Figure S3: spectral contributions to microstate development.

  a  Proportion of each credible microstate effect explained by the spectrum,
     1 - adjusted / primary (points = maps, vertical lines = medians;
     arrowheads mark values beyond -100% or 150%)
  b  Within-child coupling of spectral measures with coverage, duration and
     occurrence (outcome SD per predictor SD)
  c  Between-child coupling (same)

Inputs:  OUTPUT_ROOT/analysis/brms/spectral_attenuation.csv, spectral_coupling.csv
Output:  OUTPUT_ROOT/figures/figS3_spectrum_explains.png / .pdf

Usage:  python figS3_spectrum_explains.py
"""

import os

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from config import OUTPUT_ROOT
from figure_style import CLASS_COL, MM, NAMES, letter, map_name, save

BRMS = os.path.join(OUTPUT_ROOT, "analysis", "brms")
LO, HI = -100, 150
PREDS = ["cog", "peak_height", "rel_slow", "rel_theta", "rel_alpha"]
PRED_LAB = ["Dominant freq.", "Peak height", "Slow 2-4 Hz", "Theta 4-6 Hz", "Alpha 6-12 Hz"]
OUTCOMES = [("coverage_clr", "Coverage"), ("duration", "Duration"), ("occurrence", "Occurrence")]


def panel_explained(ax, A):
    groups = [("Duration, age 5 → 10 mo", (A.outcome == "duration") & (A.family == "age") & (A["at"] == "5m->10m")),
              ("Duration, age 10 mo → 3 y", (A.outcome == "duration") & (A.family == "age") & (A["at"] == "10m->3y")),
              ("Occurrence, age", (A.outcome == "occurrence") & (A.family == "age")),
              ("Coverage, age", (A.outcome == "coverage_pct") & (A.family == "age")),
              ("Condition, all measures", A.family == "condition"),
              ("Sex, all measures", A.family == "sex")]
    rng = np.random.default_rng(3)                         # vertical jitter only
    for gi, (lab, m) in enumerate(groups):
        d = A[m]
        y = len(groups) - 1 - gi
        for _, r in d.iterrows():
            v = np.clip(r.pct_explained, LO, HI)
            mk = ">" if r.pct_explained > HI else ("<" if r.pct_explained < LO else "o")
            ax.scatter(v, y + rng.uniform(-0.22, 0.22), s=11, color=CLASS_COL.get(r["class"], "#555"),
                       edgecolor="white", lw=0.3, zorder=3, marker=mk)
        if len(d):
            med = np.median(d.pct_explained)
            ax.plot([np.clip(med, LO, HI)] * 2, [y - 0.32, y + 0.32], color="black", lw=1.4, zorder=4)
            ax.text(HI + 5, y, f"{med:.0f}%", va="center", fontsize=6.3, fontweight="bold")
    ax.axvline(0, color="#999", lw=0.5); ax.axvline(100, color="#999", lw=0.5, ls="--")
    ax.set_yticks(range(len(groups))); ax.set_yticklabels([g[0] for g in groups][::-1])
    ax.set_xlim(LO - 5, HI + 25)
    ax.set_xlabel("Effect explained by the spectrum (%)\n(1 - adjusted / primary)")
    ax.set_title("Effects explained by the spectrum", loc="left", pad=3)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=3.5, color=CLASS_COL[n], label=n) for n in NAMES],
              fontsize=6, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=7, handletextpad=0.1,
              columnspacing=0.6)


def panel_coupling(ax, C, lvl, title, first):
    rows = [(n, o) for o, _ in OUTCOMES for n in NAMES]
    M = np.full((len(rows), len(PREDS)), np.nan); S = np.zeros_like(M, dtype=int)
    for i, (n, o) in enumerate(rows):
        for j, p in enumerate(PREDS):
            r = C[(C["class"] == n) & (C.outcome == o) & (C.level == lvl) & (C.predictor == p)]
            if len(r):
                r = r.iloc[0]; M[i, j] = r["median"]
                cred = (r.l95 > 0) | (r.u95 < 0)
                S[i, j] = 2 if cred and abs(r["median"]) >= 0.1 else (1 if cred else 0)
    im = ax.imshow(M, cmap="RdBu_r", vmin=-0.4, vmax=0.4, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(PREDS)):
            if S[i, j]:
                ax.text(j, i, "**" if S[i, j] == 2 else "*", ha="center", va="center", fontsize=5.5,
                        color="white" if abs(M[i, j]) > 0.25 else "black")
    for b in (6.5, 13.5):
        ax.axhline(b, color="white", lw=1.6)
    ax.set_xticks(range(len(PREDS))); ax.set_xticklabels(PRED_LAB, fontsize=5.5, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([n for n, _ in rows] if first else [], fontsize=5.5)
    ax.tick_params(length=0)
    if first:
        for t in ax.get_yticklabels():
            t.set_color(CLASS_COL.get(t.get_text(), "#333"))
        for yy, (_, lab) in zip((3, 10, 17), OUTCOMES):
            ax.text(-2.2, yy, lab, rotation=90, va="center", ha="center", fontsize=6.3, fontweight="bold")
    ax.set_title(title, loc="left", pad=3)
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def main():
    A = pd.read_csv(os.path.join(BRMS, "spectral_attenuation.csv"))
    C = pd.read_csv(os.path.join(BRMS, "spectral_coupling.csv"))
    A["primary_credible"] = A.primary_credible.astype(str).str.lower().eq("true")
    A = A[A.primary_credible].copy()
    A["class"] = A["class"].map(map_name)
    C["class"] = C["class"].map(map_name)
    A["family"] = A.contrast.str.split(" ").str[0]

    fig = plt.figure(figsize=(180 * MM, 105 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1, 1], wspace=0.35)
    ax = fig.add_subplot(gs[0, 0]); panel_explained(ax, A); letter(ax, "a", x=-0.62, y=1.03)
    axes = [fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])]
    im = panel_coupling(axes[0], C, "within", "Within-child coupling", True)
    panel_coupling(axes[1], C, "between", "Between-child coupling", False)
    letter(axes[0], "b", x=-0.45, y=1.03); letter(axes[1], "c", x=-0.12, y=1.03)
    cb = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.03)
    cb.ax.tick_params(labelsize=5.5)
    cb.set_label("Outcome SD per predictor SD\n(* CrI excludes 0; ** and |b| ≥ 0.1)", fontsize=6)
    save(fig, "figS3_spectrum_explains")


if __name__ == "__main__":
    main()
