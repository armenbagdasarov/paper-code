"""
stage2_age_specific_maps.py
===========================
At k = 5 every age shares the same five maps; at k = 6 the sixth map
differs between infants (5m, 10m) and 3y. This script:

  1. Aligns each age's k = 6 template (full N and equal N) to the joint
     k = 5 template: five maps match the shared five, and the remaining map
     is that age's extra map.
  2. Correlates the extra maps across ages.
  3. Saves one figure: rows = templates, columns = the five shared maps in
     joint k = 5 order plus the extra map, with |r| to the shared map.

Usage:  python stage2_age_specific_maps.py   (after stage2_group_templates.py)
Output: OUTPUT_ROOT/stage2/extra_maps_k6.csv and extra_maps_k6.png

Paper: Supplementary Results (age-specific maps).
"""

import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mne.viz import plot_topomap
from scipy.optimize import linear_sum_assignment

from config import OUTPUT_ROOT

STAGE2 = os.path.join(OUTPUT_ROOT, "stage2")

ROWS = [  # (label, group folder)
    ("joint k=6", "joint_balanced"),
    ("5m", "age_5m"), ("5m equal N", "age_5m_equalN"),
    ("10m", "age_10m"), ("10m equal N", "age_10m_equalN"),
    ("3y", "age_3y"),
]


def load(group, k):
    with open(os.path.join(STAGE2, group, f"group_modk_k{k}.pkl"), "rb") as f:
        return pickle.load(f)


def corr(A, B):
    A = A - A.mean(1, keepdims=True); B = B - B.mean(1, keepdims=True)
    A = A / np.linalg.norm(A, axis=1, keepdims=True); B = B / np.linalg.norm(B, axis=1, keepdims=True)
    return A @ B.T   # signed


def align_to_shared(shared, maps):
    """Match k=5 shared maps to 5 of the k=6 maps; return (order, signs, |r|, extra_index)."""
    C = corr(shared, maps)
    r, c = linear_sum_assignment(-np.abs(C))
    order = c[np.argsort(r)]
    signs = np.sign(C[np.arange(len(shared)), order])
    absr = np.abs(C[np.arange(len(shared)), order])
    extra = [j for j in range(len(maps)) if j not in order]
    return order, signs, absr, extra


def main():
    ref = load("joint_balanced", 5)
    shared, info = ref.cluster_centers_, ref.info

    aligned, rows_out, extras = [], [], {}
    for label, group in ROWS:
        M = load(group, 6).cluster_centers_
        order, signs, absr, extra = align_to_shared(shared, M)
        maps = [M[j] * s for j, s in zip(order, signs)] + [M[e] for e in extra]
        aligned.append((label, maps, list(absr) + [np.nan] * len(extra)))
        extras[label] = M[extra[0]]
        rows_out.append({"template": label, **{f"shared{i+1}_r": round(v, 3) for i, v in enumerate(absr)},
                         "extra_max_r_to_shared": round(float(np.abs(corr(M[extra], shared)).max()), 3)})

    # Extra maps vs each other
    labels = list(extras)
    X = np.array([extras[l] for l in labels])
    xr = pd.DataFrame(np.abs(corr(X, X)).round(3), index=labels, columns=labels)

    pd.DataFrame(rows_out).to_csv(os.path.join(STAGE2, "extra_maps_k6.csv"), index=False)
    print("Each k=6 template aligned to the joint k=5 maps (|r| per shared map):")
    print(pd.DataFrame(rows_out).to_string(index=False))
    print("\nExtra (6th) maps compared with each other (|r|):")
    print(xr.to_string())
    xr.to_csv(os.path.join(STAGE2, "extra_maps_k6_vs_each_other.csv"))

    # Figure
    ncol = 6
    fig, axes = plt.subplots(len(aligned) + 1, ncol, figsize=(2.1 * ncol, 2.2 * (len(aligned) + 1)))
    for j in range(ncol):
        ax = axes[0, j]
        if j < 5:
            plot_topomap(shared[j], info, axes=ax, show=False, contours=0, sensors=False)
            ax.set_title(f"shared {j+1}", fontsize=9)
        else:
            ax.axis("off"); ax.set_title("extra map", fontsize=9)
    axes[0, 0].set_ylabel("joint k=5", fontsize=9)
    for i, (label, maps, rs) in enumerate(aligned, start=1):
        for j in range(ncol):
            ax = axes[i, j]
            plot_topomap(maps[j], info, axes=ax, show=False, contours=0, sensors=False)
            ax.set_xlabel("" if np.isnan(rs[j]) else f"|r|={rs[j]:.2f}", fontsize=8)
        axes[i, 0].set_ylabel(label, fontsize=9)
    fig.suptitle("k=6 templates aligned to the joint k=5 maps (polarity aligned)", fontsize=11)
    fig.tight_layout()
    out = os.path.join(STAGE2, "extra_maps_k6.png")
    fig.savefig(out, dpi=150)
    print(f"\nFigure: {out}")


if __name__ == "__main__":
    main()
