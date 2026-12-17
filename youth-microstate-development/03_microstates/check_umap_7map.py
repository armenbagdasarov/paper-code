"""
check_umap_7map.py
==================
Template-free look at the structure of the Stage 1 maps, to check the
7-map template:

  1. Is the 3y map a distinct map, or a blend sitting between S2 and S3?
  2. Does the infant map's region shrink from 5m to 3y?
  3. Are the shared maps (incl. S4) clean groups?

Data: Stage 1 maps (k=7 solutions) of roster recordings, sampled with equal
numbers per age x condition. Each map is average-referenced, unit-normed and
polarity-aligned to its best-matching template map, then labeled by that map
(max |r|), with its margin (best minus second-best |r|).

Pictures (UMAP with correlation distance; PCA as a linear check):
  umap_overview.png      colored by template class, age, condition, margin
  umap_by_age.png        one panel per age, colored by class
  umap_each_class.png    one panel per class highlighted
UMAP keeps neighborhoods only: island sizes and distances between islands
are not meaningful. The tables are the evidence.

Tables (all computed in the full 32-channel space, not in UMAP):
  class_distinctness.csv  per class:
     - silhouette (correlation distance)
     - kNN purity: share of a map's 30 nearest neighbours with the same label
     - r_own:  median |r| of the class's maps with their own template map
     - r_pair: median r of the same maps explained by the best combination
               of the TWO most similar other template maps (least squares)
     - blend_gap = r_own - r_pair. Near 0 -> the class's maps are about as
       well described as a mix of two other maps (a blend/transition).
       Clearly positive -> a distinct map. Compare the 3y map against the
       shared maps, which serve as the reference.
     - second_best: which class the maps would go to otherwise
  class_by_age.csv        % of each age's maps in each class

Usage:
  python check_umap_7map.py
Requires umap-learn in the pycro environment (pip install umap-learn).
Output: OUTPUT_ROOT/stage2/umap_7map/
"""

import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples
from sklearn.neighbors import NearestNeighbors

from config import OUTPUT_ROOT
from stage2_group_templates import AGES, CONDITIONS, load_roster, stage1_path

STAGE2   = os.path.join(OUTPUT_ROOT, "stage2")
TEMPLATE = os.path.join(STAGE2, "template_7map", "group_modk_k7.pkl")
OUT_DIR  = os.path.join(STAGE2, "umap_7map")
NAMES    = ["S1", "S2", "S3", "S4", "S5", "Infant", "3y"]
COLORS   = ["#1f77b4", "#2ca02c", "#17becf", "#9467bd", "#7f7f7f", "#d62728", "#ff7f0e"]
AGE_COLORS = {"5m": "#440154", "10m": "#21918c", "3y": "#fde725"}

STAGE1_K        = 7
N_PER_CELL      = 10000     # maps per age x condition (60,000 total)
N_SILHOUETTE    = 9000      # subsample for silhouette (O(n^2))
KNN             = 30
UMAP_NEIGHBORS  = 30
UMAP_MIN_DIST   = 0.1
SEED            = 20261001


def norm_rows(A):
    A = A - A.mean(axis=1, keepdims=True)
    return A / np.linalg.norm(A, axis=1, keepdims=True)


def main():
    try:
        import umap
    except ImportError:
        raise SystemExit("umap-learn is not installed (pip install umap-learn)")
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)

    with open(TEMPLATE, "rb") as f:
        T = norm_rows(pickle.load(f).cluster_centers_)

    # ---- Sample Stage 1 maps: equal numbers per age x condition ----------
    roster = load_roster()
    X, age, cond = [], [], []
    for tp in AGES:
        sub = roster[roster.timepoint == tp]
        for c in CONDITIONS:
            maps = np.vstack([np.load(stage1_path(r.participant_id, tp, c, STAGE1_K)).T for r in sub.itertuples()])
            maps = maps[np.linalg.norm(maps, axis=1) > 0]
            pick = rng.choice(len(maps), size=min(N_PER_CELL, len(maps)), replace=False)
            X.append(maps[pick]); age += [tp] * len(pick); cond += [c] * len(pick)
    X = norm_rows(np.vstack(X).astype(np.float64))
    age, cond = np.array(age), np.array(cond)
    print(f"Sampled {len(X):,} Stage 1 maps ({N_PER_CELL:,} per age x condition)")

    # ---- Label, margin, polarity alignment -------------------------------
    S = X @ T.T
    A = np.abs(S)
    lab = A.argmax(1)
    srt = np.sort(A, axis=1)
    margin = srt[:, -1] - srt[:, -2]
    second = np.argsort(A, axis=1)[:, -2]
    X = X * np.sign(S[np.arange(len(X)), lab])[:, None]

    # ---- Distinctness tables ----------------------------------------------
    sil_idx = rng.choice(len(X), size=min(N_SILHOUETTE, len(X)), replace=False)
    sil = silhouette_samples(X[sil_idx], lab[sil_idx], metric="cosine")
    nn = NearestNeighbors(n_neighbors=KNN + 1, metric="cosine").fit(X)
    _, nbr = nn.kneighbors(X)
    purity = (lab[nbr[:, 1:]] == lab[:, None]).mean(1)

    Tsim = np.abs(T @ T.T); np.fill_diagonal(Tsim, -1)
    rows = []
    for k, name in enumerate(NAMES):
        m = lab == k
        Xk = X[m]
        pair = np.argsort(Tsim[k])[-2:]                 # two most similar other maps
        B = T[pair].T                                   # 32 x 2
        coef, *_ = np.linalg.lstsq(B, Xk.T, rcond=None)
        fit = (B @ coef).T
        r_pair = np.sum(fit * Xk, 1) / np.linalg.norm(fit, axis=1)   # Xk is unit norm
        r_own = A[m, k]
        sec = pd.Series(second[m]).map(dict(enumerate(NAMES))).value_counts(normalize=True)
        rows.append({
            "class": name, "n_maps": int(m.sum()), "pct_of_sample": round(100 * m.mean(), 1),
            "silhouette": round(float(sil[lab[sil_idx] == k].mean()), 3),
            "knn_purity": round(float(purity[m].mean()), 3),
            "r_own": round(float(np.median(r_own)), 3),
            "pair_used": "+".join(NAMES[p] for p in pair),
            "r_pair": round(float(np.median(r_pair)), 3),
            "blend_gap": round(float(np.median(r_own - r_pair)), 3),
            "median_margin": round(float(np.median(margin[m])), 3),
            "second_best": ", ".join(f"{i} {v:.0%}" for i, v in sec.head(3).items()),
        })
    dist = pd.DataFrame(rows)
    dist.to_csv(os.path.join(OUT_DIR, "class_distinctness.csv"), index=False)

    by_age = (pd.crosstab(pd.Series(age, name="age"), pd.Series([NAMES[i] for i in lab], name="class"),
                          normalize="index") * 100) \
        .reindex(index=AGES, columns=NAMES).round(1)
    by_age.to_csv(os.path.join(OUT_DIR, "class_by_age.csv"))

    print("\nClass distinctness (full 32-channel space)")
    print(dist.to_string(index=False))
    print("\n% of each age's sampled maps in each class")
    print(by_age.to_string())

    # ---- UMAP + PCA -------------------------------------------------------
    print("\nRunning UMAP ...")
    U = umap.UMAP(n_neighbors=UMAP_NEIGHBORS, min_dist=UMAP_MIN_DIST, metric="cosine",
                  random_state=SEED).fit_transform(X)
    P = PCA(n_components=2, random_state=SEED).fit_transform(X)
    pd.DataFrame({"umap1": U[:, 0], "umap2": U[:, 1], "pc1": P[:, 0], "pc2": P[:, 1],
                  "class": [NAMES[i] for i in lab], "age": age, "condition": cond,
                  "margin": margin}).to_csv(os.path.join(OUT_DIR, "embedding.csv"), index=False)

    order = rng.permutation(len(X))
    def scatter(ax, emb, colors, title, s=1.5):
        ax.scatter(emb[order, 0], emb[order, 1], c=np.asarray(colors)[order], s=s, linewidths=0, rasterized=True)
        ax.set_title(title, fontsize=10); ax.set_xticks([]); ax.set_yticks([])

    cls_col = [COLORS[i] for i in lab]
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    for row, (emb, nm) in enumerate(((U, "UMAP"), (P, "PCA"))):
        scatter(axes[row, 0], emb, cls_col, f"{nm}: template class")
        scatter(axes[row, 1], emb, [AGE_COLORS[a] for a in age], f"{nm}: age")
        scatter(axes[row, 2], emb, ["#e66101" if c == "social" else "#5e3c99" for c in cond], f"{nm}: condition")
        sc = axes[row, 3].scatter(emb[order, 0], emb[order, 1], c=margin[order], cmap="magma_r",
                                  vmin=0, vmax=0.3, s=1.5, linewidths=0, rasterized=True)
        axes[row, 3].set_title(f"{nm}: margin (best - 2nd best |r|)", fontsize=10)
        axes[row, 3].set_xticks([]); axes[row, 3].set_yticks([])
    fig.colorbar(sc, ax=axes[:, 3], shrink=0.6)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=n) for n, c in zip(NAMES, COLORS)]
    handles += [plt.Line2D([], [], marker="o", ls="", color=c, label=a) for a, c in AGE_COLORS.items()]
    handles += [plt.Line2D([], [], marker="o", ls="", color="#e66101", label="social"),
                plt.Line2D([], [], marker="o", ls="", color="#5e3c99", label="nonsocial")]
    fig.legend(handles=handles, loc="lower center", ncol=12, frameon=False)
    fig.suptitle("Stage 1 maps (age x condition balanced), labeled by the 7-map template")
    fig.savefig(os.path.join(OUT_DIR, "umap_overview.png"), dpi=170, bbox_inches="tight")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    for ax, tp in zip(axes, AGES):
        m = age == tp
        ax.scatter(U[:, 0], U[:, 1], c="#e6e6e6", s=1, linewidths=0, rasterized=True)
        idx = np.where(m)[0]; idx = idx[rng.permutation(len(idx))]
        ax.scatter(U[idx, 0], U[idx, 1], c=[COLORS[i] for i in lab[idx]], s=2, linewidths=0, rasterized=True)
        ax.set_title(f"{tp}: Infant {by_age.loc[tp, 'Infant']}%, 3y {by_age.loc[tp, '3y']}%", fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
    fig.legend(handles=handles[:7], loc="lower center", ncol=7, frameon=False)
    fig.savefig(os.path.join(OUT_DIR, "umap_by_age.png"), dpi=170, bbox_inches="tight")

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    for k, ax in enumerate(axes.flat):
        if k >= len(NAMES):
            ax.axis("off"); continue
        ax.scatter(U[:, 0], U[:, 1], c="#e6e6e6", s=1, linewidths=0, rasterized=True)
        m = lab == k
        ax.scatter(U[m, 0], U[m, 1], c=COLORS[k], s=2, linewidths=0, rasterized=True)
        d = dist.iloc[k]
        ax.set_title(f"{NAMES[k]}  sil {d.silhouette:.2f}  purity {d.knn_purity:.2f}  gap {d.blend_gap:.2f}", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    fig.savefig(os.path.join(OUT_DIR, "umap_each_class.png"), dpi=170, bbox_inches="tight")
    print(f"\nFigures and tables: {OUT_DIR}")


if __name__ == "__main__":
    main()
