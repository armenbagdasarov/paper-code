"""
check_infant_map.py
===================
Is the Infant map a real central "hub" state, or a catch-all for poorly
fitting topographies? Three checks from data that already exist (no refit):

1. CENTRALITY IN THE FULL 32-CHANNEL SPACE (Stage 1 maps, k = 7)
   Sampled as in the UMAP (10,000 maps per age x condition, same seed),
   labelled by best |r| with the 7-map template. Per class:
     own_r           median |r| with its own template map
     mean_r_others   median of the mean |r| with the other six maps
                     (high = similar to everything = central)
     flatness        median SD of |r| across the 7 maps (low = flat profile)
     r_mix6          median fit of the best mix of the OTHER SIX maps
     gap6            own_r - r_mix6 (near or below 0 = the map is a mixture
                     of many others)
     pct_ambiguous   best and second-best |r| within 0.05
   plus the same centrality for the template maps themselves.
   A hub predicts: Infant maps central but well fitted by their own map.
   A catch-all predicts: central, poorly fitted, flat profile, gap6 near 0.

2. THE M7 BRIDGE (UMAP embedding)
   Infant-labelled maps lying between the main blob and the M7 island:
   how many, how ambiguous (margin = best - second-best |r|), which ages.
   Ambiguous bridge maps = in-between topographies, not a real route.

3. SIGNAL AND FIT OF INFANT MOMENTS (backfit, per recording)
   rel_gev_per_time  (class GEV / total GEV) / class coverage; 1 = average.
                     Low = the class's moments carry little signal or fit poorly.
   mean_corr         mean |r| of the class's labelled samples with its map.
   By age, for every class.

Usage:
  python check_infant_map.py
Output: OUTPUT_ROOT/backfit/7map/infant_hub_check/
"""

import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import OUTPUT_ROOT, ROSTER_PATH, stage1_dir

ROSTER = ROSTER_PATH
TEMPLATE = os.path.join(OUTPUT_ROOT, "stage2", "template_7map", "group_modk_k7.pkl")
EMBEDDING = os.path.join(OUTPUT_ROOT, "stage2", "umap_7map", "embedding.csv")
BACKFIT = os.path.join(OUTPUT_ROOT, "backfit", "7map", "backfit_7map.csv")
OUT = os.path.join(OUTPUT_ROOT, "backfit", "7map", "infant_hub_check")
NAMES = ["S1", "S2", "S3", "S4", "S5", "Infant", "M7"]
AGES, CONDS = ["5m", "10m", "3y"], ["social", "nonsocial"]
STAGE1_K, N_PER_CELL, SEED = 7, 10000, 20261001
pd.set_option("display.width", 220); pd.set_option("display.max_columns", None)


def norm_rows(A):
    A = A - A.mean(axis=1, keepdims=True)
    return A / np.linalg.norm(A, axis=1, keepdims=True)


def stage1_path(pid, tp, cond, k):
    return os.path.join(stage1_dir(tp, cond), f"{pid}_{cond}_trimmed120_stage1_centers_k{k}.npy")


def check1(T):
    rng = np.random.default_rng(SEED)
    roster = pd.read_csv(ROSTER, dtype=str)
    X, age = [], []
    for tp in AGES:
        sub = roster[roster.timepoint.str.strip() == tp]
        for c in CONDS:
            maps = np.vstack([np.load(stage1_path(p.strip(), tp, c, STAGE1_K)).T for p in sub.participant_id])
            maps = maps[np.linalg.norm(maps, axis=1) > 0]
            pick = rng.choice(len(maps), size=min(N_PER_CELL, len(maps)), replace=False)
            X.append(maps[pick]); age += [tp] * len(pick)
    X, age = norm_rows(np.vstack(X).astype(float)), np.array(age)
    A = np.abs(X @ T.T)
    lab = A.argmax(1)
    srt = np.sort(A, 1)
    margin = srt[:, -1] - srt[:, -2]
    rows = []
    for k, n in enumerate(NAMES):
        m = lab == k
        Ak = A[m]
        others = [j for j in range(7) if j != k]
        B = T[others].T                                        # 32 x 6
        coef, *_ = np.linalg.lstsq(B, X[m].T, rcond=None)
        fit = (B @ coef).T
        r_mix6 = np.abs(np.sum(fit * X[m], 1)) / np.linalg.norm(fit, axis=1)
        rows.append({"class": n, "n_maps": int(m.sum()), "pct": round(100 * m.mean(), 1),
                     "own_r": np.median(Ak[:, k]), "mean_r_others": np.median(Ak[:, others].mean(1)),
                     "flatness_sd": np.median(Ak.std(1)), "r_mix6": np.median(r_mix6),
                     "gap6": np.median(Ak[:, k] - r_mix6), "pct_ambiguous": 100 * np.mean(margin[m] < 0.05),
                     "template_mean_r_others": np.abs(T[k] @ T[others].T).mean()})
    t1 = pd.DataFrame(rows).round(3)
    prof = pd.DataFrame([np.median(A[lab == k], 0) for k in range(7)], index=NAMES, columns=NAMES).round(3)
    by_age = pd.DataFrame([{"class": n, **{a: round(float(np.median(A[(lab == k) & (age == a)][:, [j for j in range(7) if j != k]].mean(1))), 3)
                                          if np.any((lab == k) & (age == a)) else np.nan for a in AGES}} for k, n in enumerate(NAMES)])
    return t1, prof, by_age


def check2():
    e = pd.read_csv(EMBEDDING)
    e["class"] = e["class"].replace({"3y": "M7"})
    main = e[~e["class"].isin(["M7", "Infant"])][["umap1", "umap2"]].median().values
    m7 = e[e["class"] == "M7"][["umap1", "umap2"]].median().values
    v = (m7 - main) / np.linalg.norm(m7 - main)
    e["t"] = (e[["umap1", "umap2"]].values - main) @ v / np.linalg.norm(m7 - main)
    t_main = e[~e["class"].isin(["M7", "Infant"])].t.quantile(0.95)
    t_m7 = e[e["class"] == "M7"].t.quantile(0.05)
    print(f"   main blob reaches t = {t_main:.2f}, M7 island starts at t = {t_m7:.2f} (0 = blob centre, 1 = M7 centre)")
    if t_m7 <= t_main:
        print("   M7 island is not separated from the blob along this axis; no bridge to test.")
        return None
    inf = e[e["class"] == "Infant"]
    groups = {"Infant, bridge": inf[(inf.t > t_main) & (inf.t < t_m7)],
              "Infant, in blob": inf[inf.t <= t_main],
              "M7": e[e["class"] == "M7"],
              "Shared maps (S1-S5)": e[e["class"].isin(NAMES[:5])]}
    rows = []
    for g, d in groups.items():
        rows.append({"group": g, "n": len(d), "median_margin": d.margin.median(),
                     "pct_margin_lt_0.05": 100 * (d.margin < 0.05).mean(),
                     **{f"pct_{a}": 100 * (d.age == a).mean() for a in AGES},
                     "pct_social": 100 * (d.condition == "social").mean()})
    return pd.DataFrame(rows).round(2)


def check3():
    b = pd.read_csv(BACKFIT)
    b = b.rename(columns={c: c.replace("3y_", "M7_", 1) for c in b.columns if c.startswith("3y_")})
    rows = []
    for n in NAMES:
        d = b[b[f"{n}_timecov"] > 0]
        rel = (d[f"{n}_gev"] / d.gev_total) / d[f"{n}_timecov"]
        for a in AGES:
            m = d.timepoint == a
            rows.append({"class": n, "age": a, "rel_gev_per_time": rel[m].median(), "mean_corr": d.loc[m, f"{n}_mean_corr"].median()})
    t = pd.DataFrame(rows)
    return (t.pivot(index="class", columns="age", values="rel_gev_per_time").reindex(index=NAMES, columns=AGES).round(3),
            t.pivot(index="class", columns="age", values="mean_corr").reindex(index=NAMES, columns=AGES).round(3))


def main():
    os.makedirs(OUT, exist_ok=True)
    with open(TEMPLATE, "rb") as f:
        T = norm_rows(pickle.load(f).cluster_centers_)

    print("\n=== 1. Centrality in the full 32-channel space (Stage 1 maps) ===")
    t1, prof, by_age = check1(T)
    print(t1.to_string(index=False))
    print("\n   Median |r| of each class's Stage 1 maps (rows) with every template map (columns):")
    print(prof.to_string())
    print("\n   Centrality (median mean |r| with the other six maps) by age:")
    print(by_age.to_string(index=False))
    t1.to_csv(os.path.join(OUT, "1_centrality.csv"), index=False)
    prof.to_csv(os.path.join(OUT, "1_similarity_profile.csv"))
    by_age.to_csv(os.path.join(OUT, "1_centrality_by_age.csv"), index=False)

    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(prof.values, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(7)); ax.set_xticklabels(NAMES, rotation=45, ha="right"); ax.set_yticks(range(7)); ax.set_yticklabels(NAMES)
    for i in range(7):
        for j in range(7):
            ax.text(j, i, f"{prof.values[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if prof.values[i, j] < 0.6 else "black")
    ax.set_xlabel("Template map"); ax.set_ylabel("Stage 1 maps labelled as")
    ax.set_title("Similarity profile of Stage 1 maps", fontweight="bold")
    fig.colorbar(im, ax=ax, label="median |r|", shrink=0.8)
    fig.savefig(os.path.join(OUT, "1_similarity_profile.png"), dpi=200, bbox_inches="tight"); plt.close(fig)

    print("\n=== 2. The M7 bridge (UMAP embedding) ===")
    if os.path.exists(EMBEDDING):
        t2 = check2()
        if t2 is not None:
            print(t2.to_string(index=False)); t2.to_csv(os.path.join(OUT, "2_bridge.csv"), index=False)
    else:
        print("   no embedding.csv; skipped")

    print("\n=== 3. Signal and fit of each map's moments (backfit) ===")
    rel, mc = check3()
    print("   Relative GEV per unit time (1 = average signal/fit; low = weak or poorly fitting moments):")
    print(rel.to_string())
    print("\n   Mean |r| of labelled samples with their map:")
    print(mc.to_string())
    rel.to_csv(os.path.join(OUT, "3_rel_gev_per_time.csv")); mc.to_csv(os.path.join(OUT, "3_mean_corr.csv"))
    print(f"\nTables and figure: {OUT}")


if __name__ == "__main__":
    main()
