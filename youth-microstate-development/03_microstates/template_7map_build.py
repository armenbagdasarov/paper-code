"""
template_7map_build.py
======================
Builds the 7-map backfit template from the Stage 2 results:

  maps 1-5   the five maps shared by all ages
             (joint age-balanced consensus, k=5; 50 draws)
  map 6      the infant-specific map
             (average of the extra map in the 5m and 10m equal-N consensus
             templates, k=6; 50 draws each)
  map 7      the 3y-specific map
             (extra map of the 3y consensus template, k=6; 50 draws;
             compared with the extra map of the joint age-balanced k=6
             template)

The order of the maps returned by k-means is arbitrary. The five shared
maps are therefore matched one-to-one to the maps of the reference
template (reference/template_7map_reference.csv, the template reported
in the paper) and named after them; every map is given the polarity of
its reference map (polarity is ignored by the backfit and only affects
figures). The |r| of each map to its reference map is printed and saved.

Then checks the template against the data (Stage 1 maps of the roster):

  A. Refinement: the assembled maps are used as the starting point of a
     polarity-invariant modified k-means on the Stage 1 maps of every roster
     recording (ages weighted equally, conditions pooled). If the refined
     maps stay close to the assembled ones (|r| >= 0.95), the assembled
     template is a stable solution of the data, not just a hand-made mix.
     TEMPLATE_SOURCE decides which version is saved as the template
     (default: assembled; the refined maps are always saved for comparison).
  B. Explained variance (mean of the squared best |r| over Stage 1 maps)
     for: joint k=5, joint k=6, joint k=7 (data-driven), assembled 7,
     refined 7 -- does the 7-map template describe the data at least as
     well as a data-driven k=7?
  C. Map overlap: |r| between every pair of the 7 maps, and how often a
     Stage 1 map is ambiguous (best and second-best |r| within 0.05) --
     focused on the 3y map and the shared map it most resembles.
  D. Preview: share of Stage 1 maps assigned to each class, by age and
     condition (not the backfit -- just a first look at the expected
     pattern: infant map falling with age, 3y map rising).

The assembly assumes that the extra k = 6 map of the 5m and 10m equal-N
templates is the same (infant) map and that the extra map of the 3y
k = 6 template is a different (3y) map. Both are checked, and the script
stops if either fails (MIN_R_EXTRA).

Usage:  python template_7map_build.py   (after stage2_group_templates.py)

Output (OUTPUT_ROOT/stage2/template_7map/):
  group_modk_k7.pkl          the template, as a pycrostates ModKMeans object
                             (cluster names S1..S5, Infant, 3y) for the backfit;
                             the map named "3y" is M7 in the paper
  group_modk_k5.pkl          the joint k=5 template with its maps in the same
                             order and polarity as S1..S5 above (backfit of the
                             five-map robustness analyses)
  assembled_maps.npy, refined_maps.npy
  diagnostics_reference.csv  |r| of each map to the reference template
  diagnostics_*.csv, template_7map.png

Paper: Methods (Microstate analysis); Results (Microstate maps across early
childhood; Template fit); Supplementary Results (template checks).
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
from stage2_group_templates import AGES, CONDITIONS, load_roster, stage1_path

HERE    = os.path.dirname(os.path.abspath(__file__))
REFERENCE_CSV = os.path.join(HERE, "reference", "template_7map_reference.csv")
STAGE2  = os.path.join(OUTPUT_ROOT, "stage2")
OUT_DIR = os.path.join(STAGE2, "template_7map")
NAMES   = ["S1", "S2", "S3", "S4", "S5", "Infant", "3y"]
STAGE1_K = 7          # Stage 1 maps used for the data checks
MIN_R_STABLE = 0.95   # assembled vs refined threshold
AMBIG_MARGIN = 0.05
TEMPLATE_SOURCE = "assembled"   # "assembled" (each map a 50-draw consensus) or "refined"
MIN_R_EXTRA = 0.80    # 5m and 10m extra maps must agree; the 3y extra map must differ from them


# ---------------------------------------------------------------------------
def load(group, k):
    with open(os.path.join(STAGE2, group, f"group_modk_k{k}.pkl"), "rb") as f:
        return pickle.load(f)


def norm_rows(A):
    A = A - A.mean(axis=1, keepdims=True)
    return A / np.linalg.norm(A, axis=1, keepdims=True)


def corr(A, B):
    return norm_rows(A) @ norm_rows(B).T


def extra_map(shared, maps):
    """The map of a k=6 template not matched to the 5 shared maps, plus its best |r| to them."""
    C = np.abs(corr(shared, maps))
    r, c = linear_sum_assignment(-C)
    j = [i for i in range(len(maps)) if i not in set(c)][0]
    return maps[j], float(np.abs(corr(maps[[j]], shared)).max())


def align_sign(ref, m):
    return m * np.sign(float(norm_rows(ref[None])[0] @ norm_rows(m[None])[0]))


def load_reference(ch_names):
    """Reference template (rows S1..S5, Infant, 3y), columns in the order of ch_names."""
    ref = pd.read_csv(REFERENCE_CSV, index_col=0)
    missing = set(ch_names) - set(ref.columns)
    if missing:
        raise SystemExit(f"Reference template lacks channels: {sorted(missing)}")
    return ref.loc[NAMES, list(ch_names)].to_numpy(dtype=np.float64)


def order_to_reference(maps, ref):
    """Reorder maps to match the reference maps one-to-one (maximal total |r|)."""
    C = np.abs(corr(ref, maps))
    _, c = linear_sum_assignment(-C)
    return maps[c]


def modkmeans_seeded(X, C0, max_iter=500, tol=1e-7):
    """Polarity-invariant modified k-means started from C0 (rows = maps).
    X rows are normalized maps. Stops when no labels change or the centers
    move less than tol. Returns centers, labels, n_iter, converged."""
    C = norm_rows(C0)
    labels = None
    for it in range(1, max_iter + 1):
        new = np.argmax(np.abs(X @ C.T), axis=1)
        if labels is not None and np.array_equal(new, labels):
            return C, labels, it, True
        labels = new
        C_old = C.copy()
        for k in range(len(C)):
            Xk = X[labels == k]
            if len(Xk) == 0:
                continue
            w, v = np.linalg.eigh(Xk.T @ Xk)
            c = v[:, -1]
            C[k] = c * np.sign(c @ C[k])            # keep orientation stable
        C = norm_rows(C)
        if np.max(1 - np.abs(np.sum(C * C_old, axis=1))) < tol:
            return C, labels, it, True
    return C, labels, max_iter, False


def explained(X, C):
    """Mean squared best |r| of normalized Stage 1 maps to the template."""
    return float(np.mean(np.max((X @ norm_rows(C).T) ** 2, axis=1)))


# ---------------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # ---- Assemble ---------------------------------------------------------
    j5 = load("joint_balanced", 5)
    shared, info = j5.cluster_centers_, j5.info
    reference = load_reference(info.ch_names)
    shared = order_to_reference(shared, reference[:5])

    inf5, inf5_r = extra_map(shared, load("age_5m_equalN", 6).cluster_centers_)
    inf10, inf10_r = extra_map(shared, load("age_10m_equalN", 6).cluster_centers_)
    inf10 = align_sign(inf5, inf10)
    r_inf = float(corr(inf5[None], inf10[None])[0, 0])
    infant = norm_rows((norm_rows(inf5[None]) + norm_rows(inf10[None])))[0]

    y3_age, y3_r = extra_map(shared, load("age_3y", 6).cluster_centers_)
    y3_joint, _ = extra_map(shared, load("joint_balanced", 6).cluster_centers_)
    r_y3 = abs(float(corr(y3_age[None], y3_joint[None])[0, 0]))
    r_y3_inf = abs(float(corr(y3_age[None], infant[None])[0, 0]))

    if abs(r_inf) < MIN_R_EXTRA:
        raise SystemExit(f"The 5m and 10m extra k=6 maps differ (|r| = {abs(r_inf):.3f} < {MIN_R_EXTRA}); "
                         "the infant map cannot be assembled from them. Inspect extra_maps_k6.png.")
    if r_y3_inf >= MIN_R_EXTRA:
        raise SystemExit(f"The 3y k=6 extra map resembles the infant map (|r| = {r_y3_inf:.3f}); "
                         "it cannot serve as the 3y map. Inspect extra_maps_k6.png.")

    assembled = norm_rows(np.vstack([shared, infant, y3_age]))
    assembled = np.vstack([align_sign(r, m) for r, m in zip(reference, assembled)])
    np.save(os.path.join(OUT_DIR, "assembled_maps.npy"), assembled)
    r_ref = np.abs(np.sum(norm_rows(assembled) * norm_rows(reference), axis=1))
    pd.DataFrame({"class": NAMES, "abs_r_to_reference": r_ref.round(4)}).to_csv(
        os.path.join(OUT_DIR, "diagnostics_reference.csv"), index=False)

    print("Assembly")
    print(f"  infant map: 5m vs 10m extra |r| = {abs(r_inf):.3f}  "
          f"(best |r| to shared: 5m {inf5_r:.3f}, 10m {inf10_r:.3f})")
    print(f"  3y map: 3y-template extra vs joint-k6 extra |r| = {r_y3:.3f}  "
          f"(best |r| to shared: {y3_r:.3f}; |r| to the infant map: {r_y3_inf:.3f})")
    print("  |r| to the reference template: " + "  ".join(f"{n} {v:.3f}" for n, v in zip(NAMES, r_ref)))

    # ---- Stage 1 maps of the roster (ages weighted equally) ---------------
    roster = load_roster()
    X_parts, meta = [], []
    for r in roster.itertuples():
        for c in CONDITIONS:
            a = np.load(stage1_path(r.participant_id, r.timepoint, c, STAGE1_K)).T.astype(np.float64)
            a = a[np.linalg.norm(a, axis=1) > 0]
            X_parts.append(a)
            meta.append((r.timepoint, c, len(a)))
    X = norm_rows(np.vstack(X_parts))
    tp_of = np.repeat([m[0] for m in meta], [m[2] for m in meta])
    cond_of = np.repeat([m[1] for m in meta], [m[2] for m in meta])
    print(f"\nStage 1 maps (k={STAGE1_K}): {len(X):,} from {len(roster)} recordings x 2 conditions")

    # equal weight per age: subsample every age to the smallest age's count
    rng = np.random.default_rng(20261001)
    n_min = min((tp_of == tp).sum() for tp in AGES)
    bal_idx = np.concatenate([rng.choice(np.where(tp_of == tp)[0], n_min, replace=False) for tp in AGES])
    Xb = X[bal_idx]

    # ---- A. Refinement ----------------------------------------------------
    refined, lab_b, n_iter, converged = modkmeans_seeded(Xb, assembled)
    refined = np.vstack([align_sign(a, r) for a, r in zip(assembled, refined)])
    r_ar = np.abs(np.sum(norm_rows(assembled) * norm_rows(refined), axis=1))
    np.save(os.path.join(OUT_DIR, "refined_maps.npy"), refined)
    stable = bool((r_ar >= MIN_R_STABLE).all())
    pd.DataFrame({"class": NAMES, "assembled_vs_refined_abs_r": r_ar.round(4)}).to_csv(
        os.path.join(OUT_DIR, "diagnostics_refinement.csv"), index=False)
    print(f"\nA. Refinement ({'converged' if converged else 'NOT converged'} after {n_iter} iterations, "
          f"{len(Xb):,} age-balanced maps)")
    print("   assembled vs refined |r|: " + "  ".join(f"{n} {v:.3f}" for n, v in zip(NAMES, r_ar)))
    print(f"   {'STABLE' if stable else 'NOT STABLE'}: all classes >= {MIN_R_STABLE}" if stable else
          f"   NOT STABLE: classes below {MIN_R_STABLE}: {[n for n, v in zip(NAMES, r_ar) if v < MIN_R_STABLE]}")

    # ---- B. Explained variance -------------------------------------------
    ev = {
        "joint k=5": explained(Xb, shared),
        "joint k=6": explained(Xb, load("joint_balanced", 6).cluster_centers_),
        "joint k=7 (data-driven)": explained(Xb, load("joint_balanced", 7).cluster_centers_),
        "assembled 7": explained(Xb, assembled),
        "refined 7": explained(Xb, refined),
    }
    pd.DataFrame({"template": list(ev), "mean_sq_best_r": [round(v, 4) for v in ev.values()]}).to_csv(
        os.path.join(OUT_DIR, "diagnostics_explained.csv"), index=False)
    print("\nB. Explained variance of the age-balanced Stage 1 maps (mean squared best |r|)")
    for k, v in ev.items():
        print(f"   {k:26s} {v:.4f}")

    # ---- C. Overlap -------------------------------------------------------
    R = np.abs(corr(refined, refined))
    np.fill_diagonal(R, np.nan)
    pd.DataFrame(R.round(3), index=NAMES, columns=NAMES).to_csv(os.path.join(OUT_DIR, "diagnostics_overlap.csv"))
    y3_i = NAMES.index("3y")
    nearest = int(np.nanargmax(R[y3_i]))
    S = np.abs(Xb @ refined.T)
    top2 = np.sort(S, axis=1)[:, -2:]
    best = np.argmax(S, axis=1)
    second = np.argsort(S, axis=1)[:, -2]
    ambig = (top2[:, 1] - top2[:, 0]) < AMBIG_MARGIN
    pair = ambig & (((best == y3_i) & (second == nearest)) | ((best == nearest) & (second == y3_i)))
    print("\nC. Map overlap (|r| between template maps)")
    print(pd.DataFrame(R.round(2), index=NAMES, columns=NAMES).to_string())
    print(f"   3y map is most similar to {NAMES[nearest]} (|r| = {R[y3_i, nearest]:.3f})")
    print(f"   ambiguous Stage 1 maps (best - second best |r| < {AMBIG_MARGIN}): {ambig.mean():.1%} overall; "
          f"{pair.mean():.1%} between 3y and {NAMES[nearest]}")

    # ---- D. Preview by age x condition -----------------------------------
    lab_all = np.argmax(np.abs(X @ refined.T), axis=1)
    rows = []
    for tp in AGES:
        for c in CONDITIONS:
            m = (tp_of == tp) & (cond_of == c)
            share = np.bincount(lab_all[m], minlength=len(NAMES)) / m.sum()
            rows.append({"age": tp, "condition": c, **{n: round(100 * s, 1) for n, s in zip(NAMES, share)}})
    prev = pd.DataFrame(rows)
    prev.to_csv(os.path.join(OUT_DIR, "diagnostics_preview_share.csv"), index=False)
    print("\nD. Preview: % of Stage 1 maps assigned to each class (NOT the backfit)")
    print(prev.to_string(index=False))

    # ---- Save template as a ModKMeans object ------------------------------
    template = load("joint_balanced", 7)          # fitted k=7 object; centers replaced
    chosen = assembled if TEMPLATE_SOURCE == "assembled" else refined
    template._cluster_centers_ = chosen.copy()
    template._cluster_names = list(NAMES)
    with open(os.path.join(OUT_DIR, "group_modk_k7.pkl"), "wb") as f:
        pickle.dump(template, f)
    k5 = load("joint_balanced", 5)                # same maps as S1-S5, reordered
    k5._cluster_centers_ = assembled[:5].copy()
    k5._cluster_names = NAMES[:5]
    with open(os.path.join(OUT_DIR, "group_modk_k5.pkl"), "wb") as f:
        pickle.dump(k5, f)
    with open(os.path.join(OUT_DIR, "README.txt"), "w") as f:
        f.write(f"group_modk_k7.pkl: 7-map template (S1-S5 shared, Infant, 3y), {TEMPLATE_SOURCE} maps.\n"
                "group_modk_k5.pkl: joint k=5 template, maps in the order and polarity of S1-S5.\n"
                "Their GEV_ / labels_ attributes are left over from the original fits and are NOT\n"
                "meaningful for these templates; see diagnostics_*.csv instead.\n")

    # ---- Figure ------------------------------------------------------------
    fig, axes = plt.subplots(2, 7, figsize=(15, 4.8))
    for j in range(7):
        for i, (lab, maps) in enumerate((("assembled", assembled), ("refined", refined))):
            plot_topomap(maps[j], info, axes=axes[i, j], show=False, contours=0, sensors=False)
            if i == 0:
                axes[i, j].set_title(NAMES[j], fontsize=10)
        axes[1, j].set_xlabel(f"|r|={r_ar[j]:.2f}", fontsize=9)
    axes[0, 0].text(-0.35, 0.5, "assembled", transform=axes[0, 0].transAxes, rotation=90, va="center")
    axes[1, 0].text(-0.35, 0.5, "refined", transform=axes[1, 0].transAxes, rotation=90, va="center")
    fig.suptitle("7-map template (S1-S5 shared by all ages, Infant map, 3y map)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "template_7map.png"), dpi=150)
    print(f"\nTemplate saved ({TEMPLATE_SOURCE} maps): {os.path.join(OUT_DIR, 'group_modk_k7.pkl')}")


if __name__ == "__main__":
    main()
