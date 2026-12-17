"""
check_condition_templates.py
============================
Why do the 3y social and nonsocial templates agree less at k = 5 than the
5m and 10m templates?

Three parts:

1. DESCRIBE (no fitting). For every age x condition template (k = 4-7), match
   each map to the 7-map template: which template map it is, how well, and
   whether it looks like a merge of two template maps (second-best |r| also
   high) or a map the template does not contain. Plus social vs nonsocial
   agreement per age and k. Figure: the 3y social, nonsocial and pooled maps
   at k = 5-7, labelled by their template match.

2. NULL (200 fits at 3y). Is the 3y social-nonsocial difference bigger than
   what two templates of the same children give when the condition label is
   random? For each of 25 permutations, each 3y child's two recordings are
   randomly split between pseudo-group 1 and 2 (one each), so both groups
   have the same children, the same N and a 50/50 mix of conditions; both
   are fitted at k = 4-7 exactly like the real condition templates.
   p = share of permutations whose agreement is as low as or lower than the
   real social vs nonsocial agreement. If p is large, the 3y "condition
   difference" is the 3y instability already seen in number_of_maps.py,
   not a condition effect.

3. FIT BY CONDITION (backfit). Explained variance and unlabelled share by
   age x condition, and the paired social - nonsocial difference: do 3y
   social recordings fit the shared template worse?

Usage:
  python check_condition_templates.py
  python check_condition_templates.py score   # no fitting
Output: OUTPUT_ROOT/stage2/condition_check/
"""

import os
import pickle
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import wilcoxon

from config import (N_WORKERS, N_JOBS_PER_TASK, N_EPOCHS_STAGE2, COVERAGE_STAGE2, N_INIT,
                          RANDOM_STATE, OUTPUT_ROOT)
from microstate_utils import stage2_group_clustering_single_k
from stage2_group_templates import AGES, STAGE2_ROOT, load_roster, load_info, stage1_path, spatial_abs_corr

SUB = "condition_check"
OUT = os.path.join(STAGE2_ROOT, SUB)
TEMPLATE = os.path.join(STAGE2_ROOT, "template_7map", "group_modk_k7.pkl")
BACKFIT = os.path.join(OUTPUT_ROOT, "backfit", "7map", "backfit_7map.csv")
NAMES = ["S1", "S2", "S3", "S4", "S5", "Infant", "M7"]
KS = [4, 5, 6, 7]
NULL_AGES = ["3y"]          # add "10m" for a reference null where conditions agree
N_PERM = 25
SEED = 20261004
MERGE_R = 0.70              # second-best |r| >= this = the map may be a merge of two template maps
pd.set_option("display.width", 220); pd.set_option("display.max_columns", None)


# ---------------------------------------------------------------------------
# Fitting the pseudo-condition templates
# ---------------------------------------------------------------------------
def pkl(group, k):
    return os.path.join(STAGE2_ROOT, group, f"group_modk_k{k}.pkl")


def centers(group, k):
    p = pkl(group, k)
    if not os.path.exists(p):
        return None
    with open(p, "rb") as f:
        return pickle.load(f).cluster_centers_


def fit_one(group, items, k, info):
    out_dir = os.path.join(STAGE2_ROOT, group)
    os.makedirs(out_dir, exist_ok=True)
    done = os.path.join(out_dir, f"metrics_k{k}.csv")
    if os.path.exists(done):
        return f"[SKIP] {group} / k={k}"
    try:
        maps = []
        for pid, tp, c in items:
            a = np.load(stage1_path(pid, tp, c, k))
            maps.append(a[:, np.linalg.norm(a, axis=0) > 0])
        m = stage2_group_clustering_single_k(maps, info, k, out_dir, N_EPOCHS_STAGE2, COVERAGE_STAGE2,
                                             N_INIT, RANDOM_STATE, n_jobs=N_JOBS_PER_TASK)
        pd.DataFrame([{"group": group, "k": k, "n_recordings": len(items),
                       "n_social": sum(c == "social" for *_, c in items), **m}]).to_csv(done, index=False)
        return f"[DONE] {group} / k={k}"
    except Exception as e:
        return f"[FAILED] {group} / k={k}: {e}\n{traceback.format_exc()}"


def perm_groups(roster):
    path = os.path.join(OUT, "permutations.csv")
    if os.path.exists(path):
        return pd.read_csv(path, dtype=str).astype({"perm": int})
    rng = np.random.default_rng(SEED)
    rows = []
    for tp in NULL_AGES:
        kids = roster[roster.timepoint == tp][["participant_id", "timepoint"]].reset_index(drop=True)
        for p in range(1, N_PERM + 1):
            flip = rng.random(len(kids)) < 0.5
            rows.append(kids.assign(perm=p, group1_cond=np.where(flip, "social", "nonsocial")))
    out = pd.concat(rows, ignore_index=True)
    os.makedirs(OUT, exist_ok=True)
    out.to_csv(path, index=False)
    return out


def null_name(tp, p, g):
    return os.path.join(SUB, f"{tp}_perm{p:02d}_g{g}")


def fit_null():
    roster = load_roster()
    perms = perm_groups(roster)
    info = load_info()
    other = {"social": "nonsocial", "nonsocial": "social"}
    jobs = []
    for (tp, p), d in perms.groupby(["timepoint", "perm"]):
        g1 = [(r.participant_id, tp, r.group1_cond) for r in d.itertuples()]
        g2 = [(r.participant_id, tp, other[r.group1_cond]) for r in d.itertuples()]
        for k in KS:
            jobs += [(null_name(tp, int(p), 1), g1, k), (null_name(tp, int(p), 2), g2, k)]
    print(f"Pseudo-condition templates: {len(jobs)} fits, {N_WORKERS} in parallel", flush=True)
    t0, n = time.time(), {"DONE": 0, "SKIP": 0, "FAILED": 0}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = [ex.submit(fit_one, g, items, k, info) for g, items, k in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            n[r[1:r.index("]")]] += 1
            if r.startswith("[FAILED]") or i % 25 == 0:
                print(f"({i}/{len(jobs)}) {r.splitlines()[0]}", flush=True)
    print(f"Fits: {n['DONE']} done, {n['SKIP']} skipped, {n['FAILED']} failed; {(time.time() - t0) / 60:.1f} min")


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def agreement(A, B):
    """One-to-one match of two templates: per-pair |r| (sorted ascending)."""
    C = np.nan_to_num(spatial_abs_corr(A, B))
    r, c = linear_sum_assignment(-C)
    return np.sort(C[r, c])


def describe(T):
    rows, agree = [], []
    for tp in AGES:
        for k in KS:
            M = {c: centers(f"age_{tp}_{c}", k) for c in ("social", "nonsocial")}
            M["pooled"] = centers(f"age_{tp}", k)
            if any(v is None for v in M.values()):
                continue
            s = agreement(M["social"], M["nonsocial"])
            agree.append({"timepoint": tp, "k": k, "min_r": s[0], "second_r": s[1] if k > 1 else np.nan,
                          "median_r": np.median(s), "n_below_0.80": int((s < 0.80).sum())})
            for cond, X in M.items():
                C = np.nan_to_num(spatial_abs_corr(X, T))          # k x 7
                order = np.argsort(-C, 1)
                for i in range(k):
                    b, s2 = order[i, 0], order[i, 1]
                    rows.append({"timepoint": tp, "k": k, "condition": cond, "map": i,
                                 "best": NAMES[b], "best_r": C[i, b], "second": NAMES[s2], "second_r": C[i, s2],
                                 "possible_merge": C[i, s2] >= MERGE_R})
    return pd.DataFrame(rows), pd.DataFrame(agree)


def present_maps(D, tp, k, cond):
    d = D[(D.timepoint == tp) & (D.k == k) & (D.condition == cond)].sort_values("best_r", ascending=False)
    out = []
    for r in d.itertuples():
        tag = f"{r.best} {r.best_r:.2f}"
        if r.possible_merge:
            tag += f" (+{r.second} {r.second_r:.2f})"
        elif r.best_r < 0.80:
            tag += " (weak)"
        out.append(tag)
    return "; ".join(out)


def score_null(T, agree):
    rows = []
    for tp in NULL_AGES:
        for k in KS:
            for p in range(1, N_PERM + 1):
                A, B = centers(null_name(tp, p, 1), k), centers(null_name(tp, p, 2), k)
                if A is None or B is None:
                    continue
                s = agreement(A, B)
                rec = {}
                for g, X in (("g1", A), ("g2", B)):
                    C = np.nan_to_num(spatial_abs_corr(T, X))
                    rr, cc = linear_sum_assignment(-C)
                    got = dict(zip(rr, C[rr, cc]))
                    rec.update({f"{g}_{n}": got.get(j, np.nan) for j, n in enumerate(NAMES)})
                rows.append({"timepoint": tp, "k": k, "perm": p, "min_r": s[0], "median_r": np.median(s), **rec})
    N = pd.DataFrame(rows)
    if N.empty:
        return None, None
    N.to_csv(os.path.join(OUT, "null_by_permutation.csv"), index=False)
    summ = []
    for (tp, k), d in N.groupby(["timepoint", "k"]):
        obs = agree[(agree.timepoint == tp) & (agree.k == k)]
        o = obs.min_r.iloc[0] if len(obs) else np.nan
        summ.append({"timepoint": tp, "k": k, "n_perm": len(d), "observed_social_vs_nonsocial_min_r": o,
                     "null_median_min_r": d.min_r.median(), "null_5th_pct": d.min_r.quantile(0.05),
                     "null_min": d.min_r.min(),
                     "p_null_as_low": (np.sum(d.min_r <= o) + 1) / (len(d) + 1)})
    return N, pd.DataFrame(summ)


def condition_recovery(T):
    rows = []
    for tp in AGES:
        for k in KS:
            for cond in ("social", "nonsocial", "pooled"):
                X = centers(f"age_{tp}" if cond == "pooled" else f"age_{tp}_{cond}", k)
                if X is None:
                    continue
                C = np.nan_to_num(spatial_abs_corr(T, X))
                rr, cc = linear_sum_assignment(-C)
                got = dict(zip(rr, C[rr, cc]))
                rows.append({"timepoint": tp, "k": k, "condition": cond, **{n: got.get(j, np.nan) for j, n in enumerate(NAMES)}})
    return pd.DataFrame(rows)


def backfit_by_condition():
    if not os.path.exists(BACKFIT):
        return None
    b = pd.read_csv(BACKFIT)
    b = b.rename(columns={c: c.replace("3y_", "M7_", 1) for c in b.columns if c.startswith("3y_")})
    cols = [c for c in ("gev_total", "unlabeled") if c in b.columns]
    rows = []
    for tp in AGES:
        d = b[b.timepoint == tp].pivot_table(index="participant_id", columns="condition", values=cols).dropna()
        for c in cols:
            s, n = d[(c, "social")], d[(c, "nonsocial")]
            rows.append({"timepoint": tp, "measure": c, "n_children": len(d), "social_median": s.median(),
                         "nonsocial_median": n.median(), "median_paired_diff": (s - n).median(),
                         "p_wilcoxon": wilcoxon(s, n).pvalue if len(d) > 10 else np.nan})
    return pd.DataFrame(rows)


def topo_figure(T, D, info):
    from mne.viz import plot_topomap
    TN = T - T.mean(1, keepdims=True)
    rows = [(k, c) for k in (5, 6, 7) for c in ("pooled", "social", "nonsocial")]
    fig, axes = plt.subplots(len(rows), 7, figsize=(10.5, 1.45 * len(rows)))
    for ri, (k, cond) in enumerate(rows):
        X = centers("age_3y" if cond == "pooled" else f"age_3y_{cond}", k)
        for ax in axes[ri]:
            ax.axis("off")
        if X is None:
            continue
        X = X - X.mean(1, keepdims=True)
        C = np.nan_to_num(spatial_abs_corr(X, T))
        order = np.argsort(np.argmax(C, 1) + (1 - C.max(1)))         # sort by template map, then fit
        for ci, i in enumerate(order):
            b = int(np.argmax(C[i]))
            m = X[i] * np.sign(X[i] @ TN[b] or 1)
            v = np.abs(m).max()
            plot_topomap(m, info, axes=axes[ri, ci], show=False, cmap="RdBu_r", vlim=(-v, v), contours=6,
                         sensors=False, outlines="head", sphere="auto")
            sec = np.sort(C[i])[-2]
            col = "#C0392B" if C[i, b] < 0.80 else ("#E67E22" if sec >= MERGE_R else "black")
            axes[ri, ci].set_title(f"{NAMES[b]} {C[i, b]:.2f}" + (f"\n+{NAMES[int(np.argsort(C[i])[-2])]} {sec:.2f}" if sec >= MERGE_R else ""),
                                   fontsize=7.5, color=col)
        axes[ri, 0].text(-0.35, 0.5, f"k={k}\n{cond}", transform=axes[ri, 0].transAxes, ha="right", va="center",
                         fontsize=9, fontweight="bold")
    fig.suptitle("3-year templates by condition: each map's best 7-map template match (|r|)\n"
                 "red = no good match (< 0.80); orange = also close to a second map (possible merge)",
                 x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.savefig(os.path.join(OUT, "fig_3y_condition_templates.png"), dpi=250, bbox_inches="tight"); plt.close(fig)


def score():
    with open(TEMPLATE, "rb") as f:
        T = pickle.load(f).cluster_centers_
    D, agree = describe(T)
    D.to_csv(os.path.join(OUT, "condition_maps_vs_template.csv"), index=False)
    agree.to_csv(os.path.join(OUT, "social_vs_nonsocial_agreement.csv"), index=False)

    print("\n1a. Social vs nonsocial template agreement (one-to-one |r|)")
    print(agree.assign(timepoint=pd.Categorical(agree.timepoint, AGES)).sort_values(["timepoint", "k"])
          .round(3).to_string(index=False))

    print("\n1b. What each 3y template contains (map: best 7-map match |r|; '+X' = also close to X, possible merge)")
    for k in KS:
        for cond in ("pooled", "social", "nonsocial"):
            print(f"  k={k} {cond:9s} {present_maps(D, '3y', k, cond)}")

    R = condition_recovery(T)
    R.to_csv(os.path.join(OUT, "template_recovery_by_condition.csv"), index=False)
    print("\n1c. Recovery of each 7-map template map by the condition templates (|r|, one-to-one)")
    for tp in AGES:
        print(f"\n  {tp}")
        print(R[R.timepoint == tp].drop(columns="timepoint").set_index(["k", "condition"]).round(2).to_string())

    N, S = score_null(T, agree)
    if S is not None:
        S.to_csv(os.path.join(OUT, "null_summary.csv"), index=False)
        print("\n2. Is the real social-vs-nonsocial disagreement larger than chance? (pseudo-conditions, same children)")
        print(S.round(3).to_string(index=False))
        print("   p = share of permutations (with +1 correction) whose weakest matched pair is as low as the real one.")
    else:
        print("\n2. No pseudo-condition templates yet (run without 'score').")

    B = backfit_by_condition()
    if B is not None:
        B.to_csv(os.path.join(OUT, "backfit_fit_by_condition.csv"), index=False)
        print("\n3. Backfit fit by condition (paired within child; 7-map template)")
        print(B.round(4).to_string(index=False))

    try:
        topo_figure(T, D, load_info())
    except Exception as e:
        print(f"(figure skipped: {e})")
    print(f"\nTables and figure: {OUT}")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if "score" not in sys.argv[1:]:
        fit_null()
    score()
