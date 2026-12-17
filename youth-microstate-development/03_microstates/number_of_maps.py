"""
number_of_maps.py
=================
How many maps does each age have? A replicability criterion is used
instead of the meta-criterion (which combines internal fit indices and is
unreliable for choosing k).

A map exists at an age if independent groups of children of that age
produce it repeatedly. Pre-specified decision rule:
  - The same pool size is used for every age: all recordings of the
    smallest visit, and a fixed random sample of the same size at the other
    visits, so pool size and overlap cannot explain differences between
    ages.
  - The pool is split into two random halves 25 times, giving 50
    half-sample templates per age for k = 4-7. Each template is a full
    two-pass Stage 2 fit (same code and settings as the other templates;
    both conditions pooled).
  - k is REPLICABLE at an age if, in >= 90% of splits, every map of one half
    is matched by a map of the other half at |r| >= 0.80.
  - A map of the 7-map template is PRESENT at an age if it is recovered at
    |r| >= 0.80 in >= 90% of the 50 half-sample templates at some replicable
    k. Its "first k" is the smallest such k.
  Also reported: recovery rates at every k (replicable or not) and the
  median |r| of each recovered map.

Steps (finished fits are skipped on re-runs):
  1. fit    600 Stage 2 fits (3 ages x 25 splits x 2 halves x 4 k);
            run after stage2_group_templates.py
  2. score  replicability, presence, decision table and figure; needs the
            7-map template (template_7map_build.py)

Usage:  python number_of_maps.py fit
        python number_of_maps.py score
Output: OUTPUT_ROOT/stage2/number_of_maps/

Paper: Methods (Microstate analysis); Results (Microstate maps across early
childhood); Figure 1a.
"""

import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import N_WORKERS
from stage2_group_templates import (AGES, STAGE2_ROOT, load_roster, load_info, process_one,
                                    spatial_abs_corr)

SUB = "number_of_maps"
OUT = os.path.join(STAGE2_ROOT, SUB)
TEMPLATE = os.path.join(STAGE2_ROOT, "template_7map", "group_modk_k7.pkl")
NAMES = ["S1", "S2", "S3", "S4", "S5", "Infant", "M7"]
KS = [4, 5, 6, 7]
N_SPLITS = 25
SEED = 20261003
R_MATCH = 0.80
RATE = 0.90
CLASS_COL = {"S1": "#3B6FB6", "S2": "#2A9D8F", "S3": "#7FB8DA", "S4": "#9B72B0",
             "S5": "#E9A23B", "Infant": "#D1495B", "M7": "#8A8A8A"}
pd.set_option("display.width", 220); pd.set_option("display.max_columns", None)


def make_splits(roster):
    path = os.path.join(OUT, "splits.csv")
    if os.path.exists(path):
        return pd.read_csv(path, dtype=str).astype({"split": int})
    rng = np.random.default_rng(SEED)
    pool_n = int(roster.timepoint.value_counts().reindex(AGES).min())   # size of the smallest visit
    print(f"Pool per age: {pool_n} recordings (size of the smallest visit)")
    rows = []
    for tp in AGES:
        pool = roster[roster.timepoint == tp]
        pool = pool.iloc[np.sort(rng.choice(len(pool), size=pool_n, replace=False))]
        for s in range(1, N_SPLITS + 1):
            perm = rng.permutation(len(pool))
            half = np.empty(len(pool), dtype=object)
            half[perm[: len(pool) // 2]] = "A"; half[perm[len(pool) // 2:]] = "B"
            rows.append(pool[["participant_id", "base_id", "timepoint"]].assign(split=s, half=half))
    out = pd.concat(rows, ignore_index=True)
    os.makedirs(OUT, exist_ok=True)
    out.to_csv(path, index=False)
    return out


def group_name(tp, s, h):
    return os.path.join(SUB, f"{tp}_split{s:02d}{h}")


def fit_all():
    roster = load_roster()
    splits = make_splits(roster)
    info = load_info()
    jobs = []
    for (tp, s, h), g in splits.groupby(["timepoint", "split", "half"]):
        rows = list(zip(g.participant_id, g.timepoint))
        for k in KS:
            jobs.append((group_name(tp, int(s), h), rows, k))
    print(f"Half-sample templates: {len(jobs)} fits ({len(AGES)} ages x {N_SPLITS} splits x 2 halves x {len(KS)} k), "
          f"{N_WORKERS} in parallel")
    t0, n = time.time(), {"DONE": 0, "SKIP": 0, "FAILED": 0}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = [ex.submit(process_one, g, rows, k, info) for g, rows, k in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            n[r[1:r.index("]")]] += 1
            if r.startswith("[FAILED]") or i % 50 == 0:
                print(f"({i}/{len(jobs)}) {r.splitlines()[0]}", flush=True)
    print(f"Fits: {n['DONE']} done, {n['SKIP']} skipped, {n['FAILED']} failed; {(time.time() - t0) / 60:.1f} min")


def load_maps(tp, s, h, k):
    p = os.path.join(STAGE2_ROOT, group_name(tp, s, h), f"group_modk_k{k}.pkl")
    if not os.path.exists(p):
        return None
    with open(p, "rb") as f:
        return pickle.load(f).cluster_centers_


def score():
    from scipy.optimize import linear_sum_assignment
    with open(TEMPLATE, "rb") as f:
        T = pickle.load(f).cluster_centers_
    rep_rows, pres_rows = [], []
    for tp in AGES:
        for k in KS:
            for s in range(1, N_SPLITS + 1):
                A, B = load_maps(tp, s, "A", k), load_maps(tp, s, "B", k)
                if A is None or B is None:
                    continue
                C = np.nan_to_num(spatial_abs_corr(A, B))
                r, c = linear_sum_assignment(-C)
                rep_rows.append({"timepoint": tp, "k": k, "split": s, "min_r": C[r, c].min(), "median_r": np.median(C[r, c])})
                for h, M in (("A", A), ("B", B)):
                    CT = np.nan_to_num(spatial_abs_corr(T, M))          # 7 x k
                    rt, ct = linear_sum_assignment(-CT)
                    got = dict(zip(rt, CT[rt, ct]))
                    for j, n in enumerate(NAMES):
                        pres_rows.append({"timepoint": tp, "k": k, "split": s, "half": h, "class": n,
                                          "r": got.get(j, np.nan)})
    rep, pres = pd.DataFrame(rep_rows), pd.DataFrame(pres_rows)
    if rep.empty:
        raise SystemExit("No half-sample templates found; run the fits first.")
    rep.to_csv(os.path.join(OUT, "replicability_by_split.csv"), index=False)
    pres.to_csv(os.path.join(OUT, "recovery_by_template.csv"), index=False)

    R = rep.groupby(["timepoint", "k"]).agg(n_splits=("split", "size"),
                                             pct_all_maps_replicate=("min_r", lambda x: 100 * np.mean(x >= R_MATCH)),
                                             median_min_r=("min_r", "median")).reset_index()
    R["replicable"] = R.pct_all_maps_replicate >= 100 * RATE
    P = pres.groupby(["timepoint", "k", "class"]).agg(
        pct_recovered=("r", lambda x: 100 * np.mean(np.nan_to_num(x) >= R_MATCH)),
        median_r=("r", "median")).reset_index()
    P = P.merge(R[["timepoint", "k", "replicable"]], on=["timepoint", "k"])
    R.to_csv(os.path.join(OUT, "replicability.csv"), index=False)
    P.to_csv(os.path.join(OUT, "presence.csv"), index=False)

    print("\nA. Split-half replicability: % of splits in which EVERY map of one half has a partner in the other (|r| >= "
          f"{R_MATCH}); replicable = >= {100 * RATE:.0f}%")
    print(R.assign(timepoint=pd.Categorical(R.timepoint, AGES)).sort_values(["timepoint", "k"]).round(3).to_string(index=False))

    print(f"\nB. % of the 50 half-sample templates that recover each map (|r| >= {R_MATCH}); [] = k not replicable at that age")
    for tp in AGES:
        t = P[P.timepoint == tp].copy()
        t["cell"] = t.apply(lambda r: f"{r.pct_recovered:.0f}" if r.replicable else f"[{r.pct_recovered:.0f}]", axis=1)
        print(f"\n  {tp}\n" + t.pivot(index="k", columns="class", values="cell").reindex(columns=NAMES).to_string())

    dec = []
    for tp in AGES:
        for n in NAMES:
            t = P[(P.timepoint == tp) & (P["class"] == n) & P.replicable & (P.pct_recovered >= 100 * RATE)]
            dec.append({"timepoint": tp, "class": n, "present": len(t) > 0,
                        "first_k": int(t.k.min()) if len(t) else np.nan,
                        "max_pct_recovered_at_replicable_k": P[(P.timepoint == tp) & (P["class"] == n) & P.replicable].pct_recovered.max(),
                        "max_pct_recovered_any_k": P[(P.timepoint == tp) & (P["class"] == n)].pct_recovered.max()})
    D = pd.DataFrame(dec)
    D.to_csv(os.path.join(OUT, "decision.csv"), index=False)
    print(f"\nC. Decision (present = recovered in >= {100 * RATE:.0f}% of half-sample templates at a replicable k)")
    print(D.pivot(index="class", columns="timepoint", values="first_k").reindex(index=NAMES, columns=AGES)
          .apply(lambda col: col.map(lambda v: "absent" if pd.isna(v) else f"present from k={int(v)}")).to_string())
    print("\n   Highest recovery rate at ANY k (replicable or not):")
    print(D.pivot(index="class", columns="timepoint", values="max_pct_recovered_any_k").reindex(index=NAMES, columns=AGES).round(0).to_string())
    max_k = R[R.replicable].groupby("timepoint").k.max().reindex(AGES)
    print("\n   Largest replicable k per age: " + ", ".join(f"{a} {('none' if pd.isna(v) else int(v))}" for a, v in max_k.items()))

    # Figure: recovery rate by k for each map, one panel per age
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, tp in zip(axes, AGES):
        for n in NAMES:
            t = P[(P.timepoint == tp) & (P["class"] == n)].sort_values("k")
            ax.plot(t.k, t.pct_recovered, "-o", color=CLASS_COL[n], label=n, lw=2, ms=5)
        rr = R[R.timepoint == tp].sort_values("k")
        for _, r in rr.iterrows():
            if not r.replicable:
                ax.axvspan(r.k - 0.5, r.k + 0.5, color="#f2f2f2", zorder=0)
        ax.axhline(100 * RATE, color="grey", ls="--", lw=0.8)
        ax.set_xticks(KS); ax.set_title(tp, fontweight="bold"); ax.set_xlabel("k")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("% of half-sample templates recovering the map")
    axes[-1].legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.suptitle(f"Which maps replicate across independent halves of the children (grey = k not replicable; dashed = {100 * RATE:.0f}%)",
                 fontweight="bold", x=0.01, ha="left")
    fig.savefig(os.path.join(OUT, "fig_number_of_maps_replicability.png"), dpi=250, bbox_inches="tight"); plt.close(fig)
    print(f"\nTables and figure: {OUT}")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step == "fit":
        fit_all()
    elif step == "score":
        score()
    else:
        raise SystemExit("Usage: python number_of_maps.py fit|score")
