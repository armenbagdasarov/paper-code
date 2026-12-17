"""
stage2_group_templates.py
=========================
Stage 2 (group-level clustering). Reads only recordings on
microstate_roster.csv. Both conditions (social and nonsocial) of each
recording are pooled, so every template is shared by the two conditions
and social and nonsocial can be compared on the same maps.

Templates built for every k in K_RANGE (output under OUTPUT_ROOT/stage2/):

  1. AGE-SPECIFIC  age_5m, age_10m, age_3y
       All roster recordings at that visit.

  2. JOINT, AGE-BALANCED (main template)
       joint_draw01 ... joint_draw50, consensus in joint_balanced/
       Every draw takes the same number of recordings from each visit, so
       the three ages contribute equally. That number is the size of the
       smallest visit: all recordings of that visit are used in every draw
       and the other visits are randomly subsampled to the same size.

  3. JOINT, AGE-BALANCED, ONE VISIT PER CHILD (sensitivity analysis)
       joint_onevisit_draw01 ... 50, consensus in joint_balanced_onevisit/
       As 2, but each child contributes at most one visit per draw. The
       per-visit n is the largest for which such a sample exists, found
       with a maximum-flow assignment of children to visits. Each draw is a
       different random assignment.

  4. AGE-SPECIFIC AT EQUAL N (number of maps by age)
       age_5m_equalN_draw01 ... 50, consensus in age_5m_equalN/ (same for 10m)
       Sample size alone can change how many distinct maps a group
       supports, so 5m and 10m templates are also fitted on the 5m and 10m
       recordings of each joint draw (n = size of the smallest visit). The
       smallest visit needs no subsampling. Written:
         - stage2/age_comparison_k{k}.csv   every pair of ages matched class
                                           by class, at full N and at equal N

  5. AGE x CONDITION (check that pooling social and nonsocial is justified)
       age_5m_social, age_5m_nonsocial, ... (all roster recordings, one
       condition each). Written:
         - stage2/condition_comparison_k{k}.csv  social vs nonsocial and each
                                                 vs the pooled age template,
                                                 class by class; the age's
                                                 maps beyond the joint k = 5
                                                 maps are flagged

  For each draw family, the 50 draw templates are clustered once more (same
  k) into a consensus template, and these tables are written:
    - draw_stability_k{k}.csv    each draw matched to the consensus (|r|)
    - convergence_k{k}.csv       consensus from odd draws vs even draws
    - age_vs_joint_k{k}.csv      each age-specific template vs the consensus
  and, once both joint families exist:
    - joint_balanced_onevisit/main_vs_onevisit_k{k}.csv

Each Stage 2 fit (stage2_group_clustering_single_k in
microstate_utils.py): N_EPOCHS_STAGE2 resamples covering
COVERAGE_STAGE2 of the pooled Stage 1 maps, modified k-means on each, then
one final fit on the pooled resample centers.

Usage:  python stage2_group_templates.py   (after stage1_individual_maps.py)
Finished (group, k) fits are skipped on re-runs. Draws are saved to
stage2/*_draws.csv the first time and re-used afterwards.

Paper: Methods (Microstate analysis); Results (Microstate maps across early
childhood); Supplementary Methods and Results (template checks).
"""

import os
import pickle
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from config import (
    RANDOM_STATE,
    N_EPOCHS_STAGE2,
    COVERAGE_STAGE2,
    N_INIT,
    N_JOBS_PER_TASK,
    N_WORKERS,
    OUTPUT_ROOT,
    K_RANGE,
    ROSTER_PATH,
    stage1_dir,
)
from microstate_utils import stage2_group_clustering_single_k

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
STAGE2_ROOT = os.path.join(OUTPUT_ROOT, "stage2")

AGES       = ["5m", "10m", "3y"]
CONDITIONS = ["social", "nonsocial"]

RUN_AGE_SPECIFIC = True
RUN_JOINT        = True    # main template
RUN_ONEVISIT     = True    # sensitivity analysis
RUN_EQUAL_N      = True    # 5m/10m age templates at the 3y sample size
RUN_CONDITION    = True    # age x condition templates (pooling check)
N_DRAWS          = 50      # per draw family; convergence_k*.csv checks that this is enough
DRAW_SEED        = 20260930

FAMILIES = {
    # family: (draw-folder prefix, consensus folder, draws file)
    "joint":    ("joint_draw",          "joint_balanced",          "joint_balanced_draws.csv"),
    "onevisit": ("joint_onevisit_draw", "joint_balanced_onevisit", "joint_onevisit_draws.csv"),
    "eqn_5m":   ("age_5m_equalN_draw",  "age_5m_equalN",           None),  # uses the joint draws
    "eqn_10m":  ("age_10m_equalN_draw", "age_10m_equalN",          None),
}
JOINT_FAMILIES = ("joint", "onevisit")


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def stage1_path(participant_id, tp, cond, k):
    return os.path.join(stage1_dir(tp, cond),
                        f"{participant_id}_{cond}_trimmed120_stage1_centers_k{k}.npy")


def load_roster():
    roster = pd.read_csv(ROSTER_PATH, dtype=str)
    for c in ("participant_id", "timepoint", "base_id"):
        roster[c] = roster[c].str.strip()
    print(f"Roster: {len(roster)} recordings  " +
          "  ".join(f"{tp}={int((roster.timepoint == tp).sum())}" for tp in AGES))
    return roster


def check_stage1_complete(roster):
    missing = [
        stage1_path(r.participant_id, r.timepoint, c, k)
        for r in roster.itertuples() for c in CONDITIONS for k in K_RANGE
        if not os.path.exists(stage1_path(r.participant_id, r.timepoint, c, k))
    ]
    if missing:
        raise RuntimeError(f"Stage 1 is not finished: {len(missing)} of "
                           f"{len(roster) * len(CONDITIONS) * len(K_RANGE)} .npy files missing. "
                           f"First: {missing[0]}")
    print("Stage 1 complete for every roster recording.")


def load_info():
    for tp in AGES:
        for c in CONDITIONS:
            p = os.path.join(stage1_dir(tp, c), "info.pkl")
            if os.path.exists(p):
                with open(p, "rb") as f:
                    return pickle.load(f)
    raise FileNotFoundError("No info.pkl found in any Stage 1 folder.")


# ---------------------------------------------------------------------------
# Draws
# ---------------------------------------------------------------------------
def _saved_draws(path, n_expected):
    if not os.path.exists(path):
        return None
    draws = pd.read_csv(path, dtype={"draw": int})
    sizes = draws.groupby(["draw", "timepoint"]).size()
    if draws["draw"].nunique() != N_DRAWS or not (sizes == n_expected).all():
        raise RuntimeError(f"{path} does not match the current settings (N_DRAWS={N_DRAWS}, "
                           f"n per visit={n_expected}). Move it and the matching draw folders "
                           f"aside to draw again.")
    print(f"  re-using saved draws: {path}")
    return draws


def make_joint_draws(roster):
    """Main: n per visit = size of the smallest visit; larger visits subsampled."""
    n = int(roster.timepoint.value_counts().reindex(AGES).min())
    path = os.path.join(STAGE2_ROOT, FAMILIES["joint"][2])
    print(f"Joint (main): {N_DRAWS} draws x {n} recordings per visit (size of the smallest visit)")
    saved = _saved_draws(path, n)
    if saved is not None:
        return saved
    rng = np.random.default_rng(DRAW_SEED)
    out = []
    for d in range(1, N_DRAWS + 1):
        for tp in AGES:
            pool = roster[roster.timepoint == tp]
            pick = pool.iloc[np.sort(rng.choice(len(pool), size=n, replace=False))]
            out.append(pick[["participant_id", "base_id", "timepoint"]].assign(draw=d))
    draws = pd.concat(out, ignore_index=True)
    draws.to_csv(path, index=False)
    return draws


def _onevisit_assignment(roster, n, rng):
    """One random assignment of children to visits (each child at most once,
    each visit exactly n) via maximum flow, or None if impossible.
    Randomness comes from shuffling the order of children and edges."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_flow

    children = roster.base_id.unique()
    children = children[rng.permutation(len(children))]
    c_index = {b: i + 1 for i, b in enumerate(children)}              # 1..C
    v_index = {tp: len(children) + 1 + j for j, tp in enumerate(AGES)}
    source, sink = 0, len(children) + len(AGES) + 1

    pairs = roster[["base_id", "timepoint"]].to_numpy()
    pairs = pairs[rng.permutation(len(pairs))]
    rows = [source] * len(children) + [c_index[b] for b, _ in pairs] + list(v_index.values())
    cols = list(c_index.values()) + [v_index[tp] for _, tp in pairs] + [sink] * len(AGES)
    caps = [1] * len(children) + [1] * len(pairs) + [n] * len(AGES)
    G = csr_matrix((np.array(caps, dtype=np.int32), (rows, cols)), shape=(sink + 1, sink + 1))

    res = maximum_flow(G, source, sink, method="dinic")
    if res.flow_value < n * len(AGES):
        return None
    F = (res.flow if hasattr(res, "flow") else res.residual).tocoo()
    inv_c = {i: b for b, i in c_index.items()}
    inv_v = {i: tp for tp, i in v_index.items()}
    chosen = {(inv_c[r], inv_v[c]) for r, c, f in zip(F.row, F.col, F.data)
              if f > 0 and r in inv_c and c in inv_v}
    keep = [kv in chosen for kv in zip(roster.base_id, roster.timepoint)]
    return roster[keep]


def max_onevisit_n(roster):
    """Largest n for which every visit can get n children, each child used once."""
    rng = np.random.default_rng(0)
    lo, hi = 0, int(roster.timepoint.value_counts().reindex(AGES).min())
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _onevisit_assignment(roster, mid, rng) is not None:
            lo = mid
        else:
            hi = mid - 1
    return lo


def make_onevisit_draws(roster):
    path = os.path.join(STAGE2_ROOT, FAMILIES["onevisit"][2])
    n = max_onevisit_n(roster)
    print(f"Joint (one visit per child): {N_DRAWS} draws x {n} recordings per visit "
          f"(largest n possible with each child at one visit)")
    saved = _saved_draws(path, n)
    if saved is not None:
        return saved
    rng = np.random.default_rng(DRAW_SEED + 1)
    out = []
    for d in range(1, N_DRAWS + 1):
        pick = _onevisit_assignment(roster, n, rng)
        assert pick is not None and pick.base_id.is_unique
        out.append(pick[["participant_id", "base_id", "timepoint"]].assign(draw=d))
    draws = pd.concat(out, ignore_index=True)
    n_distinct = draws.groupby("draw").participant_id.apply(frozenset).nunique()
    print(f"  {n_distinct} distinct samples among the {N_DRAWS} draws")
    draws.to_csv(path, index=False)
    return draws


# ---------------------------------------------------------------------------
# One (group, k) fit
# ---------------------------------------------------------------------------
def process_one(group_name, rows, k, info, conds=tuple(CONDITIONS)):
    out_dir = os.path.join(STAGE2_ROOT, group_name)
    os.makedirs(out_dir, exist_ok=True)
    metrics_path = os.path.join(out_dir, f"metrics_k{k}.csv")
    if os.path.exists(metrics_path):
        return f"[SKIP] {group_name} / k={k} (already done)"
    try:
        centers = [np.load(stage1_path(pid, tp, c, k)) for pid, tp in rows for c in conds]
        # Drop all-zero Stage 1 maps (an empty cluster in one Stage 1 resample
        # leaves a zero map; it has no topography and would break the
        # GFP normalization in clustering). Counted in the metrics file.
        n_zero = 0
        for i, a in enumerate(centers):
            keep = np.linalg.norm(a, axis=0) > 0
            if not keep.all():
                n_zero += int((~keep).sum())
                centers[i] = a[:, keep]
        print(f"[{group_name} / k={k}] pooling {len(rows)} recordings x {len(conds)} condition(s)"
              + (f" ({n_zero} all-zero Stage 1 map(s) dropped)" if n_zero else ""))
        metrics = stage2_group_clustering_single_k(
            centers, info, k, out_dir,
            N_EPOCHS_STAGE2, COVERAGE_STAGE2, N_INIT, RANDOM_STATE, n_jobs=N_JOBS_PER_TASK,
        )
        tps = [tp for _, tp in rows]
        row = {"group": group_name, "k": k, "n_recordings": len(rows),
               **{f"n_{tp}": tps.count(tp) for tp in AGES}, "n_zero_maps_dropped": n_zero}
        row.update(metrics)
        pd.DataFrame([row]).to_csv(metrics_path, index=False)
        return f"[DONE] {group_name} / k={k}"
    except Exception as e:
        return f"[FAILED] {group_name} / k={k}: {e}\n{traceback.format_exc()}"


# ---------------------------------------------------------------------------
# Consensus, stability, convergence, comparisons
# ---------------------------------------------------------------------------
def spatial_abs_corr(A, B):
    """|r| between rows of A (n x ch) and rows of B (m x ch), polarity ignored."""
    A = A - A.mean(axis=1, keepdims=True)
    B = B - B.mean(axis=1, keepdims=True)
    A = A / np.linalg.norm(A, axis=1, keepdims=True)
    B = B / np.linalg.norm(B, axis=1, keepdims=True)
    return np.abs(A @ B.T)


def match_to(ref, maps):
    """Best one-to-one match of maps to the ref classes; |r| per ref class."""
    from scipy.optimize import linear_sum_assignment
    C = np.nan_to_num(spatial_abs_corr(ref, maps))   # guard against an all-zero map
    r, c = linear_sum_assignment(-C)
    out = np.empty(len(ref))
    out[r] = C[r, c]
    return out


def group_pkl(group, k):
    return os.path.join(STAGE2_ROOT, group, f"group_modk_k{k}.pkl")


def load_centers(group, k):
    with open(group_pkl(group, k), "rb") as f:
        return pickle.load(f).cluster_centers_


def fit_consensus(maps_list, k, info):
    from pycrostates.cluster import ModKMeans
    from pycrostates.io import ChData
    ModK = ModKMeans(n_clusters=k, n_init=N_INIT, random_state=RANDOM_STATE)
    ModK.fit(ChData(np.vstack(maps_list).T, info), n_jobs=N_JOBS_PER_TASK, verbose="WARNING")
    return ModK


def consolidate(family, k, info):
    prefix, consensus_dir, _ = FAMILIES[family]
    draw_groups = [f"{prefix}{d:02d}" for d in range(1, N_DRAWS + 1)]
    if not all(os.path.exists(group_pkl(g, k)) for g in draw_groups):
        print(f"[{family} / k={k}] not all draws finished -- consensus skipped (re-run later)")
        return
    out_dir = os.path.join(STAGE2_ROOT, consensus_dir)
    os.makedirs(out_dir, exist_ok=True)

    draw_maps = [load_centers(g, k) for g in draw_groups]
    ModK = fit_consensus(draw_maps, k, info)
    consensus, names = ModK.cluster_centers_, ModK.cluster_names
    with open(os.path.join(out_dir, f"group_modk_k{k}.pkl"), "wb") as f:
        pickle.dump(ModK, f)
    ModK.plot().savefig(os.path.join(out_dir, f"group_level_microstates_k{k}.png"), dpi=150)

    # Stability: each draw vs the consensus
    stab = pd.DataFrame([{"draw": d, "consensus_class": names[i], "abs_r": r}
                         for d, maps in enumerate(draw_maps, 1)
                         for i, r in enumerate(match_to(consensus, maps))])
    stab.to_csv(os.path.join(out_dir, f"draw_stability_k{k}.csv"), index=False)

    # Convergence: consensus of odd draws vs consensus of even draws
    odd  = fit_consensus(draw_maps[0::2], k, info).cluster_centers_
    even = fit_consensus(draw_maps[1::2], k, info).cluster_centers_
    conv = pd.DataFrame({"consensus_class": names,
                         "odd_vs_consensus": match_to(consensus, odd),
                         "even_vs_consensus": match_to(consensus, even),
                         "odd_vs_even": match_to(odd, even)})
    conv.to_csv(os.path.join(out_dir, f"convergence_k{k}.csv"), index=False)

    # Age-specific templates vs the consensus (joint families only)
    ages = [] if family not in JOINT_FAMILIES else [{"age": tp, "consensus_class": names[i], "abs_r": r}
            for tp in AGES if os.path.exists(group_pkl(f"age_{tp}", k))
            for i, r in enumerate(match_to(consensus, load_centers(f"age_{tp}", k)))]
    if ages:
        pd.DataFrame(ages).to_csv(os.path.join(out_dir, f"age_vs_joint_k{k}.csv"), index=False)

    print(f"\n[{family} / k={k}] consensus from {N_DRAWS} draws")
    print("  draw-to-consensus |r| (min / median):")
    print(stab.groupby("consensus_class")["abs_r"].agg(["min", "median"]).round(3).to_string())
    print(f"  odd-half vs even-half consensus |r|: min {conv.odd_vs_even.min():.3f}")
    if ages:
        print("  age-specific vs consensus |r|:")
        print(pd.DataFrame(ages).pivot(index="consensus_class", columns="age", values="abs_r")
              .reindex(columns=AGES).round(3).to_string())


def compare_conditions(k):
    """Per age: pooled template vs social, vs nonsocial, and social vs nonsocial,
    class by class (classes of the pooled age template). Classes of the pooled
    template not matched to the joint k=5 maps are flagged as the age's extra maps."""
    from scipy.optimize import linear_sum_assignment
    j5 = group_pkl(FAMILIES["joint"][1], 5)
    shared = load_centers(FAMILIES["joint"][1], 5) if os.path.exists(j5) else None
    rows = []
    for tp in AGES:
        groups = {"pooled": f"age_{tp}", "social": f"age_{tp}_social", "nonsocial": f"age_{tp}_nonsocial"}
        if not all(os.path.exists(group_pkl(g, k)) for g in groups.values()):
            continue
        P, S, N = (load_centers(groups[x], k) for x in ("pooled", "social", "nonsocial"))
        extra = set()
        if shared is not None and k > len(shared):
            C = np.nan_to_num(spatial_abs_corr(shared, P))
            r, c = linear_sum_assignment(-C)
            extra = set(range(len(P))) - set(c)
        # match social and nonsocial to the pooled classes, then compare via that alignment
        def aligned(maps):
            C = np.nan_to_num(spatial_abs_corr(P, maps))
            r, c = linear_sum_assignment(-C)
            out = np.empty(len(P), dtype=int); out[r] = c
            return out, C[r, c][np.argsort(r)]
        s_idx, s_r = aligned(S)
        n_idx, n_r = aligned(N)
        sn_r = np.abs(np.sum(
            (lambda A: A / np.linalg.norm(A, axis=1, keepdims=True))(S[s_idx] - S[s_idx].mean(1, keepdims=True)) *
            (lambda B: B / np.linalg.norm(B, axis=1, keepdims=True))(N[n_idx] - N[n_idx].mean(1, keepdims=True)),
            axis=1))
        for i in range(len(P)):
            rows.append({"age": tp, "pooled_class": i, "age_extra_map": i in extra,
                         "social_vs_pooled": s_r[i], "nonsocial_vs_pooled": n_r[i], "social_vs_nonsocial": sn_r[i]})
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(STAGE2_ROOT, f"condition_comparison_k{k}.csv"), index=False)
    print(f"\n[k={k}] condition check (|r|; classes are each age's pooled template, * = age's extra map):")
    for tp, d in df.groupby("age", sort=False):
        d = d.assign(cls=d.pooled_class.astype(str) + np.where(d.age_extra_map, "*", ""))
        print(f"  {tp}:")
        print(d.set_index("cls")[["social_vs_nonsocial", "social_vs_pooled", "nonsocial_vs_pooled"]]
              .round(3).to_string().replace("\n", "\n    ").join(["    ", ""]))


def compare_ages(k):
    """Every pair of ages matched class by class, at full N and at equal N."""
    full = {tp: f"age_{tp}" for tp in AGES}
    equal = {"5m": FAMILIES["eqn_5m"][1], "10m": FAMILIES["eqn_10m"][1], "3y": "age_3y"}
    rows = []
    for label, src in (("full_N", full), ("equal_N", equal)):
        if not all(os.path.exists(group_pkl(g, k)) for g in src.values()):
            continue
        maps = {tp: load_centers(g, k) for tp, g in src.items()}
        for i, a in enumerate(AGES):
            for b in AGES[i + 1:]:
                for c, r in enumerate(match_to(maps[a], maps[b])):
                    rows.append({"comparison": label, "age_a": a, "age_b": b,
                                 "class_in_a": c, "abs_r": r})
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(STAGE2_ROOT, f"age_comparison_k{k}.csv"), index=False)
    print(f"\n[k={k}] age vs age, lowest class match |r|:")
    print(df.groupby(["comparison", "age_a", "age_b"])["abs_r"].min().round(3).unstack(0).to_string())


def compare_families(k):
    a = os.path.join(STAGE2_ROOT, FAMILIES["joint"][1], f"group_modk_k{k}.pkl")
    b = os.path.join(STAGE2_ROOT, FAMILIES["onevisit"][1], f"group_modk_k{k}.pkl")
    if not (os.path.exists(a) and os.path.exists(b)):
        return
    with open(a, "rb") as f:
        main = pickle.load(f)
    with open(b, "rb") as f:
        one = pickle.load(f)
    r = match_to(main.cluster_centers_, one.cluster_centers_)
    pd.DataFrame({"main_class": main.cluster_names, "abs_r_onevisit": r}).to_csv(
        os.path.join(STAGE2_ROOT, FAMILIES["onevisit"][1], f"main_vs_onevisit_k{k}.csv"), index=False)
    print(f"[k={k}] main vs one-visit-per-child consensus |r|: min {r.min():.3f}, per class {np.round(r, 3)}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print(f"Stage 2 output: {STAGE2_ROOT}")
    os.makedirs(STAGE2_ROOT, exist_ok=True)
    roster = load_roster()
    check_stage1_complete(roster)
    info = load_info()

    groups = {}
    if RUN_AGE_SPECIFIC:
        for tp in AGES:
            sub = roster[roster.timepoint == tp]
            groups[f"age_{tp}"] = list(zip(sub.participant_id, sub.timepoint))
    families = []
    jd_main = None
    if RUN_JOINT:
        families.append("joint")
        jd_main = make_joint_draws(roster)
        for d, sub in jd_main.groupby("draw"):
            groups[f"{FAMILIES['joint'][0]}{int(d):02d}"] = list(zip(sub.participant_id, sub.timepoint))
    if RUN_ONEVISIT:
        families.append("onevisit")
        for d, sub in make_onevisit_draws(roster).groupby("draw"):
            groups[f"{FAMILIES['onevisit'][0]}{int(d):02d}"] = list(zip(sub.participant_id, sub.timepoint))

    if RUN_EQUAL_N:
        jd = make_joint_draws(roster) if not RUN_JOINT else jd_main
        for tp in ("5m", "10m"):
            families.append(f"eqn_{tp}")
            for d, sub in jd[jd.timepoint == tp].groupby("draw"):
                groups[f"{FAMILIES['eqn_' + tp][0]}{int(d):02d}"] = list(zip(sub.participant_id, sub.timepoint))

    group_conds = {g: tuple(CONDITIONS) for g in groups}
    if RUN_CONDITION:
        for tp in AGES:
            sub = roster[roster.timepoint == tp]
            for c in CONDITIONS:
                groups[f"age_{tp}_{c}"] = list(zip(sub.participant_id, sub.timepoint))
                group_conds[f"age_{tp}_{c}"] = (c,)

    tasks = [(g, rows, k) for g, rows in groups.items() for k in K_RANGE]
    print(f"\n{len(groups)} groups x {len(K_RANGE)} k = {len(tasks)} Stage 2 fits, "
          f"{N_WORKERS} workers x {N_JOBS_PER_TASK} cores\n")

    start, n_failed = time.time(), 0
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futures = [ex.submit(process_one, g, rows, k, info, group_conds[g]) for g, rows, k in tasks]
        for i, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            print(f"({i}/{len(tasks)}) {res}", flush=True)
            n_failed += res.startswith("[FAILED]")

    for k in K_RANGE:
        for fam in families:
            consolidate(fam, k, info)
        compare_families(k)
        compare_ages(k)
        if RUN_CONDITION:
            compare_conditions(k)

    print(f"\nStage 2 finished: {len(tasks) - n_failed} done/skipped, {n_failed} failed. "
          f"Elapsed {(time.time() - start) / 60:.1f} min.")
    if n_failed:
        print("Re-run to retry the failed fits.")


if __name__ == "__main__":
    main()
