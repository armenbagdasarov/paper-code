"""
sequence_analysis.py
====================
Is the Infant map a hub or transition state? Sequence and GFP analyses of the
label sequences saved by backfit_sequences.py.

HOW SEQUENCES ARE BUILT (per recording)
  - Each continuous run is analysed on its own; nothing crosses a run boundary.
  - Consecutive samples with the same label form a segment.
  - Unlabelled stretches (below min_corr, or edge segments): a gap of at most
    MAX_GAP_MS between two labelled segments is bridged (same label on both
    sides = one continuing segment; different labels = a transition). A longer
    gap breaks the chain. Leading/trailing unlabelled samples are dropped.

MEASURES (per recording, all corrected for how common each map is)
  1. GFP position of each map
       gfp_pct        median within-recording GFP percentile of the map's samples
       peak_ratio     share of GFP peaks that fall on the map / the map's coverage
                      (>1 = the map sits on peaks, <1 = it avoids them)
       trough_ratio   the same for GFP troughs (local minima)
  2. Excess transitions: observed i->j counts vs the count expected if, after
     each segment, the next map were drawn in proportion to how often maps
     occur in that recording (no self-transitions): E_ij = out_i * n_j / (N - n_i).
  3. Pass-through (the hub test): for every segment of map k with a different
     map before (a) and after (b), is b different from a (k connects two maps)
     or the same (k is a detour that returns)? Expected under the same null:
     P(b != a) = 1 - n_a / (N - n_k). A hub or transition state passes through
     more than expected. The expectation used is the exact one from 100
     constrained shuffles per recording (segments kept, order randomised, no
     identical neighbours); the analytic formula above is printed alongside as
     a check.
  4. Routing share: of all segments that connect two different maps (a -> k -> b,
     a != b), the share carried by each map k, observed vs expected; children
     bootstrapped. (Graph betweenness is not used: with 7 maps that all connect
     directly, shortest paths are almost always the direct edge.)

Outputs (OUTPUT_ROOT/backfit/7map/sequence_analysis/):
  sequence_measures.csv        one row per recording (inputs for the brms models)
  transition_counts.npz        observed and expected 7x7 counts per recording
  excess_transitions_*.csv     pooled log2(obs/exp) with bootstrap 95% CIs, by visit
  passthrough_by_visit.csv, routing_share_by_visit.csv, gfp_by_visit.csv, null_check.csv
  figures: fig_seq_gfp.png, fig_seq_transitions.png, fig_seq_passthrough.png

Usage:  python sequence_analysis.py   (after backfit_sequences.py)

Paper: Results and Supplementary Results (the Infant map is not a hub or
transition state; GFP position of the maps).
"""

import glob
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from config import OUTPUT_ROOT, ROSTER_PATH, TOTAL_CORES

SEQ_DIR = os.path.join(OUTPUT_ROOT, "backfit", "7map", "sequences")
OUT = os.path.join(OUTPUT_ROOT, "backfit", "7map", "sequence_analysis")
ROSTER = ROSTER_PATH
NAMES = ["S1", "S2", "S3", "S4", "S5", "Infant", "M7"]
K = 7
AGES, CONDS = ["5m", "10m", "3y"], ["nonsocial", "social"]
MAX_GAP_MS = 28                                     # -> 7 samples at 256 Hz (= minimum segment)
PEAK_DIST = 3            # samples, as for the Stage 1 GFP peaks
N_BOOT = 1000
SEED = 20261002
CLASS_COL = {"S1": "#3B6FB6", "S2": "#2A9D8F", "S3": "#7FB8DA", "S4": "#9B72B0",
             "S5": "#E9A23B", "Infant": "#D1495B", "M7": "#8A8A8A"}
AGE_COL = {"5m": "#3B0F70", "10m": "#2A9D8F", "3y": "#D4A017"}
pd.set_option("display.width", 220); pd.set_option("display.max_columns", None)


# ---------------------------------------------------------------------------
# Per recording
# ---------------------------------------------------------------------------
def chains_from_run(lab, max_gap):
    """List of chains; each chain = list of (label, start, end) segments within one run."""
    change = np.flatnonzero(np.diff(lab)) + 1
    bounds = np.r_[0, change, len(lab)]
    segs = [(int(lab[s]), s, e) for s, e in zip(bounds[:-1], bounds[1:])]
    chains, cur = [], []
    i = 0
    while i < len(segs):
        l, s, e = segs[i]
        if l >= 0:
            if cur and cur[-1][0] == l:                      # same map across a bridged gap
                cur[-1] = (l, cur[-1][1], e)
            else:
                cur.append((l, s, e))
        else:
            gap = e - s
            if gap > max_gap and cur:                        # long gap: chain ends
                chains.append(cur); cur = []
        i += 1
    if cur:
        chains.append(cur)
    return chains


def summarise(chains, lab, gfp, peaks, troughs):
    """Counts and expectations for one set of chains (a recording or a half)."""
    seq_labels = [np.array([c[0] for c in ch]) for ch in chains]
    allsegs = np.concatenate(seq_labels) if seq_labels else np.array([], int)
    n = np.bincount(allsegs, minlength=K).astype(float)
    N = n.sum()
    obs = np.zeros((K, K)); out = np.zeros(K)
    pt_obs, pt_exp, trip_n = np.zeros(K), np.zeros(K), np.zeros(K)
    for c in seq_labels:
        if len(c) > 1:
            np.add.at(obs, (c[:-1], c[1:]), 1)
            np.add.at(out, c[:-1], 1)
        if len(c) > 2:
            a, k, b = c[:-2], c[1:-1], c[2:]
            np.add.at(trip_n, k, 1)
            np.add.at(pt_obs, k, (a != b).astype(float))
            with np.errstate(divide="ignore", invalid="ignore"):
                np.add.at(pt_exp, k, 1 - n[a] / (N - n[k]))
    exp = np.zeros((K, K))
    with np.errstate(divide="ignore", invalid="ignore"):
        for i in range(K):
            if N - n[i] > 0:
                exp[i] = out[i] * n / (N - n[i])
            exp[i, i] = 0
    res = {"obs": obs, "exp": np.nan_to_num(exp), "pt_obs": pt_obs, "pt_exp": pt_exp, "trip_n": trip_n, "n_seg": n}
    if lab is not None:
        labelled = lab >= 0
        cov = np.bincount(lab[labelled], minlength=K) / max(labelled.sum(), 1)
        pk = lab[peaks]; pk = pk[pk >= 0]
        tr = lab[troughs]; tr = tr[tr >= 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            res["peak_ratio"] = (np.bincount(pk, minlength=K) / max(len(pk), 1)) / cov
            res["trough_ratio"] = (np.bincount(tr, minlength=K) / max(len(tr), 1)) / cov
    return res


# ---------------------------------------------------------------------------
# Exact null: constrained shuffles
# ---------------------------------------------------------------------------
N_SHUFFLE = 100


def shuffle_no_repeats(c, rng, tries=50):
    """Random order of the same segment labels with no two identical neighbours (best effort)."""
    p = rng.permutation(c)
    for i in range(1, len(p)):
        if p[i] == p[i - 1]:
            for _ in range(tries):
                j = rng.integers(len(p))
                if j in (i - 1, i):
                    continue
                ok_i = p[j] != p[i - 1] and (i + 1 >= len(p) or p[j] != p[i + 1])
                ok_j = (j == 0 or p[j - 1] != p[i]) and (j + 1 >= len(p) or p[j + 1] != p[i])
                if ok_i and ok_j:
                    p[i], p[j] = p[j], p[i]
                    break
    return p


def passthrough_counts(chains):
    pt, tn = np.zeros(K), np.zeros(K)
    for c in chains:
        if len(c) > 2:
            a, k, b = c[:-2], c[1:-1], c[2:]
            valid = (a != k) & (b != k)
            np.add.at(tn, k[valid], 1)
            np.add.at(pt, k[valid], (a[valid] != b[valid]).astype(float))
    return pt, tn


def process(path):
    z = np.load(path)
    lab, gfp, starts = z["labels"].astype(int), z["gfp"].astype(float), list(z["run_starts"]) + [len(z["labels"])]
    sfreq = float(z["sfreq"])
    max_gap = int(round(MAX_GAP_MS / 1000 * sfreq))
    pct = (np.argsort(np.argsort(gfp)) + 0.5) / len(gfp) * 100
    chains, peaks, troughs, run_of_chain = [], [], [], []
    for r, (s, e) in enumerate(zip(starts[:-1], starts[1:])):
        ch = chains_from_run(lab[s:e], max_gap)
        chains += [[(l, a + s, b + s) for l, a, b in c] for c in ch]
        run_of_chain += [r] * len(ch)
        g = gfp[s:e]
        peaks.append(find_peaks(g, distance=PEAK_DIST)[0] + s)
        troughs.append(find_peaks(-g, distance=PEAK_DIST)[0] + s)
    peaks, troughs = np.concatenate(peaks), np.concatenate(troughs)
    full = summarise(chains, lab, gfp, peaks, troughs)
    full["gfp_pct"] = np.array([np.median(pct[lab == k]) if np.any(lab == k) else np.nan for k in range(K)])
    full["seg_dur_ms"] = np.array([np.mean([(e - s) / sfreq * 1000 for c in chains for (l, s, e) in c if l == k])
                                   if full["n_seg"][k] else np.nan for k in range(K)])
    # exact null: constrained shuffles of each chain (same segments, random order, no repeats)
    rng = np.random.default_rng(abs(hash(os.path.basename(path))) % (2**32))
    seqs = [np.array([x[0] for x in c]) for c in chains]
    sh_pt, sh_tn = np.zeros(K), np.zeros(K)
    for _ in range(N_SHUFFLE):
        a_, b_ = passthrough_counts([shuffle_no_repeats(c, rng) for c in seqs])
        sh_pt += a_; sh_tn += b_
    with np.errstate(divide="ignore", invalid="ignore"):
        full["pt_exp_shuffle"] = np.nan_to_num(sh_pt / sh_tn) * full["trip_n"]
    key = os.path.basename(path)[:-4]
    tp_cond, pid = key.split("__", 1)        # participant IDs can contain "__"
    tp, cond = tp_cond.split("_", 1)
    return {"key": key, "participant_id": pid, "timepoint": tp, "condition": cond,
            "n_chains": len(chains), "full": full}


# ---------------------------------------------------------------------------
# Group level
# ---------------------------------------------------------------------------
def main():
    os.makedirs(OUT, exist_ok=True)
    files = sorted(glob.glob(os.path.join(SEQ_DIR, "*.npz")))
    files = [f for f in files if ".tmp" not in f]
    if not files:
        raise SystemExit(f"No sequence files in {SEQ_DIR}; run backfit_sequences.py first.")
    print(f"Sequence files: {len(files)}")
    with ProcessPoolExecutor(max_workers=max(1, TOTAL_CORES)) as ex:
        R = list(ex.map(process, files, chunksize=20))

    roster = pd.read_csv(ROSTER, dtype=str)
    base = dict(zip(roster.participant_id.str.strip(), roster.base_id.str.strip()))

    # ---- per-recording table ----------------------------------------------
    rows = []
    for r in R:
        f = r["full"]
        row = {"participant_id": r["participant_id"], "base_id": base.get(r["participant_id"], r["participant_id"]),
               "timepoint": r["timepoint"], "condition": r["condition"], "n_chains": r["n_chains"],
               "n_transitions": f["obs"].sum()}
        for k, n in enumerate(NAMES):
            row.update({f"{n}_n_seg": f["n_seg"][k], f"{n}_seg_dur_ms": f["seg_dur_ms"][k], f"{n}_gfp_pct": f["gfp_pct"][k],
                        f"{n}_peak_ratio": f["peak_ratio"][k], f"{n}_trough_ratio": f["trough_ratio"][k],
                        f"{n}_trip_n": f["trip_n"][k], f"{n}_pt_obs": f["pt_obs"][k],
                        f"{n}_pt_exp_analytic": f["pt_exp"][k], f"{n}_pt_exp": f["pt_exp_shuffle"][k],
                        f"{n}_in_obs": f["obs"][:, k].sum(), f"{n}_in_exp": f["exp"][:, k].sum()})
        rows.append(row)
    d = pd.DataFrame(rows)
    for n in NAMES:
        d[f"{n}_pt_excess"] = (d[f"{n}_pt_obs"] - d[f"{n}_pt_exp"]) / d[f"{n}_trip_n"]
    d.to_csv(os.path.join(OUT, "sequence_measures.csv"), index=False)
    obs = np.stack([r["full"]["obs"] for r in R]); exp = np.stack([r["full"]["exp"] for r in R])
    np.savez_compressed(os.path.join(OUT, "transition_counts.npz"), obs=obs, exp=exp,
                        key=np.array([r["key"] for r in R]), classes=np.array(NAMES))
    print(f"Recordings: {len(d)}; median transitions per recording {d.n_transitions.median():.0f}; "
          f"median chains {d.n_chains.median():.0f}")


    # ---- Null check: analytic expectation vs exact constrained shuffles ----
    nc = pd.DataFrame({"class": NAMES,
                       "observed_share": [d[f"{n}_pt_obs"].sum() / d[f"{n}_trip_n"].sum() for n in NAMES],
                       "shuffle_null_share": [d[f"{n}_pt_exp"].sum() / d[f"{n}_trip_n"].sum() for n in NAMES],
                       "analytic_null_share": [d[f"{n}_pt_exp_analytic"].sum() / d[f"{n}_trip_n"].sum() for n in NAMES]})
    nc.to_csv(os.path.join(OUT, "null_check.csv"), index=False)
    print(f"\n0. Pass-through null: {N_SHUFFLE} constrained shuffles per recording (used below) vs the analytic formula")
    print(nc.round(4).to_string(index=False))

    rng = np.random.default_rng(SEED)
    tp = d.timepoint.values

    # ---- 1. GFP position ---------------------------------------------------
    g = d.groupby("timepoint")[[f"{n}_{m}" for m in ("gfp_pct", "peak_ratio", "trough_ratio") for n in NAMES]].median().reindex(AGES)
    gfp_tab = pd.concat({m: g[[f"{n}_{m}" for n in NAMES]].set_axis(NAMES, axis=1) for m in ("gfp_pct", "peak_ratio", "trough_ratio")})
    gfp_tab.round(3).to_csv(os.path.join(OUT, "gfp_by_visit.csv"))
    print("\n1. GFP position (medians across recordings; gfp_pct 50 = typical; ratios 1 = as expected from coverage)")
    print(gfp_tab.round(2).to_string())

    # ---- 2. Excess transitions, pooled by visit, bootstrap over children ----
    print("\n2. Excess transitions: log2(observed / expected), pooled by visit (95% CI excludes 0 marked *)")
    trans_rows = []
    child = d.base_id.values
    for a in AGES:
        idx = np.flatnonzero(tp == a)
        kids = pd.unique(child[idx])
        by_kid = {c: idx[child[idx] == c] for c in kids}
        O, E = obs[idx].sum(0), exp[idx].sum(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            L = np.log2(O / E)
        boots = np.empty((N_BOOT, K, K))
        for bi in range(N_BOOT):
            pick = np.concatenate([by_kid[c] for c in rng.choice(kids, len(kids))])
            with np.errstate(divide="ignore", invalid="ignore"):
                boots[bi] = np.log2(obs[pick].sum(0) / exp[pick].sum(0))
        with warnings.catch_warnings():                      # diagonal is all-NaN by design
            warnings.simplefilter("ignore", RuntimeWarning)
            lo, hi = np.nanpercentile(boots, 2.5, 0), np.nanpercentile(boots, 97.5, 0)
        for i in range(K):
            for j in range(K):
                if i != j:
                    trans_rows.append({"timepoint": a, "from": NAMES[i], "to": NAMES[j], "log2_ratio": L[i, j],
                                       "l95": lo[i, j], "u95": hi[i, j], "observed": O[i, j], "expected": E[i, j]})
        M = pd.DataFrame(L, index=NAMES, columns=NAMES).round(2).astype(str)
        for i in range(K):
            for j in range(K):
                M.iloc[i, j] = "" if i == j else f"{L[i, j]:+.2f}{'*' if lo[i, j] > 0 or hi[i, j] < 0 else ''}"
        print(f"\n  {a} (rows = from, columns = to)\n" + M.to_string())
    tr = pd.DataFrame(trans_rows)
    tr.to_csv(os.path.join(OUT, "excess_transitions_by_visit.csv"), index=False)

    # ---- 3. Pass-through and 4. routing share, bootstrap over children -----
    pt_rows, bt_rows = [], []
    for a in AGES:
        idx = np.flatnonzero(tp == a)
        sub = d.iloc[idx]
        kids = pd.unique(sub.base_id)
        grp = sub.groupby("base_id")
        sums = grp[[f"{n}_{m}" for n in NAMES for m in ("pt_obs", "pt_exp", "trip_n")]].sum()
        bpt = np.empty((N_BOOT, K)); bbt = np.empty((N_BOOT, K))
        for bi in range(N_BOOT):
            pick = rng.choice(kids, len(kids))
            s = sums.loc[pick].sum()
            bpt[bi] = [(s[f"{n}_pt_obs"] - s[f"{n}_pt_exp"]) / s[f"{n}_trip_n"] for n in NAMES]
            po = np.array([s[f"{n}_pt_obs"] for n in NAMES]); pe = np.array([s[f"{n}_pt_exp"] for n in NAMES])
            bbt[bi] = po / po.sum() - pe / pe.sum()
        s = sums.sum()
        pt = np.array([(s[f"{n}_pt_obs"] - s[f"{n}_pt_exp"]) / s[f"{n}_trip_n"] for n in NAMES])
        share_obs = np.array([s[f"{n}_pt_obs"] / s[f"{n}_trip_n"] for n in NAMES])
        share_exp = np.array([s[f"{n}_pt_exp"] / s[f"{n}_trip_n"] for n in NAMES])
        po = np.array([s[f"{n}_pt_obs"] for n in NAMES]); pe = np.array([s[f"{n}_pt_exp"] for n in NAMES])
        bo, be = po / po.sum(), pe / pe.sum()
        for k, n in enumerate(NAMES):
            pt_rows.append({"timepoint": a, "class": n, "passthrough_obs": share_obs[k], "passthrough_exp": share_exp[k],
                            "excess": pt[k], "l95": np.percentile(bpt[:, k], 2.5), "u95": np.percentile(bpt[:, k], 97.5)})
            bt_rows.append({"timepoint": a, "class": n, "routing_share_obs": bo[k], "routing_share_exp": be[k],
                            "excess": bo[k] - be[k], "l95": np.percentile(bbt[:, k], 2.5), "u95": np.percentile(bbt[:, k], 97.5)})
    pt_df, bt_df = pd.DataFrame(pt_rows), pd.DataFrame(bt_rows)
    pt_df.to_csv(os.path.join(OUT, "passthrough_by_visit.csv"), index=False)
    bt_df.to_csv(os.path.join(OUT, "routing_share_by_visit.csv"), index=False)
    print("\n3. Pass-through: share of a map's segments that connect two DIFFERENT maps, observed vs expected")
    print("   (excess > 0 = the map links other maps more than chance; CI over children)")
    print(pt_df.round(3).to_string(index=False))
    print("\n4. Routing share: of all segments that connect two different maps, the share carried by each map, observed - expected")
    print(bt_df.round(3).to_string(index=False))

    # ---- Figures ------------------------------------------------------------
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, m, lab_, ref in zip(axes, ("gfp_pct", "peak_ratio", "trough_ratio"),
                                ("Median GFP percentile of the map's samples", "GFP peaks on the map / coverage",
                                 "GFP troughs on the map / coverage"), (50, 1, 1)):
        x = np.arange(K)
        for j, a in enumerate(AGES):
            v = gfp_tab.loc[(m, a)].values
            ax.bar(x + (j - 1) * 0.26, v - ref, 0.26, bottom=ref, color=AGE_COL[a], label=a)
        ax.axhline(ref, color="grey", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels(NAMES, rotation=30)
        for t, n in zip(ax.get_xticklabels(), NAMES):
            t.set_color(CLASS_COL[n])
        ax.set_title(lab_, fontsize=9.5, fontweight="bold", loc="left")
    axes[0].legend(frameon=False)
    fig.suptitle("Where each map sits in the field-strength (GFP) cycle", fontweight="bold", x=0.01, ha="left")
    fig.savefig(os.path.join(OUT, "fig_seq_gfp.png"), dpi=250, bbox_inches="tight"); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    for ax, a in zip(axes, AGES):
        t = tr[tr.timepoint == a]
        M = np.full((K, K), np.nan); S = np.zeros((K, K), bool)
        for _, r in t.iterrows():
            i, j = NAMES.index(r["from"]), NAMES.index(r["to"])
            M[i, j] = r.log2_ratio; S[i, j] = r.l95 > 0 or r.u95 < 0
        im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
        for i in range(K):
            for j in range(K):
                if i != j and np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=7.5,
                            fontweight="bold" if S[i, j] else "normal", color="black" if abs(M[i, j]) < 0.6 else "white")
        ax.set_xticks(range(K)); ax.set_xticklabels(NAMES, rotation=40); ax.set_yticks(range(K)); ax.set_yticklabels(NAMES)
        ax.set_title(a, fontweight="bold"); ax.set_xlabel("to")
    axes[0].set_ylabel("from")
    fig.colorbar(im, ax=axes, shrink=0.75, label="log2(observed / expected)")
    fig.suptitle("Transitions beyond what map frequencies predict (bold = 95% CI excludes 0)", fontweight="bold", x=0.01, ha="left")
    fig.savefig(os.path.join(OUT, "fig_seq_transitions.png"), dpi=250, bbox_inches="tight"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, df, title in zip(axes, (pt_df, bt_df), ("A  Pass-through excess", "B  Routing share excess")):
        for j, a in enumerate(AGES):
            s = df[df.timepoint == a]
            x = np.arange(K) + (j - 1) * 0.22
            ax.errorbar(x, s.excess, yerr=[s.excess - s.l95, s.u95 - s.excess], fmt="o", color=AGE_COL[a], label=a, ms=5, capsize=0, lw=1.4)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xticks(range(K)); ax.set_xticklabels(NAMES)
        for t, n in zip(ax.get_xticklabels(), NAMES):
            t.set_color(CLASS_COL[n])
        ax.set_title(title, fontsize=9.5, fontweight="bold", loc="left")
    axes[0].legend(frameon=False)
    fig.suptitle("Does any map act as a hub between the others?", fontweight="bold", x=0.01, ha="left")
    fig.savefig(os.path.join(OUT, "fig_seq_passthrough.png"), dpi=250, bbox_inches="tight"); plt.close(fig)
    print(f"\nTables and figures: {OUT}")


if __name__ == "__main__":
    main()
