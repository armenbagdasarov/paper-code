"""
temporal_clustering.py
======================
Do microstates cluster in time within a continuous run more than a stationary
spectrum predicts?

The surrogates (multivariate phase randomisation) were generated
separately for each continuous run, so they keep each run's cross-spectrum,
including slow differences BETWEEN runs, but make the spectrum stationary
within a run. If infants' microstates track moment-to-moment state changes
(attention, arousal), maps should come in multi-second stretches: a map
dominates for a few seconds, then another. Stationary surrogates cannot
produce that beyond chance, so the real data would show:
  1. more variance of a map's coverage across short windows within a run
  2. more persistence: neighbouring windows more alike (lag-1 autocorrelation)

Because the surrogates reproduce mean coverage and durations (surrogates.py, surrogate_dynamics.py;
real/surrogate ratio ~1), an excess here is not explained by maps simply
lasting longer: it is clustering of segments over seconds.

Interpretation
  real ~= surrogate: within a run, the sequence is what a stationary spectrum
    predicts; microstates are a spatial readout of the (run-level) spectrum
    even on second-to-second time scales.
  real > surrogate: microstates track within-run changes over time. Phase
    randomisation also removes amplitude bursts, so this means the spectrum's
    spatial organisation changes from moment to moment (time-varying spectrum),
    not dynamics independent of the spectrum.

Measures (per recording x map x window size W, real and surrogate):
  Windows: non-overlapping W-s windows inside each continuous run (remainder
  dropped); a window is used if >= MIN_LABELLED of its samples are labelled.
  Coverage of map k in a window = share of its labelled samples that are k.
  Deviations from each run's own mean coverage (so between-run differences,
  which the surrogates keep, are removed from both).
    within_var   variance of the deviations (pooled over runs)
    lag1_r       correlation of deviations in consecutive windows of a run
                 (centring on short runs biases lag1_r downward, more so for
                 long windows; the bias is the same for real and surrogate,
                 so read the DIFFERENCE, not the raw values)
  Recording summary: coverage-weighted mean over maps.
  Contrast per recording: log(within_var real / surrogate); lag1_r real - surrogate.

Group level: median contrast by age x condition with 95% bootstrap CIs over
children (2,000 resamples of children, all ages together, so age differences
are on the same resamples), share of recordings with real > surrogate, and
per-map results.

Inputs (saved by earlier scripts, same file names in both folders):
  backfit/7map/sequences/                (backfit_sequences.py)
  backfit/7map_surrogate/sequences/      (surrogate_dynamics.py)

Usage:
  python temporal_clustering.py
  python temporal_clustering.py summarise   # stats/figures only
Output: OUTPUT_ROOT/backfit/7map_surrogate/clustering/
"""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import OUTPUT_ROOT, ROSTER_PATH, TOTAL_CORES

REAL_DIR = os.path.join(OUTPUT_ROOT, "backfit", "7map", "sequences")
SUR_DIR = os.path.join(OUTPUT_ROOT, "backfit", "7map_surrogate", "sequences")
OUT = os.path.join(OUTPUT_ROOT, "backfit", "7map_surrogate", "clustering")
ROSTER = ROSTER_PATH
NAMES = ["S1", "S2", "S3", "S4", "S5", "Infant", "M7"]
K = 7
AGES, CONDS = ["5m", "10m", "3y"], ["nonsocial", "social"]
WINDOWS_S = [1, 2, 4]
MIN_LABELLED = 0.5            # share of labelled samples a window needs
MIN_WINDOWS = 10              # windows (with a neighbour) a recording needs per W
N_BOOT = 2000
SEED = 20261015
AGE_COL = {"5m": "#3B0F70", "10m": "#2A9D8F", "3y": "#D4A017"}
pd.set_option("display.width", 220); pd.set_option("display.max_columns", None)


# ---------------------------------------------------------------------------
# Per recording
# ---------------------------------------------------------------------------
def window_stats(lab, run_starts, sfreq, W):
    """Per map: pooled within-run variance and lag-1 r of windowed coverage; plus mean coverage."""
    n_w = int(round(W * sfreq))
    bounds = list(run_starts) + [len(lab)]
    devs, pairs_a, pairs_b, covs = [], [], [], []
    for s, e in zip(bounds[:-1], bounds[1:]):
        x = lab[s:e]
        n_win = len(x) // n_w
        if n_win < 2:
            continue
        x = x[:n_win * n_w].reshape(n_win, n_w)
        labelled = (x >= 0).sum(1)
        ok = labelled >= MIN_LABELLED * n_w
        cov = np.stack([(x == k).sum(1) for k in range(K)], 1) / np.maximum(labelled, 1)[:, None]
        cov[~ok] = np.nan
        if ok.sum() < 2:
            continue
        d = cov - np.nanmean(cov[ok], 0, keepdims=True)         # deviation from this run's mean
        devs.append(d[ok]); covs.append(cov[ok])
        both = ok[:-1] & ok[1:]                                  # consecutive valid windows
        pairs_a.append(d[:-1][both]); pairs_b.append(d[1:][both])
    if not devs:
        return None
    D, A, B, C = np.vstack(devs), np.vstack(pairs_a), np.vstack(pairs_b), np.vstack(covs)
    if len(A) < MIN_WINDOWS:
        return None
    var = (D ** 2).mean(0)                                       # deviations already centred per run
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (A * B).mean(0) / np.sqrt((A ** 2).mean(0) * (B ** 2).mean(0))
    return {"var": var, "r": r, "cov": C.mean(0), "n_windows": len(D), "n_pairs": len(A)}


def process(fname):
    rows = []
    try:
        zr, zs = np.load(os.path.join(REAL_DIR, fname)), np.load(os.path.join(SUR_DIR, fname))
    except Exception as e:
        return rows, f"{fname}: {e!r}"
    key = fname[:-4]
    tp_cond, pid = key.split("__", 1)
    tp, cond = tp_cond.split("_", 1)
    sf = float(zr["sfreq"])
    if not np.array_equal(zr["run_starts"], zs["run_starts"]) or len(zr["labels"]) != len(zs["labels"]):
        return rows, f"{fname}: real and surrogate runs differ"
    for W in WINDOWS_S:
        res = {}
        for src, z in (("real", zr), ("sur", zs)):
            res[src] = window_stats(z["labels"].astype(np.int16), z["run_starts"], sf, W)
        if res["real"] is None or res["sur"] is None:
            continue
        for k in range(K):
            rows.append({"key": key, "participant_id": pid, "timepoint": tp, "condition": cond, "W": W,
                         "map": NAMES[k], "n_windows": res["real"]["n_windows"],
                         "cov_real": res["real"]["cov"][k], "cov_sur": res["sur"]["cov"][k],
                         "var_real": res["real"]["var"][k], "var_sur": res["sur"]["var"][k],
                         "r_real": res["real"]["r"][k], "r_sur": res["sur"]["r"][k]})
    return rows, None


# ---------------------------------------------------------------------------
# Group level
# ---------------------------------------------------------------------------
def recording_summary(m):
    """Coverage-weighted mean over maps per recording x W; contrasts real vs surrogate."""
    m = m.copy()
    m["w"] = (m.cov_real + m.cov_sur) / 2
    m = m[(m.var_real > 0) & (m.var_sur > 0)]
    g = m.groupby(["key", "child", "timepoint", "condition", "W"])
    wmean = lambda col: g.apply(lambda d: np.average(d[col], weights=d.w) if d[col].notna().all()
                                else np.average(d[col].dropna(), weights=d.w[d[col].notna()]))
    s = pd.DataFrame({"var_real": wmean("var_real"), "var_sur": wmean("var_sur"),
                      "r_real": wmean("r_real"), "r_sur": wmean("r_sur")}).reset_index()
    s["log_var_ratio"] = np.log(s.var_real / s.var_sur)
    s["r_diff"] = s.r_real - s.r_sur
    return s


def boot_cells(s, cols, by, rng):
    """Median of each column per cell (by), with child-cluster bootstrap CIs; all cells on the same resamples."""
    cells = list(s.groupby(by).groups.keys())
    obs = s.groupby(by)[cols].median()
    children = s.child.unique()
    idx_by_child = s.groupby("child").indices
    boots = []
    for _ in range(N_BOOT):
        pick = rng.choice(children, len(children), replace=True)
        b = s.iloc[np.concatenate([idx_by_child[c] for c in pick])]
        boots.append(b.groupby(by)[cols].median().reindex(cells))
    B = np.stack([b.values for b in boots])                     # boot x cell x col
    lo, hi = np.nanpercentile(B, 2.5, 0), np.nanpercentile(B, 97.5, 0)
    out = obs.reindex(cells).copy()
    for j, c in enumerate(cols):
        out[f"{c}_lo"], out[f"{c}_hi"] = lo[:, j], hi[:, j]
    return out, B, cells


def summarise(m):
    os.makedirs(OUT, exist_ok=True)
    roster = pd.read_csv(ROSTER, dtype=str)
    roster["participant_id"] = roster.participant_id.str.strip()
    child = roster.drop_duplicates("participant_id").set_index("participant_id").base_id
    m["child"] = m.participant_id.map(child)
    if m.child.isna().any():
        print(f"WARNING: {m.child.isna().sum()} rows not in roster (dropped)")
    m = m[m.child.notna()]
    rng = np.random.default_rng(SEED)

    print("Recordings per age x condition x window:")
    print(m.drop_duplicates(["key", "W"]).groupby(["timepoint", "condition", "W"]).size().unstack("W"))
    print("\nCheck: mean coverage real vs surrogate (should match closely, as in surrogates.py):")
    print(m.groupby(["timepoint", "map"])[["cov_real", "cov_sur"]].median().unstack("timepoint").round(3))

    s = recording_summary(m)
    s.to_csv(os.path.join(OUT, "clustering_by_recording.csv"), index=False)
    cols = ["log_var_ratio", "r_diff", "r_real", "r_sur"]
    tab, B, cells = boot_cells(s, cols, ["timepoint", "condition", "W"], rng)
    share = s.groupby(["timepoint", "condition", "W"]).apply(
        lambda d: pd.Series({"pct_var_real_gt_sur": 100 * (d.log_var_ratio > 0).mean(),
                             "pct_r_real_gt_sur": 100 * (d.r_diff > 0).mean(), "n": len(d)}))
    tab = tab.join(share)
    tab["var_ratio"] = np.exp(tab.log_var_ratio)
    tab["var_ratio_lo"], tab["var_ratio_hi"] = np.exp(tab.log_var_ratio_lo), np.exp(tab.log_var_ratio_hi)
    tab.to_csv(os.path.join(OUT, "clustering_by_age_condition.csv"))

    print("\n=== A. Within-run clustering, all maps (coverage-weighted), real vs surrogate ===")
    print("var_ratio = median real/surrogate variance of windowed coverage (1 = as a stationary spectrum predicts)")
    print("r_diff    = median real - surrogate lag-1 autocorrelation of windowed coverage")
    show = tab.reset_index()[["timepoint", "condition", "W", "n", "var_ratio", "var_ratio_lo", "var_ratio_hi",
                              "pct_var_real_gt_sur", "r_real", "r_sur", "r_diff", "r_diff_lo", "r_diff_hi",
                              "pct_r_real_gt_sur"]]
    show["timepoint"] = pd.Categorical(show.timepoint, AGES)
    print(show.sort_values(["timepoint", "condition", "W"]).round(3).to_string(index=False))

    # age differences and condition differences on the same bootstrap resamples
    ci = lambda v: (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5))
    rows = []
    cidx = {c: i for i, c in enumerate(cells)}
    for W in WINDOWS_S:
        for j, col in enumerate(["log_var_ratio", "r_diff"]):
            for cond in CONDS:
                for a, b in (("5m", "10m"), ("10m", "3y"), ("5m", "3y")):
                    if (a, cond, W) in cidx and (b, cond, W) in cidx:
                        d = B[:, cidx[(b, cond, W)], j] - B[:, cidx[(a, cond, W)], j]
                        o = tab.loc[(b, cond, W), col] - tab.loc[(a, cond, W), col]
                        rows.append({"contrast": f"{b} - {a}", "condition": cond, "W": W, "measure": col,
                                     "estimate": o, "lo": ci(d)[0], "hi": ci(d)[1]})
            for tp in AGES:
                if (tp, "social", W) in cidx and (tp, "nonsocial", W) in cidx:
                    d = B[:, cidx[(tp, "social", W)], j] - B[:, cidx[(tp, "nonsocial", W)], j]
                    o = tab.loc[(tp, "social", W), col] - tab.loc[(tp, "nonsocial", W), col]
                    rows.append({"contrast": f"social - nonsocial at {tp}", "condition": "-", "W": W,
                                 "measure": col, "estimate": o, "lo": ci(d)[0], "hi": ci(d)[1]})
    eff = pd.DataFrame(rows)
    eff["excludes_0"] = (eff.lo > 0) | (eff.hi < 0)
    eff.to_csv(os.path.join(OUT, "clustering_effects.csv"), index=False)
    print("\n=== B. Age and condition differences in the real-vs-surrogate contrast (95% bootstrap CI) ===")
    print(eff.round(3).to_string(index=False))

    # per map (W = 2 s)
    mm = m[(m.W == 2) & (m.var_real > 0) & (m.var_sur > 0)].copy()
    mm["log_var_ratio"] = np.log(mm.var_real / mm.var_sur)
    mm["r_diff"] = mm.r_real - mm.r_sur
    pm = mm.groupby(["timepoint", "map"]).agg(var_ratio=("log_var_ratio", lambda v: np.exp(np.median(v))),
                                              pct_real_gt_sur=("log_var_ratio", lambda v: 100 * (v > 0).mean()),
                                              r_diff=("r_diff", "median")).round(3)
    pm.to_csv(os.path.join(OUT, "clustering_by_map_W2.csv"))
    print("\n=== C. Per map, 2-s windows (both conditions) ===")
    print(pm.unstack("timepoint").reindex(NAMES).reindex(columns=AGES, level=1))
    plot(tab.reset_index(), pm.reset_index())
    print("\nSaved to", OUT)


def plot(tab, pm):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, col, lab in ((axes[0], "var_ratio", "variance ratio real / surrogate"),
                         (axes[1], "r_diff", "lag-1 r: real - surrogate")):
        for tp in AGES:
            for cond, ls in (("nonsocial", "-"), ("social", "--")):
                d = tab[(tab.timepoint == tp) & (tab.condition == cond)].sort_values("W")
                if len(d):
                    ax.errorbar(d.W * (1 + 0.04 * (AGES.index(tp) - 1)), d[col],
                                yerr=[d[col] - d[f"{col}_lo"], d[f"{col}_hi"] - d[col]],
                                color=AGE_COL[tp], ls=ls, marker="o", capsize=2, label=f"{tp} {cond}")
        ax.axhline(1 if col == "var_ratio" else 0, color="0.5", lw=0.8)
        ax.set_xscale("log"); ax.set_xticks(WINDOWS_S); ax.set_xticklabels(WINDOWS_S)
        ax.set_xlabel("window (s)"); ax.set_ylabel(lab)
    axes[0].legend(fontsize=7, frameon=False)
    ax = axes[2]
    for tp in AGES:
        d = pm[pm.timepoint == tp].set_index("map").reindex(NAMES)
        ax.plot(range(K), d.var_ratio, "o-", color=AGE_COL[tp], label=tp)
    ax.axhline(1, color="0.5", lw=0.8)
    ax.set_xticks(range(K)); ax.set_xticklabels(NAMES, rotation=45)
    ax.set_ylabel("variance ratio (2-s windows)"); ax.legend(fontsize=7, frameon=False)
    fig.suptitle("Within-run temporal clustering of microstates: real vs stationary-spectrum surrogates")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_clustering.png"), dpi=200)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    mfile = os.path.join(OUT, "clustering_by_recording_map.csv")
    if len(sys.argv) > 1 and sys.argv[1] == "summarise":
        summarise(pd.read_csv(mfile, dtype={"participant_id": str}))
        return
    real = {f for f in os.listdir(REAL_DIR) if f.endswith(".npz")}
    sur = {f for f in os.listdir(SUR_DIR) if f.endswith(".npz")}
    files = sorted(real & sur)
    print(f"real {len(real)}, surrogate {len(sur)}, matched {len(files)}")
    t0, rows, errs = time.time(), [], []
    with ProcessPoolExecutor(max_workers=TOTAL_CORES) as ex:
        for r, err in ex.map(process, files, chunksize=8):
            rows += r
            if err:
                errs.append(err)
    if errs:
        print(f"{len(errs)} problems; first: {errs[:3]}")
    m = pd.DataFrame(rows)
    m.to_csv(mfile, index=False)
    print(f"Done in {(time.time() - t0) / 60:.1f} min; {m.key.nunique()} recordings")
    summarise(m)


if __name__ == "__main__":
    main()
