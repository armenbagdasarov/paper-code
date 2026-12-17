"""
temporal_clustering_power.py
============================
Is the within-run microstate clustering excess (temporal_clustering.py)
just fluctuations in oscillatory POWER (theta/alpha bursts), or does the
spatial organisation change beyond what power changes explain?

Logic. Phase-randomised surrogates have a stationary spectrum within each run:
no power bursts. Real EEG has bursts. If microstate clustering is only bursts,
then in the real data window-to-window changes in map coverage should be
predictable from window-to-window changes in band power, and once that
power-predictable part is removed the real-vs-surrogate excess should vanish.

Per recording, real and its surrogate (regenerated with the same seed),
for windows W = 1, 2, 4 s inside each continuous run (same windows and
validity rule as temporal_clustering.py):
  coverage   share of the window's labelled samples in each of the 7 maps
             (labels from the saved sequences)
  power      log band power summed over channels (GFP-type power; no spatial
             information) in 5 bands: 1-3, 3-6, 6-9, 9-13, 13-20 Hz
             (Hann-tapered FFT of the spatially filtered, median-GFP normalised
             EEG, i.e. exactly the data the backfit labelled)
  Both centred within each run. For each map, coverage deviations are
  regressed on the 5 power deviations (pooled over runs):
    var_raw    SS / (n - n_runs)               (as in the clustering script)
    var_resid  SSE / (n - n_runs - 5)          (degrees of freedom corrected)
    r2         share of coverage variation explained by power
Recording summary: coverage-weighted mean over maps.
  excess_before = log(var_raw real / var_raw surrogate)   (the excess reported by temporal_clustering.py)
  excess_after  = log(var_resid real / var_resid surrogate)
  explained     = 1 - median(excess_after) / median(excess_before)
Also: how bursty the real power is (variance of windowed log band power,
real / surrogate) and how much coverage variation power explains in each.

Reading it:
  excess_after ~ 0 (explained ~ 100%): the clustering is power bursts; when
    rhythms wax and wane, the maps they project onto do too.
  excess_after clearly > 0: the spatial organisation changes over seconds
    beyond what band power changes explain (which regions/patterns dominate,
    not just how strong the rhythms are).
Caveat: power is summarised as 5 band totals; topography-specific power
changes count as "beyond power" here.

Checks before the analysis (printed):
  - real: the regenerated EEG matches the saved sequences (sample counts, run
    starts, and GFP correlation with the GFP saved in the real sequence files)
  - surrogate: for the first VERIFY_N recordings the regenerated surrogate is
    backfit again and its labels compared with the saved surrogate labels
    (should be identical)

Usage: (reloads the EEG of every recording; time roughly
that of the original backfit without the smoothing step):
  python temporal_clustering_power.py
  python temporal_clustering_power.py summarise
Output: OUTPUT_ROOT/backfit/7map_surrogate/clustering/power/
"""

import os
import sys

ARGS = sys.argv[1:]
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import hashlib
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import mne

import surrogates as s4     # phase_randomise, key_of (also imports the backfit module)
bf = s4.bf
from microstate_utils import apply_spatial_filter_fixed
from config import OUTPUT_ROOT

REAL_SEQ = os.path.join(OUTPUT_ROOT, "backfit", "7map", "sequences")
SUR_SEQ = os.path.join(OUTPUT_ROOT, "backfit", "7map_surrogate", "sequences")
OUT = os.path.join(OUTPUT_ROOT, "backfit", "7map_surrogate", "clustering", "power")
NAMES = ["S1", "S2", "S3", "S4", "S5", "Infant", "M7"]
K = 7
AGES, CONDS = ["5m", "10m", "3y"], ["nonsocial", "social"]
WINDOWS_S = [1, 2, 4]
BANDS = [(1, 3), (3, 6), (6, 9), (9, 13), (13, 20)]
MIN_LABELLED = 0.5
VERIFY_N = 5
N_BOOT = 2000
SEED = 20261017
pd.set_option("display.width", 220); pd.set_option("display.max_columns", None)


# ---------------------------------------------------------------------------
# Window-level computation (pure numpy; tested separately)
# ---------------------------------------------------------------------------
def band_logpower(x, sfreq):
    """x: (n_channels, n_samples) one window -> log band power summed over channels, per band."""
    n = x.shape[1]
    taper = np.hanning(n)
    F = np.fft.rfft((x - x.mean(1, keepdims=True)) * taper, axis=1)
    p = (np.abs(F) ** 2).sum(0)
    f = np.fft.rfftfreq(n, 1 / sfreq)
    return np.log(np.array([p[(f >= lo) & (f < hi)].sum() for lo, hi in BANDS]) + 1e-20)


def window_table(lab, data, run_starts, sfreq, W):
    """Rows = valid windows: run id, 7 coverages, 5 log band powers."""
    n_w = int(round(W * sfreq))
    bounds = list(run_starts) + [len(lab)]
    run_id, cov, pw = [], [], []
    for r, (s, e) in enumerate(zip(bounds[:-1], bounds[1:])):
        for i in range((e - s) // n_w):
            a, b = s + i * n_w, s + (i + 1) * n_w
            x = lab[a:b]
            nl = (x >= 0).sum()
            if nl < MIN_LABELLED * n_w:
                continue
            run_id.append(r)
            cov.append(np.bincount(x[x >= 0], minlength=K) / nl)
            pw.append(band_logpower(data[:, a:b], sfreq))
    if not run_id:
        return None
    return np.array(run_id), np.array(cov), np.array(pw)


def coverage_vs_power(run_id, cov, pw):
    """Centre within run; regress each map's coverage deviations on power deviations."""
    keep = np.isin(run_id, [r for r in np.unique(run_id) if (run_id == r).sum() >= 2])
    run_id, cov, pw = run_id[keep], cov[keep], pw[keep]
    if len(run_id) < 12:
        return None
    C, P = cov.copy(), pw.copy()
    for r in np.unique(run_id):
        m = run_id == r
        C[m] -= C[m].mean(0); P[m] -= P[m].mean(0)
    n, n_runs, p = len(C), len(np.unique(run_id)), P.shape[1]
    if n - n_runs - p < 5:
        return None
    beta, *_ = np.linalg.lstsq(P, C, rcond=None)
    R = C - P @ beta
    ss, sse = (C ** 2).sum(0), (R ** 2).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r2 = 1 - sse / ss
    return {"var_raw": ss / (n - n_runs), "var_resid": sse / (n - n_runs - p), "r2": r2,
            "cov": cov.mean(0), "n": n, "pow_var": (P ** 2).sum(0) / (n - n_runs)}


# ---------------------------------------------------------------------------
# Per recording
# ---------------------------------------------------------------------------
def regenerate(t, adjacency):
    """Real and surrogate EEG exactly as the backfits saw them: per-run (n_ch, n) arrays, median-GFP normalised."""
    key = s4.key_of(t)
    ep = mne.io.read_epochs_eeglab(t["set_path"], verbose="ERROR"); ep.pick("eeg")
    if len(t["orig_indices"]) != len(ep):
        raise ValueError("continuity length mismatch")
    X = ep.get_data()
    runs = bf.find_continuous_runs(t["orig_indices"], t["seg_numbers"])
    rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:12], 16))
    Sx = np.empty_like(X)
    for a, b in runs:
        n_ep, n_ch, n_t = X[a:b].shape
        run = X[a:b].transpose(1, 0, 2).reshape(n_ch, n_ep * n_t)
        Sx[a:b] = s4.phase_randomise(run, rng).reshape(n_ch, n_ep, n_t).transpose(1, 0, 2)
    out = {}
    for src, arr in (("real", X), ("sur", Sx)):
        e = mne.EpochsArray(arr.copy(), ep.info, verbose="ERROR")
        apply_spatial_filter_fixed(e, adjacency=adjacency, n_jobs=1)
        norm, _ = bf.normalize_by_median_gfp(e)
        out[src] = [bf.build_raw_from_run(norm, a, b).get_data() for a, b in runs]
    return out, runs, ep.info["sfreq"]


def process(t, adjacency):
    key = s4.key_of(t)
    try:
        zr, zs = np.load(os.path.join(REAL_SEQ, f"{key}.npz")), np.load(os.path.join(SUR_SEQ, f"{key}.npz"))
        eeg, runs, sf = regenerate(t, adjacency)
        lens = [d.shape[1] for d in eeg["real"]]
        starts = np.r_[0, np.cumsum(lens)[:-1]]
        for z in (zr, zs):
            if len(z["labels"]) != sum(lens) or not np.array_equal(z["run_starts"], starts):
                return [], {"key": key, "error": "sample counts / run starts differ from saved sequences"}
        real_data = np.concatenate(eeg["real"], 1)
        gfp_r = np.corrcoef(real_data.std(0), zr["gfp"])[0, 1]
        rows = []
        for W in WINDOWS_S:
            res = {}
            for src, z in (("real", zr), ("sur", zs)):
                tab = window_table(z["labels"].astype(np.int16), np.concatenate(eeg[src], 1), starts, sf, W)
                res[src] = None if tab is None else coverage_vs_power(*tab)
            if res["real"] is None or res["sur"] is None:
                continue
            base = {"key": key, "participant_id": t["participant_id"], "base_id": t["base_id"],
                    "timepoint": t["timepoint"], "condition": t["condition"], "W": W, "n_windows": res["real"]["n"]}
            for k in range(K):
                rows.append({**base, "map": NAMES[k],
                             **{f"{q}_{src}": res[src][q][k] for q in ("var_raw", "var_resid", "r2", "cov")
                                for src in ("real", "sur")}})
            for j, (lo, hi) in enumerate(BANDS):
                rows.append({**base, "map": f"power_{lo}-{hi}Hz",
                             "var_raw_real": res["real"]["pow_var"][j], "var_raw_sur": res["sur"]["pow_var"][j]})
        return rows, {"key": key, "gfp_r_real": gfp_r, "error": ""}
    except Exception as e:
        return [], {"key": key, "error": f"{e!r}"[:300], "tb": traceback.format_exc()[-800:]}


def verify_surrogate(tasks, adjacency):
    """Backfit the regenerated surrogate of a few recordings and compare with the saved labels."""
    ModK = bf.load_template()
    for t in tasks[:VERIFY_N]:
        key = s4.key_of(t)
        eeg, runs, sf = regenerate(t, adjacency)
        hw = int(round(bf.HALF_WINDOW_MS / 1000 * sf)); ms = int(round(bf.MIN_SEGMENT_MS / 1000 * sf))
        L = []
        ep = mne.io.read_epochs_eeglab(t["set_path"], verbose="ERROR"); ep.pick("eeg")
        for d in eeg["sur"]:
            raw = mne.io.RawArray(d, ep.info, verbose="ERROR")
            seg = ModK.predict(raw, factor=bf.BESAG_FACTOR, half_window_size=hw, min_segment_length=ms,
                               reject_edges=True, min_corr=bf.MIN_CORR)
            L.append(np.asarray(seg.labels))
        saved = np.load(os.path.join(SUR_SEQ, f"{key}.npz"))["labels"]
        new = np.concatenate(L)
        agree = np.mean(new == saved) if len(new) == len(saved) else np.nan
        print(f"  surrogate check {key}: label agreement with saved = {agree:.4f}", flush=True)


# ---------------------------------------------------------------------------
# Group level
# ---------------------------------------------------------------------------
def summarise(m, info):
    os.makedirs(OUT, exist_ok=True)
    print("\n=== Checks ===")
    bad = info[info.error.fillna("") != ""]
    print(f"Recordings processed: {len(info)}; problems: {len(bad)}")
    if len(bad):
        print(bad.error.value_counts().head(5))
    g = info.gfp_r_real.dropna()
    print(f"Real EEG vs saved sequences, GFP correlation: median {g.median():.5f}, min {g.min():.5f} "
          f"({'OK' if g.min() > 0.999 else 'CHECK: regenerated real EEG does not match the saved sequences'})")

    maps = m[m["map"].isin(NAMES)].copy()
    powr = m[m["map"].str.startswith("power_")].copy()
    maps = maps[(maps.var_raw_real > 0) & (maps.var_raw_sur > 0) & (maps.var_resid_real > 0) & (maps.var_resid_sur > 0)]
    maps["w"] = (maps.cov_real + maps.cov_sur) / 2

    def wavg(d, c):
        return np.average(d[c], weights=d.w)
    rec = maps.groupby(["key", "base_id", "timepoint", "condition", "W"]).apply(lambda d: pd.Series(
        {c: wavg(d, c) for c in ("var_raw_real", "var_raw_sur", "var_resid_real", "var_resid_sur", "r2_real", "r2_sur")}))
    rec = rec.reset_index()
    rec["excess_before"] = np.log(rec.var_raw_real / rec.var_raw_sur)
    rec["excess_after"] = np.log(rec.var_resid_real / rec.var_resid_sur)
    rec.to_csv(os.path.join(OUT, "power_partial_by_recording.csv"), index=False)

    rng = np.random.default_rng(SEED)
    cols = ["excess_before", "excess_after", "r2_real", "r2_sur"]
    cells = sorted(rec.groupby(["timepoint", "condition", "W"]).groups.keys(),
                   key=lambda c: (AGES.index(c[0]), c[1], c[2]))
    obs = rec.groupby(["timepoint", "condition", "W"])[cols].median().reindex(cells)
    idx = rec.groupby("base_id").indices
    kids = np.array(list(idx.keys()), dtype=object)
    B = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(kids), len(kids))
        b = rec.iloc[np.concatenate([idx[kids[i]] for i in pick])]
        B.append(b.groupby(["timepoint", "condition", "W"])[cols].median().reindex(cells).values)
    B = np.stack(B)
    lo, hi = np.nanpercentile(B, 2.5, 0), np.nanpercentile(B, 97.5, 0)
    expl = 1 - B[:, :, 1] / B[:, :, 0]
    tab = obs.copy()
    for j, c in enumerate(cols):
        tab[f"{c}_lo"], tab[f"{c}_hi"] = lo[:, j], hi[:, j]
    tab["explained_pct"] = 100 * (1 - obs.excess_after / obs.excess_before)
    tab["explained_lo"], tab["explained_hi"] = 100 * np.nanpercentile(expl, 2.5, 0), 100 * np.nanpercentile(expl, 97.5, 0)
    tab["var_ratio_before"], tab["var_ratio_after"] = np.exp(obs.excess_before), np.exp(obs.excess_after)
    tab.to_csv(os.path.join(OUT, "power_partial_by_age_condition.csv"))

    print("\n=== A. Clustering excess before vs after removing power-predictable variation ===")
    print("var_ratio = median real / surrogate variance of windowed map coverage (1 = no excess)")
    show = tab.reset_index()[["timepoint", "condition", "W", "var_ratio_before", "var_ratio_after",
                              "excess_after_lo", "excess_after_hi", "explained_pct", "explained_lo", "explained_hi"]]
    print(show.round(3).to_string(index=False))
    print("(excess_after_lo/hi: 95% CI of the log ratio after removing power; excludes 0 = excess remains)")

    print("\n=== B. How much of the window-to-window coverage variation does band power explain? (median R^2) ===")
    print(tab.reset_index()[["timepoint", "condition", "W", "r2_real", "r2_real_lo", "r2_real_hi", "r2_sur"]]
          .round(3).to_string(index=False))

    powr = powr[(powr.var_raw_real > 0) & (powr.var_raw_sur > 0)]
    powr["log_ratio"] = np.log(powr.var_raw_real / powr.var_raw_sur)
    pt = powr.groupby(["timepoint", "W", "map"]).log_ratio.median().apply(np.exp).unstack("map")
    pt = pt.reindex(columns=[f"power_{lo}-{hi}Hz" for lo, hi in BANDS])
    print("\n=== C. Burstiness of real power: variance of windowed log band power, real / surrogate (median) ===")
    print(pt.reindex(AGES, level=0).round(2))
    pt.to_csv(os.path.join(OUT, "power_burstiness.csv"))

    mm = maps[maps.W == 2].copy()
    mm["after"] = np.log(mm.var_resid_real / mm.var_resid_sur)
    mm["before"] = np.log(mm.var_raw_real / mm.var_raw_sur)
    pm = mm.groupby(["timepoint", "map"])[["before", "after", "r2_real"]].median()
    pm[["before", "after"]] = np.exp(pm[["before", "after"]])
    print("\n=== D. Per map, 2-s windows: variance ratio before / after removing power, R^2 (real) ===")
    print(pm.unstack("timepoint").reindex(NAMES).reindex(columns=AGES, level=1).round(3))
    print("\nSaved to", OUT)


def main():
    os.makedirs(OUT, exist_ok=True)
    mfile, ifile = os.path.join(OUT, "power_partial_by_recording_map.csv"), os.path.join(OUT, "power_checks.csv")
    if "summarise" in ARGS:
        summarise(pd.read_csv(mfile, dtype={"base_id": str, "participant_id": str}), pd.read_csv(ifile))
        return
    roster = pd.read_csv(bf.ROSTER_PATH, dtype=str)
    for c in roster.columns:
        roster[c] = roster[c].str.strip()
    tasks = bf.build_tasks(roster, bf.load_continuity())
    ref = sorted(tasks, key=lambda t: (f"eeg_{t['timepoint']}_{t['condition']}", os.path.basename(t["set_path"])))[0]
    adjacency = bf.compute_reference_adjacency(ref["set_path"])
    tasks = [t for t in tasks if os.path.exists(os.path.join(SUR_SEQ, f"{s4.key_of(t)}.npz"))
             and os.path.exists(os.path.join(REAL_SEQ, f"{s4.key_of(t)}.npz"))]
    print(f"Recordings with real and surrogate sequences: {len(tasks)}; {bf.N_WORKERS} workers", flush=True)
    print(f"Verifying surrogate regeneration on {VERIFY_N} recordings...", flush=True)
    verify_surrogate(tasks, adjacency)
    t0, rows, infos = time.time(), [], []
    with ProcessPoolExecutor(max_workers=bf.N_WORKERS) as ex:
        futs = [ex.submit(process, t, adjacency) for t in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            r, inf = f.result()
            rows += r; infos.append(inf)
            if inf.get("error"):
                print(f"[PROBLEM] {inf['key']}: {inf['error']}", flush=True)
            if i % 500 == 0:
                print(f"({i}/{len(tasks)}) {(time.time() - t0) / 60:.1f} min", flush=True)
    m, info = pd.DataFrame(rows), pd.DataFrame(infos)
    m.to_csv(mfile, index=False); info.to_csv(ifile, index=False)
    print(f"Done in {(time.time() - t0) / 60:.1f} min", flush=True)
    summarise(m, info)


if __name__ == "__main__":
    main()
