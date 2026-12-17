"""
positive_control_simulations.py
===============================
Positive control for the surrogate test (surrogates.py, surrogate_dynamics.py).

The question
  Phase-randomised surrogates (same multichannel cross-spectrum, nothing
  else) reproduce the microstate statistics (surrogates.py,
  surrogate_dynamics.py). Would the surrogate test detect genuinely discrete
  states at all? This script answers that by simulation. If the test detects
  simulated switching, the real-data result becomes a bound: the data contain
  at most a given share of discrete switching.

Simulated recordings (one per background recording x grid cell)
  Y = sqrt(w) * SWITCH + sqrt(1 - w) * BACKGROUND + sqrt(NOISE) * WHITE
  - BACKGROUND: a real roster recording of that age, phase-randomised per
    continuous run (Gaussian, with that recording's real cross-spectrum).
    This is exactly the null hypothesis "EEG = stationary linear process".
  - SWITCH: a semi-Markov sequence of the 7 template maps. Dwell times are
    gamma distributed (shape 2) with mean DWELL ms; the next map is drawn so
    that occupancy matches the observed coverage at that age. Within a state
    the field is map_k * a(t), where a(t) is the recording's first principal
    component time course, phase-randomised (so it carries that recording's
    dominant rhythm and 1/f shape). Transitions are instantaneous ("sharp")
    or cross-faded over 10 ms ("smooth"). Variance matched to BACKGROUND.
  - WHITE: spatially white sensor noise, NOISE = 5% of the variance.
  - w (share of variance from discrete switching) runs 0 ... 1.
    w = 0 is the false-positive control: data and surrogate must agree.
  Each simulated recording keeps the background recording's channels,
  sampling rate and continuous-run structure.

Then everything is identical to the real analysis
  The simulated recording and its own surrogate (same phase randomisation as
  surrogates.py) each go through the backfit (the same imported
  functions): spatial filter with the shared adjacency, median-GFP
  normalisation, continuous runs, 7-map template, Besag smoothing,
  minimum segment duration, edge rejection, min_corr 0.50. Label sequences are
  captured from the same predict() call for the surrogate_dynamics.py duration and
  transition measures.

Measures (data minus its surrogate, per simulated recording)
  dGEV      total explained variance
  dCorr     coverage-weighted mean |r| of labelled samples with their map
  dUnlab    unlabelled fraction
  dP99      99th-percentile segment duration, % (median over maps)
  dMedian   median segment duration, %
  trans_r   correlation of the 7 x 7 transition matrices
  The same quantities are computed for the real data versus their surrogates (backfit_7map.csv, surrogate_7map.csv, surrogate_dynamics.csv).

Effect grid (10m backgrounds, sharp transitions, DWELL 100 ms)
  Three paired groups on the same background recordings:
    A base;  B Infant-map occupancy x 0.6;  C every dwell time x 1.25
  For each w: effect B - A on Infant coverage and C - A on mean duration,
  in the simulated data and in their surrogates (% reproduced). This shows
  directly whether "surrogates reproduce the effect" can happen even when the
  effect is produced by genuinely discrete states.

Summary
  1  false-positive control (w = 0): data - surrogate differences ~ 0
  2  sensitivity: each measure against w, by age, dwell and transition type
  3  bound: smallest w whose simulated difference (lower 95% CI) exceeds the
     upper 95% CI of the observed real-data difference ("detectable"); the
     real data are then consistent only with switching shares below it.
     Primary bound = GEV and mean |r| (monotone in the predicted direction);
     the main grid adds w = 0.02, 0.05, 0.075, 0.15, 0.2 to resolve it
  3b implied switching share: the w at which the simulated curve equals the
     observed value (and its upper 95% CI)
  4  realism: simulated GEV and durations against the real data, by w
  5  effect grid: % of each group effect reproduced by surrogates, by w
  Figures: fig_positive_control_sensitivity.png, fig_positive_control_effects.png

Usage (after surrogates.py and surrogate_dynamics.py):
  python positive_control_simulations.py
  python positive_control_simulations.py summarise
Safe to re-run: finished simulations are skipped.
Output: OUTPUT_ROOT/spectral/positive_control/
"""

import os
import sys
import time
import pickle
import hashlib
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ARGS = sys.argv[1:]                                  # read before importing surrogates.py, which resets sys.argv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import surrogate_dynamics as s4b   # duration/transition measures
s4 = s4b.s4                                              # phase randomisation
bf = s4.bf                                               # backfit (7map template, settings)

import mne
from microstate_utils import apply_spatial_filter_fixed
from config import OUTPUT_ROOT

OUT = os.path.join(OUTPUT_ROOT, "spectral", "positive_control")
SIM_DIR = os.path.join(OUT, "sims")
NAMES = ["S1", "S2", "S3", "S4", "S5", "Infant", "M7"]
AGES = ["5m", "10m", "3y"]
AGE_LABEL = {"5m": "5 months", "10m": "10 months", "3y": "3 years"}

# Observed mean coverage (%) per map and age (7-map backfit, Figure 2) = target occupancy
OCCUPANCY = {"5m": [25.4, 13.1, 12.5, 8.1, 27.1, 8.2, 5.7],
             "10m": [26.4, 12.8, 12.7, 8.5, 26.4, 7.7, 5.5],
             "3y": [26.1, 14.8, 15.2, 7.8, 25.0, 5.0, 6.1]}

# Main grid
W_GRID = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
W_FINE = [0.02, 0.05, 0.075, 0.15, 0.2]           # main grid only: tightens the bound at low w
DWELL_GRID = [60, 100, 150]                          # mean generative dwell time, ms
TRANS_GRID = ["sharp", "smooth"]
N_REP = 20                                           # background recordings per age (paired across cells)
# Effect grid
EFF_AGE, EFF_DWELL, EFF_TRANS, N_EFF = "10m", 100, "sharp", 40
GROUPS = {"A": {}, "B_occ": {"infant_occ": 0.6}, "C_dwell": {"dwell_scale": 1.25}}

GAMMA_SHAPE = 2.0
CROSSFADE_MS = 10
NOISE = 0.05
N_BOOT, SEED = 2000, 20261012
pd.set_option("display.width", 220); pd.set_option("display.max_columns", None)


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------
def seed_of(key):
    return int(hashlib.sha256(key.encode()).hexdigest()[:12], 16)


def visit_probs(occ, dwell):
    """Draw probabilities q for 'next map != current' so that occupancy = occ.
    Embedded chain P_ij = q_j / (1 - q_i) has stationary visits pi_i ~ q_i (1 - q_i);
    occupancy ~ pi_i * dwell_i. Solved by fixed-point iteration."""
    occ = np.asarray(occ, float) / np.sum(occ)
    q = occ.copy()
    for _ in range(500):
        q_new = occ / (dwell * (1 - q)); q_new /= q_new.sum()
        if np.max(np.abs(q_new - q)) < 1e-12:
            break
        q = q_new
    return q


def state_sequence(n, sf, occ, dwell_ms, rng):
    """Semi-Markov labels (n samples). dwell_ms: array of mean dwell per map."""
    q = visit_probs(occ, dwell_ms)
    labels = np.empty(n, np.int16)
    cur, pos = rng.choice(7, p=q), 0
    while pos < n:
        d = max(1, int(round(rng.gamma(GAMMA_SHAPE, dwell_ms[cur] / GAMMA_SHAPE) / 1000 * sf)))
        labels[pos:pos + d] = cur
        pos += d
        p = q.copy(); p[cur] = 0; p /= p.sum()
        cur = rng.choice(7, p=p)
    return labels


def switching_run(bg_run, maps, labels, sf, trans, rng):
    """bg_run: (n_ch, n) background run; maps: (7, n_ch) unit-norm, average-referenced."""
    x = bg_run - bg_run.mean(1, keepdims=True)
    U, S, Vt = np.linalg.svd(x, full_matrices=False)
    a = s4.phase_randomise((S[0] * Vt[0])[None, :], rng)[0]
    a = (a - a.mean()) / a.std()
    W = np.zeros((len(labels), 7)); W[np.arange(len(labels)), labels] = 1.0
    if trans == "smooth":
        k = max(1, int(round(CROSSFADE_MS / 1000 * sf)))
        ker = np.ones(k) / k
        W = np.column_stack([np.convolve(W[:, j], ker, mode="same") for j in range(7)])
        W /= W.sum(1, keepdims=True)
    return (W @ maps).T * a[None, :]


def scale_to(x, ref):
    return x * np.sqrt(np.sum(ref ** 2) / max(np.sum(x ** 2), 1e-30))


def simulate(X, runs_idx, maps, sf, w, occ, dwell_ms, trans, rng):
    """X: (n_ep, n_ch, n_t) real epochs. Returns simulated epochs and the true labels."""
    Y = np.empty_like(X); true_lab = []
    for a, b in runs_idx:
        n_ep, n_ch, n_t = X[a:b].shape
        run = X[a:b].transpose(1, 0, 2).reshape(n_ch, n_ep * n_t)
        run = run - run.mean(0, keepdims=True)                     # average reference
        bg = s4.phase_randomise(run, rng)                          # Gaussian, real cross-spectrum
        lab = state_sequence(run.shape[1], sf, occ, dwell_ms, rng)
        sw = scale_to(switching_run(run, maps, lab, sf, trans, rng), bg)
        wn = rng.standard_normal(run.shape); wn -= wn.mean(0, keepdims=True); wn = scale_to(wn, bg)
        y = np.sqrt(w) * sw + np.sqrt(1 - w) * bg + np.sqrt(NOISE) * wn
        Y[a:b] = y.reshape(n_ch, n_ep, n_t).transpose(1, 0, 2)
        true_lab.append(lab)
    return Y, np.concatenate(true_lab)


# ---------------------------------------------------------------------------
# Identical backfit, capturing label sequences from the same predict() call
# ---------------------------------------------------------------------------
def backfit_with_labels(Y, info, t, adjacency):
    ep = mne.EpochsArray(Y.copy(), info, verbose="ERROR")          # copy: the spatial filter works in place
    apply_spatial_filter_fixed(ep, adjacency=adjacency, n_jobs=1)
    ModK = bf.load_template()
    store = []
    orig_predict = ModK.predict

    def predict(*args, **kw):
        seg = orig_predict(*args, **kw)
        store.append(np.asarray(seg.labels).astype(np.int8).copy())
        return seg
    ModK.predict = predict
    res = bf.backfit_recording(ep, ModK, t["orig_indices"], t["seg_numbers"])
    starts = np.cumsum([0] + [len(l) for l in store[:-1]])
    lab = np.concatenate(store)
    runs = s4b.segments(lab, starts, len(lab))
    return res, runs


def summary_of(res, runs, sf):
    out = {"gev": res["gev_total"], "unlab": res["unlabeled"]}
    cov = np.array([res["3y_timecov"] if n == "M7" else res[f"{n}_timecov"] for n in NAMES], float)
    cor = np.array([res["3y_mean_corr"] if n == "M7" else res[f"{n}_mean_corr"] for n in NAMES], float)
    ok = np.isfinite(cov) & np.isfinite(cor)
    out["corr"] = float(np.sum(cov[ok] * cor[ok]) / np.sum(cov[ok])) if ok.any() else np.nan
    for n in NAMES:
        src = "3y" if n == "M7" else n
        out[f"{n}_coverage"] = 100 * res[f"{src}_timecov"]
        out[f"{n}_duration"] = 1000 * res[f"{src}_meandurs"]
    ds = s4b.duration_stats(runs, sf)
    for n in NAMES:
        for m in ("median", "p99"):
            out[f"{n}_{m}"] = ds[n][m] if n in ds else np.nan
    P, _ = s4b.transitions(runs)
    return out, P


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------
def sim_tasks(tasks):
    """Paired design: replicate r uses the same background recording in every cell."""
    by_age = {}
    for a in AGES:
        pool = sorted([t for t in tasks if t["timepoint"] == a], key=s4.key_of)
        idx = np.random.default_rng(SEED + AGES.index(a)).permutation(len(pool))
        by_age[a] = [pool[i] for i in idx]
    out = []
    for a in AGES:
        for r in range(N_REP):
            for w in sorted(W_GRID + W_FINE):
                for d in DWELL_GRID:
                    for tr in TRANS_GRID:
                        out.append({"grid": "main", "age": a, "rep": r, "w": w, "dwell": d, "trans": tr,
                                    "group": "A", "task": by_age[a][r]})
    for r in range(N_EFF):
        for w in W_GRID:
            for g in GROUPS:
                out.append({"grid": "effect", "age": EFF_AGE, "rep": r, "w": w, "dwell": EFF_DWELL,
                            "trans": EFF_TRANS, "group": g, "task": by_age[EFF_AGE][N_REP + r]})
    return out


def sim_key(s):
    return f"{s['grid']}_{s['age']}_r{s['rep']:02d}_w{s['w']:.2f}_d{s['dwell']}_{s['trans']}_{s['group']}"


def run_sim(s, adjacency):
    key = sim_key(s)
    path = os.path.join(SIM_DIR, f"{key}.pkl")
    if os.path.exists(path):
        return f"[SKIP] {key}"
    try:
        t = s["task"]
        rng = np.random.default_rng(seed_of(key))
        # background, switching sequence and source rhythm for replicate r are identical across w
        # (paired); in the effect grid the background is also shared across groups
        rng_pair = np.random.default_rng(seed_of(f"{s['grid']}_{s['age']}_r{s['rep']}_d{s['dwell']}_{s['trans']}"))
        ep = mne.io.read_epochs_eeglab(t["set_path"], verbose="ERROR"); ep.pick("eeg")
        if len(t["orig_indices"]) != len(ep):
            return f"[FAILED] {key}: continuity length mismatch"
        X, sf = ep.get_data(), ep.info["sfreq"]
        runs_idx = bf.find_continuous_runs(t["orig_indices"], t["seg_numbers"])
        ModK = bf.load_template()
        tch = list(ModK.info["ch_names"])
        maps = ModK.cluster_centers_[:, [tch.index(c) for c in ep.ch_names]]
        maps = maps - maps.mean(1, keepdims=True); maps /= np.linalg.norm(maps, axis=1, keepdims=True)
        occ = np.array(OCCUPANCY[s["age"]], float)
        g = GROUPS[s["group"]]
        if "infant_occ" in g:
            occ[NAMES.index("Infant")] *= g["infant_occ"]
        dwell = np.full(7, float(s["dwell"])) * g.get("dwell_scale", 1.0)
        Y, true_lab = simulate(X, runs_idx, maps, sf, s["w"], occ, dwell, s["trans"], rng_pair)
        # its surrogate: identical phase randomisation to surrogates.py
        Ys = np.empty_like(Y)
        for a, b in runs_idx:
            n_ep, n_ch, n_t = Y[a:b].shape
            run = Y[a:b].transpose(1, 0, 2).reshape(n_ch, n_ep * n_t)
            Ys[a:b] = s4.phase_randomise(run, rng).reshape(n_ch, n_ep, n_t).transpose(1, 0, 2)
        rd, runs_d = backfit_with_labels(Y, ep.info, t, adjacency)
        rs, runs_s = backfit_with_labels(Ys, ep.info, t, adjacency)
        sd, Pd = summary_of(rd, runs_d, sf)
        ss, Ps = summary_of(rs, runs_s, sf)
        off = ~np.eye(7, dtype=bool)
        row = {k: v for k, v in s.items() if k != "task"}
        row.update({"key": key, "background": s4.key_of(t), "trans_r": float(np.corrcoef(Pd[off], Ps[off])[0, 1]),
                    "true_switch_share": float(np.mean(np.diff(true_lab) != 0))})
        row.update({f"data_{k}": v for k, v in sd.items()}); row.update({f"sur_{k}": v for k, v in ss.items()})
        tmp = path + f".{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            pickle.dump(row, f)
        os.replace(tmp, path)
        return f"[DONE] {key}"
    except Exception as e:
        return f"[FAILED] {key}: {e}\n{traceback.format_exc()}"


def collect():
    rows = []
    for fn in os.listdir(SIM_DIR):
        if fn.endswith(".pkl"):
            with open(os.path.join(SIM_DIR, fn), "rb") as f:
                rows.append(pickle.load(f))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "positive_control_sims.csv"), index=False)
    return df


def run_all():
    os.makedirs(SIM_DIR, exist_ok=True)
    roster = pd.read_csv(bf.ROSTER_PATH, dtype=str)
    for c in roster.columns:
        roster[c] = roster[c].str.strip()
    tasks = bf.build_tasks(roster, bf.load_continuity())
    ref = sorted(tasks, key=lambda t: (f"eeg_{t['timepoint']}_{t['condition']}", os.path.basename(t["set_path"])))[0]
    adjacency = bf.compute_reference_adjacency(ref["set_path"])
    sims = sim_tasks(tasks)
    print(f"Simulations: {len(sims)} ({N_REP} backgrounds per age in the main grid, {N_EFF} in the effect grid); "
          f"{bf.N_WORKERS} workers; output {OUT}", flush=True)
    t0, n = time.time(), {"DONE": 0, "SKIP": 0, "FAILED": 0}
    with ProcessPoolExecutor(max_workers=bf.N_WORKERS) as ex:
        futs = [ex.submit(run_sim, s, adjacency) for s in sims]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result(); n[r[1:r.index("]")]] += 1
            if r.startswith("[FAILED]") or i % 200 == 0:
                print(f"({i}/{len(sims)}) {r.splitlines()[0]}  {(time.time() - t0) / 60:.1f} min", flush=True)
        collect()
        print(f"Done: {n['DONE']} new, {n['SKIP']} skipped, {n['FAILED']} failed; {(time.time() - t0) / 60:.1f} min. "
              f"Results written; if the process does not exit, Ctrl-C is safe.", flush=True)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def boot(v, rng, stat=np.mean):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) < 3:
        return np.nan, np.nan, np.nan
    b = stat(v[rng.integers(0, len(v), (N_BOOT, len(v)))], axis=1)
    return stat(v), np.percentile(b, 2.5), np.percentile(b, 97.5)


def add_diffs(df, pre_d="data_", pre_s="sur_"):
    d = pd.DataFrame(index=df.index)
    d["dGEV"] = df[f"{pre_d}gev"] - df[f"{pre_s}gev"]
    d["dCorr"] = df[f"{pre_d}corr"] - df[f"{pre_s}corr"]
    d["dUnlab"] = df[f"{pre_d}unlab"] - df[f"{pre_s}unlab"]
    for m, lab in (("p99", "dP99"), ("median", "dMedian")):
        r = np.column_stack([100 * (df[f"{pre_d}{n}_{m}"] / df[f"{pre_s}{n}_{m}"] - 1) for n in NAMES])
        d[lab] = np.nanmedian(r, axis=1)
    return d


PRIMARY = ["dGEV", "dCorr"]
METRICS = [("dGEV", "GEV, data - surrogate", +1), ("dCorr", "mean |r|, data - surrogate", +1),
           ("dUnlab", "unlabelled, data - surrogate", 0), ("dP99", "99th-pct duration, % longer", +1),
           ("dMedian", "median duration, % longer", +1), ("trans_r", "transition matrix r", -1)]


def observed(rng):
    """Real data versus their surrogates, per age (medians over children, bootstrap CI)."""
    R = s4.tidy(pd.read_csv(s4.REAL_CSV)); S = s4.tidy(pd.read_csv(os.path.join(s4.OUT, "surrogate_7map.csv")))
    keys = ["participant_id", "base_id", "timepoint", "condition"]
    M = R.merge(S, on=keys, suffixes=("_r", "_s"))
    cov_r = np.column_stack([M[f"{n}_timecov_r"] for n in NAMES]); cov_s = np.column_stack([M[f"{n}_timecov_s"] for n in NAMES])
    cor_r = np.column_stack([M[f"{n}_mean_corr_r"] for n in NAMES]); cor_s = np.column_stack([M[f"{n}_mean_corr_s"] for n in NAMES])
    O = M[keys].copy()
    O["dGEV"] = M.gev_total_r - M.gev_total_s
    O["dCorr"] = np.nansum(cov_r * cor_r, 1) / np.nansum(cov_r, 1) - np.nansum(cov_s * cor_s, 1) / np.nansum(cov_s, 1)
    O["dUnlab"] = M.unlabeled_r - M.unlabeled_s
    D = pd.read_csv(os.path.join(s4b.OUT, "surrogate_dynamics.csv"))
    Du = D[D.analysis == "duration"].copy()
    for m, lab in (("p99", "dP99"), ("median", "dMedian")):
        Du[lab] = 100 * (Du[f"real_{m}"] / Du[f"sur_{m}"] - 1)
    Du = Du.groupby(keys)[["dP99", "dMedian"]].median().reset_index()
    Tr = D[D.analysis == "transition"][keys + ["r_real_sur"]].rename(columns={"r_real_sur": "trans_r"})
    O = O.merge(Du, on=keys, how="left").merge(Tr, on=keys, how="left")
    rows = []
    for a in AGES:
        c = O[O.timepoint == a].groupby("base_id").mean(numeric_only=True)
        for m, _, _ in METRICS:
            e, l, u = boot(c[m].values, rng, np.median)
            rows.append({"age": a, "metric": m, "obs": e, "obs_l95": l, "obs_u95": u})
    return pd.DataFrame(rows)


def summarise():
    rng = np.random.default_rng(SEED)
    df = collect()
    df = pd.concat([df, add_diffs(df)], axis=1)
    main, eff = df[df.grid == "main"], df[df.grid == "effect"]
    obs = observed(rng)
    obs.to_csv(os.path.join(OUT, "observed_real_vs_surrogate.csv"), index=False)
    print(f"Simulations: {len(main)} main grid, {len(eff)} effect grid")

    # Sensitivity table: mean over replicates with 95% CI
    rows = []
    for (a, d, tr, w), g in main.groupby(["age", "dwell", "trans", "w"]):
        r = {"age": a, "dwell": d, "trans": tr, "w": w, "n": len(g)}
        for m, _, _ in METRICS:
            r[m], r[f"{m}_l95"], r[f"{m}_u95"] = boot(g[m].values, rng)
        r["data_gev"] = g.data_gev.mean()
        r["data_dur"] = np.nanmean(np.column_stack([g[f"data_{n}_duration"] for n in NAMES]))
        rows.append(r)
    SENS = pd.DataFrame(rows); SENS.to_csv(os.path.join(OUT, "sensitivity.csv"), index=False)

    print("\n1. False-positive control (w = 0: background only). Data - surrogate should be ~0.")
    z = SENS[SENS.w == 0]
    for m, lab, _ in METRICS:
        if m == "trans_r":      # a correlation, not a difference: compare with the real data instead
            print(f"   {lab:32s} mean {z[m].mean():.3f} (real data vs surrogate: "
                  + ", ".join(f"{a} {obs[(obs.age == a) & (obs.metric == m)].obs.iloc[0]:.3f}" for a in AGES) + ")")
            continue
        print(f"   {lab:32s} mean {z[m].mean():+.4f}; cells whose 95% CI excludes 0: "
              f"{int(((z[f'{m}_l95'] > 0) | (z[f'{m}_u95'] < 0)).sum())} of {len(z)}")

    print("\n2. Sensitivity: data - surrogate by w (sharp transitions, mean over ages and dwell times)")
    t = SENS[SENS.trans == "sharp"].groupby("w")[[m for m, _, _ in METRICS]].mean()
    print(t.to_string(float_format=lambda v: f"{v:+.4f}"))
    print("   Observed real data (median over children [95% CI]):")
    for a in AGES:
        o = obs[obs.age == a].set_index("metric")
        print(f"   {AGE_LABEL[a]:9s} " + "  ".join(f"{m} {o.loc[m, 'obs']:+.4f} [{o.loc[m, 'obs_l95']:+.4f},{o.loc[m, 'obs_u95']:+.4f}]"
                                                for m, _, _ in METRICS))

    print("\n3. Bound: smallest switching share w that the test detects beyond what the real data show")
    print("   (simulated 95% CI entirely beyond the observed 95% CI). Primary bound = GEV and mean |r|, which move")
    print("   monotonically in the predicted direction; the other measures are secondary (unlabelled time is")
    print("   two-sided and differs slightly from real data even at w = 0; transitions are insensitive)")
    brows = []
    for (a, d, tr), g in SENS.groupby(["age", "dwell", "trans"]):
        o = obs[obs.age == a].set_index("metric")
        r = {"age": a, "dwell": d, "trans": tr}
        for m, _, sign in METRICS:
            g2 = g.sort_values("w")
            above = g2[f"{m}_l95"] > o.loc[m, "obs_u95"]
            below = g2[f"{m}_u95"] < o.loc[m, "obs_l95"]
            hit = g2[above] if sign > 0 else g2[below] if sign < 0 else g2[above | below]   # 0 = either direction
            r[m] = hit.w.min() if len(hit) else np.nan
        prim = [r[m] for m in PRIMARY if np.isfinite(r[m])]
        r["bound"] = min(prim) if prim else np.nan
        brows.append(r)
    BOUND = pd.DataFrame(brows); BOUND.to_csv(os.path.join(OUT, "bound.csv"), index=False)
    print(BOUND.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("   NaN = not detected even at w = 1 (the test is blind to switching under that setting).")
    print("   Reading: real data are consistent only with switching shares below 'bound'.")
    print(f"   Primary bound across all settings: median {BOUND.bound.median():.3f}, worst case {BOUND.bound.max():.3f}")

    print("\n3b. Implied switching share: w at which the simulated mean curve equals the observed value")
    print("    (linear interpolation; curve made monotone; 'upper' uses the observed upper 95% CI)")
    irows = []
    for (a, d, tr), g in SENS.groupby(["age", "dwell", "trans"]):
        o = obs[obs.age == a].set_index("metric"); g2 = g.sort_values("w")
        r = {"age": a, "dwell": d, "trans": tr}
        for m in PRIMARY:
            y = np.maximum.accumulate(g2[m].values); x = g2.w.values
            r[f"{m}_w"] = float(np.interp(o.loc[m, "obs"], y, x, left=0.0, right=np.nan))
            r[f"{m}_w_upper"] = float(np.interp(o.loc[m, "obs_u95"], y, x, left=0.0, right=np.nan))
        irows.append(r)
    IMP = pd.DataFrame(irows); IMP.to_csv(os.path.join(OUT, "implied_switching_share.csv"), index=False)
    print(IMP.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    for a in AGES:
        q = IMP[IMP.age == a]
        print(f"   {AGE_LABEL[a]:9s} implied w: GEV median {q.dGEV_w.median():.3f} (upper {q.dGEV_w_upper.max():.3f}); "
              f"|r| median {q.dCorr_w.median():.3f} (upper {q.dCorr_w_upper.max():.3f})")

    print("\n4. Realism: simulated levels by w (sharp, dwell 100 ms) vs real data")
    R = s4.tidy(pd.read_csv(s4.REAL_CSV))
    for a in AGES:
        g = SENS[(SENS.age == a) & (SENS.trans == "sharp") & (SENS.dwell == 100)].sort_values("w")
        rr = R[R.timepoint == a]
        rd = np.nanmean(np.column_stack([rr[f"{n}_duration"] for n in NAMES]))
        print(f"   {AGE_LABEL[a]:9s} real GEV {rr.gev_total.median():.3f}, mean duration {rd:.1f} ms | simulated: "
              + "; ".join(f"w {w:.2f}: GEV {v:.3f}, {dd:.1f} ms" for w, v, dd in zip(g.w, g.data_gev, g.data_dur)))

    print("\n5. Effect grid: are effects of genuinely discrete states reproduced by surrogates?")
    erows = []
    for w, g in eff.groupby("w"):
        P = g.pivot_table(index="rep", columns="group",
                          values=["data_Infant_coverage", "sur_Infant_coverage"]
                          + [f"{p}_{n}_duration" for p in ("data", "sur") for n in NAMES])
        r = {"w": w}
        for p in ("data", "sur"):
            r[f"occ_{p}"] = boot((P[(f"{p}_Infant_coverage", "B_occ")] - P[(f"{p}_Infant_coverage", "A")]).values, rng)[0]
            dA = np.column_stack([P[(f"{p}_{n}_duration", "A")] for n in NAMES])
            dC = np.column_stack([P[(f"{p}_{n}_duration", "C_dwell")] for n in NAMES])
            r[f"dwell_{p}"] = boot(100 * np.nanmean(dC / dA - 1, axis=1), rng)[0]
        r["occ_reproduced_%"] = 100 * r["occ_sur"] / r["occ_data"] if abs(r["occ_data"]) > 1e-9 else np.nan
        r["dwell_reproduced_%"] = 100 * r["dwell_sur"] / r["dwell_data"] if abs(r["dwell_data"]) > 1e-9 else np.nan
        erows.append(r)
    EFF = pd.DataFrame(erows); EFF.to_csv(os.path.join(OUT, "effects.csv"), index=False)
    print("   occ_*: Infant coverage, group B - A (points); dwell_*: mean duration, group C - A (%)")
    print(EFF.to_string(index=False, float_format=lambda v: f"{v:+.2f}"))
    figures(SENS, obs, EFF)
    print(f"\nTables and figures: {OUT}")


def figures(SENS, obs, EFF):
    show = [m for m in METRICS if m[0] != "dMedian"]
    fig, axes = plt.subplots(len(show), 3, figsize=(12, 2.6 * len(show)), sharex=True)
    cols = {60: "#7FB8DA", 100: "#3B6FB6", 150: "#1B2F5E"}
    for i, (m, lab, _) in enumerate(show):
        for j, a in enumerate(AGES):
            ax = axes[i, j]
            o = obs[(obs.age == a) & (obs.metric == m)].iloc[0]
            ax.axhspan(o.obs_l95, o.obs_u95, color="#E9A23B", alpha=0.35, lw=0)
            ax.axhline(o.obs, color="#E9A23B", lw=1)
            for d in DWELL_GRID:
                for tr, ls in (("sharp", "-"), ("smooth", "--")):
                    g = SENS[(SENS.age == a) & (SENS.dwell == d) & (SENS.trans == tr)].sort_values("w")
                    ax.plot(g.w, g[m], ls, color=cols[d], lw=1.4, label=f"{d} ms, {tr}" if (i == 0 and j == 2) else None)
                    ax.fill_between(g.w, g[f"{m}_l95"], g[f"{m}_u95"], color=cols[d], alpha=0.08, lw=0)
            if i == 0:
                ax.set_title(AGE_LABEL[a], fontweight="bold")
            if j == 0:
                ax.set_ylabel(lab, fontsize=8)
            if i == len(show) - 1:
                ax.set_xlabel("share of variance from discrete switching (w)")
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 2].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.suptitle("Positive control: does the surrogate test detect simulated discrete switching? "
                 "(orange band = real data, 95% CI)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_positive_control_sensitivity.png"), dpi=250, bbox_inches="tight"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, (k, lab) in zip(axes, (("occ", "Infant coverage, B - A (points)"), ("dwell", "mean duration, C - A (%)"))):
        ax.plot(EFF.w, EFF[f"{k}_data"], "-o", color="#3B6FB6", label="simulated data")
        ax.plot(EFF.w, EFF[f"{k}_sur"], "--o", color="#E9A23B", label="its surrogate")
        ax.set_xlabel("share of variance from discrete switching (w)"); ax.set_ylabel(lab)
        ax.axhline(0, color="#999", lw=0.8); ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle("Are effects of genuinely discrete states reproduced by spectrum-preserving surrogates?",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_positive_control_effects.png"), dpi=250, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if "summarise" in ARGS:
        summarise()
    else:
        run_all()
        summarise()
