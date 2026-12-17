"""
surrogates.py
=============
Do spectrum-preserving surrogates reproduce
the microstate statistics and their development?

Surrogates
  Multivariate phase randomisation (Prichard & Theiler, 1994), applied to the
  preprocessed EEG of each continuous run: every frequency component of every
  channel gets the same random phase shift. This keeps each channel's power
  spectrum and every cross-spectrum (so the spatial covariance at every
  frequency, i.e. which topographies dominate at which frequencies) and
  destroys everything else: non-linear structure, bursts, non-stationarity,
  and any temporal organisation beyond what the spectra imply.
  The surrogate then goes through the identical microstate pipeline as the
  real data: same spatial filter and adjacency, median-GFP normalisation,
  same continuous runs, same 7-map template, Besag smoothing (lambda 10,
  +/-3 samples), 7-sample (27.3 ms) minimum segment, edge rejection, min_corr 0.50
  (functions imported from backfit.py, so nothing can
  drift). One surrogate per recording, seeded from the recording name
  (reproducible).

Interpretation
  surrogate ~= real (levels and age/condition effects): the microstate
    statistics follow from the multichannel spectrum (second-order
    structure); their development is spectral development seen through a
    spatial lens.
  real durations longer than surrogate (or effects not reproduced): the
    real data contain temporal organisation beyond the spectrum that
    stabilises or sequences the maps.

Summary (real backfit_7map.csv vs surrogate)
  A  levels by age: medians real vs surrogate and their ratio, per map and
     measure (coverage %, mean duration ms, occurrence /s), plus GEV and
     unlabelled time
  B  individual differences: does a recording's spectrum predict its own
     microstate measures? Spearman real vs surrogate across recordings, by age
  C  effects: age change 5m->10m, 10m->3y and social - nonsocial at each age,
     real vs surrogate on the same bootstrap resamples of children (2,000):
     effect in each, % reproduced (surrogate / real), 95% CI of real minus
     surrogate. Coverage in points; duration and occurrence in % change
     (geometric means).

Usage: (time about that of the original backfit):
  python surrogates.py
  python surrogates.py summarise
Output: OUTPUT_ROOT/backfit/7map_surrogate/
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

import numpy as np
import pandas as pd

ARGS = sys.argv[1:]
sys.argv = [sys.argv[0], "7map"]
import backfit as bf      # same template, smoothing patch, settings, functions

import mne
from microstate_utils import apply_spatial_filter_fixed
from config import OUTPUT_ROOT

OUT = os.path.join(OUTPUT_ROOT, "backfit", "7map_surrogate")
REC_DIR = os.path.join(OUT, "recordings")
REAL_CSV = os.path.join(bf.OUT_DIR, "backfit_7map.csv")
NAMES = ["S1", "S2", "S3", "S4", "S5", "Infant", "M7"]
AGES = ["5m", "10m", "3y"]
N_BOOT, SEED = 2000, 20261007
pd.set_option("display.width", 220); pd.set_option("display.max_columns", None)


def key_of(t):
    return f"{t['timepoint']}_{t['condition']}__{t['participant_id']}"


def phase_randomise(x, rng):
    """x: (n_channels, n_times). Same random phase per frequency for all channels."""
    n = x.shape[1]
    mu = x.mean(1, keepdims=True)
    F = np.fft.rfft(x - mu, axis=1)
    ph = rng.uniform(0, 2 * np.pi, F.shape[1])
    ph[0] = 0.0
    if n % 2 == 0:
        ph[-1] = 0.0                               # Nyquist bin stays real
    return np.fft.irfft(F * np.exp(1j * ph)[None, :], n=n, axis=1) + mu


def process(t, adjacency):
    key = key_of(t)
    out = os.path.join(REC_DIR, f"{key}.pkl")
    if os.path.exists(out):
        return f"[SKIP] {key}"
    try:
        rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:12], 16))
        ep = mne.io.read_epochs_eeglab(t["set_path"], verbose="ERROR"); ep.pick("eeg")
        if len(t["orig_indices"]) != len(ep):
            return f"[FAILED] {key}: continuity length mismatch"
        X = ep.get_data(); S = np.empty_like(X)
        for a, b in bf.find_continuous_runs(t["orig_indices"], t["seg_numbers"]):
            n_ep, n_ch, n_t = X[a:b].shape
            run = X[a:b].transpose(1, 0, 2).reshape(n_ch, n_ep * n_t)
            S[a:b] = phase_randomise(run, rng).reshape(n_ch, n_ep, n_t).transpose(1, 0, 2)
        sur = mne.EpochsArray(S, ep.info, verbose="ERROR")
        apply_spatial_filter_fixed(sur, adjacency=adjacency, n_jobs=1)
        res = bf.backfit_recording(sur, bf.load_template(), t["orig_indices"], t["seg_numbers"])
        res = {"participant_id": t["participant_id"], "base_id": t["base_id"], "timepoint": t["timepoint"],
               "condition": t["condition"], "template": "7map_surrogate", **res}
        tmp = out + f".{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            pickle.dump(res, f)
        os.replace(tmp, out)
        return f"[DONE] {key}"
    except Exception as e:
        return f"[FAILED] {key}: {e}\n{traceback.format_exc()}"


def run_all():
    os.makedirs(REC_DIR, exist_ok=True)
    roster = pd.read_csv(bf.ROSTER_PATH, dtype=str)
    for c in roster.columns:
        roster[c] = roster[c].str.strip()
    tasks = bf.build_tasks(roster, bf.load_continuity())
    ref = sorted(tasks, key=lambda t: (f"eeg_{t['timepoint']}_{t['condition']}", os.path.basename(t["set_path"])))[0]
    adjacency = bf.compute_reference_adjacency(ref["set_path"])
    print(f"Recordings: {len(tasks)}; adjacency reference {os.path.basename(ref['set_path'])}; "
          f"{bf.N_WORKERS} workers; output {OUT}", flush=True)
    t0, n = time.time(), {"DONE": 0, "SKIP": 0, "FAILED": 0}
    with ProcessPoolExecutor(max_workers=bf.N_WORKERS) as ex:
        futs = [ex.submit(process, t, adjacency) for t in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result(); n[r[1:r.index("]")]] += 1
            if r.startswith("[FAILED]") or i % 500 == 0:
                print(f"({i}/{len(tasks)}) {r.splitlines()[0]}  {(time.time() - t0) / 60:.1f} min", flush=True)
    rows = []
    for fn in os.listdir(REC_DIR):
        if fn.endswith(".pkl"):
            with open(os.path.join(REC_DIR, fn), "rb") as f:
                rows.append(pickle.load(f))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "surrogate_7map.csv"), index=False)
    print(f"Done: {n['DONE']} new, {n['SKIP']} skipped, {n['FAILED']} failed; {(time.time() - t0) / 60:.1f} min", flush=True)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def tidy(df):
    df = df.rename(columns={c: c.replace("3y_", "M7_", 1) for c in df.columns if c.startswith("3y_")})
    df["participant_id"] = df.participant_id.astype(str).str.strip()
    df["base_id"] = df.base_id.astype(str).str.strip()
    for n in NAMES:
        df[f"{n}_coverage"] = 100 * df[f"{n}_timecov"]
        df[f"{n}_duration"] = 1000 * df[f"{n}_meandurs"]
        df[f"{n}_occurrence"] = df[f"{n}_occurrences"]
    return df


MEAS = [("coverage", "points"), ("duration", "%"), ("occurrence", "%")]


def child_stats(M, kids, col, log):
    """Per-child sums for vectorised bootstrap: age sums/counts and paired social - nonsocial."""
    v = M[col].where(M[col] > 0) if log else M[col]
    d = M[["base_id", "timepoint", "condition"]].assign(v=np.log(v) if log else v).dropna(subset=["v"])
    out = {}
    for a in AGES:
        g = d[d.timepoint == a].groupby("base_id").v
        out[f"S_{a}"] = g.sum().reindex(kids).fillna(0).values
        out[f"N_{a}"] = g.size().reindex(kids).fillna(0).values
        pw = d[d.timepoint == a].pivot_table(index="base_id", columns="condition", values="v").reindex(kids)
        diff = (pw.get("social") - pw.get("nonsocial")) if {"social", "nonsocial"} <= set(pw.columns) else pd.Series(np.nan, index=kids)
        out[f"D_{a}"] = diff.fillna(0).values
        out[f"P_{a}"] = diff.notna().astype(float).values
    return out


def effects_vec(st, W, log):
    """W: (n_boot, n_kids) child weights. Returns {effect: array(n_boot)}."""
    m = {a: (W @ st[f"S_{a}"]) / (W @ st[f"N_{a}"]) for a in AGES}
    out = {f"age {a}->{b}": m[b] - m[a] for a, b in (("5m", "10m"), ("10m", "3y"))}
    for a in AGES:
        out[f"social-nonsocial {a}"] = (W @ st[f"D_{a}"]) / (W @ st[f"P_{a}"])
    if log:
        out = {k: 100 * (np.exp(v) - 1) for k, v in out.items()}
    return out


def summarise():
    R, S = tidy(pd.read_csv(REAL_CSV)), tidy(pd.read_csv(os.path.join(OUT, "surrogate_7map.csv")))
    keys = ["participant_id", "base_id", "timepoint", "condition"]
    M = R.merge(S, on=keys, suffixes=("_real", "_sur"))
    print(f"Recordings with both real and surrogate backfits: {len(M)}")

    print("\nA. Levels: medians by age, real vs surrogate (ratio = surrogate / real)")
    rows = []
    for a in AGES:
        d = M[M.timepoint == a]
        for name in ["gev_total", "unlabeled"]:
            rows.append({"timepoint": a, "map": "-", "measure": name, "real": d[f"{name}_real"].median(),
                         "surrogate": d[f"{name}_sur"].median()})
        for n in NAMES:
            for meas, _ in MEAS:
                rows.append({"timepoint": a, "map": n, "measure": meas, "real": d[f"{n}_{meas}_real"].median(),
                             "surrogate": d[f"{n}_{meas}_sur"].median()})
    L = pd.DataFrame(rows); L["ratio"] = L.surrogate / L.real
    L.to_csv(os.path.join(OUT, "levels_real_vs_surrogate.csv"), index=False)
    for meas in ["gev_total", "unlabeled", "coverage", "duration", "occurrence"]:
        t = L[L.measure == meas]
        print(f"\n  {meas}")
        print(t.pivot(index="map", columns="timepoint", values=["real", "surrogate", "ratio"])
              .reindex(columns=AGES, level=1).round(3).to_string())

    print("\nB. Individual differences: Spearman rho, real vs surrogate measure across recordings")
    rows = []
    for a in AGES:
        d = M[M.timepoint == a]
        for n in NAMES:
            for meas, _ in MEAS:
                x = d[[f"{n}_{meas}_real", f"{n}_{meas}_sur"]].dropna()
                rows.append({"timepoint": a, "map": n, "measure": meas,
                             "rho": x.corr(method="spearman").iloc[0, 1] if len(x) > 20 else np.nan})
    B = pd.DataFrame(rows); B.to_csv(os.path.join(OUT, "individual_real_vs_surrogate.csv"), index=False)
    print(B.pivot_table(index="map", columns=["measure", "timepoint"], values="rho")
          .reindex(index=NAMES).reindex(columns=[(m, a) for m, _ in MEAS for a in AGES]).round(2).to_string())

    print("\nC. Effects, real vs surrogate (same bootstrap resamples of children; 95% CI)")
    rng = np.random.default_rng(SEED)
    kids = np.sort(M.base_id.unique())
    W = rng.multinomial(len(kids), np.full(len(kids), 1 / len(kids)), size=N_BOOT).astype(float)
    one = np.ones((1, len(kids)))
    rows = []
    for n in NAMES:
        for meas, unit in MEAS:
            log = unit == "%"
            sr, ss = (child_stats(M, kids, f"{n}_{meas}_{x}", log) for x in ("real", "sur"))
            er, es = effects_vec(sr, one, log), effects_vec(ss, one, log)
            br, bs = effects_vec(sr, W, log), effects_vec(ss, W, log)
            for k in er:
                rows.append({"map": n, "measure": meas, "unit": unit, "effect": k,
                             "real": er[k][0], "surrogate": es[k][0],
                             "real_l95": np.nanpercentile(br[k], 2.5), "real_u95": np.nanpercentile(br[k], 97.5),
                             "sur_l95": np.nanpercentile(bs[k], 2.5), "sur_u95": np.nanpercentile(bs[k], 97.5),
                             "diff_l95": np.nanpercentile(br[k] - bs[k], 2.5),
                             "diff_u95": np.nanpercentile(br[k] - bs[k], 97.5)})
    E = pd.DataFrame(rows)
    E["real_credible"] = (E.real_l95 > 0) | (E.real_u95 < 0)
    E["pct_reproduced"] = np.where(E.real_credible, 100 * E.surrogate / E.real, np.nan)
    E["differs"] = (E.diff_l95 > 0) | (E.diff_u95 < 0)
    E.to_csv(os.path.join(OUT, "effects_real_vs_surrogate.csv"), index=False)
    for meas, unit in MEAS:
        t = E[(E.measure == meas) & E.real_credible].copy()
        if not len(t):
            continue
        t["real_eff"] = [f"{r:+.2f} [{l:+.2f},{u:+.2f}]" for r, l, u in zip(t.real, t.real_l95, t.real_u95)]
        t["sur_eff"] = [f"{r:+.2f} [{l:+.2f},{u:+.2f}]" for r, l, u in zip(t.surrogate, t.sur_l95, t.sur_u95)]
        print(f"\n  {meas} ({unit}); credible real effects only")
        print(t[["map", "effect", "real_eff", "sur_eff", "pct_reproduced", "differs"]].round({"pct_reproduced": 0})
              .to_string(index=False))
    s = E[E.real_credible].groupby(E.effect.str.split().str[0]).agg(
        n=("pct_reproduced", "size"), median_pct_reproduced=("pct_reproduced", "median"),
        n_real_differs_from_surrogate=("differs", "sum"))
    print("\n  Summary (credible real effects):"); print(s.round(0).to_string())
    print(f"\nTables: {OUT}")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if "summarise" not in ARGS:
        run_all()
    summarise()
