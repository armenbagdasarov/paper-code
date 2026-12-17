"""
backfit.py
==========
Backfits a group template to every recording on the microstate
roster (5m, 10m, 3y; social and nonsocial) and writes one CSV of
per-recording microstate measures.

Templates (first command-line argument; default 7map):
  7map      stage2/template_7map/group_modk_k7.pkl
            S1-S5 shared by all ages + Infant map + M7 ("3y")   main analysis
  joint_k5  stage2/template_7map/group_modk_k5.pkl (joint k=5 maps, ordered as S1-S5)
            the five shared maps only (S1-S5)                    robustness check
  S1-S5 are the same maps, in the same order, in both templates.

Method
  - pycrostates spatial filter with one shared adjacency matrix (same
    reference file as Stage 1)
  - each recording divided by its median GFP
  - epochs joined only where they are continuous in the original recording:
    consecutive original epoch index and the same continuous run
    (kept_epoch_original_indices and kept_epoch_run_numbers in the QC2
    tables); every continuous run is backfit separately
  - predict(): Besag smoothing (BESAG_FACTOR, HALF_WINDOW_MS), minimum
    segment length (MIN_SEGMENT_MS), edge segments rejected, min_corr 0.50
  - Besag smoothing capped at 1,000 iterations (pycrostates' loop has no
    cap; non-converging stretches are counted per recording)
Measures per class: mean duration, occurrences per second, time coverage,
GEV and mean |r|; plus the unlabeled fraction (samples below min_corr).

Requires a pycrostates version whose ModKMeans.predict() has min_corr (see
the repository README).

Usage:  python backfit.py 7map
        python backfit.py joint_k5
Output: OUTPUT_ROOT/backfit/<template>/ (one .pkl per recording, the
combined backfit_<template>.csv and run_info.json). Finished recordings are
skipped on re-runs.

Paper: Methods (Microstate analysis); Results (Template fit; Development);
robustness analyses (joint_k5).
"""

import os
# One thread per worker process (prevents numpy/BLAS oversubscription)
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import hashlib
import inspect
import json
import pickle
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import mne
import pycrostates
from pycrostates.cluster import ModKMeans
from pycrostates.cluster._base import _BaseCluster
from scipy.signal import convolve2d

from config import (OUTPUT_ROOT, ROSTER_PATH, FOLDERS, BESAG_FACTOR, HALF_WINDOW_MS,
                          MIN_SEGMENT_MS, TOTAL_CORES, qc2_metrics_path)
from microstate_utils import (load_and_spatial_filter, normalize_by_median_gfp,
                                    compute_reference_adjacency)

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
STAGE2      = os.path.join(OUTPUT_ROOT, "stage2")
TEMPLATES = {
    "7map":     os.path.join(STAGE2, "template_7map", "group_modk_k7.pkl"),
    "joint_k5": os.path.join(STAGE2, "template_7map", "group_modk_k5.pkl"),
}
TEMPLATE_NAMES = {"7map": ["S1", "S2", "S3", "S4", "S5", "Infant", "3y"],
                  "joint_k5": ["S1", "S2", "S3", "S4", "S5"]}
CONDITIONS = ["social", "nonsocial"]
MIN_CORR = 0.50
N_WORKERS = TOTAL_CORES          # one core per recording
PYCROSTATES_COMMIT = "d81233a"   # pycrostates main-branch commit used (recorded in run_info.json)

TEMPLATE = sys.argv[1] if len(sys.argv) > 1 else "7map"
if TEMPLATE not in TEMPLATES:
    raise SystemExit(f"Unknown template '{TEMPLATE}'. Choose one of {list(TEMPLATES)}.")
MODK_PATH = TEMPLATES[TEMPLATE]
OUT_DIR = os.path.join(OUTPUT_ROOT, "backfit", TEMPLATE)


# ---------------------------------------------------------------------------
# Iteration cap for pycrostates' Besag smoothing loop
# ---------------------------------------------------------------------------
MAX_SMOOTH_ITER = 1000
_SMOOTH_STATS = {"nonconverged": 0}


def _smooth_segment_capped(data, states, labels, factor, tol, half_window_size):
    Ne, Nt = data.shape
    Nu = states.shape[0]
    Vvar = np.sum(data * data, axis=0)
    rmat = np.tile(np.arange(0, Nu), (Nt, 1)).T
    w = np.zeros((Nu, Nt))
    w[(rmat == labels)] = 1
    e = np.sum(Vvar - np.sum(np.dot(w.T, states).T * data, axis=0) ** 2) / (Nt * (Ne - 1))
    window = np.ones((1, 2 * half_window_size + 1))
    S0 = 0
    best_labels, best_Su = labels, np.inf
    for _ in range(MAX_SMOOTH_ITER):
        Nb = convolve2d(w, window, mode="same")
        x = (np.tile(Vvar, (Nu, 1)) - (np.dot(states, data)) ** 2) / (2 * e * (Ne - 1)) - factor * Nb
        labels = np.argmin(x, axis=0)
        w = np.zeros((Nu, Nt))
        w[(rmat == labels)] = 1
        Su = np.sum(Vvar - np.sum(np.dot(w.T, states).T * data, axis=0) ** 2) / (Nt * (Ne - 1))
        if np.abs(Su - S0) <= np.abs(tol * Su):
            return labels
        if Su < best_Su:
            best_labels, best_Su = labels, Su
        S0 = Su
    _SMOOTH_STATS["nonconverged"] += 1
    return best_labels


_BaseCluster._smooth_segment = staticmethod(_smooth_segment_capped)


# ---------------------------------------------------------------------------
# Template
# ---------------------------------------------------------------------------
def load_template():
    with open(MODK_PATH, "rb") as f:
        ModK = pickle.load(f)
    names = TEMPLATE_NAMES[TEMPLATE]
    if ModK.n_clusters != len(names):
        raise ValueError(f"{MODK_PATH} has {ModK.n_clusters} classes, expected {len(names)}.")
    ModK._cluster_names = list(names)
    return ModK


def check_shared_maps_identical():
    """S1-S5 of the 7-map template must be the joint k=5 maps in the same order."""
    with open(TEMPLATES["7map"], "rb") as f:
        a = pickle.load(f).cluster_centers_[:5]
    with open(TEMPLATES["joint_k5"], "rb") as f:
        b = pickle.load(f).cluster_centers_
    def nr(x):
        x = x - x.mean(1, keepdims=True)
        return x / np.linalg.norm(x, axis=1, keepdims=True)
    r = np.abs(np.sum(nr(a) * nr(b), axis=1))
    if not (r > 0.999).all():
        raise RuntimeError(f"S1-S5 differ between the two templates (|r| = {np.round(r, 4)}).")


# ---------------------------------------------------------------------------
# Inputs: roster, files, continuity
# ---------------------------------------------------------------------------
def folder_dir(tp, cond):
    for t, c, d in FOLDERS:
        if t == f"eeg_{tp}" and c == cond:
            return d
    raise KeyError(f"No folder for {tp} {cond} in FOLDERS")


def load_continuity():
    """{(tp, cond, participant_id): (orig_indices, run_numbers)} from the QC2 tables.
    run_numbers identify continuous stretches of recording (a video block,
    or part of a block when a pause was removed)."""
    out = {}
    for tp in ("5m", "10m", "3y"):
        for cond in CONDITIONS:
            p = qc2_metrics_path(tp, cond)
            df = pd.read_csv(p, dtype={"kept_epoch_original_indices": str, "kept_epoch_run_numbers": str})
            for r in df.itertuples():
                idx, seg = r.kept_epoch_original_indices, r.kept_epoch_run_numbers
                if isinstance(idx, str) and idx and isinstance(seg, str) and seg:
                    out[(tp, cond, r.participant_id.strip())] = (
                        np.array([int(float(x)) for x in idx.split(";")]),
                        np.array([int(float(x)) for x in seg.split(";")]))
    return out


def build_tasks(roster, continuity):
    tasks, missing = [], []
    for r in roster.itertuples():
        for cond in CONDITIONS:
            fname = getattr(r, f"{cond}_file")
            path = os.path.join(folder_dir(r.timepoint, cond), fname)
            key = (r.timepoint, cond, r.participant_id)
            if not os.path.exists(path):
                missing.append(f"file missing: {path}")
            elif key not in continuity:
                missing.append(f"no continuity info in QC2 table: {r.timepoint} {cond} {r.participant_id}")
            else:
                idx, seg = continuity[key]
                tasks.append({"participant_id": r.participant_id, "base_id": r.base_id,
                              "timepoint": r.timepoint, "condition": cond, "set_path": path,
                              "orig_indices": idx, "seg_numbers": seg})
    if missing:
        raise RuntimeError(f"{len(missing)} roster recording(s) cannot be backfit. First few:\n  "
                           + "\n  ".join(missing[:10]))
    return tasks


# ---------------------------------------------------------------------------
# Backfit
# ---------------------------------------------------------------------------
def find_continuous_runs(orig_indices, seg_numbers):
    """(start, end) of each stretch of consecutive original epochs within one
    continuous run; seg_numbers are the run numbers."""
    runs, start = [], 0
    for i in range(1, len(orig_indices)):
        if not (orig_indices[i] - orig_indices[i - 1] == 1 and seg_numbers[i] == seg_numbers[i - 1]):
            runs.append((start, i))
            start = i
    runs.append((start, len(orig_indices)))
    return runs


def build_raw_from_run(epochs, run_start, run_end):
    data = epochs.get_data()[run_start:run_end]
    n_ep, n_ch, n_times = data.shape
    return mne.io.RawArray(data.transpose(1, 0, 2).reshape(n_ch, n_ep * n_times), epochs.info, verbose="WARNING")


def compute_timepoint_correlations(data, centers, labels):
    dc_all = data - data.mean(axis=0, keepdims=True)
    dn_all = np.linalg.norm(dc_all, axis=0)
    cc = centers - centers.mean(axis=1, keepdims=True)
    cn = np.linalg.norm(cc, axis=1)
    corr = np.full(labels.shape, np.nan)
    valid = labels != -1
    if not np.any(valid):
        return corr
    lbl = labels[valid]
    with np.errstate(invalid="ignore", divide="ignore"):
        corr[valid] = np.abs(np.sum(dc_all[:, valid] * cc[lbl].T, axis=0) / (dn_all[valid] * cn[lbl]))
    return corr


def backfit_recording(epochs, ModK, orig_indices, seg_numbers):
    sfreq = epochs.info["sfreq"]
    half_window_size = int(round(HALF_WINDOW_MS / 1000 * sfreq))
    min_segment_length = int(round(MIN_SEGMENT_MS / 1000 * sfreq))
    _SMOOTH_STATS["nonconverged"] = 0
    norm_epochs, median_gfp = normalize_by_median_gfp(epochs)
    runs = find_continuous_runs(orig_indices, seg_numbers)
    names, centers = ModK.cluster_names, ModK.cluster_centers_

    durs = {n: [] for n in names}
    gev_num = {n: 0.0 for n in names}
    corr_sum = {n: 0.0 for n in names}
    n_cls = {n: 0 for n in names}
    gev_den = 0.0
    n_labeled = n_all = 0
    rec_time = 0.0

    for (a, b) in runs:
        raw = build_raw_from_run(norm_epochs, a, b)
        rec_time += raw.n_times / sfreq
        n_all += raw.n_times
        seg = ModK.predict(raw, factor=BESAG_FACTOR, half_window_size=half_window_size,
                           min_segment_length=min_segment_length, reject_edges=True, min_corr=MIN_CORR)
        params = seg.compute_parameters(return_dist=True)
        for n in names:
            if f"{n}_dist_durs" in params:
                durs[n].extend(list(params[f"{n}_dist_durs"]))
        data, labels = raw.get_data(), seg.labels
        gfp = data.std(axis=0)
        gev_den += np.sum(gfp ** 2)
        n_labeled += int(np.sum(labels != -1))
        corrs = compute_timepoint_correlations(data, centers, labels)
        for i, n in enumerate(names):
            m = labels == i
            if np.any(m):
                gev_num[n] += np.sum((gfp[m] * corrs[m]) ** 2)
                corr_sum[n] += np.sum(corrs[m])
                n_cls[n] += int(np.sum(m))

    res = {"median_gfp": median_gfp, "n_continuous_runs": len(runs),
           "total_recording_time_s": rec_time, "n_smooth_nonconverged": _SMOOTH_STATS["nonconverged"],
           "unlabeled": (n_all - n_labeled) / n_all if n_all else np.nan}
    for n in names:
        res[f"{n}_meandurs"] = np.mean(durs[n]) if durs[n] else np.nan
        res[f"{n}_occurrences"] = len(durs[n]) / n_labeled * sfreq if n_labeled else np.nan
        res[f"{n}_timecov"] = n_cls[n] / n_labeled if n_labeled else np.nan
        res[f"{n}_gev"] = gev_num[n] / gev_den if gev_den else np.nan
        res[f"{n}_mean_corr"] = corr_sum[n] / n_cls[n] if n_cls[n] else np.nan
    res["gev_total"] = sum(gev_num.values()) / gev_den if gev_den else np.nan
    return res


def process_one(task, adjacency):
    key = f"{task['timepoint']}_{task['condition']}__{task['participant_id']}"
    out_path = os.path.join(OUT_DIR, "recordings", f"{key}.pkl")
    if os.path.exists(out_path):
        return f"[SKIP] {key}"
    try:
        ModK = load_template()
        epochs = load_and_spatial_filter(task["set_path"], n_jobs=1, adjacency=adjacency)
        if len(task["orig_indices"]) != len(epochs):
            return f"[FAILED] {key}: continuity length {len(task['orig_indices'])} != {len(epochs)} epochs"
        res = backfit_recording(epochs, ModK, task["orig_indices"], task["seg_numbers"])
        res = {"participant_id": task["participant_id"], "base_id": task["base_id"],
               "timepoint": task["timepoint"], "condition": task["condition"],
               "template": TEMPLATE, **res}
        tmp = out_path + f".{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            pickle.dump(res, f)
        os.replace(tmp, out_path)
        return f"[DONE] {key}"
    except Exception as e:
        return f"[FAILED] {key}: {e}\n{traceback.format_exc()}"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    if "min_corr" not in inspect.signature(ModKMeans.predict).parameters:
        raise RuntimeError("This pycrostates version has no min_corr in predict(); see the README.")
    if not os.path.exists(MODK_PATH):
        raise FileNotFoundError(MODK_PATH)
    os.makedirs(os.path.join(OUT_DIR, "recordings"), exist_ok=True)
    check_shared_maps_identical()
    ModK = load_template()

    roster = pd.read_csv(ROSTER_PATH, dtype=str)
    for c in roster.columns:
        roster[c] = roster[c].str.strip()
    continuity = load_continuity()
    tasks = build_tasks(roster, continuity)

    # Same adjacency reference as Stage 1 (first file in folder-label / file-name order)
    ref = sorted(tasks, key=lambda t: (f"eeg_{t['timepoint']}_{t['condition']}", os.path.basename(t["set_path"])))[0]
    adjacency = compute_reference_adjacency(ref["set_path"])

    with open(MODK_PATH, "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    with open(ROSTER_PATH, "rb") as f:
        roster_md5 = hashlib.md5(f.read()).hexdigest()
    info = {"template": TEMPLATE, "template_path": MODK_PATH, "template_md5": md5,
            "classes": list(ModK.cluster_names), "min_corr": MIN_CORR, "besag_factor": BESAG_FACTOR,
            "half_window_ms": HALF_WINDOW_MS, "min_segment_ms": MIN_SEGMENT_MS,
            "max_smooth_iter": MAX_SMOOTH_ITER, "adjacency_reference": os.path.basename(ref["set_path"]),
            "pycrostates": pycrostates.__version__, "pycrostates_commit": PYCROSTATES_COMMIT,
            "mne": mne.__version__, "roster_md5": roster_md5, "n_recordings": len(tasks)}
    with open(os.path.join(OUT_DIR, "run_info.json"), "w") as f:
        json.dump(info, f, indent=2)

    print(f"Template: {TEMPLATE}  classes {list(ModK.cluster_names)}  ({MODK_PATH})")
    print(f"min_corr {MIN_CORR}; pycrostates {pycrostates.__version__} @ {PYCROSTATES_COMMIT}; mne {mne.__version__}")
    print(f"Recordings: {len(tasks)} (" + ", ".join(
        f"{tp} {c}: {sum(1 for t in tasks if t['timepoint'] == tp and t['condition'] == c)}"
        for tp in ("5m", "10m", "3y") for c in CONDITIONS) + ")")
    print(f"Adjacency reference: {info['adjacency_reference']}")
    print(f"Output: {OUT_DIR}\n{N_WORKERS} workers x 1 core\n")

    start, counts = time.time(), {"DONE": 0, "SKIP": 0, "FAILED": 0}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futures = [ex.submit(process_one, t, adjacency) for t in tasks]
        for i, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            print(f"({i}/{len(tasks)}) {res}", flush=True)
            counts[res[1:res.index("]")]] += 1
    print(f"\nBackfit finished: {counts['DONE']} done, {counts['SKIP']} skipped, {counts['FAILED']} failed. "
          f"Elapsed {(time.time() - start) / 60:.1f} min.")

    # Combine (roster recordings only)
    wanted = {f"{t['timepoint']}_{t['condition']}__{t['participant_id']}.pkl" for t in tasks}
    rows = []
    for fname in os.listdir(os.path.join(OUT_DIR, "recordings")):
        if fname in wanted:
            with open(os.path.join(OUT_DIR, "recordings", fname), "rb") as f:
                rows.append(pickle.load(f))
    if not rows:
        print("No finished recordings to combine -- check the [FAILED] messages above.")
        return
    df = pd.DataFrame(rows).sort_values(["timepoint", "condition", "participant_id"])
    csv = os.path.join(OUT_DIR, f"backfit_{TEMPLATE}.csv")
    df.to_csv(csv, index=False)
    print(f"Combined CSV: {csv}  ({len(df)} of {len(tasks)} recordings)")
    if len(df) < len(tasks):
        print("Some recordings are missing -- re-run to retry the failed ones.")


if __name__ == "__main__":
    main()
