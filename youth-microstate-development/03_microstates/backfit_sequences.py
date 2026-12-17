"""
backfit_sequences.py
====================
Runs the 7-map backfit as backfit.py does (same
template, spatial filter, median-GFP normalisation, continuous runs, Besag
smoothing lambda = 10 over +/-3 samples, 7-sample (27.3 ms) minimum segment, edge rejection,
min_corr 0.50, smoothing capped at 1,000 iterations; the functions are
imported from that script) and saves the sample-by-sample output used by
the sequence, clustering and surrogate analyses:

  per recording, one compressed .npz in backfit/7map/sequences/:
    labels      int8    map index per sample (0..6 = S1..S5, Infant, M7;
                        -1 = unlabelled: below min_corr or an edge segment)
    gfp         float32 global field power per sample (median-GFP units)
    r_assigned  float16 |r| of each labelled sample with its map (NaN if unlabelled)
    r_best      float16 best |r| with any map, before smoothing and threshold
    run_starts  int32   first sample of each continuous run (runs are
                        concatenated; a run boundary is not a transition)
    sfreq, median_gfp, classes

Afterwards it checks that coverage recomputed from the saved labels matches
backfit_7map.csv for every recording, and writes where each map's samples
fall in each recording's own GFP distribution.

Usage:  python backfit_sequences.py   (after the 7map backfit)
Finished recordings are skipped on re-runs.

Paper: Results (The developing Infant map: sequence and GFP analyses);
input to the clustering and surrogate analyses.
"""

import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

sys.argv = [sys.argv[0], "7map"]           # the backfit module reads its template from argv
import backfit as bf   # same functions, settings and smoothing patch

SEQ_DIR = os.path.join(bf.OUT_DIR, "sequences")
NAMES = ["S1", "S2", "S3", "S4", "S5", "Infant", "M7"]


def seq_path(task):
    return os.path.join(SEQ_DIR, f"{task['timepoint']}_{task['condition']}__{task['participant_id']}.npz")


def process_one(task, adjacency):
    out = seq_path(task)
    if os.path.exists(out):
        return f"[SKIP] {os.path.basename(out)}"
    try:
        ModK = bf.load_template()
        epochs = bf.load_and_spatial_filter(task["set_path"], n_jobs=1, adjacency=adjacency)
        if len(task["orig_indices"]) != len(epochs):
            return f"[FAILED] {os.path.basename(out)}: continuity length mismatch"
        sfreq = epochs.info["sfreq"]
        hw = int(round(bf.HALF_WINDOW_MS / 1000 * sfreq))
        minseg = int(round(bf.MIN_SEGMENT_MS / 1000 * sfreq))
        norm_epochs, median_gfp = bf.normalize_by_median_gfp(epochs)
        centers = ModK.cluster_centers_
        cn = centers - centers.mean(1, keepdims=True); cn /= np.linalg.norm(cn, axis=1, keepdims=True)
        L, G, RA, RB, starts, pos = [], [], [], [], [], 0
        for a, b in bf.find_continuous_runs(task["orig_indices"], task["seg_numbers"]):
            raw = bf.build_raw_from_run(norm_epochs, a, b)
            seg = ModK.predict(raw, factor=bf.BESAG_FACTOR, half_window_size=hw, min_segment_length=minseg,
                               reject_edges=True, min_corr=bf.MIN_CORR)
            data, labels = raw.get_data(), np.asarray(seg.labels)
            dc = data - data.mean(0, keepdims=True)
            rb = np.abs(cn @ (dc / np.linalg.norm(dc, axis=0, keepdims=True))).max(0)
            starts.append(pos); pos += data.shape[1]
            L.append(labels.astype(np.int8)); G.append(data.std(0).astype(np.float32))
            RA.append(bf.compute_timepoint_correlations(data, centers, labels).astype(np.float16))
            RB.append(rb.astype(np.float16))
        tmp = out + f".{os.getpid()}.tmp.npz"
        np.savez_compressed(tmp, labels=np.concatenate(L), gfp=np.concatenate(G), r_assigned=np.concatenate(RA),
                            r_best=np.concatenate(RB), run_starts=np.array(starts, np.int32), sfreq=sfreq,
                            median_gfp=median_gfp, classes=np.array(NAMES))
        os.replace(tmp, out)
        return f"[DONE] {os.path.basename(out)}"
    except Exception as e:
        return f"[FAILED] {os.path.basename(out)}: {e}\n{traceback.format_exc()}"


def verify_and_summarise(tasks):
    bfc = pd.read_csv(os.path.join(bf.OUT_DIR, "backfit_7map.csv"))
    bfc = bfc.rename(columns={c: c.replace("3y_", "M7_", 1) for c in bfc.columns if c.startswith("3y_")})
    bfc["key"] = bfc.timepoint + "_" + bfc.condition + "__" + bfc.participant_id.astype(str).str.strip()
    bfc = bfc.set_index("key")
    diffs, rows = [], []
    for t in tasks:
        p = seq_path(t)
        if not os.path.exists(p):
            continue
        z = np.load(p)
        lab, gfp = z["labels"], z["gfp"]
        key = os.path.basename(p)[:-4]
        n_lab = (lab >= 0).sum()
        if key in bfc.index and n_lab:
            cov = np.array([(lab == k).sum() / n_lab for k in range(7)])
            ref = bfc.loc[key, [f"{n}_timecov" for n in NAMES]].values.astype(float)
            diffs.append(np.nanmax(np.abs(cov - ref)))
        # GFP percentile of every sample within this recording
        pct = (np.argsort(np.argsort(gfp)) + 0.5) / len(gfp) * 100
        row = {"timepoint": t["timepoint"], "condition": t["condition"]}
        for k, n in enumerate(NAMES + ["unlabelled"]):
            m = lab == (k if n != "unlabelled" else -1)
            row[n] = np.median(pct[m]) if m.any() else np.nan
        rows.append(row)
    if diffs:
        d = np.array(diffs)
        print(f"\nCheck against backfit_7map.csv ({len(d)} recordings): max |coverage difference| "
              f"median {np.median(d):.2e}, worst {d.max():.2e} "
              f"({'identical' if d.max() < 1e-6 else 'NOT identical: check the backfit settings'})")
    g = pd.DataFrame(rows)
    out = g.groupby("timepoint")[NAMES + ["unlabelled"]].median().reindex(["5m", "10m", "3y"]).round(1)
    out.to_csv(os.path.join(SEQ_DIR, "..", "gfp_percentile_by_class.csv"))
    print("\nMedian within-recording GFP percentile of each map's samples (50 = typical; low = weak-field moments):")
    print(out.to_string())


def main():
    os.makedirs(SEQ_DIR, exist_ok=True)
    roster = pd.read_csv(bf.ROSTER_PATH, dtype=str)
    for c in roster.columns:
        roster[c] = roster[c].str.strip()
    tasks = bf.build_tasks(roster, bf.load_continuity())
    ref = sorted(tasks, key=lambda t: (f"eeg_{t['timepoint']}_{t['condition']}", os.path.basename(t["set_path"])))[0]
    adjacency = bf.compute_reference_adjacency(ref["set_path"])
    print(f"Recordings: {len(tasks)}; adjacency reference {os.path.basename(ref['set_path'])}; "
          f"{bf.N_WORKERS} workers\nOutput: {SEQ_DIR}\n")
    start, counts = time.time(), {"DONE": 0, "SKIP": 0, "FAILED": 0}
    with ProcessPoolExecutor(max_workers=bf.N_WORKERS) as ex:
        futures = [ex.submit(process_one, t, adjacency) for t in tasks]
        for i, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            counts[res[1:res.index("]")]] += 1
            if not res.startswith("[SKIP]") and (i % 200 == 0 or res.startswith("[FAILED]")):
                print(f"({i}/{len(tasks)}) {res}", flush=True)
    print(f"\nFinished: {counts['DONE']} done, {counts['SKIP']} skipped, {counts['FAILED']} failed; "
          f"{(time.time() - start) / 60:.1f} min")
    verify_and_summarise(tasks)


if __name__ == "__main__":
    main()
