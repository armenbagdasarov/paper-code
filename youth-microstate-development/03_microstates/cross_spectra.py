"""
cross_spectra.py
================
Cross-spectral matrices of every analysed recording (Supplementary Methods
S16), used by eigenmodes.py and brain_age_surrogate_gap.py.

Per recording (the 120 trimmed 1-s epochs, with the same spatial filter and
average reference as the backfit): complex 32 x 32 cross-spectral matrix at
1-20 Hz (Hann window, 1-Hz bins), averaged over epochs.

Input:  OUTPUT_ROOT/backfit/7map/backfit_7map.csv (analysed recordings),
        TRIM_ROOT/<tp>/<cond>/*_trimmed120.set
Output: OUTPUT_ROOT/eigenmodes/csd/<tp>_<cond>__<recording>.npz
Finished recordings are skipped on re-runs.

Usage:
  python cross_spectra.py
"""
import glob
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from config import OUTPUT_ROOT, TRIM_ROOT, TIMEPOINTS, CONDITIONS, TOTAL_CORES

SAMPLE = os.path.join(OUTPUT_ROOT, "backfit", "7map", "backfit_7map.csv")
CACHE = os.path.join(OUTPUT_ROOT, "eigenmodes", "csd")
F = np.arange(1, 21)   # 1-Hz bins, 1-20 Hz


def csd_one(task):
    tp, cond, path = task
    name = os.path.basename(path)[:-4]
    out = os.path.join(CACHE, f"{tp}_{cond}__{name}.npz")
    if os.path.exists(out):
        return "skip"
    try:
        import mne
        from mne.channels import find_ch_adjacency
        from microstate_utils import apply_spatial_filter_fixed
        ep = mne.io.read_epochs_eeglab(path, verbose="ERROR")
        ep.pick("eeg")
        adj, _ = find_ch_adjacency(ep.info, "eeg")
        apply_spatial_filter_fixed(ep, adjacency=adj, n_jobs=1)
        X = ep.get_data()
        X = X - X.mean(1, keepdims=True)                       # average reference
        Y = np.fft.rfft(X * np.hanning(X.shape[2]), axis=2)
        fr = np.fft.rfftfreq(X.shape[2], 1 / ep.info["sfreq"])
        Y = Y[:, :, [int(np.argmin(abs(fr - f))) for f in F]]
        C = np.einsum("eif,ejf->fij", Y, Y.conj()) / len(Y)    # frequency x channel x channel
        np.savez(out, C=C.astype(np.complex64), ch=np.array(ep.ch_names))
        return "ok"
    except Exception as e:
        return f"FAILED {name}: {e}\n{traceback.format_exc()}"


def main():
    os.makedirs(CACHE, exist_ok=True)
    t0 = time.time()
    smp = pd.read_csv(SAMPLE, usecols=["participant_id", "timepoint", "condition"])
    keep = {f"{r.timepoint}_{r.condition}__{r.participant_id}_{r.condition}_trimmed120" for r in smp.itertuples()}
    tasks = []
    for tp in TIMEPOINTS:
        for c in CONDITIONS:
            fs = sorted(glob.glob(os.path.join(TRIM_ROOT, tp, c, "*.set")))
            tasks += [(tp, c, f) for f in fs if f"{tp}_{c}__{os.path.basename(f)[:-4]}" in keep]
    print(f"{len(tasks)} recordings ({len(keep)} expected), {TOTAL_CORES} workers", flush=True)
    if len(tasks) != len(keep):
        raise SystemExit("Not every analysed recording was found in the trimmed-data folders.")
    done, failed = 0, 0
    with ProcessPoolExecutor(TOTAL_CORES) as ex:
        for r in ex.map(csd_one, tasks, chunksize=4):
            done += 1
            if r.startswith("FAILED"):
                failed += 1
                print(r, flush=True)
            if done % 500 == 0:
                print(f"  {done}/{len(tasks)}  {time.time() - t0:.0f} s", flush=True)
    print(f"Cross-spectra done in {(time.time() - t0) / 60:.1f} min. Output: {CACHE}")
    if failed:
        sys.exit(f"{failed} recordings failed -- re-run to retry them.")


if __name__ == "__main__":
    main()
