"""
stage1_individual_maps.py
=========================
Runs Stage 1 (per-recording clustering) for every recording on the
microstate roster, across all timepoint/condition folders, in parallel,
using a process pool: N_WORKERS
recordings are processed simultaneously, each using N_JOBS_PER_TASK cores
(set in config.py).

Only files listed in microstate_roster.csv (eeg_qc2.R) are processed. If a
roster file is not found on disk, the script stops and lists it.

Method (per recording and condition): pycrostates spatial filter (with the
tie-handling fix in microstate_utils.py and one shared adjacency
matrix), GFP peaks (minimum distance 3 samples), 50 random resamples
covering 95% of the peaks, and modified k-means (k = 4-7, 50
initialisations) on each resample.

Output: OUTPUT_ROOT/stage1/eeg_<tp>_<cond>/<file>_stage1_centers_k<k>.npy
(channels x maps; 50 resamples x k maps), per-recording and shared info.pkl,
stage1_run_info.json (parameters and software versions) and, if any,
stage1_failed.csv.

Usage:  python stage1_individual_maps.py
Recordings with all K_RANGE files present are skipped, so the script can be
restarted after an interruption.

Paper: Methods (Microstate analysis).
"""

import csv
import os
import pickle
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from config import (
    K_RANGE,
    RANDOM_STATE,
    N_EPOCHS_STAGE1,
    COVERAGE_STAGE1,
    N_INIT,
    N_JOBS_PER_TASK,
    N_WORKERS,
    ROSTER_PATH,
    STAGE1_ROOT,
    build_subject_task_list,
)
from microstate_utils import (
    subject_id_from_path,
    load_and_spatial_filter,
    stage1_individual_clustering,
    compute_reference_adjacency,
)



# ---------------------------------------------------------------------------
# Roster
# ---------------------------------------------------------------------------
def load_roster_files(path):
    """Set of trimmed .set file names (social + nonsocial) on the roster."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Roster not found: {path} (written by eeg_qc2.R)")
    files, n_rows = set(), 0
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        missing_cols = {"social_file", "nonsocial_file"} - set(reader.fieldnames or [])
        if missing_cols:
            raise ValueError(f"Roster is missing column(s) {missing_cols}; found {reader.fieldnames}")
        for row in reader:
            n_rows += 1
            files.add(row["social_file"].strip())
            files.add(row["nonsocial_file"].strip())
    print(f"Roster: {n_rows} recordings -> {len(files)} condition files ({path})")
    return files


def filter_tasks_to_roster(tasks, roster_files):
    kept = [t for t in tasks if os.path.basename(t[2]) in roster_files]
    found = {os.path.basename(t[2]) for t in kept}
    missing = sorted(roster_files - found)
    n_ignored = len(tasks) - len(kept)
    print(f"Files found in the data folders: {len(tasks)}; on roster: {len(kept)}; "
          f"ignored (not on roster): {n_ignored}")
    if missing:
        raise RuntimeError(
            f"{len(missing)} roster file(s) were not found in any data folder "
            f"(check FOLDERS in config.py). First few:\n  " + "\n  ".join(missing[:20])
        )
    if len(found) != len(kept):
        raise RuntimeError("The same roster file name was found in more than one folder -- check FOLDERS.")
    # Deterministic order -> the reference adjacency always comes from the same file
    return sorted(kept, key=lambda t: (t[0], os.path.basename(t[2])))


# ---------------------------------------------------------------------------
# Run record (parameters + software versions, for the methods section)
# ---------------------------------------------------------------------------
def write_run_info(tasks):
    import json, platform, datetime, hashlib
    import mne, pycrostates
    with open(ROSTER_PATH, "rb") as f:
        roster_md5 = hashlib.md5(f.read()).hexdigest()
    run_info = {
        "started": datetime.datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "numpy": np.__version__, "mne": mne.__version__, "pycrostates": pycrostates.__version__,
        "roster_path": ROSTER_PATH, "roster_md5": roster_md5, "n_condition_files": len(tasks),
        "K_RANGE": list(K_RANGE), "N_EPOCHS_STAGE1": N_EPOCHS_STAGE1,
        "COVERAGE_STAGE1": COVERAGE_STAGE1, "N_INIT": N_INIT, "RANDOM_STATE": RANDOM_STATE,
        "gfp_min_peak_distance_samples": 3,
        "spatial_filter": "pycrostates-style, tie-fixed, shared adjacency from " + os.path.basename(tasks[0][2]),
    }
    path = os.path.join(STAGE1_ROOT, "stage1_run_info.json")
    with open(path, "w") as f:
        json.dump(run_info, f, indent=2)
    print(f"Run parameters and versions written to {path}")


# ---------------------------------------------------------------------------
# One recording
# ---------------------------------------------------------------------------
def process_one_subject(task, adjacency):
    label, data_dir, set_path = task
    subject_id = subject_id_from_path(set_path)
    out_dir = os.path.join(STAGE1_ROOT, label)
    os.makedirs(out_dir, exist_ok=True)

    out_paths = {k: os.path.join(out_dir, f"{subject_id}_stage1_centers_k{k}.npy") for k in K_RANGE}
    if all(os.path.exists(p) for p in out_paths.values()):
        return f"[SKIP] {label} / {subject_id} (already done)"

    try:
        epochs = load_and_spatial_filter(set_path, n_jobs=N_JOBS_PER_TASK, adjacency=adjacency)
        subject_centers_by_k, info = stage1_individual_clustering(
            epochs, subject_id, K_RANGE, N_EPOCHS_STAGE1, COVERAGE_STAGE1,
            N_INIT, RANDOM_STATE, n_jobs=N_JOBS_PER_TASK,
        )

        # Write to a temp name, then rename, so a crash never leaves a
        # half-written .npy that the skip check would treat as finished
        for k in K_RANGE:
            tmp = out_paths[k] + ".tmp.npy"
            np.save(tmp, subject_centers_by_k[k])
            os.replace(tmp, out_paths[k])

        # One info file per recording, plus the shared folder-level info.pkl
        # that Stage 2 reads (channel info is identical for every recording).
        # Both written via temp + rename so parallel workers can't corrupt them.
        for name in (f"{subject_id}_stage1_info.pkl", "info.pkl"):
            final = os.path.join(out_dir, name)
            tmp = f"{final}.{os.getpid()}.tmp"
            with open(tmp, "wb") as f:
                pickle.dump(info, f)
            os.replace(tmp, final)

        return f"[DONE] {label} / {subject_id}"
    except Exception as e:
        return f"[FAILED] {label} / {subject_id}: {e}\n{traceback.format_exc()}"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print(f"Output folder: {STAGE1_ROOT}")
    os.makedirs(STAGE1_ROOT, exist_ok=True)

    roster_files = load_roster_files(ROSTER_PATH)
    tasks = filter_tasks_to_roster(build_subject_task_list(), roster_files)
    write_run_info(tasks)

    by_label = {}
    for label, _, _ in tasks:
        by_label[label] = by_label.get(label, 0) + 1
    for label in sorted(by_label):
        print(f"  {label}: {by_label[label]}")

    print(f"\nRunning {len(tasks)} recordings with {N_WORKERS} parallel workers "
          f"({N_JOBS_PER_TASK} cores each, {N_WORKERS * N_JOBS_PER_TASK} cores total)\n")

    _, _, reference_set_path = tasks[0]
    print(f"Computing ONE fixed reference adjacency matrix from {os.path.basename(reference_set_path)} "
          "to reuse for every recording...")
    adjacency = compute_reference_adjacency(reference_set_path)
    print("Reference adjacency computed.\n")

    start = time.time()
    counts = {"DONE": 0, "SKIP": 0, "FAILED": 0}
    failed = []

    with ProcessPoolExecutor(max_workers=N_WORKERS) as executor:
        futures = {executor.submit(process_one_subject, task, adjacency): task for task in tasks}
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            print(f"({i}/{len(tasks)}) {result}", flush=True)
            status = result[1:result.index("]")]
            counts[status] = counts.get(status, 0) + 1
            if status == "FAILED":
                label, _, set_path = futures[future]
                failed.append((label, os.path.basename(set_path), result.splitlines()[0]))

    if failed:
        fail_path = os.path.join(STAGE1_ROOT, "stage1_failed.csv")
        with open(fail_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["folder", "file", "error"])
            w.writerows(failed)
        print(f"\nFailed recordings listed in {fail_path}")

    elapsed = time.time() - start
    print(f"\nStage 1 complete: {counts['DONE']} done, {counts['SKIP']} skipped (already done), "
          f"{counts['FAILED']} failed. Elapsed: {elapsed / 60:.1f} minutes.")
    if counts["FAILED"]:
        print("Re-run this script to retry only the failed/incomplete recordings.")


if __name__ == "__main__":
    main()
