"""
config.py
=========
Shared configuration for the microstate and spectral analyses. Every
analysis script imports its paths and settings from here.

Paths
-----
PREPROC_ROOT  output folder of the preprocessing pipeline (out_root in
              01_preprocessing/preproc_config.m). Read from it:
                05_qc2/microstate_roster.csv                 recordings analysed
                04_trimmed/<tp>/<cond>/*_trimmed120.set      EEG
                04_trimmed/<tp>/qc2_metrics/*_qc2_output.csv epoch continuity, QC2 metrics
                02_preprocessed/<tp>/summaries/*.csv         preprocessing indices
              and 00_inputs/participant_information.xlsx (age, sex).
OUTPUT_ROOT   folder for all analysis outputs:
                stage1/eeg_<tp>_<cond>/   Stage 1 maps per recording
                stage2/                   group templates, number of maps, template checks
                backfit/                  backfit measures and label sequences
                spectral/                 spectral analyses and surrogates
                analysis/                 analysis file, models, child-level analyses
                figures/                  figures

Defaults are relative to the repository (../data/...). Machine-specific
paths go in config_local.py in this folder (not part of the
repository); any name defined there replaces the default below.
"""

import os

HERE = os.path.dirname(os.path.abspath(__file__))

PREPROC_ROOT = os.path.join(HERE, "..", "data", "derivatives")
OUTPUT_ROOT = os.path.join(HERE, "..", "data", "microstates")

# Cores available for parallel work (each recording or fit is one task)
TOTAL_CORES = max(1, (os.cpu_count() or 2) - 2)
N_JOBS_PER_TASK = 4   # cores per Stage 1 recording / Stage 2 fit

try:
    from config_local import *  # noqa: F401,F403
except ImportError:
    pass

PREPROC_ROOT = os.path.normpath(PREPROC_ROOT)
OUTPUT_ROOT = os.path.normpath(OUTPUT_ROOT)
N_WORKERS = max(1, TOTAL_CORES // N_JOBS_PER_TASK)

ROSTER_PATH = os.path.join(PREPROC_ROOT, "05_qc2", "microstate_roster.csv")
PARTICIPANT_INFO_PATH = os.path.join(PREPROC_ROOT, "00_inputs", "participant_information.xlsx")
TRIM_ROOT = os.path.join(PREPROC_ROOT, "04_trimmed")
PREPROC_SUMMARY_GLOB = os.path.join(PREPROC_ROOT, "02_preprocessed", "*", "summaries",
                                    "all_participants_*_preprocessing_summary.csv")
STAGE1_ROOT = os.path.join(OUTPUT_ROOT, "stage1")

TIMEPOINTS = ["5m", "10m", "3y"]
CONDITIONS = ["social", "nonsocial"]

# (folder label, condition, folder with the trimmed .set files)
FOLDERS = [(f"eeg_{tp}", cond, os.path.join(TRIM_ROOT, tp, cond))
           for tp in TIMEPOINTS for cond in ("nonsocial", "social")]


def qc2_metrics_path(tp, cond):
    """QC2 table of one timepoint and condition (trim_and_qc2.m)."""
    return os.path.join(TRIM_ROOT, tp, "qc2_metrics", f"{tp}_{cond}_qc2_output.csv")


def stage1_dir(tp, cond):
    """Folder with the Stage 1 maps of one timepoint and condition."""
    return os.path.join(STAGE1_ROOT, f"eeg_{tp}_{cond}")


# ---------------------------------------------------------------------------
# Microstate settings
# ---------------------------------------------------------------------------
K_RANGE = [4, 5, 6, 7]
RANDOM_STATE = 42

N_EPOCHS_STAGE1 = 50      # resamples per recording (Stage 1)
N_EPOCHS_STAGE2 = 100     # resamples of the pooled Stage 1 maps (Stage 2)
N_INIT = 50               # modified k-means initialisations
COVERAGE_STAGE1 = 0.95
COVERAGE_STAGE2 = 0.95

BESAG_FACTOR = 10         # backfit temporal smoothing (lambda)
HALF_WINDOW_MS = 12       # +/-3 samples at 256 Hz, i.e. a 7-sample (27.3 ms) window
MIN_SEGMENT_MS = 28       # 7 samples (27.3 ms) at 256 Hz


def folder_label(timepoint, condition):
    return f"{timepoint}_{condition}"


def build_subject_task_list():
    """Flat list of (label, data_dir, set_path) across all 6 folders and all
    .set files found. stage1_individual_maps.py filters this to the roster."""
    from microstate_utils import get_subject_files

    tasks = []
    for timepoint, condition, data_dir in FOLDERS:
        label = folder_label(timepoint, condition)
        for set_path in get_subject_files(data_dir):
            tasks.append((label, data_dir, set_path))
    return tasks
