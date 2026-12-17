# =========================================================
# qc_config.R -- paths for combine_summaries.R, eeg_qc1.R and eeg_qc2.R
#
# Edit the paths below, or put machine-specific values in
# qc_config_local.R (same folder, not part of the repository), which is
# sourced after the defaults and before the output folders are derived.
# out_root must be the same folder as out_root in preproc_config.m.
# Scripts are run from this folder.
# =========================================================

# Root folder for all outputs (see preproc_config.m for the layout)
out_root <- file.path("..", "data", "derivatives")

# YOUth data files (obtained through the YOUth data request procedure).
# Empty = <out_root>/00_inputs/<file name>
participant_info_path <- ""   # participant_information.xlsx
birth_info_path       <- ""   # birth_info.csv
demo_info_path        <- ""   # demo_info_clean.csv

# Machine-specific overrides
if (file.exists("qc_config_local.R")) source("qc_config_local.R")

inputs_dir <- file.path(out_root, "00_inputs")
if (participant_info_path == "") participant_info_path <- file.path(inputs_dir, "participant_information.xlsx")
if (birth_info_path == "")       birth_info_path       <- file.path(inputs_dir, "birth_info.csv")
if (demo_info_path == "")        demo_info_path        <- file.path(inputs_dir, "demo_info_clean.csv")

# Output folders
prep_dir    <- file.path(out_root, "01_prep")
preproc_dir <- file.path(out_root, "02_preprocessed")
qc1_dir     <- file.path(out_root, "03_qc1")
trim_dir    <- file.path(out_root, "04_trimmed")
qc2_dir     <- file.path(out_root, "05_qc2")
