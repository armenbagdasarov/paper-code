# =========================================================================
# config.R -- paths for the R analysis scripts in this folder
#
# Same folders as config.py:
#   preproc_root  output folder of the preprocessing pipeline
#                 (out_root in 01_preprocessing/preproc_config.m)
#   output_root   folder for all analysis outputs (OUTPUT_ROOT in config.py)
# Defaults are relative to the repository. Machine-specific paths go in
# config_local.R in this folder (not part of the repository).
# Scripts are run from this folder.
# =========================================================================

preproc_root <- file.path("..", "data", "derivatives")
output_root  <- file.path("..", "data", "microstates")

if (file.exists("config_local.R")) source("config_local.R")

roster_path           <- file.path(preproc_root, "05_qc2", "microstate_roster.csv")
participant_info_path <- file.path(preproc_root, "00_inputs", "participant_information.xlsx")
preproc_summary_files <- Sys.glob(file.path(preproc_root, "02_preprocessed", "*", "summaries",
                                            "all_participants_*_preprocessing_summary.csv"))
backfit_dir  <- file.path(output_root, "backfit")
spectral_dir <- file.path(output_root, "spectral")
analysis_dir <- file.path(output_root, "analysis")
figures_dir  <- file.path(output_root, "figures")
