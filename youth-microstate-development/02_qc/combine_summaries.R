# =========================================================
# combine_summaries.R -- merge per-recording logs after a parallel run
#
# prep_data.m and process_data.m write one summary CSV per recording.
# When they run as several parallel processes (run_pipeline.sh), each
# process also writes partial combined files to a shards/ subfolder. This
# script rebuilds, for each timepoint, the combined files from the
# per-recording CSVs and the shard error logs:
#   01_prep/<tp>/trial_info/all_participants_<tp>_coherence_summary.csv
#   01_prep/<tp>/trial_info/<tp>_error_log.csv
#   02_preprocessed/<tp>/summaries/all_participants_<tp>_preprocessing_summary.csv
#   02_preprocessed/<tp>/summaries/<tp>_error_log.csv
# The result is the same whatever the number of parallel processes.
#
# Usage: Rscript combine_summaries.R prep          (after prep_data.m)
#        Rscript combine_summaries.R preprocessed  (after process_data.m)
# =========================================================

source("qc_config.R")
suppressPackageStartupMessages({ library(readr); library(dplyr) })

stage <- commandArgs(trailingOnly = TRUE)[1]
if (is.na(stage) || !stage %in% c("prep", "preprocessed")) {
  stop("Usage: Rscript combine_summaries.R prep|preprocessed")
}

timepoints <- c("5m", "10m", "3y")

read_chr <- function(f) read_csv(f, col_types = cols(.default = col_character()),
                                 na = c("", "NA", "NaN"), progress = FALSE)

for (tp in timepoints) {
  if (stage == "prep") {
    dir_sum   <- file.path(prep_dir, tp, "trial_info")
    pattern   <- "_coherence_summary\\.csv$"
    out_name  <- paste0("all_participants_", tp, "_coherence_summary.csv")
  } else {
    dir_sum   <- file.path(preproc_dir, tp, "summaries")
    pattern   <- "_preprocessing_summary\\.csv$"
    out_name  <- paste0("all_participants_", tp, "_preprocessing_summary.csv")
  }
  if (!dir.exists(dir_sum)) { message("No folder for ", tp, ": ", dir_sum); next }

  files <- list.files(dir_sum, pattern = pattern, full.names = TRUE)
  files <- files[!startsWith(basename(files), "all_participants_")]
  combined <- bind_rows(lapply(files, read_chr)) %>% arrange(participant_id)
  write_csv(combined, file.path(dir_sum, out_name), na = "NaN")

  shard_errors <- list.files(file.path(dir_sum, "shards"),
                             pattern = paste0("^", tp, "_error_log_shard[0-9]+\\.csv$"),
                             full.names = TRUE)
  err_file <- file.path(dir_sum, paste0(tp, "_error_log.csv"))
  if (length(shard_errors)) {
    errors <- bind_rows(lapply(shard_errors, read_chr)) %>% arrange(participant_id)
    write_csv(errors, err_file, na = "")
  }

  message(sprintf("%s %s: %d recordings, %d errors", stage, tp, nrow(combined),
                  if (length(shard_errors)) nrow(errors) else 0L))
}
