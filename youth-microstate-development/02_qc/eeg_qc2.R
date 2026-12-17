# =========================================================================
# eeg_qc2.R -- second-stage quality control and the final microstate roster
#
# Runs after trim_and_qc2.m. Pipeline position:
#   eeg_qc1.R       -> recordings_to_process.csv  (eligibility, first-stage QC, duplicates)
#   trim_and_qc2.m  -> <tp>_<condition>_qc2_output.csv (trimmed files + QC metrics)
#   eeg_qc2.R       -> microstate_roster.csv      (recordings used in all microstate analyses)
#
# Steps
#   1. Check that every recording selected by eeg_qc1.R was trimmed and
#      saved in both conditions; recordings with a problem in either
#      condition are dropped from both.
#   2. Express six metrics as robust z-scores (median and scaled MAD)
#      within timepoint, pooling conditions:
#        max/median GFP, max/median channel RMS, GFP peaks per epoch,
#        mean GMD, GFP-GMD correlation, mean GMD around GFP peaks.
#   3. A recording with |z| > 3.5 on at least two metrics in either
#      condition is excluded from both conditions at that timepoint.
#   4. Write the roster of recordings that passed both stages.
#
# Inputs   04_trimmed/<tp>/qc2_metrics/<tp>_<condition>_qc2_output.csv
#          03_qc1/recordings_to_process.csv
# Outputs  05_qc2/qc2_exclusions_all_timepoints.csv (child x timepoint)
#          05_qc2/qc2_exclusion_log.csv            (recording, stage, reason)
#          05_qc2/microstate_roster.csv
#          05_qc2/qc2_metric_distributions_<tp>.pdf
#
# Paths are set in qc_config.R.
# Paper: Methods (EEG preprocessing) and Supplementary Methods
#        (second-stage quality control; sample flow).
# =========================================================================

source("qc_config.R")
library(tidyverse)

# -------------------------------------------------------------------------
# 0. SETTINGS
# -------------------------------------------------------------------------

allowlist_path     <- file.path(qc1_dir, "recordings_to_process.csv")   # from eeg_qc1.R
timepoint_levels   <- c("5m", "10m", "3y")
conditions         <- c("social", "nonsocial")
flag_threshold     <- 3.5     # |robust z| cutoff
min_metrics_failed <- 2       # exclusion rule: fail >= 2 metrics
write_output       <- TRUE

exclusions_file <- file.path(qc2_dir, "qc2_exclusions_all_timepoints.csv")
log_file        <- file.path(qc2_dir, "qc2_exclusion_log.csv")
roster_file     <- file.path(qc2_dir, "microstate_roster.csv")

metrics <- c(
  "max_median_GFP_ratio",
  "max_median_chan_RMSE_ratio",
  "gfp_peak_rate_per_epoch",
  "mean_GMD",
  "GFP_GMD_corr",
  "peak_GMD_mean"
)

metric_labels <- c(
  max_median_GFP_ratio       = "Max/Median GFP ratio\n(transient artifact)",
  max_median_chan_RMSE_ratio = "Max/Median channel RMSE ratio\n(residual noisy channel)",
  gfp_peak_rate_per_epoch    = "GFP peaks per epoch\n(sampling adequacy)",
  mean_GMD                   = "Mean GMD\n(overall topographic stability)",
  GFP_GMD_corr               = "GFP-GMD correlation\n(expect negative)",
  peak_GMD_mean              = "GMD around GFP peaks\n(peak instability)"
)

# MATLAB may write logicals as 1/0 or true/false -- normalize to TRUE/FALSE
to_bool <- function(x) if (is.logical(x)) x else as.numeric(as.character(x)) == 1

# -------------------------------------------------------------------------
# 1. LOAD -- all timepoints and conditions into one long table
# -------------------------------------------------------------------------

qc_files <- unlist(lapply(timepoint_levels, function(tp) {
  file.path(trim_dir, tp, "qc2_metrics",
            paste0(tp, "_", conditions, "_qc2_output.csv"))
}))
missing_files <- qc_files[!file.exists(qc_files)]
if (length(missing_files)) warning("QC2 file(s) not found: ", paste(missing_files, collapse = ", "))
qc_files <- qc_files[file.exists(qc_files)]

qc_all <- qc_files %>%
  map_dfr(~ read_csv(.x, show_col_types = FALSE,
                     col_types = cols(kept_epoch_original_indices = col_character(),
                                      kept_epoch_segment_numbers  = col_character(),
                                      kept_epoch_run_numbers      = col_character(),
                                      .default = col_guess()))) %>%
  mutate(
    timepoint        = factor(timepoint, levels = timepoint_levels),
    excluded_apriori = to_bool(excluded_apriori),
    set_saved        = to_bool(set_saved)
  )

qc_all %>% count(timepoint, condition, excluded_apriori)
missing_tp <- setdiff(timepoint_levels, as.character(unique(qc_all$timepoint)))
if (length(missing_tp)) warning("No QC data found for: ", paste(missing_tp, collapse = ", "))

# -------------------------------------------------------------------------
# 1b. COMPLETENESS against the eeg_qc1.R allowlist
#     Every allowlisted recording must have a row in both conditions with
#     set_saved = TRUE and notes = "OK". Anything else (no file, processing
#     error, < 120 good epochs, save failed) makes the recording unusable,
#     and it is dropped from both conditions (the analysis is within-child
#     social vs nonsocial, and QC1 already required both conditions).
# -------------------------------------------------------------------------

allowlist <- read_csv(allowlist_path, show_col_types = FALSE) %>%
  mutate(participant_id = str_trim(participant_id), timepoint = str_trim(as.character(timepoint)))

processed <- qc_all %>%
  filter(!excluded_apriori) %>%
  mutate(timepoint = as.character(timepoint)) %>%
  select(participant_id, timepoint, condition, set_saved, notes)

completeness <- allowlist %>%
  crossing(condition = conditions) %>%
  left_join(processed, by = c("participant_id", "timepoint", "condition")) %>%
  mutate(problem = case_when(
    is.na(set_saved)            ~ "no QC2 row (file missing for this condition)",
    !set_saved                  ~ paste0("trimmed file not saved: ", notes),
    is.na(notes) | notes != "OK" ~ paste0("QC2 note: ", notes),
    TRUE                        ~ NA_character_
  ))

qc2_processing_problems <- completeness %>%
  filter(!is.na(problem)) %>%
  select(participant_id, timepoint, condition, problem)

cat("\nAllowlisted recordings x condition with a QC2 processing problem (expect 0):",
    nrow(qc2_processing_problems), "\n")
print(qc2_processing_problems, n = Inf)

# Processed recordings that are not on the allowlist (should be impossible)
not_allowlisted <- anti_join(processed %>% distinct(participant_id, timepoint), allowlist,
                             by = c("participant_id", "timepoint"))
if (nrow(not_allowlisted)) warning(nrow(not_allowlisted), " processed recording(s) are not on the allowlist -- was the allowlist changed after trim_and_qc2.m ran?")

# -------------------------------------------------------------------------
# 2. FILTER - usable recordings only (allowlisted, trimmed + saved in both
#    conditions, metrics computed) before looking at distributions
# -------------------------------------------------------------------------

problem_recordings <- qc2_processing_problems %>% distinct(participant_id, timepoint)

qc_kept <- qc_all %>%
  filter(!excluded_apriori, set_saved, notes == "OK") %>%
  anti_join(problem_recordings %>% mutate(timepoint = factor(timepoint, levels = timepoint_levels)),
            by = c("participant_id", "timepoint"))

qc_kept %>% count(timepoint, condition)

# -------------------------------------------------------------------------
# 3. RESHAPE - long format for faceted plotting
# -------------------------------------------------------------------------

qc_long <- qc_kept %>%
  select(participant_id, timepoint, condition, all_of(metrics)) %>%
  pivot_longer(cols = all_of(metrics), names_to = "metric", values_to = "value") %>%
  mutate(metric = factor(metric, levels = metrics, labels = metric_labels[metrics]))

# -------------------------------------------------------------------------
# 4. PLOT - one 2x3 panel per timepoint, condition as fill
# -------------------------------------------------------------------------

plot_qc_panel <- function(data, tp) {
  d <- data %>% filter(timepoint == tp)

  # Percentile lines computed within this timepoint, conditions pooled
  quantile_df <- d %>%
    group_by(metric) %>%
    summarise(
      p50 = median(value, na.rm = TRUE),
      p90 = quantile(value, 0.90, na.rm = TRUE),
      p95 = quantile(value, 0.95, na.rm = TRUE),
      p99 = quantile(value, 0.99, na.rm = TRUE),
      .groups = "drop"
    )

  ggplot(d, aes(x = value, fill = condition)) +
    geom_histogram(bins = 40, alpha = 0.6, position = "identity", color = "white") +
    geom_vline(data = quantile_df, aes(xintercept = p50), color = "black", linewidth = 0.4) +
    geom_vline(data = quantile_df, aes(xintercept = p90), color = "#DC143C", linetype = "dashed", linewidth = 0.4) +
    geom_vline(data = quantile_df, aes(xintercept = p95), color = "#DC143C", linetype = "solid", linewidth = 0.4) +
    geom_vline(data = quantile_df, aes(xintercept = p99), color = "#DC143C", linetype = "dotted", linewidth = 0.4) +
    facet_wrap(~ metric, scales = "free", ncol = 3) +
    labs(
      title = paste0("Second-stage QC metric distributions - ", tp,
                     " (n=", n_distinct(d$participant_id), ")"),
      subtitle = "black=median, red dashed/solid/dotted = 90th/95th/99th percentile (pooled across conditions)",
      x = NULL, y = "count", fill = "Condition"
    ) +
    theme_minimal(base_size = 11) +
    theme(legend.position = "top")
}

timepoints <- intersect(timepoint_levels, as.character(unique(qc_kept$timepoint)))
qc_panels  <- map(timepoints, ~ plot_qc_panel(qc_long, .x)) %>% set_names(timepoints)

walk(qc_panels, print)
if (write_output) {
  dir.create(qc2_dir, showWarnings = FALSE, recursive = TRUE)
  iwalk(qc_panels, ~ ggsave(file.path(qc2_dir, paste0("qc2_metric_distributions_", .y, ".pdf")),
                            .x, width = 11, height = 7))
}

# -------------------------------------------------------------------------
# 4b. CONDITION CHECK - conditions are pooled within timepoint; confirm
#     social and nonsocial don't diverge at any timepoint
# -------------------------------------------------------------------------

qc_long %>%
  group_by(timepoint, metric, condition) %>%
  summarise(median = median(value, na.rm = TRUE),
            mad    = mad(value, na.rm = TRUE),
            .groups = "drop") %>%
  pivot_wider(names_from = condition, values_from = c(median, mad)) %>%
  arrange(timepoint, metric) %>%
  print(n = Inf)

# -------------------------------------------------------------------------
# 5. SUMMARY STATS - median, MAD, percentiles per timepoint (conditions pooled)
# -------------------------------------------------------------------------

qc_summary <- qc_long %>%
  group_by(timepoint, metric) %>%
  summarise(
    n      = sum(!is.na(value)),
    median = median(value, na.rm = TRUE),
    mad    = mad(value, na.rm = TRUE),  # R's mad() already scales by 1.4826
    mean   = mean(value, na.rm = TRUE),
    sd     = sd(value, na.rm = TRUE),
    p90    = quantile(value, 0.90, na.rm = TRUE),
    p95    = quantile(value, 0.95, na.rm = TRUE),
    p99    = quantile(value, 0.99, na.rm = TRUE),
    .groups = "drop"
  )

print(qc_summary, n = Inf)

# -------------------------------------------------------------------------
# 5b. THRESHOLD SENSITIVITY -- % flagged at alternative robust-z cutoffs,
#     per metric per timepoint
# -------------------------------------------------------------------------

threshold_grid <- c(3.0, 3.5, 4.0)

qc_threshold_sensitivity <- qc_long %>%
  group_by(timepoint, metric) %>%
  mutate(
    med      = median(value, na.rm = TRUE),
    mad_val  = mad(value, na.rm = TRUE),
    robust_z = abs((value - med) / mad_val)
  ) %>%
  ungroup() %>%
  crossing(threshold = threshold_grid) %>%
  group_by(timepoint, metric, threshold) %>%
  summarise(
    n_flagged   = sum(robust_z > threshold, na.rm = TRUE),
    pct_flagged = round(100 * n_flagged / n(), 1),
    .groups = "drop"
  ) %>%
  arrange(timepoint, metric, threshold)

print(qc_threshold_sensitivity, n = Inf)

qc_threshold_sensitivity %>%
  select(-n_flagged) %>%
  pivot_wider(names_from = threshold, values_from = pct_flagged, names_prefix = "pct_at_") %>%
  arrange(timepoint, metric) %>%
  print(n = Inf)

# -------------------------------------------------------------------------
# 6. FLAGGING - robust z per metric, computed within timepoint
#    (conditions pooled; done on the wide table)
# -------------------------------------------------------------------------

qc_flagged <- qc_kept %>%
  group_by(timepoint) %>%
  mutate(across(
    all_of(metrics),
    ~ abs((.x - median(.x, na.rm = TRUE)) / mad(.x, na.rm = TRUE)) > flag_threshold,
    .names = "flag_{.col}"
  )) %>%
  ungroup() %>%
  mutate(
    n_metrics_flagged = rowSums(across(starts_with("flag_")), na.rm = TRUE),
    any_flagged       = n_metrics_flagged > 0
  )

qc_flagged %>%
  group_by(timepoint) %>%
  summarise(across(starts_with("flag_"), ~ sum(.x, na.rm = TRUE)), .groups = "drop")

qc_flagged %>%
  group_by(timepoint) %>%
  summarise(
    flagged_any_1 = sum(n_metrics_flagged >= 1),
    flagged_any_2 = sum(n_metrics_flagged >= 2),
    total_n       = n(),
    .groups = "drop"
  )

# -------------------------------------------------------------------------
# 7. FLAGGED RECORDINGS
# -------------------------------------------------------------------------

qc_flagged %>%
  select(participant_id, base_id, timepoint, condition, n_metrics_flagged, starts_with("flag_")) %>%
  filter(n_metrics_flagged > 0) %>%
  arrange(timepoint, desc(n_metrics_flagged)) %>%
  print(n = Inf)

# -------------------------------------------------------------------------
# 8. QC2 EXCLUSIONS - fail >= min_metrics_failed metrics, collapsed to
#    participant level within each timepoint: failing in either condition
#    excludes that participant from both conditions at that timepoint only
#    (other timepoints are judged on their own data).
# -------------------------------------------------------------------------

qc_final_exclusions <- qc_flagged %>%
  group_by(timepoint, base_id, participant_id) %>%
  summarise(
    excluded_final       = any(n_metrics_flagged >= min_metrics_failed),
    flagged_in_social    = any(condition == "social"    & n_metrics_flagged >= min_metrics_failed),
    flagged_in_nonsocial = any(condition == "nonsocial" & n_metrics_flagged >= min_metrics_failed),
    max_metrics_failed   = max(n_metrics_flagged),
    .groups = "drop"
  ) %>%
  filter(excluded_final) %>%
  arrange(timepoint, base_id)

print(qc_final_exclusions, n = Inf)
qc_final_exclusions %>% count(timepoint, name = "n_excluded")

# Recording-level log for the flowchart: processing problems + metric outliers
qc2_exclusion_log <- bind_rows(
  qc2_processing_problems %>%
    group_by(participant_id, timepoint) %>%
    summarise(reason = paste0(condition, ": ", problem, collapse = "; "), .groups = "drop") %>%
    mutate(stage = "QC2 processing"),
  qc_final_exclusions %>%
    transmute(participant_id, timepoint = as.character(timepoint), stage = "QC2 metrics",
              reason = paste0(">= ", min_metrics_failed, " metrics |robust z| > ", flag_threshold,
                              " (social: ", flagged_in_social, ", nonsocial: ", flagged_in_nonsocial, ")"))
) %>%
  mutate(timepoint = factor(timepoint, levels = timepoint_levels)) %>%
  arrange(timepoint, stage, participant_id)

qc2_exclusion_log %>% count(timepoint, stage)

# -------------------------------------------------------------------------
# 9. MICROSTATE ROSTER - allowlisted recordings that passed QC2
#    One row per recording (= participant x timepoint). Both conditions'
#    trimmed files are listed. All microstate analyses use this list.
# -------------------------------------------------------------------------

roster <- allowlist %>%
  anti_join(qc2_exclusion_log %>% mutate(timepoint = as.character(timepoint)) %>% distinct(participant_id, timepoint),
            by = c("participant_id", "timepoint")) %>%
  mutate(
    base_id        = str_extract(participant_id, "^[^_]+"),
    social_file    = paste0(participant_id, "_social_trimmed120.set"),
    nonsocial_file = paste0(participant_id, "_nonsocial_trimmed120.set"),
    timepoint      = factor(timepoint, levels = timepoint_levels)
  ) %>%
  select(participant_id, base_id, timepoint, social_file, nonsocial_file) %>%
  arrange(timepoint, participant_id)

# Checks: one recording per child per timepoint; roster + QC2 exclusions = allowlist
stopifnot(!any(duplicated(roster[c("base_id", "timepoint")])))

qc2_flow <- tibble(timepoint = timepoint_levels) %>%
  left_join(allowlist %>% count(timepoint, name = "allowlisted_qc1"), by = "timepoint") %>%
  left_join(qc2_exclusion_log %>% mutate(timepoint = as.character(timepoint)) %>%
              filter(stage == "QC2 processing") %>% count(timepoint, name = "qc2_processing"), by = "timepoint") %>%
  left_join(qc2_exclusion_log %>% mutate(timepoint = as.character(timepoint)) %>%
              filter(stage == "QC2 metrics") %>% count(timepoint, name = "qc2_metrics"), by = "timepoint") %>%
  left_join(roster %>% mutate(timepoint = as.character(timepoint)) %>% count(timepoint, name = "roster"), by = "timepoint") %>%
  mutate(across(-timepoint, ~ replace_na(.x, 0L)),
         check = allowlisted_qc1 - qc2_processing - qc2_metrics == roster)
print(qc2_flow)
if (!all(qc2_flow$check)) warning("Flow doesn't add up -- a recording may have both a processing problem and a metric flag.")

# Longitudinal overlap in the final roster
roster_ids <- split(roster$base_id, roster$timepoint)
cat("5m & 10m:", length(intersect(roster_ids[["5m"]], roster_ids[["10m"]])), "\n")
cat("3y & 10m:", length(intersect(roster_ids[["3y"]], roster_ids[["10m"]])), "\n")
cat("3y & 5m: ", length(intersect(roster_ids[["3y"]], roster_ids[["5m"]])),  "\n")
cat("all three:", length(Reduce(intersect, roster_ids[timepoint_levels])), "\n")

if (write_output) {
  dir.create(qc2_dir, showWarnings = FALSE, recursive = TRUE)
  write_csv(qc_final_exclusions, exclusions_file)
  write_csv(qc2_exclusion_log,   log_file)
  write_csv(roster,              roster_file)
  message("Saved: ", exclusions_file, "\n       ", log_file, "\n       ", roster_file)
}
