# =========================================================================
# build_analysis_data.R -- the analysis file (5m, 10m, 3y)
#
# Combines, one row per recording (child x visit x condition):
#   - backfit measures, 7-map template (main) and joint k=5 (robustness)
#   - age at the visit (months, from participant_information.xlsx weeks)
#   - sex (Gender_ch1: Vrouw = female, Man = male)
#   - preprocessing covariates (preprocessing logs): variance retained after
#     ICA, ICs removed, bad channels, % data removed by ASR, % epochs flagged
#     (condition-specific)
#   - centered log-ratio (clr) of the 7-map coverages, for compositional models
#
# Writes (to output_root/analysis):
#   youth_ms_analysis_wide.csv   one row per recording, all measures
#   youth_ms_analysis_long.csv   one row per recording x class (7-map), with
#                                coverage, duration, occurrences, GEV, clr
#   youth_ms_k5_wide.csv         joint k=5 backfit, same IDs/covariates
#
# Usage: Rscript build_analysis_data.R   (after both backfits)
# Paths are set in config.R.
# Paper: Methods (Participants; Statistical models).
# =========================================================================

library(tidyverse)
library(readxl)

# -------------------------------------------------------------------------
# 0. Paths
# -------------------------------------------------------------------------
source("config.R")
bf_7    <- file.path(backfit_dir, "7map", "backfit_7map.csv")
bf_5    <- file.path(backfit_dir, "joint_k5", "backfit_joint_k5.csv")
stopifnot(file.exists(participant_info_path), length(preproc_summary_files) == 3)
out_dir <- analysis_dir
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

age_cols <- c("5m"  = "m5_coherence_ch1_age(weeks)",
              "10m" = "m10_coherence_ch1_age(weeks)",
              "3y"  = "y3_coherence_ch1_age(weeks)")
age_windows_months <- list("5m" = c(4, 7), "10m" = c(9, 12), "3y" = c(24, 60))
classes7 <- c("S1", "S2", "S3", "S4", "S5", "Infant", "3y")
timepoint_levels <- c("5m", "10m", "3y")

# -------------------------------------------------------------------------
# 1. Backfit results
# -------------------------------------------------------------------------
w7 <- read_csv(bf_7, show_col_types = FALSE)
w5 <- read_csv(bf_5, show_col_types = FALSE)
n_expected <- 2 * nrow(read_csv(roster_path, show_col_types = FALSE))   # roster recordings x 2 conditions
stopifnot(nrow(w7) == n_expected, nrow(w5) == n_expected)
stopifnot(!any(duplicated(w7[c("participant_id", "timepoint", "condition")])))

# The 7th class is stored as "3y" in the template (the age at which clustering
# isolates it); it is present at every age and is called M7 in the analyses.
names(w7) <- str_replace(names(w7), "^3y_", "M7_")
classes7  <- c("S1", "S2", "S3", "S4", "S5", "Infant", "M7")

# -------------------------------------------------------------------------
# 2. Age and sex
# -------------------------------------------------------------------------
pinfo <- read_excel(participant_info_path)
stopifnot(all(c("Pseudo_ch1", "Gender_ch1", age_cols) %in% names(pinfo)))

age_long <- map_dfr(names(age_cols), function(tp) {
  tibble(base_id   = as.character(pinfo$Pseudo_ch1),
         timepoint = tp,
         age_weeks = suppressWarnings(as.numeric(pinfo[[age_cols[[tp]]]])))
}) %>%
  mutate(age_months = age_weeks * 7 / 30.4375) %>%
  distinct(base_id, timepoint, .keep_all = TRUE)

sex <- pinfo %>%
  transmute(base_id = as.character(Pseudo_ch1),
            sex = case_when(str_trim(Gender_ch1) == "Vrouw" ~ "female",
                            str_trim(Gender_ch1) == "Man"   ~ "male",
                            TRUE ~ NA_character_)) %>%
  distinct(base_id, .keep_all = TRUE)
cat("Gender_ch1 values in participant_information.xlsx:\n"); print(table(pinfo$Gender_ch1, useNA = "ifany"))

# -------------------------------------------------------------------------
# 3. Preprocessing covariates (one log row per session)
# -------------------------------------------------------------------------
log_files <- preproc_summary_files
cat("\nPreprocessing logs:\n"); print(basename(log_files))
logs <- map_dfr(log_files, ~ read_csv(.x, show_col_types = FALSE, guess_max = 10000) %>%
                  mutate(across(everything(), as.character))) %>%
  distinct(participant_id, .keep_all = TRUE) %>%
  mutate(across(c(raw_data_length_s, asr_data_removed_s, var_retained, n_ics_removed, n_bad_chans,
                  social_pct_epochs_flagged, nonsocial_pct_epochs_flagged), as.numeric),
         pct_asr_removed = 100 * asr_data_removed_s / raw_data_length_s)

session_cov <- logs %>% select(participant_id, var_retained, n_ics_removed, n_bad_chans, pct_asr_removed)
cond_cov <- logs %>%
  select(participant_id, social = social_pct_epochs_flagged, nonsocial = nonsocial_pct_epochs_flagged) %>%
  pivot_longer(-participant_id, names_to = "condition", values_to = "pct_epochs_flagged")

# -------------------------------------------------------------------------
# 4. Merge
# -------------------------------------------------------------------------
add_covariates <- function(d) {
  d %>%
    mutate(base_id = as.character(base_id)) %>%
    left_join(age_long, by = c("base_id", "timepoint")) %>%
    left_join(sex, by = "base_id") %>%
    left_join(session_cov, by = "participant_id") %>%
    left_join(cond_cov, by = c("participant_id", "condition")) %>%
    mutate(timepoint = factor(timepoint, levels = timepoint_levels),
           condition = factor(condition, levels = c("nonsocial", "social")),
           sex       = factor(sex, levels = c("female", "male")),
           log_age_months = log(age_months))
}
wide7 <- add_covariates(w7)
wide5 <- add_covariates(w5)

# clr of the 7 coverages (pseudocount for any exact zeros)
cov_mat <- as.matrix(wide7[paste0(classes7, "_timecov")])
n_zero  <- sum(cov_mat == 0, na.rm = TRUE)
cov_mat[cov_mat == 0] <- 1e-4
cov_mat <- cov_mat / rowSums(cov_mat)
clr     <- log(cov_mat) - rowMeans(log(cov_mat))
colnames(clr) <- paste0(classes7, "_clr")
wide7 <- bind_cols(wide7, as_tibble(clr))

# -------------------------------------------------------------------------
# 5. Checks
# -------------------------------------------------------------------------
cat("\n==== CHECKS ====\n")
cat("Recordings:", nrow(wide7), " children:", n_distinct(wide7$base_id), "\n")
print(wide7 %>% count(timepoint, condition) %>% pivot_wider(names_from = condition, values_from = n))
cat("\nMissing age:", sum(is.na(wide7$age_months)), " missing sex:", sum(is.na(wide7$sex)),
    " missing preprocessing covariates:", sum(is.na(wide7$var_retained)),
    " zero coverages replaced for clr:", n_zero, "\n")
out_of_window <- wide7 %>%
  rowwise() %>% filter(!is.na(age_months)) %>%
  filter(age_months < age_windows_months[[as.character(timepoint)]][1] |
         age_months >= age_windows_months[[as.character(timepoint)]][2]) %>% ungroup()
cat("Visits outside their age window (should be 0):", nrow(out_of_window), "\n")

cat("\nAge (months) by visit:\n")
print(wide7 %>% distinct(base_id, timepoint, age_months) %>% group_by(timepoint) %>%
        summarise(n = n(), mean = mean(age_months), sd = sd(age_months),
                  min = min(age_months), max = max(age_months), .groups = "drop"), width = Inf)
cat("\nSex by visit (children):\n")
print(wide7 %>% distinct(base_id, timepoint, sex) %>% count(timepoint, sex) %>%
        pivot_wider(names_from = sex, values_from = n))
cat("\nVisits per child:\n")
print(wide7 %>% distinct(base_id, timepoint) %>% group_by(base_id) %>%
        summarise(visits = paste(sort(as.character(timepoint)), collapse = "+"), .groups = "drop") %>%
        count(visits, sort = TRUE))
cat("\nMean coverage (%) by visit x condition (7-map):\n")
print(wide7 %>% group_by(timepoint, condition) %>%
        summarise(across(all_of(paste0(classes7, "_timecov")), ~ round(100 * mean(.x), 1)), .groups = "drop") %>%
        rename_with(~ str_remove(.x, "_timecov")), width = Inf)

# -------------------------------------------------------------------------
# 6. Long format (7-map)
# -------------------------------------------------------------------------
id_cols <- c("participant_id", "base_id", "timepoint", "condition", "age_weeks", "age_months",
             "log_age_months", "sex", "var_retained", "n_ics_removed", "n_bad_chans",
             "pct_asr_removed", "pct_epochs_flagged", "unlabeled", "gev_total", "median_gfp")
long7 <- wide7 %>%
  select(all_of(id_cols), matches(paste0("^(", paste(classes7, collapse = "|"),
                                         ")_(timecov|meandurs|occurrences|gev|mean_corr|clr)$"))) %>%
  pivot_longer(-all_of(id_cols), names_to = c("class", ".value"),
               names_pattern = paste0("^(", paste(classes7, collapse = "|"), ")_(.*)$")) %>%
  mutate(class = factor(class, levels = classes7))
stopifnot(nrow(long7) == nrow(wide7) * length(classes7))

write_csv(wide7, file.path(out_dir, "youth_ms_analysis_wide.csv"))
write_csv(long7, file.path(out_dir, "youth_ms_analysis_long.csv"))
write_csv(wide5, file.path(out_dir, "youth_ms_k5_wide.csv"))
cat("\nWritten to", out_dir, ":\n  youth_ms_analysis_wide.csv (", nrow(wide7), "rows)\n",
    " youth_ms_analysis_long.csv (", nrow(long7), "rows)\n  youth_ms_k5_wide.csv (", nrow(wide5), "rows)\n")
