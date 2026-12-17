# ============================================================
# brain_age.R -- do microstates give a reliable child-level
# developmental measure that the spectrum alone does not?
# ============================================================
# "Brain age" approach. A ridge regression predicts each recording's age
# (log months) from its EEG features; the child-level measure is the GAP
# between predicted and actual age: is this child's EEG organisation ahead
# of or behind their age?
#
# Three feature sets, same children, same folds:
#   MS     coverage (%) and mean duration (ms) of the 7 maps   (14)
#   SPEC   whole-head spectral features: cog, peak_height, rel_slow,
#          rel_theta, rel_alpha                                  (5)
#   BOTH   MS + SPEC                                             (19)
# All visits (5m, 10m, 3y) and both conditions train the model, so it learns
# the developmental direction; predictions are out-of-fold (10-fold CV,
# grouped by child: a child's own recordings never train their prediction).
#
# Gap = predicted - actual log age, then bias-corrected within visit x
# condition (residual of the gap on actual age; standard brain-age
# correction for regression to the mean). Expressed as % ahead/behind.
# Child-level gap per visit = mean of social and nonsocial.
#
# Questions (printed in order):
#   A. Accuracy: overall, and within visit (does the index track months of
#      age inside a visit? that is the developmental signal at child level)
#   B. Stability of the gap: social vs nonsocial (same visit), and across
#      visits 5m-10m, 10m-3y, 5m-3y (Spearman rho, child bootstrap 95% CI)
#   C. Does MS add a stable maturity component beyond SPEC? The MS gap
#      residualised on the SPEC gap (same recording): is that stable?
#      Stricter: residualised on the SPEC gap AND all 5 spectral features,
#      so spectral information unrelated to age is removed too.
#      Strictest: also the regional spectral features (each region x the 5
#      measures), i.e. the spatial distribution of the spectrum.
#
# Reading it: microstates are useful at the child level if the MS (or both)
# gap is stable across conditions and visits, beats SPEC, and/or its
# MS-beyond-SPEC component is itself stable.
#
# Inputs: analysis/youth_ms_analysis_wide.csv (build_analysis_data.R)
#         spectral/spectral_measures.csv (spectral_measures.py)
# Output: output_root/analysis/maturity_index/
# Usage (from this folder): Rscript brain_age.R
# Paper: Results (A child-level microstate profile); Supplementary Results.
# ============================================================
library(tidyverse)
library(glmnet)

source("config.R")
ms_path    <- file.path(analysis_dir, "youth_ms_analysis_wide.csv")
spec_path  <- file.path(spectral_dir, "spectral_measures.csv")
output_dir <- file.path(analysis_dir, "maturity_index")
dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)

MS_MAPS <- c("S1", "S2", "S3", "S4", "S5", "Infant", "M7")
SPEC    <- c("cog", "peak_height", "rel_slow", "rel_theta", "rel_alpha")
AGES    <- c("5m", "10m", "3y")
K_FOLDS <- 10
N_BOOT  <- 2000
set.seed(2026)

# ------------------------------------------------------------
# STEP 1: Recording-level features (all visits, both conditions)
# ------------------------------------------------------------
ms_raw <- read_csv(ms_path, show_col_types = FALSE)
need <- c("participant_id", "base_id", "timepoint", "condition", "age_months",
          paste0(MS_MAPS, "_timecov"), paste0(MS_MAPS, "_meandurs"))
stopifnot(all(need %in% names(ms_raw)))
rec <- ms_raw %>%
  transmute(participant_id = trimws(as.character(participant_id)), child = trimws(as.character(base_id)),
            timepoint, condition, age_months,
            across(all_of(paste0(MS_MAPS, "_timecov")), ~ 100 * .x, .names = "ms_{sub('_timecov', '', .col)}_coverage"),
            across(all_of(paste0(MS_MAPS, "_meandurs")), ~ 1000 * .x, .names = "ms_{sub('_meandurs', '', .col)}_duration"))
# duration is undefined when a map never occurs: fill with that map's median at that visit (counted)
n_fill <- 0
for (m in MS_MAPS) {
  cv <- paste0("ms_", m, "_coverage"); dv <- paste0("ms_", m, "_duration")
  z <- rec[[cv]] == 0 | is.na(rec[[dv]])
  n_fill <- n_fill + sum(z, na.rm = TRUE)
  rec[[dv]][which(z)] <- NA
  rec <- rec %>% group_by(timepoint) %>%
    mutate(!!dv := ifelse(is.na(.data[[dv]]), median(.data[[dv]], na.rm = TRUE), .data[[dv]])) %>% ungroup()
}
sp_all <- read_csv(spec_path, show_col_types = FALSE) %>%
  mutate(participant_id = trimws(as.character(participant_id)), rel_alpha = rel_low_alpha + rel_high_alpha)
# regional spectral features (every region except the whole-head average), for the strictest test
sp_reg <- sp_all %>% filter(region != "all") %>%
  select(participant_id, condition, region, all_of(SPEC)) %>%
  pivot_wider(names_from = region, values_from = all_of(SPEC), names_glue = "reg_{.value}_{region}")
cat("Regions in the spectral file (besides 'all'):", paste(setdiff(unique(sp_all$region), "all"), collapse = ", "), "\n")
sp <- read_csv(spec_path, show_col_types = FALSE) %>%
  filter(region == "all") %>%
  mutate(participant_id = trimws(as.character(participant_id)), rel_alpha = rel_low_alpha + rel_high_alpha) %>%
  select(participant_id, condition, all_of(SPEC)) %>%
  rename_with(~ paste0("spec_", .x), all_of(SPEC))
rec <- rec %>% inner_join(sp, by = c("participant_id", "condition")) %>%
  left_join(sp_reg, by = c("participant_id", "condition")) %>%
  filter(timepoint %in% AGES, !is.na(age_months)) %>%
  drop_na(starts_with("ms_"), starts_with("spec_")) %>%
  mutate(timepoint = factor(timepoint, AGES), y = log(age_months))
cat("Recordings:", nrow(rec), "| children:", n_distinct(rec$child),
    "| map-recording cells with undefined duration filled:", n_fill, "\n")
print(rec %>% count(timepoint, condition))
print(rec %>% group_by(timepoint) %>% summarise(age_min = min(age_months), age_med = median(age_months),
                                                age_max = max(age_months)))

ms_vars   <- grep("^ms_", names(rec), value = TRUE)
spec_vars <- grep("^spec_", names(rec), value = TRUE)
SETS <- list(MS = ms_vars, SPEC = spec_vars, BOTH = c(ms_vars, spec_vars))

# ------------------------------------------------------------
# STEP 2: Out-of-fold age predictions (ridge, folds grouped by child)
# ------------------------------------------------------------
kids <- unique(rec$child)
fold_of <- setNames(sample(rep_len(1:K_FOLDS, length(kids))), kids)
rec$fold <- fold_of[rec$child]

oof <- function(cols) {
  pred <- rep(NA_real_, nrow(rec))
  for (f in 1:K_FOLDS) {
    tr <- rec$fold != f; te <- !tr
    X <- as.matrix(rec[, cols])
    mu <- colMeans(X[tr, , drop = FALSE]); sdv <- apply(X[tr, , drop = FALSE], 2, sd)
    Xs <- sweep(sweep(X, 2, mu), 2, sdv, "/")
    # inner folds also grouped by child
    tr_kids <- unique(rec$child[tr])
    inner <- setNames(sample(rep_len(1:5, length(tr_kids))), tr_kids)[rec$child[tr]]
    cvm <- cv.glmnet(Xs[tr, , drop = FALSE], rec$y[tr], alpha = 0, foldid = inner)
    pred[te] <- as.numeric(predict(cvm, Xs[te, , drop = FALSE], s = "lambda.min"))
  }
  pred
}
for (s in names(SETS)) rec[[paste0("pred_", s)]] <- oof(SETS[[s]])

# ------------------------------------------------------------
# STEP 3: Accuracy
# ------------------------------------------------------------
acc <- map_dfr(names(SETS), function(s) {
  p <- rec[[paste0("pred_", s)]]
  overall <- tibble(set = s, scope = "all visits", n = nrow(rec), r = cor(p, rec$y),
                    mae_months = median(abs(exp(p) - rec$age_months)))
  within <- rec %>% mutate(p = p) %>% group_by(timepoint) %>%
    summarise(n = n(), r = cor(p, y, method = "spearman"),
              mae_months = median(abs(exp(p) - age_months)), .groups = "drop") %>%
    transmute(set = s, scope = paste("within", timepoint), n, r, mae_months)
  bind_rows(overall, within)
})
cat("\n=== A. Age prediction accuracy (out of fold) ===\n")
cat("'within' = Spearman r between predicted and actual age INSIDE a visit (the child-level developmental signal)\n")
print(acc %>% mutate(across(c(r, mae_months), ~ round(.x, 3))), n = Inf)

# ------------------------------------------------------------
# STEP 4: Bias-corrected gaps; child-level per visit
# ------------------------------------------------------------
for (s in names(SETS)) {
  g <- rec[[paste0("pred_", s)]] - rec$y
  rec[[paste0("gap_", s)]] <- ave(seq_along(g), rec$timepoint, rec$condition, FUN = function(i)
    residuals(lm(g[i] ~ rec$y[i])))
}
# MS beyond SPEC, within visit x condition:
#   gap_MSbeyond         MS gap residualised on the SPEC gap (age-related spectral information only)
#   gap_MSbeyond_strict  MS gap residualised on the SPEC gap AND all 5 spectral features, so any
#                        spectral information (age-related or not) is removed
rec$gap_MSbeyond <- ave(seq_len(nrow(rec)), rec$timepoint, rec$condition, FUN = function(i)
  residuals(lm(rec$gap_MS[i] ~ rec$gap_SPEC[i])))
spec_form <- paste("gap_MS ~ gap_SPEC +", paste(spec_vars, collapse = " + "))
rec$gap_MSbeyond_strict <- ave(seq_len(nrow(rec)), rec$timepoint, rec$condition, FUN = function(i)
  residuals(lm(as.formula(spec_form), data = rec[i, ])))
r2_strict <- rec %>% group_by(timepoint, condition) %>%
  group_modify(~ tibble(r2 = summary(lm(as.formula(spec_form), data = .x))$r.squared)) %>% ungroup()
cat("\nShare of MS-gap variance explained by spectral gap + 5 spectral features (R^2, within visit x condition):\n")
print(r2_strict %>% mutate(r2 = round(r2, 3)))
# Strictest: also remove regional spectral features (the spatial distribution of the spectrum),
# fitted on recordings with complete regional data (others get NA)
reg_vars <- grep("^reg_", names(rec), value = TRUE)
reg_vars <- reg_vars[colMeans(is.na(rec[reg_vars])) < 0.05 & sapply(rec[reg_vars], function(v) sd(v, na.rm = TRUE) > 0)]
GAPS <- c("gap_MS", "gap_SPEC", "gap_BOTH", "gap_MSbeyond", "gap_MSbeyond_strict")
if (length(reg_vars)) {
  reg_form <- paste(spec_form, "+", paste(reg_vars, collapse = " + "))
  rec$gap_MSbeyond_regional <- NA_real_
  for (g in split(seq_len(nrow(rec)), list(rec$timepoint, rec$condition), drop = TRUE)) {
    ok <- g[complete.cases(rec[g, c("gap_MS", "gap_SPEC", spec_vars, reg_vars)])]
    fit <- lm(as.formula(reg_form), data = rec[ok, ])
    rec$gap_MSbeyond_regional[ok] <- residuals(fit)
  }
  cat("Strictest test: also removing", length(reg_vars), "regional spectral features;",
      "R^2 of the MS gap on all spectral information (median over visit x condition):",
      round(median(sapply(split(seq_len(nrow(rec)), list(rec$timepoint, rec$condition), drop = TRUE), function(g) {
        ok <- g[complete.cases(rec[g, c("gap_MS", "gap_SPEC", spec_vars, reg_vars)])]
        summary(lm(as.formula(reg_form), data = rec[ok, ]))$r.squared })), 3), "\n")
  GAPS <- c(GAPS, "gap_MSbeyond_regional")
}
cat("\nCorrelation of gaps across feature sets (recording level, Spearman):\n")
print(round(cor(rec[, c("gap_MS", "gap_SPEC", "gap_BOTH")], method = "spearman"), 2))

child_visit <- rec %>% group_by(child, timepoint) %>%
  summarise(n_cond = n(), age_months = mean(age_months), across(all_of(GAPS), mean), .groups = "drop")
write_csv(rec %>% select(participant_id, child, timepoint, condition, age_months, starts_with("pred_"), all_of(GAPS)),
          file.path(output_dir, "maturity_gaps_by_recording.csv"))
write_csv(child_visit, file.path(output_dir, "maturity_gaps_by_child_visit.csv"))

# ------------------------------------------------------------
# STEP 5: Stability
# ------------------------------------------------------------
rho_boot <- function(x, y) {
  ok <- is.finite(x) & is.finite(y); x <- x[ok]; y <- y[ok]; n <- length(x)
  if (n < 20) return(tibble(n = n, rho = NA, lo = NA, hi = NA))
  b <- replicate(N_BOOT, { i <- sample.int(n, n, TRUE); cor(x[i], y[i], method = "spearman") })
  tibble(n = n, rho = cor(x, y, method = "spearman"), lo = quantile(b, .025), hi = quantile(b, .975))
}
stab_cond <- map_dfr(GAPS, function(g) map_dfr(AGES, function(a) {
  w <- rec %>% filter(timepoint == a) %>% select(child, condition, v = all_of(g)) %>%
    pivot_wider(names_from = condition, values_from = v)
  rho_boot(w$nonsocial, w$social) %>% mutate(gap = g, comparison = paste("social vs nonsocial", a))
}))
stab_age <- map_dfr(GAPS, function(g) map_dfr(list(c("5m", "10m"), c("10m", "3y"), c("5m", "3y")), function(p) {
  w <- child_visit %>% filter(timepoint %in% p) %>% select(child, timepoint, v = all_of(g)) %>%
    pivot_wider(names_from = timepoint, values_from = v)
  rho_boot(w[[p[1]]], w[[p[2]]]) %>% mutate(gap = g, comparison = paste(p, collapse = " vs "))
}))
stab <- bind_rows(stab_cond, stab_age) %>% mutate(excludes_0 = lo > 0 | hi < 0)
write_csv(stab, file.path(output_dir, "maturity_gap_stability.csv"))
cat("\n=== B/C. Stability of the maturity gap (Spearman rho, 95% child bootstrap CI) ===\n")
cat("gap_MSbeyond = microstate gap after removing what the spectral gap explains\n")
cat("gap_MSbeyond_strict = after removing the spectral gap AND all 5 spectral features (stricter)\n")
cat("gap_MSbeyond_regional = also removing the regional spectral features (strictest)\n")
print(stab %>% select(gap, comparison, n, rho, lo, hi, excludes_0) %>%
        mutate(across(c(rho, lo, hi), ~ round(.x, 3))) %>% arrange(gap), n = Inf)

write_csv(acc, file.path(output_dir, "maturity_accuracy.csv"))
cat("\nSaved to", output_dir, "\n")
