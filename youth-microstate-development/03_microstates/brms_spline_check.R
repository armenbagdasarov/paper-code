# =========================================================================
# Linear log-age vs spline: which age model fits, and the spline results
#
# 1. LOO per class x outcome, computed directly from the pointwise elpd
#    (spline minus linear; positive = spline predicts better), with the
#    share of observations whose Pareto k > 0.7 (LOO unreliable there).
# 2. Fit at the visits: model-predicted vs observed cell means
#    (visit x condition x sex) for the linear and the spline model.
#    The observed values use the same scale as the model:
#      coverage  composition from mean clr (% of labeled time)
#      duration / occurrence  geometric means
# 3. Key results of the spline model (same layout as the main summary).
#
# Usage (from this folder, after brms_models.R):  Rscript brms_spline_check.R
# Paper: Methods (Statistical models: choice of the age model); Supplementary Results.
# =========================================================================
suppressPackageStartupMessages({ library(dplyr); library(tidyr); library(readr); library(purrr) })
options(width = 200)

source("config.R")
an_dir <- analysis_dir
bdir <- file.path(an_dir, "brms")
classes7 <- c("S1", "S2", "S3", "S4", "S5", "Infant", "M7")
outcomes <- c("coverage_clr", "duration", "occurrence")
job <- function(v, cl, oc) readRDS(file.path(bdir, "jobs", paste(v, cl, oc, sep = "__") %>% paste0(".rds")))

# ---- 1. LOO ---------------------------------------------------------------
loo_tab <- map_dfr(classes7, function(cl) map_dfr(outcomes, function(oc) {
  a <- job("main", cl, oc)$loo; b <- job("spline", cl, oc)$loo
  d <- b$pointwise[, "elpd_loo"] - a$pointwise[, "elpd_loo"]
  tibble(class = cl, outcome = oc,
         elpd_spline_minus_linear = sum(d), se = sqrt(length(d)) * sd(d),
         pct_high_k_linear = 100 * mean(a$diagnostics$pareto_k > 0.7),
         pct_high_k_spline = 100 * mean(b$diagnostics$pareto_k > 0.7))
})) %>% mutate(favors = case_when(elpd_spline_minus_linear >  2 * se ~ "spline",
                                  elpd_spline_minus_linear < -2 * se ~ "linear",
                                  TRUE ~ "neither (|diff| < 2 SE)"))
cat("\n1. LOO: elpd(spline) - elpd(linear); positive favors the spline\n")
print(as.data.frame(loo_tab %>% mutate(across(where(is.numeric), ~ round(.x, 1)))), row.names = FALSE)

# ---- 2. Fit at the visits -------------------------------------------------
pred  <- read_csv(file.path(bdir, "predictions.csv"), show_col_types = FALSE)
predc <- read_csv(file.path(bdir, "predictions_coverage_pct.csv"), show_col_types = FALSE)
long  <- read_csv(file.path(an_dir, "youth_ms_analysis_long.csv"), show_col_types = FALSE)

obs_cov <- long %>% group_by(timepoint, condition, sex, class) %>% summarise(g = mean(clr), .groups = "drop") %>%
  group_by(timepoint, condition, sex) %>% mutate(observed = 100 * exp(g) / sum(exp(g))) %>% ungroup() %>%
  mutate(outcome = "coverage_pct") %>% select(class, outcome, timepoint, condition, sex, observed)
obs_other <- map_dfr(classes7, function(cl) map_dfr(c("duration", "occurrence"), function(oc)
  job("main", cl, oc)$observed %>% transmute(class = cl, outcome = oc, timepoint = as.character(timepoint),
                                             condition = as.character(condition), sex = as.character(sex),
                                             observed = mean)))
obs <- bind_rows(obs_cov, obs_other)

fitted <- bind_rows(predc, pred %>% filter(outcome != "coverage_clr")) %>%
  filter(variant %in% c("main", "spline"), template == "7map", pt == "visit") %>%
  transmute(variant, class, outcome, timepoint = at, condition, sex, predicted = median)
cmp <- fitted %>% inner_join(obs, by = c("class", "outcome", "timepoint", "condition", "sex")) %>%
  mutate(err = predicted - observed,
         rel = ifelse(outcome == "coverage_pct", err, 100 * err / observed))   # points or %
fit_tab <- cmp %>% group_by(class, outcome, variant) %>%
  summarise(max_abs_error = max(abs(rel)), .groups = "drop") %>%
  pivot_wider(names_from = variant, values_from = max_abs_error, names_prefix = "maxerr_")
cat("\n2. Largest |predicted - observed| over the 12 visit x condition x sex cells\n",
   "   (coverage: percentage points; duration/occurrence: % of observed)\n")
print(as.data.frame(fit_tab %>% mutate(across(where(is.numeric), ~ round(.x, 2))) %>%
                      arrange(outcome, match(class, classes7))), row.names = FALSE)
cat("\n   Infant, by visit (averaged over condition and sex):\n")
print(as.data.frame(cmp %>% filter(class == "Infant") %>% group_by(outcome, variant, timepoint) %>%
        summarise(predicted = mean(predicted), observed = mean(observed), .groups = "drop") %>%
        mutate(timepoint = factor(timepoint, c("5m", "10m", "3y"))) %>% arrange(outcome, variant, timepoint) %>%
        mutate(across(where(is.numeric), ~ round(.x, 3)))), row.names = FALSE)

# ---- 3. Spline model results ----------------------------------------------
contr  <- read_csv(file.path(bdir, "contrasts.csv"), show_col_types = FALSE)
contrc <- read_csv(file.path(bdir, "contrasts_coverage_pct.csv"), show_col_types = FALSE)
key <- tribble(~contrast, ~within, ~at, ~short,
  "condition (social - nonsocial)", "all", "5m",  "cond@5m",
  "condition (social - nonsocial)", "all", "10m", "cond@10m",
  "condition (social - nonsocial)", "all", "3y",  "cond@3y",
  "sex (male - female)",            "all", "5m",  "sex@5m",
  "sex (male - female)",            "all", "10m", "sex@10m",
  "sex (male - female)",            "all", "3y",  "sex@3y",
  "age change",                     "all", "5m->10m", "age 5m-10m",
  "age change",                     "all", "10m->3y", "age 10m-3y")
fmt <- function(m, l, u) sprintf("%+.2f [%+.2f,%+.2f]%s", m, l, u, ifelse(l > 0 | u < 0, "*", " "))
show <- function(tab, oc, note, pct = FALSE) {
  t <- tab %>% filter(variant == "spline", outcome == oc) %>% inner_join(key, by = c("contrast", "within", "at"))
  if (pct) t <- t %>% mutate(across(c(median, l95, u95), ~ 100 * (exp(.x) - 1)))
  cat(sprintf("\n3. %s, SPLINE model %s\n", oc, note))
  print(t %>% mutate(est = fmt(median, l95, u95)) %>% select(class, short, est) %>%
          pivot_wider(names_from = short, values_from = est) %>% arrange(match(class, classes7)) %>%
          as.data.frame(), right = FALSE)
}
show(contrc, "coverage_pct", "(percentage points of labeled time)")
show(contr, "duration", "(% change in mean duration)", pct = TRUE)
show(contr, "occurrence", "(% change in occurrence rate)", pct = TRUE)
cat("* = 95% CrI excludes 0\n")
