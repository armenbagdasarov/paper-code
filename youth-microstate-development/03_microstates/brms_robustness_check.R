# =========================================================================
# Robustness of the primary (spline) model's conclusions
#   cov_spline: + preprocessing covariates
#   k5_spline:  joint k=5 template (S1-S5 only; its coverage % is a share of
#               5-class labeled time, so compare direction/credibility, not size)
# Contrasts compared: all "within = all" contrasts (condition, sex, age change,
# interactions) on the reporting scale (coverage: % points; duration and
# occurrence: % change).
# Usage (from this folder, after brms_models.R):  Rscript brms_robustness_check.R
# Paper: Results (Robustness); Supplementary Results.
# =========================================================================
suppressPackageStartupMessages({ library(dplyr); library(tidyr); library(readr) })
options(width = 200)
source("config.R")
an_dir <- analysis_dir
d <- file.path(an_dir, "brms")
a <- read_csv(file.path(d, "contrasts.csv"), show_col_types = FALSE) %>%
  filter(outcome != "coverage_clr") %>% mutate(across(c(median, l95, u95), ~ 100 * (exp(.x) - 1)))
b <- read_csv(file.path(d, "contrasts_coverage_pct.csv"), show_col_types = FALSE)
x <- bind_rows(a, b) %>%
  filter(within == "all", variant %in% c("spline", "cov_spline", "k5_spline")) %>%
  mutate(cred = l95 > 0 | u95 < 0, est = sprintf("%+.2f [%+.2f,%+.2f]%s", median, l95, u95, ifelse(cred, "*", ""))) %>%
  select(variant, class, outcome, contrast, at, median, cred, est)
w <- x %>% pivot_wider(names_from = variant, values_from = c(median, cred, est))

for (v in c("cov_spline", "k5_spline")) {
  c <- w %>% filter(!is.na(.data[[paste0("median_", v)]])) %>%
    transmute(class, outcome, contrast, at, prim = median_spline, alt = .data[[paste0("median_", v)]],
              cp = cred_spline, ca = .data[[paste0("cred_", v)]],
              est_primary = est_spline, est_alt = .data[[paste0("est_", v)]])
  cat(sprintf("\n==== %s vs primary spline: %d contrasts ====\n", v, nrow(c)))
  cat(sprintf("credible in both: %d | primary only: %d | %s only: %d | neither: %d\n",
              sum(c$cp & c$ca), sum(c$cp & !c$ca), v, sum(!c$cp & c$ca), sum(!c$cp & !c$ca)))
  cat(sprintf("credible in both but opposite sign: %d | correlation of estimates: %.3f\n",
              sum(c$cp & c$ca & sign(c$prim) != sign(c$alt)), cor(c$prim, c$alt)))
  by_out <- c %>% group_by(outcome) %>% summarise(n = n(), r = round(cor(prim, alt), 3),
                                                  agree = sum(cp == ca), .groups = "drop")
  print(as.data.frame(by_out), row.names = FALSE)
  ch <- c %>% filter(cp != ca | (cp & ca & sign(prim) != sign(alt))) %>%
    arrange(outcome, class, contrast, at) %>% select(class, outcome, contrast, at, est_primary, est_alt)
  cat(sprintf("Contrasts whose conclusion changes (%d):\n", nrow(ch)))
  if (nrow(ch)) print(as.data.frame(ch), row.names = FALSE, right = FALSE)
}
