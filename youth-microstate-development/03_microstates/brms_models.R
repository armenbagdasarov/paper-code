# =========================================================================
# brms_models.R -- Bayesian multilevel models (5m, 10m, 3y)
#
# One model per class x outcome:
#   outcomes  coverage_clr  centered log-ratio of coverage (compositional)
#             duration      log mean duration (ms)
#             occurrence    log occurrences per second
#   fixed     condition x sex x age   (age = log months, continuous)
#             condition and sex coded -0.5/+0.5, so each effect is averaged
#             over the other factor
#   random    (1 + condition + age | child) + (1 | child:visit)
#             child: stable individual differences, individual age slopes
#             and condition effects; child:visit: same-session dependence of
#             the social and nonsocial recordings (same cap, same day)
#   residual  sigma ~ visit (variance allowed to differ by age)
#   outcome is z-scored within each model; priors on that scale:
#             b, Intercept ~ N(0, 1); sd ~ Exp(1); cor ~ LKJ(2)
#
# Variants (each class x outcome):
#   main    7-map template                           (21 models)
#   spline  age as a natural spline (knots at 8 and 18 months, the gaps
#           between visits), compared with main by LOO (21 models)
#   cov     main + preprocessing covariates (z): variance retained after
#           ICA, ICs removed, bad channels, % ASR removed, % epochs flagged
#           (QC2 noise ratio deliberately not used)              (21 models)
#   k5      main model on the joint k=5 template backfit         (15 models)
#   cov_spline, k5_spline  the same two robustness checks on the spline
#           model, which fits clearly better than linear log-age and is the
#           primary model                                  (21 + 15 models)
#   complete  primary spline model on children seen at all three visits only
#           (no attrition: every child contributes the whole trajectory) (21)
#   mundlak primary spline model + each child's mean of the age-spline terms
#           (Mundlak / correlated random effects). The spline terms then give
#           the within-child age change (the same child getting older); the
#           mean terms capture how much children who were measured at older
#           ages differ beyond that (between-child). Reported:
#             "age change"                       within-child
#             "age change, between-child"        between-child
#             "age change, between minus within" ~0 if visit patterns and
#                                                attrition do not bias age  (21)
#   spec_adj  primary spline model + the recording's spectral measures (whole
#           head, from spectral_measures.py; z-scored over all recordings):
#           dominant frequency (centre of gravity, 4-12 Hz), peak height, and
#           relative power in slow 2-4, theta 4-6 and alpha 6-12 Hz. Age and
#           condition contrasts are then estimated at the same spectrum, so
#           comparing them with the primary model shows how much of each
#           microstate effect the spectrum accounts for (attenuation)       (21)
#   spec_wb primary spline model + the same five measures standardised within
#           each visit x condition (so they carry no age or condition effect)
#           and split into the child's mean (between-child: children who stand
#           higher at their age) and the recording's deviation from it
#           (within-child: a child whose standing changes). Coefficients are in
#           outcome SD per predictor SD; joint model, so each is a unique
#           contribution                                                    (21)
#
# Reported (posterior median, 95% CrI, probability of direction):
#   - condition effect (social - nonsocial) at each visit's mean age
#   - sex effect (male - female) at each visit's mean age
#   - age change 5m->10m, 10m->3y, 5m->3y
#   - interactions: change of condition / sex effects with age; condition x sex
#   - coverage as % of labeled time, reconstructed from the 7 (or 5) clr models
#     (softmax across classes per draw; draws of separate models are
#     combined, so the CrIs of this derived scale are approximate)
#
# Usage (from this folder; after build_analysis_data.R, and after
# spectral_measures.py for the spec_adj and spec_wb variants):
#   Rscript brms_models.R                  # all variants, then summaries
#   Rscript brms_models.R main spline      # only some variants
#   Rscript brms_models.R summarise        # tables/figures from finished fits
# Finished models are skipped on re-runs (delete brms/jobs/<job>.rds to refit).
# Environment: TOTAL_CORES (default: all cores minus 2),
#              BRMS_ITER (5000, per chain incl. warmup), BRMS_WARMUP (1000),
#              BRMS_THIN (4; 4 chains x 1,000 kept draws = 4,000 draws),
#              SAVE_FITS = main (default) | all | none
# Output: output_root/analysis/brms/
# Paper: Methods (Statistical models); Results (Development; Robustness;
#        Spectral context); Supplementary Results.
# =========================================================================

Sys.setenv(OMP_NUM_THREADS = "1", MKL_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1",
           NUMEXPR_NUM_THREADS = "1")
suppressPackageStartupMessages({
  library(brms); library(posterior); library(loo); library(splines); library(parallel)
  library(dplyr); library(tidyr); library(readr); library(purrr); library(stringr)
  library(tibble); library(ggplot2)
})

# -------------------------------------------------------------------------
# 0. Settings and paths
# -------------------------------------------------------------------------
args         <- commandArgs(trailingOnly = TRUE)
ALL_VARIANTS <- c("main", "spline", "cov", "k5", "cov_spline", "k5_spline", "complete", "mundlak",
                  "spec_adj", "spec_wb")
PRIMARY      <- "spline"   # primary model (LOO and fit at the visits favor it)
SUMMARY_ONLY <- "summarise" %in% args
VARIANTS     <- intersect(args, ALL_VARIANTS); if (!length(VARIANTS)) VARIANTS <- ALL_VARIANTS

TOTAL_CORES   <- as.integer(Sys.getenv("TOTAL_CORES", max(1, parallel::detectCores() - 2)))
CHAINS        <- 4
ITER          <- as.integer(Sys.getenv("BRMS_ITER", "5000"))
WARMUP        <- as.integer(Sys.getenv("BRMS_WARMUP", "1000"))
THIN          <- as.integer(Sys.getenv("BRMS_THIN", "4"))   # keep every THIN-th draw (memory/disk)
ADAPT_DELTA   <- 0.95
MAX_TREEDEPTH <- 12
SAVE_FITS     <- Sys.getenv("SAVE_FITS", "main")
SEED          <- 20261001

source("config.R")
an_dir <- analysis_dir
out_dir  <- file.path(an_dir, "brms")
job_dir  <- file.path(out_dir, "jobs")
fit_dir  <- file.path(out_dir, "fits")
fig_dir  <- file.path(out_dir, "figures")
err_dir  <- file.path(out_dir, "errors")
for (d in c(out_dir, job_dir, fit_dir, fig_dir, file.path(fig_dir, "ppcheck"), err_dir))
  dir.create(d, showWarnings = FALSE, recursive = TRUE)

has_cmdstan <- requireNamespace("cmdstanr", quietly = TRUE) &&
  !is.null(tryCatch(cmdstanr::cmdstan_path(), error = function(e) NULL))
BACKEND <- if (has_cmdstan) "cmdstanr" else "rstan"
# cmdstanr runs the 4 chains of a model in parallel. rstan cannot do that inside
# forked workers (it hangs), so with rstan each model runs its chains one after
# another on one core and more models run at once.
CORES_PER_MODEL <- if (BACKEND == "cmdstanr") CHAINS else 1
N_PARALLEL      <- max(1, TOTAL_CORES %/% CORES_PER_MODEL)

classes7  <- c("S1", "S2", "S3", "S4", "S5", "Infant", "M7")
OUTCOMES  <- c("coverage_clr", "duration", "occurrence")
TP_LEVELS <- c("5m", "10m", "3y")
COVARS    <- c("var_retained", "n_ics_removed", "n_bad_chans", "pct_asr_removed", "pct_epochs_flagged")
SPLINE_KNOTS_MONTHS <- c(8, 18)

# -------------------------------------------------------------------------
# 1. Data
# -------------------------------------------------------------------------
long7 <- read_csv(file.path(an_dir, "youth_ms_analysis_long.csv"), show_col_types = FALSE)
k5w   <- read_csv(file.path(an_dir, "youth_ms_k5_wide.csv"), show_col_types = FALSE)

k5_classes <- str_remove(grep("_timecov$", names(k5w), value = TRUE), "_timecov$")
cov5 <- as.matrix(k5w[paste0(k5_classes, "_timecov")])
cov5[cov5 == 0] <- 1e-4
cov5 <- cov5 / rowSums(cov5)
clr5 <- log(cov5) - rowMeans(log(cov5)); colnames(clr5) <- paste0(k5_classes, "_clr")
k5_id <- c("participant_id", "base_id", "timepoint", "condition", "age_months", "log_age_months", "sex", COVARS)
long5 <- bind_cols(k5w, as_tibble(clr5)) %>%
  select(all_of(k5_id), matches(paste0("^(", paste(k5_classes, collapse = "|"), ")_(timecov|meandurs|occurrences|clr)$"))) %>%
  pivot_longer(-all_of(k5_id), names_to = c("class", ".value"),
               names_pattern = paste0("^(", paste(k5_classes, collapse = "|"), ")_(.*)$"))

# Age centering and spline basis are shared by all models
rec <- long7 %>% distinct(participant_id, condition, .keep_all = TRUE)
AGE_CENTER <- mean(rec$log_age_months)
NS_BASIS   <- ns(rec$log_age_months - AGE_CENTER, knots = log(SPLINE_KNOTS_MONTHS) - AGE_CENTER,
                 Boundary.knots = range(rec$log_age_months - AGE_CENTER))
add_spline <- function(d) {
  B <- predict(NS_BASIS, d$age_c); colnames(B) <- paste0("a", seq_len(ncol(B)))
  bind_cols(d, as_tibble(B))
}
COV_MEAN <- sapply(COVARS, function(v) mean(rec[[v]], na.rm = TRUE))
COV_SD   <- sapply(COVARS, function(v) sd(rec[[v]], na.rm = TRUE))
VISIT_AGE <- rec %>% distinct(base_id, timepoint, age_months) %>% group_by(timepoint) %>%
  summarise(age = mean(age_months), .groups = "drop") %>%
  mutate(timepoint = factor(timepoint, TP_LEVELS)) %>% arrange(timepoint)
VISIT_AGE <- setNames(VISIT_AGE$age, as.character(VISIT_AGE$timepoint))

prep <- function(d) {
  d <- d %>% mutate(
    base_id   = as.character(base_id),
    timepoint = factor(timepoint, levels = TP_LEVELS),
    condition = factor(condition, levels = c("nonsocial", "social")),
    sex       = factor(sex, levels = c("female", "male")),
    visit_id  = paste(base_id, timepoint, sep = "_"),
    cond_c    = ifelse(condition == "social", 0.5, -0.5),
    sex_c     = ifelse(sex == "male", 0.5, -0.5),
    age_c     = log_age_months - AGE_CENTER)
  for (v in COVARS) d[[paste0("z_", v)]] <- (d[[v]] - COV_MEAN[[v]]) / COV_SD[[v]]
  # child-level means of the spline terms over the child's visits (Mundlak), and
  # the number of visits the child has
  add_spline(d) %>% group_by(base_id) %>%
    mutate(m1 = mean(a1[!duplicated(timepoint)]), m2 = mean(a2[!duplicated(timepoint)]),
           m3 = mean(a3[!duplicated(timepoint)]), n_visits = n_distinct(timepoint)) %>% ungroup()
}
long7 <- prep(long7)

# Spectral measures (whole head) from spectral_measures.py, if available
SPEC <- c("cog", "peak_height", "rel_slow", "rel_theta", "rel_alpha")
SPEC_FILE <- file.path(spectral_dir, "spectral_measures.csv")
HAS_SPEC <- file.exists(SPEC_FILE)
if (HAS_SPEC) {
  sp <- read_csv(SPEC_FILE, show_col_types = FALSE) %>% filter(region == "all") %>%
    mutate(participant_id = str_trim(as.character(participant_id)), rel_alpha = rel_low_alpha + rel_high_alpha) %>%
    select(participant_id, condition, all_of(SPEC))
  long7 <- long7 %>% mutate(participant_id = str_trim(as.character(participant_id))) %>%
    left_join(sp, by = c("participant_id", "condition"))
  rs <- long7 %>% distinct(participant_id, condition, .keep_all = TRUE)
  for (v in SPEC) {
    long7[[paste0("zs_", v)]] <- (long7[[v]] - mean(rs[[v]], na.rm = TRUE)) / sd(rs[[v]], na.rm = TRUE)
    cell <- rs %>% group_by(timepoint, condition) %>%
      summarise(mu = mean(.data[[v]], na.rm = TRUE), sdv = sd(.data[[v]], na.rm = TRUE), .groups = "drop")
    zc <- long7 %>% select(timepoint, condition, all_of(v)) %>% left_join(cell, by = c("timepoint", "condition"))
    long7[[paste0("zc_", v)]] <- (zc[[v]] - zc$mu) / zc$sdv
  }
  # between = child's mean standing over all their recordings; within = deviation from it
  bw <- long7 %>% distinct(participant_id, condition, .keep_all = TRUE) %>% group_by(base_id) %>%
    summarise(across(all_of(paste0("zc_", SPEC)), ~ mean(.x, na.rm = TRUE), .names = "b_{sub('zc_', '', .col)}"),
              .groups = "drop")
  long7 <- long7 %>% left_join(bw, by = "base_id")
  for (v in SPEC) long7[[paste0("w_", v)]] <- long7[[paste0("zc_", v)]] - long7[[paste0("b_", v)]]
  cat(sprintf("Spectral measures joined for %d of %d recordings\n",
              sum(complete.cases(rs[SPEC])), nrow(rs)))
}
long5 <- prep(long5)
M_MEAN <- long7 %>% distinct(participant_id, condition, .keep_all = TRUE) %>%
  summarise(across(c(m1, m2, m3), mean)) %>% unlist()

make_data <- function(job) {
  src <- if (job$template == "7map") long7 else long5
  d <- src %>% filter(class == job$class)
  n_all <- nrow(d)
  d$y_raw <- switch(job$outcome,
    coverage_clr = d$clr,
    duration     = ifelse(d$timecov > 0 & d$meandurs > 0, log(1000 * d$meandurs), NA),
    occurrence   = ifelse(d$occurrences > 0, log(d$occurrences), NA))
  d <- d %>% filter(is.finite(y_raw))
  if (job$variant %in% c("cov", "cov_spline")) d <- d %>% filter(if_all(all_of(paste0("z_", COVARS)), is.finite))
  if (job$variant == "complete") d <- d %>% filter(n_visits == 3)
  if (grepl("^spec_", job$variant)) d <- d %>% filter(if_all(all_of(c(paste0("zs_", SPEC), paste0("w_", SPEC), paste0("b_", SPEC))), is.finite))
  m <- mean(d$y_raw); s <- sd(d$y_raw)
  d$y <- (d$y_raw - m) / s
  list(data = d, m = m, s = s, n_dropped = n_all - nrow(d))
}

# -------------------------------------------------------------------------
# 2. Models
# -------------------------------------------------------------------------
RE <- "(1 + cond_c + age_c | base_id) + (1 | visit_id)"
FORMULAS <- list(
  main   = bf(as.formula(paste("y ~ cond_c * sex_c * age_c +", RE)), sigma ~ timepoint),
  spline = bf(as.formula(paste("y ~ cond_c * sex_c * (a1 + a2 + a3) +", RE)), sigma ~ timepoint),
  cov    = bf(as.formula(paste("y ~ cond_c * sex_c * age_c +",
                               paste0("z_", COVARS, collapse = " + "), "+", RE)), sigma ~ timepoint),
  cov_spline = bf(as.formula(paste("y ~ cond_c * sex_c * (a1 + a2 + a3) +",
                               paste0("z_", COVARS, collapse = " + "), "+", RE)), sigma ~ timepoint),
  mundlak = bf(as.formula(paste("y ~ cond_c * sex_c * (a1 + a2 + a3) + m1 + m2 + m3 +", RE)), sigma ~ timepoint),
  spec_adj = bf(as.formula(paste("y ~ cond_c * sex_c * (a1 + a2 + a3) +", paste0("zs_", SPEC, collapse = " + "), "+", RE)),
                sigma ~ timepoint),
  spec_wb = bf(as.formula(paste("y ~ cond_c * sex_c * (a1 + a2 + a3) +", paste0("w_", SPEC, collapse = " + "), "+",
                                paste0("b_", SPEC, collapse = " + "), "+", RE)), sigma ~ timepoint))
formula_key <- function(variant) switch(variant, k5 = "main", k5_spline = "spline", complete = "spline", variant)
template_of <- function(variant) if (grepl("^k5", variant)) "joint_k5" else "7map"
PRIORS <- c(prior(normal(0, 1), class = "Intercept"),
            prior(normal(0, 1), class = "b"),
            prior(exponential(1), class = "sd"),
            prior(lkj(2), class = "cor"),
            prior(normal(0, 1), class = "Intercept", dpar = "sigma"),
            prior(normal(0, 1), class = "b", dpar = "sigma"))

jobs <- bind_rows(
  expand_grid(variant = c("main", "spline", "cov"), template = "7map", class = classes7, outcome = OUTCOMES),
  expand_grid(variant = "k5", template = "joint_k5", class = k5_classes, outcome = OUTCOMES),
  expand_grid(variant = "cov_spline", template = "7map", class = classes7, outcome = OUTCOMES),
  expand_grid(variant = "k5_spline", template = "joint_k5", class = k5_classes, outcome = OUTCOMES),
  expand_grid(variant = c("complete", "mundlak"), template = "7map", class = classes7, outcome = OUTCOMES),
  if (HAS_SPEC) expand_grid(variant = c("spec_adj", "spec_wb"), template = "7map", class = classes7, outcome = OUTCOMES)) %>%
  mutate(job_id = paste(variant, class, outcome, sep = "__"),
         seed   = SEED + row_number())
job_file <- function(id) file.path(job_dir, paste0(id, ".rds"))

# Prediction grid: visit mean ages (for contrasts) and a curve over age (figures)
CURVE_AGES <- exp(seq(log(4), log(60), length.out = 40))
GRID <- expand_grid(condition = c("nonsocial", "social"), sex = c("female", "male"),
                    bind_rows(tibble(pt = "visit", at = names(VISIT_AGE), age_months = unname(VISIT_AGE)),
                              tibble(pt = "curve", at = NA_character_, age_months = CURVE_AGES))) %>%
  mutate(cond_c = ifelse(condition == "social", 0.5, -0.5),
         sex_c  = ifelse(sex == "male", 0.5, -0.5),
         age_c  = log(age_months) - AGE_CENTER,
         timepoint = factor(case_when(age_months < 8 ~ "5m", age_months < 18 ~ "10m", TRUE ~ "3y"), TP_LEVELS)) %>%
  add_spline()
for (v in COVARS) GRID[[paste0("z_", v)]] <- 0
# Within-child predictions: child means held at the sample average.
# Between-child predictions: a child whose visits are all at that age (means = own terms).
for (j in 1:3) GRID[[paste0("m", j)]] <- M_MEAN[[j]]
for (v in SPEC) for (pre in c("zs_", "w_", "b_")) GRID[[paste0(pre, v)]] <- 0   # spectrum held at the sample mean
GRID_B <- GRID %>% mutate(m1 = a1, m2 = a2, m3 = a3)

# -------------------------------------------------------------------------
# 3. Contrasts (draws x grid matrix on the scale of interest)
# -------------------------------------------------------------------------
pd_fun <- function(x) max(mean(x > 0), mean(x < 0))
summ <- function(x) c(median = median(x), l95 = unname(quantile(x, .025)),
                      u95 = unname(quantile(x, .975)), pd = pd_fun(x))

contrast_draws <- function(E, g) {
  cell <- function(tp, cond = NULL, sx = NULL) {
    k <- g$pt == "visit" & g$at == tp
    if (!is.null(cond)) k <- k & g$condition == cond
    if (!is.null(sx))   k <- k & g$sex == sx
    rowMeans(E[, k, drop = FALSE])
  }
  ceff <- function(tp, sx = NULL) cell(tp, "social", sx) - cell(tp, "nonsocial", sx)
  seff <- function(tp, cond = NULL) cell(tp, cond, "male") - cell(tp, cond, "female")
  out <- list()
  add <- function(contrast, within, at, x) out[[length(out) + 1]] <<- list(contrast = contrast, within = within, at = at, x = x)
  for (tp in TP_LEVELS) {
    add("condition (social - nonsocial)", "all", tp, ceff(tp))
    for (sx in c("female", "male")) add("condition (social - nonsocial)", sx, tp, ceff(tp, sx))
    add("sex (male - female)", "all", tp, seff(tp))
    for (cd in c("nonsocial", "social")) add("sex (male - female)", cd, tp, seff(tp, cd))
    add("condition x sex (cond. effect male - female)", "all", tp, ceff(tp, "male") - ceff(tp, "female"))
  }
  for (pr in list(c("5m", "10m"), c("10m", "3y"), c("5m", "3y"))) {
    at <- paste0(pr[1], "->", pr[2])
    add("age change", "all", at, cell(pr[2]) - cell(pr[1]))
    for (cd in c("nonsocial", "social")) add("age change", cd, at, cell(pr[2], cd) - cell(pr[1], cd))
    for (sx in c("female", "male")) add("age change", sx, at, cell(pr[2], sx = sx) - cell(pr[1], sx = sx))
    add("condition x age (change in cond. effect)", "all", at, ceff(pr[2]) - ceff(pr[1]))
    add("sex x age (change in sex effect)", "all", at, seff(pr[2]) - seff(pr[1]))
  }
  out
}

contrast_table <- function(E, g, log_scale = FALSE, sd_y = NULL) {
  map_dfr(contrast_draws(E, g), function(o) {
    r <- tibble(contrast = o$contrast, within = o$within, at = o$at, !!!as.list(summ(o$x)))
    if (log_scale) r <- r %>% mutate(ratio_median = exp(median), ratio_l95 = exp(l95), ratio_u95 = exp(u95))
    if (!is.null(sd_y)) r <- r %>% mutate(std_median = median / sd_y, std_l95 = l95 / sd_y, std_u95 = u95 / sd_y)
    r
  })
}

# Mundlak model: between-child age change, and between minus within (E = within)
between_rows <- function(Eb, E, g, ...) {
  pick <- function(t, lab) t %>% filter(contrast == "age change", within == "all") %>% mutate(contrast = lab)
  bind_rows(pick(contrast_table(Eb, g, ...), "age change, between-child"),
            pick(contrast_table(Eb - E, g, ...), "age change, between minus within"))
}

pred_table <- function(E, g) {
  bind_cols(g %>% select(condition, sex, pt, at, age_months),
            as_tibble(t(apply(E, 2, function(x) c(median = median(x), l95 = quantile(x, .025, names = FALSE),
                                                   u95 = quantile(x, .975, names = FALSE))))))
}

# -------------------------------------------------------------------------
# 4. One model
# -------------------------------------------------------------------------
run_job <- function(i, templates) {
  job <- jobs[i, ]
  t0 <- Sys.time()
  res <- tryCatch({
    dd <- make_data(job)
    fit <- update(templates[[formula_key(job$variant)]], newdata = dd$data, recompile = FALSE,
                  chains = CHAINS, cores = CORES_PER_MODEL, iter = ITER, warmup = WARMUP, thin = THIN, seed = job$seed,
                  control = list(adapt_delta = ADAPT_DELTA, max_treedepth = MAX_TREEDEPTH), refresh = 0)

    # diagnostics over all saved parameters
    sd_all <- summarise_draws(as_draws_array(fit), rhat, ess_bulk, ess_tail)
    np <- nuts_params(fit)
    diag <- tibble(job_id = job$job_id, n_obs = nrow(dd$data), n_children = n_distinct(dd$data$base_id),
                   n_dropped = dd$n_dropped,
                   max_rhat = max(sd_all$rhat, na.rm = TRUE),
                   min_ess_bulk = min(sd_all$ess_bulk, na.rm = TRUE),
                   min_ess_tail = min(sd_all$ess_tail, na.rm = TRUE),
                   divergences = sum(np$Value[np$Parameter == "divergent__"]),
                   treedepth_hits = sum(np$Value[np$Parameter == "treedepth__"] >= MAX_TREEDEPTH),
                   minutes = as.numeric(difftime(Sys.time(), t0, units = "mins")))

    # population-level and variance parameters
    keep <- grep("^(b_|sd_|cor_)", variables(fit), value = TRUE)
    dr <- as_draws_df(fit, variable = keep)
    params <- summarise_draws(dr, median, ~quantile(.x, c(.025, .975)), pd = pd_fun, rhat, ess_bulk) %>%
      rename(l95 = `2.5%`, u95 = `97.5%`)

    # predictions (re_formula = NA: population average) on the transformed scale
    E <- posterior_epred(fit, newdata = GRID, re_formula = NA) * dd$s + dd$m
    log_scale <- job$outcome != "coverage_clr"
    contr <- contrast_table(E, GRID, log_scale = log_scale, sd_y = dd$s)
    Eb <- NULL
    if (job$variant == "mundlak") {
      Eb <- posterior_epred(fit, newdata = GRID_B, re_formula = NA) * dd$s + dd$m
      contr <- bind_rows(contr, between_rows(Eb, E, GRID, log_scale = log_scale, sd_y = dd$s))
    }
    natural <- if (log_scale) exp(E) else E          # ms, occurrences/s, clr
    preds <- pred_table(natural, GRID)

    lo <- if (job$variant %in% c("main", "spline")) loo(fit) else NULL

    observed <- dd$data %>% group_by(timepoint, condition, sex) %>%
      summarise(n = n(), age_months = mean(age_months),
                mean = if (log_scale) exp(mean(y_raw)) else mean(y_raw),
                se_log = sd(y_raw) / sqrt(n()), .groups = "drop")

    if (job$variant %in% c("main", "spline")) {
      p <- pp_check(fit, type = "dens_overlay_grouped", group = "timepoint", ndraws = 50) +
        ggtitle(paste(job$class, job$outcome, "(z-scored)"))
      ggsave(file.path(fig_dir, "ppcheck", paste0(job$job_id, ".png")), p, width = 9, height = 3.2, dpi = 120)
    }
    if (SAVE_FITS == "all" || (SAVE_FITS == "main" && job$variant %in% c("main", "spline")))
      saveRDS(fit, file.path(fit_dir, paste0(job$job_id, ".rds")))

    out <- list(job = job, m = dd$m, s = dd$s, diag = diag, params = params,
                E = E, Eb = Eb, contrasts = contr, preds = preds, loo = lo, observed = observed)
    saveRDS(out, job_file(job$job_id))
    rm(fit, E, dr, sd_all); gc()
    sprintf("%s done in %.1f min (max Rhat %.3f, div %d)", job$job_id, diag$minutes, diag$max_rhat, diag$divergences)
  }, error = function(e) {
    writeLines(conditionMessage(e), file.path(err_dir, paste0(job$job_id, ".txt")))
    sprintf("%s FAILED: %s", job$job_id, conditionMessage(e))
  })
  message(format(Sys.time(), "%H:%M:%S "), res)
  res
}

# -------------------------------------------------------------------------
# 5. Fit
# -------------------------------------------------------------------------
if (!SUMMARY_ONLY) {
  todo <- which(jobs$variant %in% VARIANTS & !file.exists(job_file(jobs$job_id)))
  cat(sprintf("Backend: %s | models to fit: %d | in parallel: %d models x %d cores | iter %d (warmup %d, thin %d)\n",
              BACKEND, length(todo), N_PARALLEL, CORES_PER_MODEL, ITER, WARMUP, THIN))
  cat(sprintf("Age centered at %.2f months; visit mean ages: %s\n", exp(AGE_CENTER),
              paste(sprintf("%s %.1f", names(VISIT_AGE), VISIT_AGE), collapse = ", ")))
  cat("Joint k=5 classes:", paste(k5_classes, collapse = ", "), "\n")
  if (length(todo)) {
    keys <- unique(map_chr(jobs$variant[todo], formula_key))
    templates <- list()
    for (k in keys) {
      first <- todo[map_chr(jobs$variant[todo], formula_key) == k][1]
      cat("Compiling", k, "model ...\n")
      templates[[k]] <- brm(FORMULAS[[k]], data = make_data(jobs[first, ])$data, prior = PRIORS,
                            chains = 0, backend = BACKEND, silent = 2)
    }
    msgs <- mclapply(todo, run_job, templates = templates, mc.cores = min(N_PARALLEL, length(todo)),
                     mc.preschedule = FALSE)
    cat("\n", paste(unlist(msgs), collapse = "\n"), "\n")
  }
}

# -------------------------------------------------------------------------
# 6. Summaries
# -------------------------------------------------------------------------
done <- jobs %>% filter(file.exists(job_file(job_id)))
cat(sprintf("\n==== SUMMARY: %d of %d models finished ====\n", nrow(done), nrow(jobs)))
if (!nrow(done)) quit(save = "no")
R <- setNames(map(done$job_id, ~ readRDS(job_file(.x))), done$job_id)
lab <- function(r) tibble(variant = r$job$variant, template = r$job$template, class = r$job$class, outcome = r$job$outcome)

diag_all <- map_dfr(R, ~ bind_cols(lab(.x), .x$diag))
write_csv(diag_all, file.path(out_dir, "diagnostics.csv"))
bad <- diag_all %>% filter(max_rhat > 1.01 | min_ess_bulk < 400 | min_ess_tail < 400 | divergences > 0)
cat("\nConvergence: max Rhat", round(max(diag_all$max_rhat), 3), "| min bulk ESS", round(min(diag_all$min_ess_bulk)),
    "| divergences", sum(diag_all$divergences), "| treedepth hits", sum(diag_all$treedepth_hits), "\n")
if (nrow(bad)) { cat("Models needing attention (Rhat > 1.01, ESS < 400 or divergences):\n"); print(bad %>% select(job_id, max_rhat, min_ess_bulk, min_ess_tail, divergences)) }

write_csv(map_dfr(R, ~ bind_cols(lab(.x), .x$params)), file.path(out_dir, "parameters.csv"))
contr_all <- map_dfr(R, ~ bind_cols(lab(.x), .x$contrasts))
write_csv(contr_all, file.path(out_dir, "contrasts.csv"))
write_csv(map_dfr(R, ~ bind_cols(lab(.x), .x$preds)), file.path(out_dir, "predictions.csv"))

# ---- coverage as % of labeled time, from the clr models of one template ----
comp_contr <- list(); comp_pred <- list(); comp_obs <- list()
for (vt in unique(paste(done$variant, done$template))) {
  v <- word(vt, 1); tm <- word(vt, 2)
  cls <- if (tm == "7map") classes7 else k5_classes
  ids <- paste(v, cls, "coverage_clr", sep = "__")
  if (!all(ids %in% names(R))) next
  A <- simplify2array(map(ids, ~ R[[.x]]$E))               # draws x grid x class
  P <- 100 * exp(A) / array(apply(exp(A), c(1, 2), sum), dim(A))
  Pb <- NULL
  if (v == "mundlak" && all(map_lgl(ids, ~ !is.null(R[[.x]]$Eb)))) {
    Ab <- simplify2array(map(ids, ~ R[[.x]]$Eb))
    Pb <- 100 * exp(Ab) / array(apply(exp(Ab), c(1, 2), sum), dim(Ab))
  }
  for (k in seq_along(cls)) {
    info <- tibble(variant = v, template = tm, class = cls[k], outcome = "coverage_pct")
    ct <- contrast_table(P[, , k], GRID)
    if (!is.null(Pb)) ct <- bind_rows(ct, between_rows(Pb[, , k], P[, , k], GRID))
    comp_contr[[length(comp_contr) + 1]] <- bind_cols(info, ct)
    comp_pred[[length(comp_pred) + 1]]  <- bind_cols(info, pred_table(P[, , k], GRID))
  }
  src <- if (tm == "7map") long7 else long5
  comp_obs[[vt]] <- src %>% group_by(timepoint, condition, sex, class) %>%
    summarise(age_months = mean(age_months), g = mean(clr), .groups = "drop") %>%
    group_by(timepoint, condition, sex) %>% mutate(mean = 100 * exp(g) / sum(exp(g))) %>% ungroup() %>%
    mutate(variant = v, template = tm)
}
comp_contr <- bind_rows(comp_contr); comp_pred <- bind_rows(comp_pred)
if (nrow(comp_contr)) {
  write_csv(comp_contr, file.path(out_dir, "contrasts_coverage_pct.csv"))
  write_csv(comp_pred, file.path(out_dir, "predictions_coverage_pct.csv"))
}

# ---- LOO: linear log-age vs spline ----
loo_rows <- list()
for (cl in unique(done$class)) for (oc in OUTCOMES) {
  a <- paste("main", cl, oc, sep = "__"); b <- paste("spline", cl, oc, sep = "__")
  if (!all(c(a, b) %in% names(R)) || is.null(R[[a]]$loo) || is.null(R[[b]]$loo)) next
  dd <- R[[b]]$loo$pointwise[, "elpd_loo"] - R[[a]]$loo$pointwise[, "elpd_loo"]
  pk <- function(l) 100 * mean(l$diagnostics$pareto_k > 0.7)
  loo_rows[[length(loo_rows) + 1]] <- tibble(
    class = cl, outcome = oc, elpd_spline_minus_linear = sum(dd), se = sqrt(length(dd)) * sd(dd),
    favors = ifelse(sum(dd) > 2 * sqrt(length(dd)) * sd(dd), "spline",
                    ifelse(sum(dd) < -2 * sqrt(length(dd)) * sd(dd), "linear", "neither")),
    pct_high_k_linear = pk(R[[a]]$loo), pct_high_k_spline = pk(R[[b]]$loo))
}
loo_tab <- bind_rows(loo_rows)
if (nrow(loo_tab)) {
  write_csv(loo_tab, file.path(out_dir, "loo_linear_vs_spline.csv"))
  cat("\nLOO, elpd(spline) - elpd(linear log-age); 'favors' needs |diff| > 2 SE.\n",
      "Many Pareto k > 0.7 (two recordings per visit), so treat LOO as a rough guide.\n")
  print(loo_tab %>% mutate(across(where(is.numeric), ~ round(.x, 1))), n = Inf)
}

# ---- Console overview of the main model ----
fmt <- function(m, l, u, pd) sprintf("%+.2f [%+.2f,%+.2f]%s", m, l, u, ifelse(l > 0 | u < 0, "*", " "))
key <- tribble(~contrast, ~within, ~at, ~short,
  "condition (social - nonsocial)", "all", "5m",  "cond@5m",
  "condition (social - nonsocial)", "all", "10m", "cond@10m",
  "condition (social - nonsocial)", "all", "3y",  "cond@3y",
  "sex (male - female)",            "all", "5m",  "sex@5m",
  "sex (male - female)",            "all", "10m", "sex@10m",
  "sex (male - female)",            "all", "3y",  "sex@3y",
  "age change",                     "all", "5m->10m", "age 5m-10m",
  "age change",                     "all", "10m->3y", "age 10m-3y")
show_key <- function(tab, oc, v = PRIMARY, note = "") {
  t <- tab %>% filter(variant == v, outcome == oc) %>% inner_join(key, by = c("contrast", "within", "at"))
  if (!nrow(t)) return(invisible())
  cat(sprintf("\n%s, %s model%s %s\n", oc, v, ifelse(v == PRIMARY, " (primary)", ""), note))
  print(t %>% mutate(est = fmt(median, l95, u95)) %>% select(class, short, est) %>%
          pivot_wider(names_from = short, values_from = est) %>%
          arrange(match(class, c(classes7, k5_classes))) %>% as.data.frame(), right = FALSE)
}
if (nrow(comp_contr)) show_key(comp_contr, "coverage_pct", note = "(percentage points of labeled time)")
show_key(contr_all %>% mutate(median = 100 * (exp(median) - 1), l95 = 100 * (exp(l95) - 1), u95 = 100 * (exp(u95) - 1)),
         "duration", note = "(% change in mean duration)")
show_key(contr_all %>% mutate(median = 100 * (exp(median) - 1), l95 = 100 * (exp(l95) - 1), u95 = 100 * (exp(u95) - 1)),
         "occurrence", note = "(% change in occurrence rate)")
cat("* = 95% CrI excludes 0. Interactions and per-sex/per-condition effects: contrasts.csv\n")

# ---- Robustness: main vs covariates vs k5 (same contrasts side by side) ----
rob <- bind_rows(contr_all, comp_contr) %>%
  filter(variant %in% c(PRIMARY, "cov_spline", "k5_spline", "main"), outcome != "coverage_clr") %>%
  mutate(est = fmt(median, l95, u95)) %>%
  select(class, outcome, contrast, within, at, variant, est) %>%
  pivot_wider(names_from = variant, values_from = est)
rob <- rob %>% select(class, outcome, contrast, within, at, any_of(c(PRIMARY, "cov_spline", "k5_spline", "main"))) %>%
  rename(any_of(c(primary_spline = PRIMARY, linear_age = "main")))
write_csv(rob, file.path(out_dir, "robustness_spline_cov_k5_linear.csv"))

# ---- Practical significance (ROPE), primary model ----
# Region of practical equivalence: an effect is "meaningful" if >= 95% of its
# posterior lies beyond the ROPE on one side, "negligible" if >= 95% lies
# inside it, otherwise "uncertain". Two ROPEs, set in advance:
#   natural:      coverage +/-0.5 percentage points; duration and occurrence
#                 +/-2% (about 1 ms of a ~50 ms mean duration, a quarter of
#                 one 3.9 ms sample at 256 Hz)
#   standardised: +/-0.1 SD of the outcome on the model scale (clr or log),
#                 half of a conventionally "small" effect (Kruschke)
ROPE_NAT <- c(coverage_pct = 0.5, duration = 2, occurrence = 2)
ROPE_STD <- 0.1
rope_row <- function(x, w) {
  pin <- mean(abs(x) < w); pa <- mean(x >= w); pb <- mean(x <= -w)
  tibble(p_in = pin, p_above = pa, p_below = pb,
         decision = case_when(pa >= .95 ~ "meaningful +", pb >= .95 ~ "meaningful -",
                              pin >= .95 ~ "negligible", TRUE ~ "uncertain"))
}
rope_rows <- list()
for (cl in classes7) for (oc in OUTCOMES) {
  id <- paste(PRIMARY, cl, oc, sep = "__"); if (!id %in% names(R)) next
  r <- R[[id]]
  std <- contrast_draws(r$E, GRID)                                   # model scale
  nat <- if (oc == "coverage_clr") {
    ids <- paste(PRIMARY, classes7, "coverage_clr", sep = "__"); if (!all(ids %in% names(R))) next
    A <- simplify2array(map(ids, ~ R[[.x]]$E))
    P <- 100 * exp(A) / array(apply(exp(A), c(1, 2), sum), dim(A))
    contrast_draws(P[, , match(cl, classes7)], GRID)
  } else map(std, ~ { .x$x <- 100 * (exp(.x$x) - 1); .x })
  ocn <- if (oc == "coverage_clr") "coverage_pct" else oc
  for (j in seq_along(std)) {
    if (std[[j]]$within != "all") next
    xn <- nat[[j]]$x
    rope_rows[[length(rope_rows) + 1]] <- bind_cols(
      tibble(class = cl, outcome = ocn, contrast = std[[j]]$contrast, at = std[[j]]$at,
             median = median(xn), l95 = quantile(xn, .025, names = FALSE), u95 = quantile(xn, .975, names = FALSE),
             rope = ROPE_NAT[[ocn]]),
      rope_row(xn, ROPE_NAT[[ocn]]),
      rope_row(std[[j]]$x / r$s, ROPE_STD) %>% rename_with(~ paste0(.x, "_std")))
  }
}
rope <- bind_rows(rope_rows)
if (nrow(rope)) {
  rope <- rope %>% mutate(ci_excludes_0 = l95 > 0 | u95 < 0)
  write_csv(rope, file.path(out_dir, "practical_significance_rope.csv"))
  sym <- function(d) recode(d, "meaningful +" = "++", "meaningful -" = "--", "negligible" = "~0", "uncertain" = "?")
  cat("\n==== PRACTICAL SIGNIFICANCE (primary model) ====\n",
      sprintf("ROPE: coverage +/-%.1f pts, duration/occurrence +/-%.0f%%; ++/-- = meaningful (>=95%% beyond ROPE),\n",
              ROPE_NAT[["coverage_pct"]], ROPE_NAT[["duration"]]),
      " ~0 = negligible (>=95% inside), ? = uncertain. Cell: natural-ROPE decision / standardised (+/-0.1 SD) decision\n")
  keyc <- tribble(~contrast, ~at, ~short,
    "condition (social - nonsocial)", "5m", "cond 5m", "condition (social - nonsocial)", "10m", "cond 10m",
    "condition (social - nonsocial)", "3y", "cond 3y", "sex (male - female)", "5m", "sex 5m",
    "sex (male - female)", "10m", "sex 10m", "sex (male - female)", "3y", "sex 3y",
    "age change", "5m->10m", "age 5m-10m", "age change", "10m->3y", "age 10m-3y")
  for (oc in c("coverage_pct", "duration", "occurrence")) {
    t <- rope %>% filter(outcome == oc) %>% inner_join(keyc, by = c("contrast", "at")) %>%
      mutate(cell = paste0(sym(decision), "/", sym(decision_std))) %>%
      select(class, short, cell) %>% pivot_wider(names_from = short, values_from = cell)
    cat("\n", oc, "\n"); print(as.data.frame(t[, c("class", intersect(keyc$short, names(t)))]), row.names = FALSE, right = FALSE)
  }
  sn <- rope %>% filter(ci_excludes_0, decision != "meaningful +", decision != "meaningful -")
  cat(sprintf("\nEffects whose 95%% CrI excludes 0 but are NOT practically meaningful (natural ROPE): %d of %d credible effects\n",
              nrow(sn), sum(rope$ci_excludes_0)))
  if (nrow(sn)) print(as.data.frame(sn %>% mutate(est = sprintf("%+.2f [%+.2f,%+.2f]", median, l95, u95)) %>%
                                      select(class, outcome, contrast, at, est, p_in, decision, decision_std)),
                      row.names = FALSE, right = FALSE)
}

# ---- Within-child checks: complete-case and Mundlak vs primary ----
concl <- function(l, u) ifelse(l > 0, "+", ifelse(u < 0, "-", "0"))
pct <- function(t) t %>% mutate(across(c(median, l95, u95), ~ 100 * (exp(.x) - 1)))
wc <- bind_rows(pct(contr_all %>% filter(outcome %in% c("duration", "occurrence"))), comp_contr) %>%
  filter(variant %in% c(PRIMARY, "complete", "mundlak"), within == "all",
         variant != "mundlak" | grepl("^age change", contrast))
if (any(c("complete", "mundlak") %in% wc$variant)) {
  wc <- wc %>% mutate(col = case_when(variant == PRIMARY ~ "primary",
                                      variant == "complete" ~ "complete_3visits",
                                      contrast == "age change" ~ "within_child",
                                      contrast == "age change, between-child" ~ "between_child",
                                      TRUE ~ "between_minus_within"),
                      contrast = ifelse(variant == "mundlak", "age change", contrast),
                      est = fmt(median, l95, u95), conclusion = concl(l95, u95))
  wide <- wc %>% select(class, outcome, contrast, at, col, est) %>%
    pivot_wider(names_from = col, values_from = est)
  cc <- wc %>% select(class, outcome, contrast, at, col, conclusion) %>%
    pivot_wider(names_from = col, values_from = conclusion, names_prefix = "c_")
  wide <- wide %>% left_join(cc, by = c("class", "outcome", "contrast", "at")) %>%
    arrange(outcome, match(class, classes7), contrast, at)
  for (cn in c("primary", "complete_3visits", "within_child", "between_child", "between_minus_within"))
    for (nm in c(cn, paste0("c_", cn))) if (!nm %in% names(wide)) wide[[nm]] <- NA_character_
  write_csv(wide, file.path(out_dir, "within_child_checks.csv"))
  cols <- intersect(c("primary", "complete_3visits", "within_child", "between_child", "between_minus_within"), names(wide))
  cat("\n==== WITHIN-CHILD AGE EFFECTS (coverage: points; duration/occurrence: % change) ====\n",
      "complete_3visits = children with all three visits; within_child / between_child from the Mundlak model;\n",
      "between_minus_within ~ 0 means visit patterns / attrition do not bias the age effect. * = 95% CrI excludes 0\n")
  for (oc in c("coverage_pct", "duration", "occurrence")) {
    t <- wide %>% filter(outcome == oc, contrast == "age change")
    if (!nrow(t)) next
    cat("\n", oc, "\n"); print(as.data.frame(t %>% select(class, at, all_of(cols))), right = FALSE, row.names = FALSE)
  }
  # conclusions that change relative to the primary model
  chg <- wide %>% filter(!is.na(c_primary)) %>%
    filter((!is.na(c_complete_3visits) & c_complete_3visits != c_primary) |
           (contrast == "age change" & !is.na(c_within_child) & c_within_child != c_primary))
  cat(sprintf("\nContrasts (condition, sex, age; all visits) whose conclusion differs from the primary model: %d of %d\n",
              nrow(chg), sum(!is.na(wide$c_primary))))
  if (nrow(chg)) print(as.data.frame(chg %>% select(class, outcome, contrast, at, any_of(c("primary", "complete_3visits", "within_child")))),
                       right = FALSE, row.names = FALSE)
  bmw <- wide %>% filter(contrast == "age change", !is.na(c_between_minus_within), c_between_minus_within != "0")
  cat(sprintf("Between-minus-within age differences whose 95%% CrI excludes 0: %d of %d\n",
              nrow(bmw), sum(!is.na(wide$c_between_minus_within))))
}

# ---- Spectral basis: attenuation (spec_adj) and between/within coupling (spec_wb) ----
if (any(c("spec_adj", "spec_wb") %in% done$variant)) {
  cat("\n==== SPECTRAL BASIS OF MICROSTATE EFFECTS ====\n")
  if (HAS_SPEC) {
    rs <- long7 %>% distinct(participant_id, condition, .keep_all = TRUE)
    cat("Correlations among the spectral covariates (z over all recordings):\n")
    print(round(cor(rs[paste0("zs_", SPEC)], use = "pairwise.complete.obs"), 2))
    cat("Same, standardised within visit x condition:\n")
    print(round(cor(rs[paste0("zc_", SPEC)], use = "pairwise.complete.obs"), 2))
  }
  pctt <- function(t) t %>% mutate(across(c(median, l95, u95), ~ 100 * (exp(.x) - 1)))
  allc <- bind_rows(pctt(contr_all %>% filter(outcome %in% c("duration", "occurrence"))), comp_contr) %>%
    filter(within == "all", variant %in% c(PRIMARY, "spec_adj"))
  keyA <- tribble(~contrast, ~at,
    "age change", "5m->10m", "age change", "10m->3y",
    "condition (social - nonsocial)", "5m", "condition (social - nonsocial)", "10m", "condition (social - nonsocial)", "3y",
    "sex (male - female)", "5m", "sex (male - female)", "10m", "sex (male - female)", "3y")
  A <- allc %>% inner_join(keyA, by = c("contrast", "at")) %>%
    select(variant, class, outcome, contrast, at, median, l95, u95) %>%
    pivot_wider(names_from = variant, values_from = c(median, l95, u95))
  if (all(c(paste0("median_", PRIMARY), "median_spec_adj") %in% names(A))) {
    A <- A %>% mutate(
      primary = fmt(.data[[paste0("median_", PRIMARY)]], .data[[paste0("l95_", PRIMARY)]], .data[[paste0("u95_", PRIMARY)]]),
      adjusted = fmt(median_spec_adj, l95_spec_adj, u95_spec_adj),
      primary_credible = .data[[paste0("l95_", PRIMARY)]] > 0 | .data[[paste0("u95_", PRIMARY)]] < 0,
      pct_explained = ifelse(primary_credible, 100 * (1 - median_spec_adj / .data[[paste0("median_", PRIMARY)]]), NA)) %>%
      arrange(outcome, match(class, classes7), contrast, at)
    write_csv(A, file.path(out_dir, "spectral_attenuation.csv"))
    cat("\nA. How much of each microstate effect does the spectrum account for?\n",
        "  primary vs the same model holding the recording's spectrum at the sample mean (spec_adj).\n",
        "  pct_explained = 1 - adjusted/primary (posterior medians), shown where the primary effect is credible;\n",
        "  > 100 = reverses sign; < 0 = grows. Coverage in points, duration/occurrence in %.\n")
    for (oc in c("coverage_pct", "duration", "occurrence")) {
      t <- A %>% filter(outcome == oc, primary_credible)
      if (!nrow(t)) next
      cat("\n", oc, "\n")
      print(as.data.frame(t %>% transmute(class, contrast = str_replace(contrast, " \\(.*", ""), at, primary, adjusted,
                                          pct_explained = round(pct_explained))), right = FALSE, row.names = FALSE)
    }
    s_sum <- A %>% filter(primary_credible) %>% group_by(contrast = str_replace(contrast, " \\(.*", "")) %>%
      summarise(n = n(), median_pct_explained = round(median(pct_explained, na.rm = TRUE)),
                n_no_longer_credible = sum(!(l95_spec_adj > 0 | u95_spec_adj < 0)), .groups = "drop")
    cat("\n  Summary over credible primary effects:\n"); print(as.data.frame(s_sum), row.names = FALSE)
  }
  P <- map_dfr(R[grepl("^spec_wb__", names(R))], ~ bind_cols(lab(.x), .x$params)) %>%
    filter(grepl("^b_(w|b)_", variable)) %>%
    mutate(level = ifelse(grepl("^b_w_", variable), "within", "between"),
           predictor = sub("^b_(w|b)_", "", variable),
           est = sprintf("%+.2f%s", median, ifelse(l95 > 0 | u95 < 0, ifelse(abs(median) >= 0.1, "**", "*"), "")))
  if (nrow(P)) {
    write_csv(P, file.path(out_dir, "spectral_coupling.csv"))
    cat("\nB. Coupling of microstates with the spectrum (spec_wb): outcome SD per SD of the predictor,\n",
        "  predictors standardised within visit x condition. between = children who stand higher at their age;\n",
        "  within = a child whose standing changes. * = 95% CrI excludes 0; ** = also |b| >= 0.1 SD\n")
    for (lv in c("within", "between")) {
      cat("\n ", lv, "-child\n", sep = "")
      print(as.data.frame(P %>% filter(level == lv) %>% select(class, outcome, predictor, est) %>%
                            pivot_wider(names_from = predictor, values_from = est) %>%
                            arrange(match(outcome, OUTCOMES), match(class, classes7)) %>%
                            select(class, outcome, any_of(SPEC))), right = FALSE, row.names = FALSE)
    }
  }
}

# ---- Figures: predicted trajectories with observed cell means ----
plot_traj <- function(pred, obs, ylab, title, file) {
  pc <- pred %>% filter(pt == "curve")
  p <- ggplot(pc, aes(age_months, median, colour = condition, fill = condition, linetype = sex)) +
    geom_ribbon(aes(ymin = l95, ymax = u95), alpha = .12, colour = NA) +
    geom_line(linewidth = .7) +
    geom_point(data = obs, aes(age_months, mean, shape = sex), inherit.aes = FALSE, size = 1.6,
               colour = ifelse(obs$condition == "social", "#e66101", "#5e3c99")) +
    scale_x_log10(breaks = c(5, 10, 24, 36, 48, 60)) +
    scale_colour_manual(values = c(nonsocial = "#5e3c99", social = "#e66101")) +
    scale_fill_manual(values = c(nonsocial = "#5e3c99", social = "#e66101")) +
    facet_wrap(~ class, scales = "free_y", nrow = 2) +
    labs(x = "Age (months, log scale)", y = ylab, title = title,
         subtitle = "Lines: population-average posterior median and 95% CrI; points: observed cell means") +
    theme_bw(base_size = 10) + theme(legend.position = "bottom")
  ggsave(file, p, width = 12, height = 6.5, dpi = 150)
}
for (v in unique(done$variant)) {
  tm <- template_of(v); cls <- if (tm == "7map") classes7 else k5_classes
  ord <- function(d) d %>% mutate(class = factor(class, cls))
  pr <- comp_pred %>% filter(variant == v)
  if (nrow(pr)) plot_traj(ord(pr), ord(comp_obs[[paste(v, tm)]]), "Coverage (% of labeled time)",
                          paste("Coverage -", v), file.path(fig_dir, paste0("coverage_", v, ".png")))
  for (oc in c("duration", "occurrence")) {
    ids <- intersect(paste(v, cls, oc, sep = "__"), names(R)); if (!length(ids)) next
    pr <- map_dfr(ids, ~ bind_cols(lab(R[[.x]]), R[[.x]]$preds))
    ob <- map_dfr(ids, ~ bind_cols(lab(R[[.x]]), R[[.x]]$observed))
    plot_traj(ord(pr), ord(ob), if (oc == "duration") "Mean duration (ms, geometric mean)" else "Occurrences per second (geometric mean)",
              paste(str_to_sentence(oc), "-", v), file.path(fig_dir, paste0(oc, "_", v, ".png")))
  }
}
cat("\nTables and figures:", out_dir, "\n")
