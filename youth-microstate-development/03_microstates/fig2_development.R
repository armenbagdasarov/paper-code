# =========================================================================
# fig2_development.R -- Figure 2: development and viewing condition
#
#   a  Coverage of each map across age (spline model, posterior median,
#      averaged over condition and sex) with observed visit means
#   b  Mean duration of each map across age (same)
#   c  Social minus nonsocial coverage at each visit (posterior median, 95% CrI);
#      faded = CrI includes 0; open = not robust to quality covariates or the
#      five-map template; dotted lines = region of practical equivalence
#
# Inputs:  analysis/youth_ms_analysis_long.csv
#          analysis/brms/predictions_coverage_pct.csv, predictions.csv,
#          contrasts_coverage_pct.csv
# Output:  figures/fig2_development.png / .pdf
#
# Usage (from 03_microstates):  Rscript fig2_development.R
# =========================================================================

suppressPackageStartupMessages({
  library(dplyr); library(tidyr); library(readr); library(ggplot2); library(patchwork)
})
options(lifecycle_verbosity = "quiet")

source("config.R")
an   <- analysis_dir
bdir <- file.path(analysis_dir, "brms")
figs <- figures_dir
dir.create(figs, showWarnings = FALSE, recursive = TRUE)
need <- function(...) { p <- file.path(...); if (!file.exists(p)) stop("missing ", p); p }

CLASSES   <- c("S1", "S2", "S3", "S4", "S5", "Infant", "M7")
CLASS_COL <- c(S1 = "#3B6FB6", S2 = "#2A9D8F", S3 = "#7FB8DA", S4 = "#9B72B0",
               S5 = "#E9A23B", Infant = "#D1495B", M7 = "#8A8A8A")
TPS   <- c("5m", "10m", "3y")
TPLAB <- c("5m" = "5 mo", "10m" = "10 mo", "3y" = "3 y")
fix_names <- function(x) recode(x, "3y" = "M7")
mm <- 1 / 25.4

theme_fig <- function() {
  theme_classic(base_size = 7, base_family = "sans") %+replace%
    theme(axis.line = element_line(linewidth = 0.3), axis.ticks = element_line(linewidth = 0.3),
          axis.text = element_text(size = 6.3, colour = "grey15"),
          axis.title = element_text(size = 7, colour = "grey10"),
          plot.title = element_text(size = 7.5, face = "bold", hjust = 0, margin = margin(0, 0, 3, 0)),
          plot.tag = element_text(size = 10, face = "bold"),
          legend.text = element_text(size = 6.5), legend.title = element_blank(),
          legend.key.size = unit(3, "mm"), legend.position = "bottom",
          plot.background = element_rect(fill = "white", colour = NA))
}

# --- data ----------------------------------------------------------------
long <- read_csv(need(an, "youth_ms_analysis_long.csv"), show_col_types = FALSE) %>%
  mutate(class = factor(fix_names(class), CLASSES), timepoint = factor(timepoint, TPS))

# observed visit means on the model's scale (composition of mean clr; geometric mean duration)
obs_cov <- long %>% group_by(timepoint, class) %>%
  summarise(age_months = mean(age_months), g = mean(clr), .groups = "drop") %>%
  group_by(timepoint) %>% mutate(value = 100 * exp(g) / sum(exp(g))) %>% ungroup()
obs_dur <- long %>% filter(timecov > 0, meandurs > 0) %>% group_by(timepoint, class) %>%
  summarise(age_months = mean(age_months), value = exp(mean(log(1000 * meandurs))), .groups = "drop")

# population-average curves: mean over the four condition x sex curves
pred <- bind_rows(read_csv(need(bdir, "predictions_coverage_pct.csv"), show_col_types = FALSE),
                  read_csv(need(bdir, "predictions.csv"), show_col_types = FALSE) %>% filter(outcome == "duration")) %>%
  filter(variant == "spline", template == "7map", pt == "curve") %>%
  mutate(class = factor(fix_names(class), CLASSES)) %>%
  group_by(outcome, class, age_months) %>% summarise(median = mean(median), .groups = "drop")

con_all <- read_csv(need(bdir, "contrasts_coverage_pct.csv"), show_col_types = FALSE) %>%
  filter(within == "all", contrast == "condition (social - nonsocial)", at %in% TPS) %>%
  mutate(class = fix_names(class), cred = l95 > 0 | u95 < 0)
# robust = same conclusion (credible or not, same sign) with quality covariates and with the 5-map template
alt <- con_all %>% filter(variant %in% c("cov_spline", "k5_spline")) %>%
  select(variant, class, at, alt_med = median, alt_cred = cred)
con <- con_all %>% filter(variant == "spline") %>%
  left_join(alt, by = c("class", "at"), relationship = "many-to-many") %>%
  group_by(class, at, median, l95, u95, cred) %>%
  summarise(robust = all(is.na(alt_cred) | (cred == alt_cred & (!cred | sign(median) == sign(alt_med)))),
            .groups = "drop") %>%
  mutate(class = factor(class, rev(CLASSES)), at = factor(at, rev(TPS)),
         shape = ifelse(robust, "robust", "not robust"))
cat("Condition effects on coverage (pp):\n"); print(as.data.frame(con %>% arrange(class, at)), digits = 2)

# --- panels --------------------------------------------------------------
age_scale <- scale_x_log10(breaks = c(5, 10, 20, 40), labels = c("5", "10", "20", "40"))
visits <- annotate("rect", xmin = c(4, 9, 24), xmax = c(7, 12, 60), ymin = -Inf, ymax = Inf, fill = "grey95")

traj <- function(oc, obs, ylab, title) {
  ggplot(filter(pred, outcome == oc), aes(age_months, median, colour = class)) +
    visits +
    geom_line(linewidth = 0.6) +
    geom_point(data = obs, aes(age_months, value), size = 1.1, shape = 21, fill = "white", stroke = 0.5) +
    age_scale + scale_colour_manual(values = CLASS_COL, breaks = CLASSES) +
    labs(x = "Age (months, log scale)", y = ylab, title = title) +
    guides(colour = guide_legend(nrow = 1, override.aes = list(linewidth = 0.8, size = 1.3))) +
    theme_fig()
}
pa <- traj("coverage_pct", obs_cov, "Coverage (% of labeled time)", "Coverage")
pb <- traj("duration", obs_dur, "Mean duration (ms)", "Duration")

pc <- ggplot(con, aes(median, class, colour = at, group = at)) +   # dotted lines: region of practical equivalence, +/- 0.5 pp
  geom_vline(xintercept = c(-0.5, 0.5), colour = "grey70", linewidth = 0.35, linetype = "11") +
  geom_vline(xintercept = 0, colour = "grey60", linewidth = 0.3) +
  geom_linerange(aes(xmin = l95, xmax = u95, alpha = cred), linewidth = 0.5,
                 position = position_dodge(width = 0.6)) +
  geom_point(aes(alpha = cred, fill = ifelse(robust, as.character(at), "hollow")), shape = 21,
             size = 1.4, stroke = 0.5, position = position_dodge(width = 0.6)) +
  scale_fill_manual(values = c("5m" = "#3B0F70", "10m" = "#2A9D8F", "3y" = "#D4A017", hollow = "white"),
                    guide = "none") +
  scale_colour_manual(values = c("5m" = "#3B0F70", "10m" = "#2A9D8F", "3y" = "#D4A017"),
                      breaks = TPS, labels = TPLAB, name = NULL) +
  scale_alpha_manual(values = c(`TRUE` = 1, `FALSE` = 0.35), guide = "none") +
  labs(x = "Social minus nonsocial (pp)", y = NULL, title = "Viewing condition") +
  guides(colour = guide_legend(nrow = 1)) +
  theme_fig() + theme(axis.text.y = element_text(face = "bold", size = 6.5))

fig <- pa + pb + pc + plot_layout(widths = c(1, 1, 0.9), guides = "collect") +
  plot_annotation(tag_levels = "a") &
  theme(legend.position = "bottom", legend.box = "horizontal", legend.box.spacing = unit(1, "mm"),
        legend.spacing.x = unit(1, "mm"), legend.margin = margin(0, 8, 0, 8))

ggsave(file.path(figs, "fig2_development.png"), fig, width = 180 * mm, height = 70 * mm, dpi = 600, bg = "white")
dev_pdf <- if (capabilities("cairo")) cairo_pdf else pdf
ggsave(file.path(figs, "fig2_development.pdf"), fig, width = 180 * mm, height = 70 * mm, device = dev_pdf, bg = "white")
cat("Wrote figures/fig2_development.png/.pdf\n")
