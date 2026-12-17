# =========================================================================
# figS1_S2.R -- Supplementary Figures S1 and S2
#
#   S1  Sample flow: child-visits retained and excluded at each step, by
#       visit, counted from the QC exclusion logs and the analysis roster
#   S2  Condition, sex and age effects for every map and measure (spline
#       model; posterior median and 95% CrI). Faded = CrI includes 0;
#       open = not robust to quality covariates or the five-map template
#
# Inputs:  <preproc_root>/03_qc1/exclusion_log.csv, recordings_to_process.csv
#          <preproc_root>/05_qc2/qc2_exclusion_log.csv, microstate_roster.csv
#          analysis/brms/contrasts.csv, contrasts_coverage_pct.csv
# Output:  figures/figS1_sample_flow.png / .pdf, figures/figS2_effects.png / .pdf
#
# Usage (from 03_microstates):  Rscript figS1_S2.R
# =========================================================================

suppressPackageStartupMessages({
  library(dplyr); library(tidyr); library(readr); library(ggplot2); library(scales)
})
options(lifecycle_verbosity = "quiet")

source("config.R")
qc1_dir <- file.path(preproc_root, "03_qc1")
bdir    <- file.path(analysis_dir, "brms")
figs    <- figures_dir
dir.create(figs, showWarnings = FALSE, recursive = TRUE)
need <- function(...) { p <- file.path(...); if (!file.exists(p)) stop("missing ", p); p }

CLASSES  <- c("S1", "S2", "S3", "S4", "S5", "Infant", "M7")
TPS      <- c("5m", "10m", "3y")
TP_LAB   <- c("5m" = "5 months", "10m" = "10 months", "3y" = "3 years")
AGE_COL  <- c("5m" = "#3B0F70", "10m" = "#2A9D8F", "3y" = "#D4A017")
STEP_COL <- c("5m->10m" = "#8AB17D", "10m->3y" = "#E76F51")
STEP_LAB <- c("5m" = "5 mo", "10m" = "10 mo", "3y" = "3 y", "5m->10m" = "5 → 10 mo", "10m->3y" = "10 mo → 3 y")
EFF_LAB  <- c(coverage_pct = "Coverage (pp)", duration = "Duration (% change)",
              occurrence = "Occurrence (% change)")
fix_names  <- function(x) recode(x, "3y" = "M7")
pct_change <- function(x) 100 * (exp(x) - 1)
mm <- 1 / 25.4

save_fig <- function(p, name, w, h) {
  dev_pdf <- if (capabilities("cairo")) cairo_pdf else pdf
  ggsave(file.path(figs, paste0(name, ".png")), p, width = w * mm, height = h * mm, dpi = 600, bg = "white")
  ggsave(file.path(figs, paste0(name, ".pdf")), p, width = w * mm, height = h * mm, device = dev_pdf, bg = "white")
  cat("Wrote figures/", name, ".png/.pdf\n", sep = "")
}

# -------------------------------------------------------------------------
# S1 -- sample flow
# -------------------------------------------------------------------------
excl  <- read_csv(need(qc1_dir, "exclusion_log.csv"), show_col_types = FALSE)
kept1 <- read_csv(need(qc1_dir, "recordings_to_process.csv"), show_col_types = FALSE)
qc2   <- read_csv(need(dirname(roster_path), "qc2_exclusion_log.csv"), show_col_types = FALSE)
final <- read_csv(need(roster_path), show_col_types = FALSE)

n_by <- function(d) d %>% distinct(timepoint, participant_id) %>% count(timepoint)
step_counts <- excl %>%
  mutate(step = case_when(stage == "eligibility" & grepl("gestation", reason) ~ "twin",
                          stage == "eligibility" ~ "age",
                          stage == "error" ~ "err",
                          stage == "QC" ~ "qc",
                          stage == "duplicate" ~ "dup",
                          TRUE ~ "other")) %>%
  distinct(timepoint, participant_id, step) %>% count(timepoint, step) %>%
  pivot_wider(names_from = step, values_from = n, values_fill = 0)
if ("other" %in% names(step_counts)) stop("unrecognized stage in exclusion_log.csv")

flow <- tibble(timepoint = TPS) %>%
  left_join(step_counts, by = "timepoint") %>%
  left_join(n_by(kept1) %>% rename(kept1 = n), by = "timepoint") %>%
  left_join(n_by(qc2) %>% rename(qc2 = n), by = "timepoint") %>%
  left_join(final %>% count(timepoint, name = "final"), by = "timepoint") %>%
  mutate(across(-timepoint, ~ coalesce(.x, 0L)),
         all = kept1 + twin + age + err + qc + dup,
         elig = all - twin - age, pass1 = elig - err - qc, uniq = pass1 - dup,
         tp = factor(TP_LAB[timepoint], TP_LAB))
stopifnot(all(flow$uniq - flow$qc2 == flow$final))   # counts must add up to the roster
print(as.data.frame(flow %>% select(timepoint, all, twin, age, err, qc, dup, qc2, final)))

main_boxes <- flow %>% transmute(tp,
    `1` = paste0("Preprocessed recordings\nn = ", comma(all)),
    `2` = paste0("Eligible\nn = ", comma(elig)),
    `3` = paste0("Passed QC1\nn = ", comma(pass1)),
    `4` = paste0("One recording per child\nn = ", comma(uniq)),
    `5` = paste0("Final sample\nn = ", comma(final), " children")) %>%
  pivot_longer(-tp, names_to = "step", values_to = "label") %>%
  mutate(step = as.integer(step), y = -step * 1.25)
side_boxes <- flow %>% transmute(tp,
    `1.5` = paste0("Not eligible: ", twin + age, "\n  multiple gestation ", twin, "\n  age outside window ", age),
    `2.5` = paste0("Failed QC1: ", err + qc, "\n  preprocessing error ", err, "\n  failed a QC1 criterion ", qc),
    `3.5` = paste0("Duplicate set aside: ", dup),
    `4.5` = paste0("Failed QC2: ", qc2)) %>%
  pivot_longer(-tp, names_to = "step", values_to = "label") %>%
  mutate(y = -as.numeric(step) * 1.25)

p1 <- ggplot() +
  geom_segment(data = main_boxes %>% filter(step < 5), aes(x = 0, xend = 0, y = y - 0.34, yend = y - 0.91),
               arrow = arrow(length = unit(1.2, "mm"), type = "closed"), colour = "grey55", linewidth = 0.3) +
  geom_segment(data = side_boxes, aes(x = 0, xend = 0.62, y = y, yend = y), colour = "grey70", linewidth = 0.3) +
  geom_label(data = main_boxes, aes(0, y, label = label, fill = step == 5), size = 2.1, label.size = 0.25,
             label.padding = unit(1.6, "mm"), lineheight = 1.05, colour = "grey15") +
  geom_label(data = side_boxes, aes(0.62, y, label = label), hjust = 0, size = 1.85, fill = "#F7F1EC",
             label.size = 0.15, colour = "#6B4A33", lineheight = 1.05, label.padding = unit(1.1, "mm")) +
  scale_fill_manual(values = c(`FALSE` = "white", `TRUE` = "#E4EEF6"), guide = "none") +
  facet_wrap(~ tp, nrow = 1) + coord_cartesian(xlim = c(-0.9, 2.1), ylim = c(-6.75, -0.85)) +
  theme_void(base_size = 7) +
  theme(strip.text = element_text(face = "bold", size = 7.5, margin = margin(0, 0, 4, 0)),
        plot.background = element_rect(fill = "white", colour = NA), plot.margin = margin(4, 4, 4, 4))
save_fig(p1, "figS1_sample_flow", 180, 85)

# -------------------------------------------------------------------------
# S2 -- effects for every map and measure
# -------------------------------------------------------------------------
a <- read_csv(need(bdir, "contrasts.csv"), show_col_types = FALSE) %>%
  filter(outcome %in% c("duration", "occurrence")) %>%
  mutate(across(c(median, l95, u95), pct_change))          # log scale -> % change
b <- read_csv(need(bdir, "contrasts_coverage_pct.csv"), show_col_types = FALSE)
ct <- bind_rows(a, b) %>% filter(within == "all") %>%
  mutate(class = fix_names(class), cred = l95 > 0 | u95 < 0)

prim <- ct %>% filter(variant == "spline")
alt  <- ct %>% filter(variant %in% c("cov_spline", "k5_spline")) %>%
  select(variant, class, outcome, contrast, at, alt_med = median, alt_cred = cred)
# robust = same conclusion (credible or not, and the same sign) with quality covariates and with the five-map template
robust <- prim %>% select(class, outcome, contrast, at, median, cred) %>%
  left_join(alt, by = c("class", "outcome", "contrast", "at"), relationship = "many-to-many") %>%
  mutate(same = is.na(alt_cred) | (cred == alt_cred & (!cred | sign(median) == sign(alt_med)))) %>%
  group_by(class, outcome, contrast, at) %>% summarise(robust = all(same), .groups = "drop")

fam <- tribble(~contrast, ~family,
               "condition (social - nonsocial)", "Social minus nonsocial",
               "sex (male - female)", "Male minus female",
               "age change", "Age change")
AT <- c(TPS, "5m->10m", "10m->3y")
d <- prim %>% inner_join(fam, by = "contrast") %>% filter(at %in% AT) %>%
  left_join(robust, by = c("class", "outcome", "contrast", "at")) %>%
  mutate(family = factor(family, fam$family), outcome = factor(EFF_LAB[outcome], EFF_LAB),
         at = factor(at, AT), class = factor(class, rev(CLASSES)),
         fill_key = ifelse(robust %in% FALSE, "open", as.character(at)),
         panel = factor(paste(outcome, family, sep = "\n"),
                        levels = as.vector(t(outer(levels(outcome), levels(family), paste, sep = "\n")))))
cols <- c(AGE_COL, STEP_COL)
pd <- position_dodge(width = 0.65)
p2 <- ggplot(d, aes(median, class, colour = at, group = at)) +
  geom_vline(xintercept = 0, colour = "grey60", linewidth = 0.3) +
  geom_linerange(aes(xmin = l95, xmax = u95, alpha = cred), position = pd, linewidth = 0.45) +
  geom_point(aes(fill = fill_key, alpha = cred), position = pd, shape = 21, size = 1.2, stroke = 0.45) +
  facet_wrap(~ panel, ncol = 3, scales = "free_x") +
  scale_colour_manual(values = cols, breaks = AT, labels = STEP_LAB[AT], name = "Visit / age step") +
  scale_fill_manual(values = c(cols, open = "white"), guide = "none") +
  scale_alpha_manual(values = c(`TRUE` = 1, `FALSE` = 0.4), guide = "none") +
  labs(x = NULL, y = NULL) +
  theme_minimal(base_size = 7) +
  theme(panel.grid.minor = element_blank(), panel.grid.major = element_line(colour = "grey92", linewidth = 0.3),
        panel.spacing = unit(0.7, "lines"), axis.text.y = element_text(face = "bold"),
        strip.text = element_text(face = "bold", size = 6.5, hjust = 0),
        legend.position = "bottom", legend.title = element_text(face = "bold", size = 6.5),
        plot.background = element_rect(fill = "white", colour = NA))
save_fig(p2, "figS2_effects", 180, 190)
