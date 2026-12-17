# =========================================================
# eeg_qc1.R -- first-stage quality control and recording selection
#
# Runs after process_data.m. For each timepoint (5m, 10m, 3y):
#   0. Eligibility, applied before any quality control
#        - children from multiple births: all visits excluded
#          (birth_info.csv child_count > 1; mothers are mapped to their
#          enrolled child with demo_info_clean.csv)
#        - visits outside the age window, or without a recorded age:
#          that visit excluded
#            5m : 4 <= age < 7 months
#            10m: 9 <= age < 12 months
#            3y : 24 <= age < 60 months
#          Age comes from participant_information.xlsx (weeks, converted
#          to months with 30.4375 days per month).
#   1. Quality control (applied in this order)
#        - preprocessing error (process_data.m error log)
#        - at least 120 s of data after pause removal
#        - no more than 5 bad channels (process_data.m stops processing
#          these recordings after bad-channel detection)
#        - at least 60 s of data after ASR
#        - at least 50% of variance retained after component removal
#        - at least 120 unflagged epochs in each condition
#   2. Duplicate recordings (same child, same task, same timepoint):
#        a) the recording whose condition order (social or nonsocial
#           first) matches the child's order at another visit is kept
#           (reference visits in REF_PRIORITY, first available wins);
#        b) otherwise, the recording with more unflagged epochs (social +
#           nonsocial) is kept.
#      The task appears under three file names (coherence, facehouse,
#      faceemo), which are treated as the same task.
#
# Inputs   02_preprocessed/<tp>/summaries/all_participants_<tp>_preprocessing_summary.csv
#          02_preprocessed/<tp>/summaries/<tp>_error_log.csv
#          00_inputs/participant_information.xlsx, birth_info.csv, demo_info_clean.csv
# Outputs  03_qc1/recordings_to_process.csv  (input to trim_and_qc2.m)
#          03_qc1/excluded_participants.csv  (child x timepoint)
#          03_qc1/exclusion_log.csv          (recording, stage, reason)
#
# Paths are set in qc_config.R.
# Paper: Methods (Participants; EEG preprocessing) and Supplementary
#        Methods (sample flow).
# =========================================================

source("qc_config.R")
library(readxl)
library(readr)
library(dplyr)
library(stringr)

# ---------------------------------------------------------
# 0. Settings
# ---------------------------------------------------------
timepoints  <- c("5m", "10m", "3y")
write_files <- TRUE

# Reference visits for duplicate resolution, in order of preference
REF_PRIORITY <- list(
  "5m"  = c("10m", "3y"),
  "10m" = c("5m", "3y"),
  "3y"  = c("10m", "5m")
)

# Eligibility
participant_info_sheet <- 1
child_id_col           <- "Pseudo_ch1"
age_cols <- c(                       # age at each visit, in weeks
  "5m"  = "m5_coherence_ch1_age(weeks)",
  "10m" = "m10_coherence_ch1_age(weeks)",
  "3y"  = "y3_coherence_ch1_age(weeks)"
)
age_windows_months <- list(          # lower bound inclusive, upper bound exclusive
  "5m"  = c(4, 7),
  "10m" = c(9, 12),
  "3y"  = c(24, 60)
)
KEEP_MISSING_AGE <- FALSE            # FALSE = a visit with no recorded age is excluded

# QC thresholds (same for every timepoint)
MIN_RAW_S      <- 120   # s of data after pause removal
MAX_BAD_CHANS  <- 5     # same value as max_bad_chans in process_data.m
MIN_POST_ASR_S <- 60    # s of data after ASR
MIN_VAR_RET    <- 50    # % variance retained after component removal
MIN_COND_DUR   <- 120   # unflagged 1-s epochs per condition

# ---------------------------------------------------------
# 1. Read the preprocessing summaries and error logs
# ---------------------------------------------------------
info_dir <- function(tp) file.path(preproc_dir, tp, "summaries")
summary_file <- function(tp) file.path(info_dir(tp), paste0("all_participants_", tp, "_preprocessing_summary.csv"))
error_file   <- function(tp) file.path(info_dir(tp), paste0(tp, "_error_log.csv"))

available  <- timepoints[file.exists(sapply(timepoints, summary_file))]
missing_tp <- setdiff(timepoints, available)
if (length(missing_tp)) warning("Skipping timepoints without a preprocessing summary: ", paste(missing_tp, collapse = ", "))

read_chr <- function(f) read_csv(f, col_types = cols(.default = col_character()), na = c("", "NA", "NaN"))

prep  <- setNames(lapply(available, function(tp) read_chr(summary_file(tp))), available)
error <- setNames(lapply(available, function(tp) {
  if (file.exists(error_file(tp))) read_chr(error_file(tp)) else tibble(participant_id = character())
}), available)

# ---------------------------------------------------------
# 2. Convert QC/numeric columns from character to numeric
#    (any_of() so a missing text column does not throw an error)
# ---------------------------------------------------------
exclude_cols <- c("participant_id", "timepoint", "extra_chans_dropped",
                  "seg_order", "bad_chans", "ics_removed", "notes")

convert_numeric <- function(df) {
  df %>% mutate(across(-any_of(exclude_cols), as.numeric))
}

# ---------------------------------------------------------
# 3. "Clean" retained-epoch duration per condition
#    (total epochs minus epochs flagged bad)
# ---------------------------------------------------------
add_duration_vars <- function(df) {
  df %>% mutate(
    social_duration    = social_n_epochs_total    - social_n_epochs_flagged_bad,
    nonsocial_duration = nonsocial_n_epochs_total - nonsocial_n_epochs_flagged_bad
  )
}

prep <- lapply(prep, function(df) df %>% convert_numeric() %>% add_duration_vars())

# ---------------------------------------------------------
# 3b. ELIGIBILITY -- twins (all visits) + age window (per visit)
# ---------------------------------------------------------
clean_id <- function(pid) str_extract(pid, "^[^_]+")

# Twins: child-level. birth_info's SubjectNo is the MOTHER's ID (the birth
# questionnaire is filled out by the mother), so flagged mothers are mapped
# to their enrolled child via demo_info_clean.csv. In this cohort typically
# only one child per multiple-gestation pregnancy was enrolled, so each
# flagged mother should map to exactly one child (checked below).
birth_info <- read_csv(birth_info_path, show_col_types = FALSE)
demo_info  <- read_csv(demo_info_path,  show_col_types = FALSE)

multi_gestation_mothers <- birth_info %>%
  filter(child_count > 1) %>%
  pull(SubjectNo) %>%
  unique()

twin_map <- demo_info %>%
  filter(mother_id %in% multi_gestation_mothers) %>%
  distinct(mother_id, child_id)

twin_ids <- unique(as.character(twin_map$child_id))

cat("Mothers with child_count > 1:", length(multi_gestation_mothers), "\n")
cat("Enrolled children mapped from them:", length(twin_ids), "\n")
cat("Children per flagged mother (expect all = 1):\n")
print(table(twin_map %>% count(mother_id) %>% pull(n)))
unmapped <- setdiff(multi_gestation_mothers, twin_map$mother_id)
if (length(unmapped)) cat("Flagged mothers with no child in demo_info_clean:", length(unmapped), "\n")

# Age at each visit (weeks -> months)
pinfo <- read_excel(participant_info_path, sheet = participant_info_sheet)
stopifnot(child_id_col %in% names(pinfo))
missing_age_cols <- setdiff(age_cols[available], names(pinfo))
if (length(missing_age_cols)) stop("Age column(s) not found: ", paste(missing_age_cols, collapse = ", "))

age_long <- bind_rows(lapply(available, function(tp) {
  tibble(
    participant_id_clean = as.character(pinfo[[child_id_col]]),
    timepoint_label      = tp,
    age_weeks            = suppressWarnings(as.numeric(pinfo[[age_cols[[tp]]]]))
  )
})) %>%
  mutate(age_months = age_weeks * 7 / 30.4375) %>%
  distinct(participant_id_clean, timepoint_label, .keep_all = TRUE)

check_eligibility <- function(df, tp) {
  win <- age_windows_months[[tp]]
  df %>%
    mutate(participant_id_clean = clean_id(participant_id)) %>%
    left_join(age_long %>% filter(timepoint_label == tp) %>% select(participant_id_clean, age_weeks, age_months),
              by = "participant_id_clean") %>%
    mutate(
      is_twin      = participant_id_clean %in% twin_ids,
      age_missing  = is.na(age_months),
      out_of_range = !age_missing & (age_months < win[1] | age_months >= win[2]),
      eligible     = !is_twin & !out_of_range & (KEEP_MISSING_AGE | !age_missing),
      eligibility_reason = case_when(
        is_twin ~ "multiple gestation",
        out_of_range ~ sprintf("age %.1f months outside [%g, %g)", age_months, win[1], win[2]),
        age_missing & !KEEP_MISSING_AGE ~ "age missing",
        TRUE ~ NA_character_
      )
    )
}

prep_checked <- setNames(lapply(available, function(tp) check_eligibility(prep[[tp]], tp)), available)

eligibility_summary <- bind_rows(lapply(available, function(tp) {
  d <- prep_checked[[tp]]
  tibble(
    timepoint          = tp,
    n_recordings       = nrow(d),
    multiple_gestation = sum(d$is_twin),
    out_of_age_range   = sum(!d$is_twin & d$out_of_range),
    age_missing        = sum(!d$is_twin & d$age_missing),
    age_missing_action = if (KEEP_MISSING_AGE) "kept" else "excluded",
    n_eligible         = sum(d$eligible)
  )
}))
print(eligibility_summary)

# ID-format check: twin IDs (demo_info_clean child_id) should use the same
# format as the EEG IDs (e.g. "B00000"); if this is 0 while twins exist,
# the ID formats don't match.
cat("Multiple-gestation children found in the EEG data (any timepoint):",
    length(intersect(twin_ids, unlist(lapply(prep_checked, function(d) d$participant_id_clean)))), "\n")

# Age distribution of eligible visits, per timepoint (sanity check)
bind_rows(lapply(available, function(tp) prep_checked[[tp]] %>% filter(eligible) %>% mutate(timepoint = tp))) %>%
  group_by(timepoint) %>%
  summarise(min_months = min(age_months, na.rm = TRUE), median_months = median(age_months, na.rm = TRUE),
            max_months = max(age_months, na.rm = TRUE), .groups = "drop") %>%
  print()

eligibility_excluded <- setNames(lapply(available, function(tp) {
  prep_checked[[tp]] %>% filter(!eligible) %>% select(participant_id, reason = eligibility_reason)
}), available)

# Keep the full (pre-eligibility) data for the duplicate-order reference in
# step 8: a child's recording order at another visit is valid information
# even if that visit is out of the age window.
prep_all <- prep

# From here on, QC runs on ELIGIBLE recordings only
prep <- setNames(lapply(available, function(tp) {
  prep_checked[[tp]] %>% filter(eligible) %>%
    select(-participant_id_clean, -age_weeks, -age_months, -is_twin, -age_missing,
           -out_of_range, -eligible, -eligibility_reason)
}), available)

# ---------------------------------------------------------
# 4. QC failure summary - each criterion counted independently
#    (a participant can be counted under several criteria)
# ---------------------------------------------------------
qc_failure_summary <- function(data, error_df, timepoint_label) {
  tibble(
    timepoint = timepoint_label,
    criterion = c(
      "error",
      paste0("raw_data_length_s < ", MIN_RAW_S),
      paste0("n_bad_chans > ", MAX_BAD_CHANS),
      paste0("post_asr_data_length_s < ", MIN_POST_ASR_S),
      paste0("var_retained < ", MIN_VAR_RET),
      paste0("social_duration < ", MIN_COND_DUR),
      paste0("nonsocial_duration < ", MIN_COND_DUR)
    ),
    n_failed = c(
      sum(data$participant_id %in% error_df$participant_id),
      sum(data$raw_data_length_s < MIN_RAW_S, na.rm = TRUE),
      sum(data$n_bad_chans > MAX_BAD_CHANS, na.rm = TRUE),
      sum(data$post_asr_data_length_s < MIN_POST_ASR_S, na.rm = TRUE),
      sum(data$var_retained < MIN_VAR_RET, na.rm = TRUE),
      sum(data$social_duration < MIN_COND_DUR, na.rm = TRUE),
      sum(data$nonsocial_duration < MIN_COND_DUR, na.rm = TRUE)
    )
  )
}

qc_summary <- setNames(lapply(available, function(tp) qc_failure_summary(prep[[tp]], error[[tp]], tp)), available)

# ---------------------------------------------------------
# 5. Apply QC filters SEQUENTIALLY (each step filters what's
#    left after the previous one)
# ---------------------------------------------------------
apply_qc_filters <- function(df, error_df) {
  df %>%
    filter(!participant_id %in% error_df$participant_id) %>%              # flagged errors
    filter(raw_data_length_s >= MIN_RAW_S) %>%                            # short raw recordings
    filter(n_bad_chans <= MAX_BAD_CHANS) %>%                              # too many bad channels
    filter(post_asr_data_length_s >= MIN_POST_ASR_S) %>%                  # short post-ASR data
    filter(var_retained >= MIN_VAR_RET) %>%                               # low variance retained
    filter(social_duration >= MIN_COND_DUR, nonsocial_duration >= MIN_COND_DUR)  # short clean epochs
}

final <- setNames(lapply(available, function(tp) apply_qc_filters(prep[[tp]], error[[tp]])), available)

# ---------------------------------------------------------
# 5b. QC-failed exclusion lists
#     Must run here, right after apply_qc_filters() and before
#     duplicate resolution -- otherwise duplicate losers would
#     also be picked up as "QC failures".
# ---------------------------------------------------------
get_qc_excluded <- function(df, error_df, final_df) {
  df %>%
    filter(!participant_id %in% error_df$participant_id) %>%   # errors are not QC failures
    filter(!participant_id %in% final_df$participant_id) %>%   # failed >= 1 QC criterion
    mutate(
      fail_raw_length    = raw_data_length_s < MIN_RAW_S,
      fail_bad_chans     = n_bad_chans > MAX_BAD_CHANS,
      fail_post_asr      = post_asr_data_length_s < MIN_POST_ASR_S,
      fail_var_retained  = var_retained < MIN_VAR_RET,
      fail_social_dur    = social_duration < MIN_COND_DUR,
      fail_nonsocial_dur = nonsocial_duration < MIN_COND_DUR
    ) %>%
    rowwise() %>%
    mutate(
      fail_reasons = paste(
        c(paste0("raw_data_length_s<", MIN_RAW_S), paste0("n_bad_chans>", MAX_BAD_CHANS),
          paste0("post_asr_data_length_s<", MIN_POST_ASR_S), paste0("var_retained<", MIN_VAR_RET),
          paste0("social_duration<", MIN_COND_DUR), paste0("nonsocial_duration<", MIN_COND_DUR))[
            c(fail_raw_length, fail_bad_chans, fail_post_asr,
              fail_var_retained, fail_social_dur, fail_nonsocial_dur) %in% TRUE   # NA-safe
          ],
        collapse = "; "
      )
    ) %>%
    ungroup() %>%
    select(participant_id, fail_reasons)
}

qc_excluded <- setNames(lapply(available, function(tp) get_qc_excluded(prep[[tp]], error[[tp]], final[[tp]])), available)

# ---------------------------------------------------------
# 6. Clean participant ID ("B00000_5m_facehouse" -> "B00000")
# ---------------------------------------------------------
add_clean_id <- function(df) {
  df %>% mutate(participant_id_clean = str_extract(participant_id, "^[^_]+"), .after = participant_id)
}

# ---------------------------------------------------------
# 7. Task label + recording order type
#    "coherence", "facehouse" and "faceemo" are the same task under
#    different names, so they collapse to one "task" label -- a
#    participant with e.g. a coherence AND a facehouse file at one
#    timepoint has a true duplicate.
#    order_type: 1 = social first, 2 = nonsocial first
# ---------------------------------------------------------
extract_task <- function(pid, tp) {
  s <- str_remove(pid, paste0("^.*_", tp, "_"))
  s <- str_remove(s, "_1$")
  case_when(
    s %in% c("coherence", "facehouse", "faceemo") ~ "task",
    TRUE ~ s
  )
}

get_order_type <- function(seg_order) {
  first_word <- str_extract(tolower(seg_order), "^[a-z]+")
  case_when(
    str_detect(first_word, "^nonsocial") ~ 2,
    str_detect(first_word, "^social")    ~ 1,
    TRUE ~ NA_real_
  )
}

add_task_and_order <- function(df) {
  df %>% mutate(task = extract_task(participant_id, timepoint), order_type = get_order_type(seg_order))
}

final <- lapply(final, function(df) df %>% add_clean_id() %>% add_task_and_order())

# QC-passed, not yet deduplicated, and built from all recordings (before
# the eligibility step) -- used as the order reference for other
# timepoints. If a participant has
# conflicting orders at a reference timepoint, that reference is treated
# as unavailable.
reference <- setNames(lapply(available, function(tp) {
  apply_qc_filters(prep_all[[tp]], error[[tp]]) %>% add_clean_id() %>% add_task_and_order()
}), available)

# ---------------------------------------------------------
# 8. Duplicate resolution
#    A true duplicate = same participant + same task within one timepoint.
#    For each duplicate group, in order:
#      a) Look up this participant's order for the same task at the
#         reference timepoints (REF_PRIORITY), first one available wins.
#      b) If exactly one file matches that order, keep it.
#      c) Otherwise keep the file with the higher combined
#         social_duration + nonsocial_duration.
#    Every removed row is logged with a reason.
# ---------------------------------------------------------
get_reference_order <- function(pid_clean, task_name, ref_list) {
  for (nm in names(ref_list)) {
    matches <- ref_list[[nm]] %>% filter(participant_id_clean == pid_clean, task == task_name)
    if (nrow(matches) == 0) next
    orders <- unique(na.omit(matches$order_type))
    if (length(orders) == 1) return(list(order = orders, source = nm))
  }
  list(order = NA_real_, source = NA_character_)
}

resolve_duplicates <- function(target_df, ref_list) {
  removed_list <- list()
  ref_label <- paste(names(ref_list), collapse = " or ")

  dup_groups <- target_df %>%
    group_by(participant_id_clean, task) %>%
    filter(n() > 1) %>%
    group_split()

  for (grp in dup_groups) {
    pid_clean <- grp$participant_id_clean[1]
    task_name <- grp$task[1]

    ref       <- get_reference_order(pid_clean, task_name, ref_list)
    ref_order <- ref$order
    ref_name  <- ref$source

    candidates <- grp
    matched_by_order <- FALSE

    if (!is.na(ref_order)) {
      matching <- candidates %>% filter(order_type == ref_order)
      if (nrow(matching) == 1) {
        keep_id <- matching$participant_id[1]
        removed <- grp %>%
          filter(participant_id != keep_id) %>%
          mutate(reason = paste0("duplicate: seg_order did not match ", ref_name, " order for this participant/task"))
        removed_list[[length(removed_list) + 1]] <- removed
        next
      } else if (nrow(matching) > 1) {
        candidates <- matching
        matched_by_order <- TRUE
      }
      # if 0 matched, fall through and use the full group in step c
    }

    candidates <- candidates %>% mutate(total_duration = social_duration + nonsocial_duration)
    keep_row <- candidates %>% slice_max(total_duration, n = 1, with_ties = FALSE)
    keep_id  <- keep_row$participant_id[1]

    reason_text <- if (matched_by_order) {
      paste0("duplicate: order matched ", ref_name, " but tied between files; kept higher total duration")
    } else if (!is.na(ref_order)) {
      paste0("duplicate: neither file matched ", ref_name, " order; kept higher total duration")
    } else {
      paste0("duplicate: no reference order available (not present at ", ref_label, "); kept higher total duration")
    }

    removed <- grp %>%
      filter(participant_id != keep_id) %>%
      mutate(reason = reason_text)
    removed_list[[length(removed_list) + 1]] <- removed
  }

  if (length(removed_list) > 0) bind_rows(removed_list) else target_df[0, ] %>% mutate(reason = character())
}

# Resolve every timepoint against the NON-deduplicated references first,
# then drop the losers (so no timepoint's result depends on the order
# they are processed in)
removed_dups <- setNames(lapply(available, function(tp) {
  refs <- REF_PRIORITY[[tp]]
  refs <- refs[refs %in% available]
  resolve_duplicates(final[[tp]], reference[refs])
}), available)

final <- setNames(lapply(available, function(tp) {
  final[[tp]] %>% filter(!participant_id %in% removed_dups[[tp]]$participant_id)
}), available)

# ---------------------------------------------------------
# 8b. Review what got removed and why
# ---------------------------------------------------------
for (tp in available) {
  cat("\n---- Duplicates removed:", tp, "----\n")
  removed_dups[[tp]] %>%
    arrange(reason, participant_id_clean) %>%
    select(participant_id, participant_id_clean, task, reason) %>%
    print(n = Inf)
}

# ---------------------------------------------------------
# 8c. Combined exclusion list per timepoint: QC failures +
#     duplicate losers, one row per excluded recording with a reason
# ---------------------------------------------------------
combine_exclusions <- function(qc_excluded_df, removed_dups_df) {
  bind_rows(
    qc_excluded_df %>% mutate(reason = paste0("QC fail: ", fail_reasons)) %>% select(participant_id, reason),
    removed_dups_df %>% select(participant_id, reason)
  ) %>%
    distinct(participant_id, .keep_all = TRUE)  # safety net; shouldn't overlap in practice
}

excluded <- setNames(lapply(available, function(tp) combine_exclusions(qc_excluded[[tp]], removed_dups[[tp]])), available)

# One log across all stages: eligibility, preprocessing error, QC, duplicates
# (error recordings are listed separately because get_qc_excluded() skips them)
excluded_all <- bind_rows(lapply(available, function(tp) {
  bind_rows(
    eligibility_excluded[[tp]] %>% mutate(stage = "eligibility"),
    prep[[tp]] %>% filter(participant_id %in% error[[tp]]$participant_id) %>%
      distinct(participant_id) %>% mutate(reason = "preprocessing error", stage = "error"),
    excluded[[tp]] %>% mutate(stage = if_else(str_starts(reason, "duplicate"), "duplicate", "QC"))
  ) %>% mutate(timepoint = tp, .before = 1)
}))
excluded_all %>% count(timepoint, stage, name = "n_excluded")

# ---------------------------------------------------------
# 9. Sanity check -- no true duplicates should remain (all 0)
# ---------------------------------------------------------
find_remaining_dups <- function(df) {
  df %>% group_by(participant_id_clean, task) %>% filter(n() > 1) %>% ungroup() %>% arrange(participant_id_clean)
}

remaining_dups <- lapply(final, find_remaining_dups)
sapply(remaining_dups, nrow)

# ---------------------------------------------------------
# 10. Final QC summary table: add total removed + % failed
# ---------------------------------------------------------
qc_summary_all <- bind_rows(lapply(available, function(tp) {
  bind_rows(
    qc_summary[[tp]],
    tibble(
      timepoint = tp,
      criterion = "total recordings removed (error + QC + duplicates)",
      n_failed  = n_distinct(prep[[tp]]$participant_id) - n_distinct(final[[tp]]$participant_id)
    )
  ) %>%
    mutate(total_n    = n_distinct(prep[[tp]]$participant_id),   # ELIGIBLE recordings
           pct_failed = round(100 * n_failed / total_n, 2))
}))

print(qc_summary_all, n = Inf)   # percentages are relative to ELIGIBLE recordings

# Flow per timepoint: all recordings -> eligible -> after QC -> after duplicates
flow <- tibble(
  timepoint     = available,
  all           = sapply(available, function(tp) n_distinct(prep_all[[tp]]$participant_id)),
  eligible      = sapply(available, function(tp) n_distinct(prep[[tp]]$participant_id)),
  passed_qc     = sapply(available, function(tp) n_distinct(apply_qc_filters(prep[[tp]], error[[tp]])$participant_id)),
  final_unique  = sapply(available, function(tp) n_distinct(final[[tp]]$participant_id))
)
print(flow)

# ---------------------------------------------------------
# 11. Participant overlap across timepoints (final, cleaned data)
# ---------------------------------------------------------
ids <- lapply(final, function(df) unique(df$participant_id_clean))

overlap <- function(a, b) if (all(c(a, b) %in% names(ids))) length(intersect(ids[[a]], ids[[b]])) else NA
cat("5m & 10m:", overlap("5m", "10m"), "\n")
cat("3y & 10m:", overlap("3y", "10m"), "\n")
cat("3y & 5m: ", overlap("3y", "5m"),  "\n")
if (all(c("5m", "10m", "3y") %in% names(ids))) {
  cat("all three:", length(Reduce(intersect, ids[c("5m", "10m", "3y")])), "\n")
}

# ---------------------------------------------------------
# 12. Exclusion CSV: clean participant_id + timepoint,
#     all timepoints stacked in one file
# ---------------------------------------------------------
# A child is excluded at a timepoint only if NONE of their recordings
# survived (a duplicate loser whose other file was kept is not excluded)
kept_clean <- bind_rows(lapply(available, function(tp) {
  tibble(participant_id = unique(final[[tp]]$participant_id_clean), timepoint = tp)
}))

exclusion_export <- excluded_all %>%
  mutate(participant_id = str_extract(participant_id, "^[^_]+")) %>%
  distinct(participant_id, timepoint) %>%
  anti_join(kept_clean, by = c("participant_id", "timepoint")) %>%
  select(participant_id, timepoint)

stopifnot(nrow(inner_join(exclusion_export, kept_clean, by = c("participant_id", "timepoint"))) == 0)
exclusion_export %>% count(timepoint, name = "n_children_excluded") %>% print()

# Full log (recording-level, with stage + reason) -- for the paper's flowchart
exclusion_log <- excluded_all %>% arrange(timepoint, stage, participant_id)

# ---------------------------------------------------------
# 13. recordings_to_process.csv -- recording-level allowlist for
#     the MATLAB pipeline: the exact recording (full participant_id,
#     e.g. "B00157_5m_facehouse") that survived QC + duplicate
#     resolution, one row per participant/timepoint
# ---------------------------------------------------------
recordings_to_process <- bind_rows(lapply(available, function(tp) {
  final[[tp]] %>% distinct(participant_id) %>% mutate(timepoint = tp) %>% select(participant_id, timepoint)
}))

recordings_to_process %>% count(timepoint)

if (write_files) {
  dir.create(qc1_dir, showWarnings = FALSE, recursive = TRUE)
  write.csv(exclusion_export,      file.path(qc1_dir, "excluded_participants.csv"), row.names = FALSE)
  write.csv(exclusion_log,         file.path(qc1_dir, "exclusion_log.csv"),         row.names = FALSE)
  write.csv(recordings_to_process, file.path(qc1_dir, "recordings_to_process.csv"), row.names = FALSE)
  message("Wrote excluded_participants.csv, exclusion_log.csv and recordings_to_process.csv (all timepoints)")
}
