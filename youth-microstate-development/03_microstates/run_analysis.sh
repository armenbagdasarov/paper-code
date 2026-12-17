#!/usr/bin/env bash
# =========================================================================
# run_analysis.sh -- microstate and spectral analyses, in order
#
# Runs every analysis script of the paper after preprocessing and QC
# (run_pipeline.sh). Each step writes its own log to logs/<date_time>/.
# Steps that finished earlier are mostly skipped by the scripts themselves
# (finished recordings and fits are not refitted).
#
#   1  stage1_individual_maps.py         maps of each recording
#   2  stage2_group_templates.py         group templates
#   3  stage2_age_specific_maps.py       age-specific extra maps (k = 6)
#   4  template_7map_build.py            7-map template
#   5  number_of_maps.py fit, score      split-half replicability of the number of maps
#   6  template_7map_export.py           template export
#   7  backfit.py 7map, joint_k5         backfitting and microstate measures
#   8  backfit_sequences.py              label sequences
#   9  build_analysis_data.R             analysis file
#  10  spectral_measures.py, spectral_condition_test.py
#  11  brms_models.R, brms_spline_check.R, brms_robustness_check.R
#  12  spectral_map_segments.py          spectra within map segments
#  13  surrogates.py                     spectrum-preserving surrogates
#  14  surrogate_dynamics.py             durations and transitions, real vs surrogate
#  15  surrogate_within_child.py         within-child change, real vs surrogate
#  16  spectral_map_projections.py       map projections
#  17  positive_control_simulations.py   simulations with discrete state switching
#  18  temporal_clustering.py, temporal_clustering_power.py, temporal_clustering_stability.py
#  19  brain_age.R, cross_spectra.py, eigenmodes.py, brain_age_surrogate_gap.py
#  20  check_*.py, sequence_analysis.py, sample_description.py
#  21  fig*.py, fig*.R, graphical_abstract.py
#
# Usage (from any folder):
#   nohup bash run_analysis.sh > run_analysis.out 2>&1 &
#   SKIP="1 2 3" bash run_analysis.sh          # skip steps
#   ONLY="13 14" bash run_analysis.sh          # run only these steps
#   PYTHON=/path/to/env/bin/python bash run_analysis.sh
# =========================================================================
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$HERE/../logs/analysis_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"
PYTHON="${PYTHON:-python}"
RSCRIPT="${RSCRIPT:-Rscript}"
SKIP="${SKIP:-}"
ONLY="${ONLY:-}"

# One numerical-library thread per process: the scripts parallelise over
# recordings and fits themselves, so library threads would oversubscribe the cores
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG_DIR/analysis.log"; }
want() {
  if [[ -n "$ONLY" ]]; then [[ " $ONLY " == *" $1 "* ]]; else [[ " $SKIP " != *" $1 "* ]]; fi
}
run() {   # run <step> <logname> <command...>
  local step="$1" name="$2"; shift 2
  log "Step $step: $*"
  ( cd "$HERE" && "$@" ) > "$LOG_DIR/${step}_${name}.log" 2>&1 \
    || { log "Step $step failed -- see $LOG_DIR/${step}_${name}.log"; exit 1; }
}

want 1  && run 1  stage1_individual_maps           "$PYTHON" stage1_individual_maps.py
want 2  && run 2  stage2_group_templates           "$PYTHON" stage2_group_templates.py
want 3  && run 3  stage2_age_specific_maps         "$PYTHON" stage2_age_specific_maps.py
want 4  && run 4  template_7map_build              "$PYTHON" template_7map_build.py
want 5  && run 5  number_of_maps_fit               "$PYTHON" number_of_maps.py fit
want 5  && run 5  number_of_maps_score             "$PYTHON" number_of_maps.py score
want 6  && run 6  template_7map_export             "$PYTHON" template_7map_export.py
want 7  && run 7  backfit_7map                     "$PYTHON" backfit.py 7map
want 7  && run 7  backfit_joint_k5                 "$PYTHON" backfit.py joint_k5
want 8  && run 8  backfit_sequences                "$PYTHON" backfit_sequences.py
want 9  && run 9  build_analysis_data              "$RSCRIPT" build_analysis_data.R
want 10 && run 10 spectral_measures                "$PYTHON" spectral_measures.py
want 10 && run 10 spectral_condition_test          "$PYTHON" spectral_condition_test.py
want 11 && run 11 brms_models                      "$RSCRIPT" brms_models.R
want 11 && run 11 brms_spline_check                "$RSCRIPT" brms_spline_check.R
want 11 && run 11 brms_robustness_check            "$RSCRIPT" brms_robustness_check.R
want 12 && run 12 spectral_map_segments            "$PYTHON" spectral_map_segments.py
want 13 && run 13 surrogates                       "$PYTHON" surrogates.py
want 14 && run 14 surrogate_dynamics               "$PYTHON" surrogate_dynamics.py
want 15 && run 15 surrogate_within_child           "$PYTHON" surrogate_within_child.py
want 16 && run 16 spectral_map_projections         "$PYTHON" spectral_map_projections.py
want 17 && run 17 positive_control_simulations     "$PYTHON" positive_control_simulations.py
want 18 && run 18 temporal_clustering              "$PYTHON" temporal_clustering.py
want 18 && run 18 temporal_clustering_power        "$PYTHON" temporal_clustering_power.py
want 18 && run 18 temporal_clustering_stability    "$PYTHON" temporal_clustering_stability.py
want 19 && run 19 brain_age                        "$RSCRIPT" brain_age.R
want 19 && run 19 cross_spectra                    "$PYTHON" cross_spectra.py
want 19 && run 19 eigenmodes                       "$PYTHON" eigenmodes.py
want 19 && run 19 brain_age_surrogate_gap          "$PYTHON" brain_age_surrogate_gap.py
if want 20; then
  for s in check_attrition check_condition_templates check_umap_7map check_infant_map \
           check_m7_map check_s1_s5_data_quality check_unlabelled_samples sequence_analysis sample_description; do
    run 20 "$s" "$PYTHON" "$s.py"
  done
fi
want 21 && run 21 fig1_maps                        "$PYTHON" fig1_maps.py
want 21 && run 21 fig2_development                 "$RSCRIPT" fig2_development.R
want 21 && run 21 fig3_spectrum                    "$PYTHON" fig3_spectrum.py
want 21 && run 21 fig4_surrogates                  "$PYTHON" fig4_surrogates.py
want 21 && run 21 fig5_positive_control            "$PYTHON" fig5_positive_control.py
want 21 && run 21 fig6_beyond_spectrum             "$PYTHON" fig6_beyond_spectrum.py
want 21 && run 21 figS1_S2                         "$RSCRIPT" figS1_S2.R
want 21 && run 21 figS3_spectrum_explains          "$PYTHON" figS3_spectrum_explains.py
want 21 && run 21 graphical_abstract               "$PYTHON" graphical_abstract.py

log "Analysis finished"
