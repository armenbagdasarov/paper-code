# EEG microstate development in early childhood (YOUth)

Analysis code for:

> Bagdasarov, A. EEG microstate development in early childhood tracks the spatial reorganization of a maturing brain rhythm.

These scripts reproduce the results, tables and figures of the paper and its Supplementary Material from the raw YOUth EEG recordings.

## Data

The EEG and participant data come from the YOUth Cohort Study (Utrecht University) and are not included. They are available to qualified researchers through the YOUth data request procedure, subject to approval by the YOUth Data Management Committee (https://www.uu.nl/en/research/youth-cohort-study/request-youth-data). The scripts read the raw EEG recordings and four participant tables that the author compiled from YOUth data (not included):

| File | Contents |
|---|---|
| `data/raw/<timepoint>/*.bdf` | EEG recordings of the passive-viewing task, one folder per visit (`5m`, `10m`, `3y`) |
| `data/derivatives/00_inputs/participant_information.xlsx` | child ID, sex and age at each visit |
| `data/derivatives/00_inputs/birth_info.csv` | number of children per pregnancy (used to exclude multiple births) |
| `data/derivatives/00_inputs/demo_info_clean.csv` | links between mother and child IDs |
| `data/derivatives/00_inputs/demographics_mother_all_timepoints.csv` | maternal education and household income at each visit (sample description) |

The column names the scripts expect are set in `02_qc/eeg_qc1.R`, `03_microstates/build_analysis_data.R` and `03_microstates/sample_description.py`.

## Software

| Software | Version used |
|---|---|
| MATLAB | R2024b |
| EEGLAB | 2026.0.0, with the plugins Biosig, clean_rawdata, firfilt and TBT 2.6.2 |
| iMARA | main branch |
| R | 4.6.1 (packages in `requirements_R.txt`) |
| CmdStan | 2.40.0 (through cmdstanr) |
| Python | 3.11 (packages in `requirements.txt`) |

pycrostates was installed from its main branch at commit `d81233a` (version 0.7.0.dev0):

```
pip install git+https://github.com/vferat/pycrostates.git@d81233a
pip install -r requirements.txt
```

In the pycrostates version used, the spatial filter fails when two neighbouring channels have the same value at a sample. `microstate_utils.py` contains a corrected copy that removes exactly one highest and one lowest neighbour by rank; without ties its output is identical to pycrostates.

## Folder layout and paths

```
youth-microstate-development/
  01_preprocessing/   MATLAB/EEGLAB preprocessing (prep_data.m, process_data.m, trim_and_qc2.m)
  02_qc/              R quality control (eeg_qc1.R, eeg_qc2.R)
  03_microstates/     microstate, spectral and statistical analyses and figures
  run_pipeline.sh     preprocessing and quality control, in order
  run_analysis.sh     (in 03_microstates) all analyses and figures, in order
```

By default all data live in `data/` and the toolboxes in `toolboxes/` next to the code folders:

```
data/raw/             raw EEG
data/derivatives/     preprocessing and QC outputs (00_inputs ... 05_qc2)
data/microstates/     analysis outputs (stage1, stage2, backfit, spectral, analysis, figures)
toolboxes/eeglab2026.0.0, toolboxes/iMARA-main
```

Other locations can be set in a local configuration file next to the default, which overrides the default values:

| Default | Local file | Sets |
|---|---|---|
| `01_preprocessing/preproc_config.m` | `preproc_config_local.m` | `raw_root`, `out_root`, `eeglab_dir`, `imara_dir` |
| `02_qc/qc_config.R` | `qc_config_local.R` | `out_root`, YOUth input files |
| `03_microstates/config.py` | `config_local.py` | `PREPROC_ROOT`, `OUTPUT_ROOT` |
| `03_microstates/config.R` | `config_local.R` | `preproc_root`, `output_root` |

## Running

Preprocessing and quality control (MATLAB and R):

```
nohup bash run_pipeline.sh > run_pipeline.out 2>&1 &
```

Analyses and figures (Python and R):

```
cd 03_microstates
nohup env PYTHON=/path/to/env/bin/python bash run_analysis.sh > run_analysis.out 2>&1 &
```

Each step writes a log to `logs/`. Steps can be skipped or run on their own, e.g. `SKIP="1 2 3" bash run_analysis.sh` or `ONLY="21" bash run_analysis.sh`. Finished recordings and model fits are not recomputed when a step is restarted. Stage 1 clustering, the Bayesian models and the surrogate analyses are the slowest steps.

## Analysis steps

`run_pipeline.sh`

| Step | Script | Purpose |
|---|---|---|
| 1-2 | `prep_data.m`, `combine_summaries.R` | concatenate task blocks, remove pauses |
| 3-4 | `process_data.m`, `combine_summaries.R` | filtering, bad channels, ICA (iMARA), ASR, epoching |
| 5 | `eeg_qc1.R` | eligibility, first-stage QC, one recording per child-visit |
| 6 | `trim_and_qc2.m` | 120 epochs per condition, QC2 metrics |
| 7 | `eeg_qc2.R` | multivariate QC; writes the analysis roster |

`03_microstates/run_analysis.sh`

| Step | Script | Purpose |
|---|---|---|
| 1 | `stage1_individual_maps.py` | individual-recording maps |
| 2-3 | `stage2_group_templates.py`, `stage2_age_specific_maps.py` | group templates and age-specific maps |
| 4 | `template_7map_build.py` | seven-map template |
| 5 | `number_of_maps.py` | split-half replicability (number of maps) |
| 6 | `template_7map_export.py` | template export (CSV, Cartool, EEGLAB) |
| 7-8 | `backfit.py`, `backfit_sequences.py` | backfitting, microstate measures and sequences |
| 9 | `build_analysis_data.R` | analysis file |
| 10 | `spectral_measures.py`, `spectral_condition_test.py` | spectral measures |
| 11 | `brms_models.R`, `brms_spline_check.R`, `brms_robustness_check.R` | Bayesian mixed models, robustness checks |
| 12 | `spectral_map_segments.py` | spectra within map segments |
| 13-15 | `surrogates.py`, `surrogate_dynamics.py`, `surrogate_within_child.py` | spectrum-preserving surrogates |
| 16 | `spectral_map_projections.py` | map projections |
| 17 | `positive_control_simulations.py` | simulations with discrete state switching |
| 18 | `temporal_clustering.py`, `temporal_clustering_power.py`, `temporal_clustering_stability.py` | clustering of maps over seconds |
| 19 | `brain_age.R`, `cross_spectra.py`, `eigenmodes.py`, `brain_age_surrogate_gap.py` | brain-age prediction and gap stability; cross-spectral eigenmodes and surrogate brain-age gaps |
| 20 | `check_attrition.py`, `check_condition_templates.py`, `check_umap_7map.py`, `check_infant_map.py`, `check_m7_map.py`, `check_s1_s5_data_quality.py`, `check_unlabelled_samples.py`, `sequence_analysis.py`, `sample_description.py` | supplementary checks, sample description |
| 21 | `fig1_maps.py` ... `graphical_abstract.py` | Figures 1-6, Supplementary Figures S1-S3, graphical abstract |

Shared settings are in `config.py` / `config.R`, shared functions in `microstate_utils.py`, and figure settings in `figure_style.py`. The reference template used to name and order the maps is in `03_microstates/reference/`.

## Figures

| Figure | Script | Output (`data/microstates/figures/`) |
|---|---|---|
| 1 | `fig1_maps.py` | `fig1_maps` |
| 2 | `fig2_development.R` | `fig2_development` |
| 3 | `fig3_spectrum.py` | `fig3_spectrum` |
| 4 | `fig4_surrogates.py` | `fig4_surrogates` |
| 5 | `fig5_positive_control.py` | `fig5_positive_control` |
| 6 | `fig6_beyond_spectrum.py` | `fig6_beyond_spectrum` |
| S1, S2 | `figS1_S2.R` | `figS1_sample_flow`, `figS2_effects` |
| S3 | `figS3_spectrum_explains.py` | `figS3_spectrum_explains` |
| S4 | `eigenmodes.py` (step 19) | `figS4_eigenmodes_vs_maps` |
| Graphical abstract | `graphical_abstract.py` | `graphical_abstract` |

The correspondence of each map with the canonical adult maps of Custo et al. (2017) in Fig. 1b was computed with the Microstate Template Explorer from the exported template (`stage2/template_7map/export/`).

## License

MIT (see `LICENSE`).

## Contact

Armen Bagdasarov, Medical College of Wisconsin (abagdasarov@mcw.edu)
