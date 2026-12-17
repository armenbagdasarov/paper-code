%% PREPROC_CONFIG  Paths and software locations for the MATLAB scripts.
%
%   Read by prep_data.m, process_data.m and trim_and_qc2.m. Edit the
%   paths below, or put machine-specific values in preproc_config_local.m
%   (same folder, not part of the repository), which is run after the
%   defaults and before the output folders are derived.
%
%   Raw data
%     raw_root/<timepoint>/*.bdf          with <timepoint> = 5m, 10m or 3y
%
%   Outputs (all under out_root)
%     00_inputs/                          YOUth files used by eeg_qc1.R
%     01_prep/<tp>/combined/              prep_data.m: concatenated task data
%     01_prep/<tp>/trial_info/            prep_data.m: block and pause logs
%     02_preprocessed/<tp>/social/        process_data.m: preprocessed data
%     02_preprocessed/<tp>/nonsocial/
%     02_preprocessed/<tp>/summaries/     process_data.m: per-recording logs
%     02_preprocessed/<tp>/figures/       process_data.m: QC figures
%     03_qc1/                             eeg_qc1.R: recordings_to_process.csv, logs
%     04_trimmed/<tp>/social/             trim_and_qc2.m: 120-epoch files
%     04_trimmed/<tp>/nonsocial/
%     04_trimmed/<tp>/qc2_metrics/        trim_and_qc2.m: QC2 metrics
%     05_qc2/                             eeg_qc2.R: microstate_roster.csv, logs
%
%   Software
%     EEGLAB 2026.0.0 with the plugins Biosig, clean_rawdata, firfilt and
%     TBT 2.6.2 in its plugins folder; iMARA in a separate folder (eeglab
%     nogui only discovers plugins inside EEGLAB's own plugins folder).

% Raw data (BDF files, one subfolder per timepoint)
raw_root   = fullfile('..', 'data', 'raw');

% Root folder for all outputs
out_root   = fullfile('..', 'data', 'derivatives');

% Software
eeglab_dir = fullfile('..', 'toolboxes', 'eeglab2026.0.0');
imara_dir  = fullfile('..', 'toolboxes', 'iMARA-main');
tbt_dir    = '';   % empty = <eeglab_dir>/plugins/TBT2.6.2

% Timepoints processed, in order
timepoints = {'5m', '10m', '3y'};

% Machine-specific overrides
if exist('preproc_config_local.m', 'file')
    preproc_config_local;
end

if isempty(tbt_dir)
    tbt_dir = fullfile(eeglab_dir, 'plugins', 'TBT2.6.2');
end

% Output folders
prep_dir    = fullfile(out_root, '01_prep');
preproc_dir = fullfile(out_root, '02_preprocessed');
qc_dir      = fullfile(out_root, '03_qc1');
trim_dir    = fullfile(out_root, '04_trimmed');

% Parallel runs: run_pipeline.sh starts several MATLAB processes, each
% given a shard_id (1..n_shards) and processing every n_shards-th file.
% A single interactive run processes everything.
if ~exist('n_shards', 'var'), n_shards = 1; end
if ~exist('shard_id', 'var'), shard_id = 1; end
