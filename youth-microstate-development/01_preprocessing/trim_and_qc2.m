%% =========================================================================
%  TRIM_AND_QC2  Trim recordings to 120 epochs and compute second-stage QC
%
%  For every recording selected by eeg_qc1.R (recordings_to_process.csv),
%  separately for each timepoint and condition:
%    1. Remove flagged epochs (EEG.reject.rejmanual from process_data.m)
%       and keep the first 120 unflagged epochs in recording order.
%    2. Save the trimmed data (input to the microstate analysis).
%    3. Compute recording-level metrics of residual artifact relevant to
%       microstate topographies:
%         - max GFP / median GFP (transient artifact)
%         - global map dissimilarity (GMD): mean, correlation with GFP,
%           and mean GMD around GFP peaks
%         - max channel RMS / median channel RMS (residual noisy channel)
%         - number of GFP peaks
%    4. Record, for each kept epoch, its original epoch index, block
%       number and continuous-run number, so that the microstate analysis
%       can identify temporally adjacent epochs.
%
%  No exclusions are applied here. Cutoffs are applied in eeg_qc2.R.
%
%  Inputs   02_preprocessed/<tp>/<cond>/<id>_<cond>_preprocessed.set
%           03_qc1/recordings_to_process.csv (eeg_qc1.R)
%  Outputs  04_trimmed/<tp>/<cond>/<id>_<cond>_trimmed120.set
%           04_trimmed/<tp>/qc2_metrics/<tp>_<cond>_qc2_output.csv
%           04_trimmed/<tp>/qc2_metrics/<tp>_<cond>_allowlisted_but_missing.csv
%             (only if an allowlisted recording has no preprocessed file)
%
%  Requires EEGLAB 2026.0.0 and the Signal Processing Toolbox (findpeaks).
%
%  Usage    Edit preproc_config.m, then run this script from its folder.
%           All timepoints and conditions are processed. To run a single
%           combination, set timepoint and condition first, e.g.
%             matlab -batch "timepoint='5m'; condition='social'; trim_and_qc2"
%
%  Paper    Methods (EEG preprocessing; microstate analysis) and
%           Supplementary Methods (second-stage quality control).
% =========================================================================

preproc_config;

if ~exist('pop_loadset', 'file')
    addpath(eeglab_dir);
    eeglab nogui;
end

n_epochs_target     = 120;    % unflagged epochs kept per recording and condition
PRINT_ALLOWLIST_IDS = false;  % true = print every allowlisted recording ID
allowlist_csv_path  = fullfile(qc_dir, 'recordings_to_process.csv');

if exist('timepoint', 'var') && exist('condition', 'var')
    run_tp   = {timepoint};
    run_cond = {condition};
else
    run_tp   = timepoints;
    run_cond = {'social', 'nonsocial'};
end

for tp_i = 1:numel(run_tp)
    for cond_i = 1:numel(run_cond)
        run_trim_and_qc2(run_tp{tp_i}, run_cond{cond_i}, preproc_dir, trim_dir, ...
            allowlist_csv_path, n_epochs_target, PRINT_ALLOWLIST_IDS);
    end
end


%% =========================================================================
%  LOCAL FUNCTION
%% =========================================================================
function run_trim_and_qc2(timepoint, condition, preproc_dir, trim_dir, allowlist_csv_path, ...
                          n_epochs_target, PRINT_ALLOWLIST_IDS)

    fprintf('=== trim_and_qc2: timepoint %s, condition %s ===\n', timepoint, condition);

    %% Allowlist (recordings_to_process.csv from eeg_qc1.R)
    % Columns: participant_id (full recording ID, e.g. "B00157_5m_facehouse"),
    % timepoint.
    if exist(allowlist_csv_path, 'file')
        allowlist_table = readtable(allowlist_csv_path, 'TextType', 'string');

        % Guard against unexpected column names (e.g. header typos causing
        % readtable to auto-rename variables, which would silently produce
        % an empty/wrong allowed_recordings with no error).
        expected_vars = {'participant_id', 'timepoint'};
        missing_vars = setdiff(expected_vars, allowlist_table.Properties.VariableNames);
        if ~isempty(missing_vars)
            error(['Allowlist CSV is missing expected column(s): %s. ' ...
                'Found columns: %s. Check the CSV header row exactly matches ' ...
                '''participant_id,timepoint''.'], ...
                strjoin(missing_vars, ', '), strjoin(allowlist_table.Properties.VariableNames, ', '));
        end

        % Trim whitespace and match timepoint case-insensitively
        allowlist_table.participant_id = strtrim(string(allowlist_table.participant_id));
        allowlist_table.timepoint      = strtrim(string(allowlist_table.timepoint));

        tp_match = strcmpi(allowlist_table.timepoint, string(timepoint));
        allowed_recordings = cellstr(allowlist_table.participant_id(tp_match));

        fprintf('Loaded %d allowed recording(s) for timepoint %s from %s\n', ...
            length(allowed_recordings), timepoint, allowlist_csv_path);

        if isempty(allowed_recordings) && height(allowlist_table) > 0
            warning(['Allowlist CSV has %d row(s) total but NONE matched ' ...
                'timepoint ''%s''. Unique timepoint values found in the CSV: %s'], ...
                height(allowlist_table), timepoint, ...
                strjoin(cellstr(unique(allowlist_table.timepoint)), ', '));
        elseif PRINT_ALLOWLIST_IDS
            fprintf('Allowed participant recordings for %s: %s\n', timepoint, strjoin(allowed_recordings, ', '));
        end
    else
        error(['Allowlist CSV not found at %s. This script requires the ' ...
            'recording-level allowlist to run.'], allowlist_csv_path);
    end

    % Input directory (preprocessed condition files from the main pipeline)
    dir_in   = fullfile(preproc_dir, timepoint, condition);

    % Output directory for this QC step
    dir_qc_out = fullfile(trim_dir, timepoint, 'qc2_metrics');
    if ~exist(dir_qc_out, 'dir'), mkdir(dir_qc_out); end

    % Output directory for the trimmed data (input to the microstate analysis)
    dir_trimmed_set = fullfile(trim_dir, timepoint, condition);
    if ~exist(dir_trimmed_set, 'dir'), mkdir(dir_trimmed_set); end

    file_suffix    = ['_' condition '_preprocessed.set'];
    trimmed_suffix = ['_' condition '_trimmed120'];

    %% Get list of preprocessed files
    set_files = dir(fullfile(dir_in, ['*' file_suffix]));
    fprintf('Found %d .set file(s) in %s\n', length(set_files), dir_in);

    %% Allowlist vs. files on disk
    % Recordings on the allowlist with no preprocessed file for this
    % condition would otherwise disappear silently.
    found_ids = strtrim(strrep({set_files.name}, file_suffix, ''));
    allowed_missing = setdiff(allowed_recordings, found_ids);
    if ~isempty(allowed_missing)
        warning(['%d allowlisted recording(s) have NO %s file in %s:\n  %s'], ...
            numel(allowed_missing), file_suffix, dir_in, strjoin(allowed_missing, '\n  '));
        writecell(allowed_missing(:), fullfile(dir_qc_out, ...
            [timepoint '_' condition '_allowlisted_but_missing.csv']));
    else
        fprintf('All %d allowlisted recordings have a %s file.\n', numel(allowed_recordings), condition);
    end

    %% Initialize results storage
    n_files      = length(set_files);
    results      = struct('participant_id', {}, 'base_id', {}, 'timepoint', {}, 'condition', {}, ...
                           'excluded_apriori', {}, 'n_good_epochs_available', {}, ...
                           'insufficient_epochs', {}, 'n_epochs_used', {}, ...
                           'max_GFP', {}, 'median_GFP', {}, 'max_median_GFP_ratio', {}, ...
                           'gfp_peak_count', {}, 'gfp_peak_rate_per_epoch', {}, ...
                           'mean_GMD', {}, 'GFP_GMD_corr', {}, 'peak_GMD_mean', {}, ...
                           'max_chan_RMSE', {}, 'median_chan_RMSE', {}, ...
                           'max_median_chan_RMSE_ratio', {}, 'max_chan_RMSE_label', {}, ...
                           'kept_epoch_original_indices', {}, 'kept_epoch_segment_numbers', {}, ...
                           'kept_epoch_run_numbers', {}, ...
                           'set_saved', {}, 'notes', {});
    r = 0;

    %% MAIN LOOP
    for f = 1:n_files

        filename       = set_files(f).name;
        participant_id = strtrim(strrep(filename, file_suffix, ''));

        % base_id is kept for the output table / audit purposes only. The
        % allowlist check matches on the FULL participant_id (recording-level).
        base_id_match = regexp(participant_id, '^[^_]+', 'match', 'once');
        if isempty(base_id_match)
            base_id = participant_id;
        else
            base_id = base_id_match;
        end

        fprintf('\n----------------------------------------\n');
        fprintf('QC: %s (%d of %d)\n', participant_id, f, n_files);

        r = r + 1;
        res = struct();
        res.participant_id = participant_id;
        res.base_id        = base_id;
        res.timepoint      = timepoint;
        res.condition      = condition;
        res.notes          = '';

        % Defaults (overwritten as each step succeeds)
        res.n_good_epochs_available     = NaN;
        res.insufficient_epochs         = NaN;
        res.n_epochs_used               = NaN;
        res.max_GFP                     = NaN;
        res.median_GFP                  = NaN;
        res.max_median_GFP_ratio        = NaN;
        res.gfp_peak_count              = NaN;
        res.gfp_peak_rate_per_epoch     = NaN;
        res.mean_GMD                    = NaN;
        res.GFP_GMD_corr                = NaN;
        res.peak_GMD_mean               = NaN;
        res.max_chan_RMSE               = NaN;
        res.median_chan_RMSE            = NaN;
        res.max_median_chan_RMSE_ratio  = NaN;
        res.max_chan_RMSE_label         = '';
        res.kept_epoch_original_indices = '';
        res.kept_epoch_segment_numbers  = '';
        res.kept_epoch_run_numbers      = '';
        res.set_saved                   = false;

        %% Allowlist check - process only allowlisted recordings
        if ~ismember(participant_id, allowed_recordings)
            fprintf('Not on allowlist -- skipping.\n');
            res.excluded_apriori = true;
            res.notes            = 'Not on allowlist (eeg_qc1.R)';
            results(r) = res;
            continue
        end
        res.excluded_apriori = false;

        try
            %% Load
            EEG = pop_loadset('filename', filename, 'filepath', dir_in);

            %% Identify good (non-flagged) epochs
            % EEG.reject.rejmanual == 1 marks epochs flagged in process_data.m
            % (ocular or global artifact criteria).
            if ~isfield(EEG.reject, 'rejmanual') || isempty(EEG.reject.rejmanual)
                good_epoch_mask = true(1, EEG.trials);  % nothing flagged
            else
                good_epoch_mask = ~logical(EEG.reject.rejmanual);
            end

            n_good_available = sum(good_epoch_mask);
            res.n_good_epochs_available = n_good_available;

            %% Trim to first N good epochs (chronological order)
            % eeg_qc1.R requires >= 120 unflagged epochs per condition, so this
            % should not occur. If it does, metrics are still computed for the
            % table but the trimmed file is not saved.
            good_idx = find(good_epoch_mask);

            if n_good_available < n_epochs_target
                res.insufficient_epochs = true;
                res.n_epochs_used       = n_good_available;
                res.notes               = sprintf(['UNEXPECTED: only %d good epochs available ' ...
                                                   '(< %d target) -- not saved; check ' ...
                                                   'eeg_qc1.R against the epoch flags in this file.'], ...
                                                   n_good_available, n_epochs_target);
                fprintf('WARNING: %s\n', res.notes);
                use_idx = good_idx;
            else
                res.insufficient_epochs = false;
                res.n_epochs_used       = n_epochs_target;
                use_idx = good_idx(1:n_epochs_target);
            end

            %% Original epoch index, block number and continuous-run number
            % Two kept epochs are temporally adjacent only if their original
            % indices differ by exactly 1 and their run numbers match (a block
            % with a removed pause contains more than one run).
            res.kept_epoch_original_indices = char(strjoin(string(use_idx), ';'));
            res.kept_epoch_segment_numbers  = char(strjoin(string(EEG.etc.epoch_segment_number(use_idx)), ';'));
            res.kept_epoch_run_numbers      = char(strjoin(string(EEG.etc.epoch_run_number(use_idx)), ';'));

            EEG_trim = pop_select(EEG, 'trial', use_idx);
            fprintf('Trimmed to %d epochs (of %d good, %d total)\n', ...
                EEG_trim.trials, n_good_available, EEG.trials);

            %% Save trimmed data (input to the microstate analysis)
            % Saved before the metrics are computed, so the file exists even if
            % a metric calculation fails. Not saved if fewer than 120 epochs.
            if ~res.insufficient_epochs
                try
                    pop_saveset(EEG_trim, 'filename', [participant_id trimmed_suffix '.set'], ...
                        'filepath', dir_trimmed_set);
                    res.set_saved = true;
                    fprintf('Saved .set: %s\n', fullfile(dir_trimmed_set, [participant_id trimmed_suffix '.set']));
                catch ME_set
                    warning('Failed to save .set for %s: %s', participant_id, ME_set.message);
                end
            end

            %% Concatenate trimmed epochs into one continuous data matrix
            data_cat = reshape(EEG_trim.data, EEG_trim.nbchan, []);  % chan x time

            %% ---- Metric 1: GFP-based ----
            % GFP = spatial SD across channels (average reference), population
            % normalization (divide by N).
            gfp = std(data_cat, 1, 1);

            res.max_GFP    = max(gfp);
            res.median_GFP = median(gfp);
            res.max_median_GFP_ratio = res.max_GFP / res.median_GFP;

            [~, peak_locs] = findpeaks(gfp);
            res.gfp_peak_count          = length(peak_locs);
            res.gfp_peak_rate_per_epoch = res.gfp_peak_count / EEG_trim.trials;

            %% ---- Metric 1b: GMD (Global Map Dissimilarity) ----
            % Maps normalized by their own GFP, then RMS difference between
            % consecutive normalized maps (range 0-2).
            map_mean   = mean(data_cat, 1);
            norm_maps  = (data_cat - map_mean) ./ gfp;

            map_diff   = norm_maps(:, 2:end) - norm_maps(:, 1:end-1);
            gmd_series = sqrt(mean(map_diff.^2, 1));   % gmd_series(k): sample k -> k+1

            res.mean_GMD = mean(gmd_series);

            gfp_transition_avg = (gfp(1:end-1) + gfp(2:end)) / 2;
            corr_mat = corrcoef(gfp_transition_avg, gmd_series);
            res.GFP_GMD_corr = corr_mat(1, 2);

            peak_locs_valid = peak_locs(peak_locs > 1 & peak_locs < length(gfp));
            if ~isempty(peak_locs_valid)
                gmd_into  = gmd_series(peak_locs_valid - 1);
                gmd_out   = gmd_series(peak_locs_valid);
                res.peak_GMD_mean = mean([gmd_into, gmd_out]);
            end

            %% ---- Metric 2: channel RMSE-based ----
            chan_rmse = sqrt(mean(data_cat.^2, 2));

            [max_rmse, max_rmse_idx] = max(chan_rmse);
            med_rmse = median(chan_rmse);

            res.max_chan_RMSE               = max_rmse;
            res.median_chan_RMSE            = med_rmse;
            res.max_median_chan_RMSE_ratio  = max_rmse / med_rmse;
            res.max_chan_RMSE_label         = EEG_trim.chanlocs(max_rmse_idx).labels;

            if isempty(res.notes)
                res.notes = 'OK';
            end

        catch ME
            % Anything already computed (epoch indices, set_saved, earlier
            % metrics) is kept; the rest stays NaN from the defaults above.
            fprintf('ERROR processing %s: %s\n', participant_id, ME.message);
            res.notes = ['PROCESSING ERROR: ' ME.message];
        end

        results(r) = res;
    end


    qc_table = struct2table(results, 'AsArray', true);
    csv_path = fullfile(dir_qc_out, [timepoint '_' condition '_qc2_output.csv']);
    writetable(qc_table, csv_path);

    n_processed = sum(~[results.excluded_apriori]);
    n_saved     = sum([results.set_saved]);

    fprintf('\n========================================\n');
    fprintf('Saved QC table: %s\n', csv_path);
    fprintf('%d file(s) found, %d processed, %d skipped (not on allowlist)\n', ...
        n_files, n_processed, sum([results.excluded_apriori]));
    fprintf('%d trimmed file(s) saved; %d allowlisted recording(s) had no file\n', ...
        n_saved, numel(allowed_missing));
    if n_saved < n_processed
        fprintf('CHECK: %d processed recording(s) were NOT saved (see notes column)\n', n_processed - n_saved);
    end
    fprintf('========================================\n');


end
