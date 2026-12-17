%% =========================================================================
%  PROCESS_DATA  Preprocess the combined coherence task recordings
%
%  For every <id>_combined.set file produced by prep_data.m, at each
%  timepoint (5m, 10m, 3y):
%     1. Keep the 32 scalp channels.
%     2. Filter: low-pass 20 Hz, then high-pass 1 Hz (pop_eegfiltnew).
%     3. Detect bad channels in 1-s windows (+/-250 uV, sample-to-sample
%        jump > 50 uV, or range < 1 uV over at least half the window);
%        a channel failing > 30% of windows is bad. Recordings with more
%        than 5 bad channels are excluded and not processed further (the
%        bad-channel count is still written to the summary).
%     4. Interpolate bad channels (spherical) and re-reference to average.
%     5. ASR with burst rejection (burst criterion 20, window criterion
%        0.25), applied to a copy used only for ICA.
%     6. Extended Infomax ICA on the ASR-cleaned copy.
%     7. Classify artifactual components with iMARA.
%     8. Copy the ICA weights to the data before ASR and subtract the
%        artifactual components.
%     9. Split the data into the original video blocks using the onset
%        markers (129 = nonsocial, 139 = social). Each block is cut into
%        1-s epochs separately, then blocks of the same condition are
%        merged. EEG.etc.epoch_segment_number records the block (within
%        condition) of each epoch, and EEG.etc.epoch_run_number the
%        continuous run (blocks with a removed pause contain two or more
%        runs), so that later steps can identify temporally adjacent
%        epochs.
%    10. Flag epochs and interpolate bad channels within epochs (TBT):
%        a) ocular: any of Fp1, Fp2, AF3, AF4, F7, F8 beyond +/-150 uV
%           flags the epoch; in unflagged epochs channels beyond the
%           threshold are interpolated.
%        b) global: a channel is bad within an epoch if it exceeds
%           +/-150 uV, joint probability > 3 SD (single channel and
%           global), or a max-min difference > 100 uV within any
%           250-ms window of the epoch. Epochs with 4 or more
%           bad channels are flagged; in the remaining epochs bad
%           channels are interpolated.
%        Flagged epochs are left uninterpolated and marked in
%        EEG.reject.rejmanual. No epochs are removed at this stage.
%    11. Re-reference to average, save channel spectra plots and save the
%        social and nonsocial files.
%
%  Inputs   01_prep/<tp>/combined/<id>_combined.set
%  Outputs  02_preprocessed/<tp>/social/<id>_social_preprocessed.set
%           02_preprocessed/<tp>/nonsocial/<id>_nonsocial_preprocessed.set
%           02_preprocessed/<tp>/summaries/<id>_preprocessing_summary.csv
%           02_preprocessed/<tp>/summaries/all_participants_<tp>_preprocessing_summary.csv
%           02_preprocessed/<tp>/summaries/<tp>_error_log.csv
%           02_preprocessed/<tp>/figures/{bad_channels, ica_components,
%             ica_rejected, channel_spectra}
%           (folders set in preproc_config.m; in parallel runs the two
%           combined files are written per shard to summaries/shards/ and
%           merged by combine_summaries.R)
%
%  Requires EEGLAB 2026.0.0 (clean_rawdata, firfilt), TBT 2.6.2 and iMARA.
%  rng('default') is set before each recording so that ICA is
%  reproducible.
%
%  Usage    Edit preproc_config.m, then run this script from its folder.
%           Recordings whose social and nonsocial outputs already exist are
%           skipped, so the script can be restarted after an interruption.
%
%  Paper    Methods (EEG preprocessing) and Supplementary Methods
%           (preprocessing details).
% =========================================================================

preproc_config;

addpath(eeglab_dir);
addpath(imara_dir);
addpath(fullfile(imara_dir, 'iMARA'));
eeglab nogui;

addpath(fullfile(tbt_dir, 'tbt'));
addpath(fullfile(tbt_dir, 'eegmaxmin'));

assert(~isempty(which('pop_TBT')), 'pop_TBT not found');
assert(~isempty(which('pop_eegmaxmin')), 'pop_eegmaxmin not found');

%% PARAMETERS (identical for all timepoints)
% -------------------------------------------------------------------------

% --- Amplitude-based bad channel detection parameters ---
qc_epoch_len_s       = 1;      % epoch length (s) used only for this QC pass
qc_amp_thresh_uV     = 250;    % flag window if any sample exceeds +/- this
qc_flat_thresh_uV    = 1;      % flag window if range < this for >= half the window (sliding)
qc_jump_thresh_uV    = 50;     % flag window if any sample-to-sample difference exceeds this
qc_fail_frac_cutoff  = 0.30;   % channel is bad if it fails > this fraction of windows
max_bad_chans        = 5;      % recordings with more bad channels are excluded (same as eeg_qc1.R)
% -------------------------------------------------------------------------

% BioSemi 32-channel layout (same as prep_data.m)
ch_labels = {'Fp1','AF3','F7','F3','FC1','FC5','T7','C3','CP1','CP5',...
             'P7','P3','Pz','PO3','O1','Oz','O2','PO4','P4','P8',...
             'CP6','CP2','C4','T8','FC6','FC2','F4','F8','AF4','Fp2',...
             'Fz','Cz'};
sph_theta = [18, 25, 54, 39, 45, 69, 90, 90, 135, 111,...
             126, 141, -180, 155, 162, -180, -162, -155, -141, -126,...
             -111, -135, -90, -90, -69, -45, -39, -54, -25, -18,...
             0, -90];
sph_phi   = [-2, 16, -2, 30, 58, 18, -2, 44, 58, 18,...
             -2, 30, 44, 16, -2, -2, -2, 16, 30, -2,...
             18, 58, 44, -2, 18, 58, 30, -2, 16, -2,...
             44, 90];

%% =========================================================================
%  OUTER LOOP - all timepoints, in order
%% =========================================================================

timepoints_to_run = timepoints;  % from preproc_config.m

for tp_idx = 1:length(timepoints_to_run)

    timepoint = timepoints_to_run{tp_idx};

    fprintf('\n\n############################################\n');
    fprintf('##  STARTING TIMEPOINT: %s (%d of %d)\n', ...
        timepoint, tp_idx, length(timepoints_to_run));
    fprintf('############################################\n\n');

    % Input and output directories (automatically set based on timepoint)
    base_dir          = fullfile(preproc_dir, timepoint);
    dir_in            = fullfile(prep_dir, timepoint, 'combined');
    dir_social_out    = fullfile(base_dir, 'social');
    dir_nonsocial_out = fullfile(base_dir, 'nonsocial');
    dir_preproc_info  = fullfile(base_dir, 'summaries');
    dir_bad_chans     = fullfile(base_dir, 'figures', 'bad_channels');
    dir_ica_plots     = fullfile(base_dir, 'figures', 'ica_components');
    dir_ica_rej       = fullfile(base_dir, 'figures', 'ica_rejected');
    dir_spectra       = fullfile(base_dir, 'figures', 'channel_spectra');

    % Create output directories if they don't exist
    for d = {dir_social_out, dir_nonsocial_out, dir_preproc_info, ...
             dir_bad_chans, dir_ica_plots, dir_ica_rej, dir_spectra}
        if ~exist(d{1}, 'dir'), mkdir(d{1}); end
    end

    % Get list of all combined .set files for THIS timepoint
    set_files = dir(fullfile(dir_in, '*_combined.set'));
    fprintf('Found %d .set file(s) in %s\n', length(set_files), dir_in);

    % Parallel runs: this process handles every n_shards-th file
    set_files = set_files(shard_id:n_shards:end);
    if n_shards > 1
        fprintf('Shard %d of %d: %d file(s)\n', shard_id, n_shards, length(set_files));
        dir_summary = fullfile(dir_preproc_info, 'shards');
        shard_tag   = sprintf('_shard%03d', shard_id);
    else
        dir_summary = dir_preproc_info;
        shard_tag   = '';
    end
    if ~exist(dir_summary, 'dir'), mkdir(dir_summary); end

    % Initialize error log and combined summary - reset fresh per timepoint
    error_log     = struct('file', {}, 'participant_id', {}, 'error_message', {}, ...
                           'error_function', {}, 'error_line', {});
    error_count   = 0;
    all_summaries = {};

    %% MAIN LOOP (this timepoint)
    for f = 1:length(set_files)

        filename       = set_files(f).name;
        participant_id = strrep(filename, '_combined.set', '');

        fprintf('\n========================================\n');
        fprintf('[%s] Processing: %s (%d of %d)\n', timepoint, participant_id, f, length(set_files));
        fprintf('========================================\n');

        %% Skip if already preprocessed
        social_out    = fullfile(dir_social_out,    [participant_id '_social_preprocessed.set']);
        nonsocial_out = fullfile(dir_nonsocial_out, [participant_id '_nonsocial_preprocessed.set']);
        csv_existing  = fullfile(dir_preproc_info,  [participant_id '_preprocessing_summary.csv']);

        if exist(social_out, 'file') && exist(nonsocial_out, 'file')
            fprintf('Skipping %s - already preprocessed\n', participant_id);
            if exist(csv_existing, 'file')
                existing_summary = table2struct(readtable(csv_existing), 'ToScalar', true);
                all_summaries{end+1} = existing_summary;
            end
            continue
        end

        try

            %% Reproducibility
            rng('default');
            clear EEG EEG_no_rej EEG_social EEG_nonsocial

            summary_info = struct();
            summary_info.participant_id = participant_id;
            summary_info.timepoint      = timepoint;

            %% STEP 1: Load combined .set file
            EEG = pop_loadset('filename', filename, 'filepath', dir_in);
            summary_info.raw_data_length_s = EEG.pnts / EEG.srate;

            fprintf('Loaded %s\n', participant_id);
            fprintf('%.1f s, %d channels, %d samples at %d Hz\n', ...
                EEG.pnts/EEG.srate, EEG.nbchan, EEG.pnts, EEG.srate);

            %% STEP 1b: Restrict to expected 32 scalp channels
            raw_labels  = {EEG.chanlocs.labels};
            extra_chans = setdiff(raw_labels, ch_labels);
            missing_chans = setdiff(ch_labels, raw_labels);

            if ~isempty(missing_chans)
                error('Missing expected scalp channel(s): %s - check extraction pipeline output for %s', ...
                    strjoin(missing_chans, ', '), participant_id);
            end

            if ~isempty(extra_chans)
                fprintf('Dropping %d non-scalp channel(s) not in the 32-channel whitelist: %s\n', ...
                    length(extra_chans), strjoin(extra_chans, ', '));
                EEG = pop_select(EEG, 'channel', ch_labels);
            end

            summary_info.n_extra_chans_dropped = length(extra_chans);
            summary_info.extra_chans_dropped   = strjoin(extra_chans, ', ');

            if EEG.nbchan ~= 32
                error('Expected 32 channels after selection, got %d for %s', EEG.nbchan, participant_id);
            end

            if ~isfield(EEG, 'etc') || ~isfield(EEG.etc, 'seg_conditions')
                error('EEG.etc.seg_conditions not found - file was not created by prep_data.m');
            end

            seg_conditions = EEG.etc.seg_conditions;
            n_segs         = EEG.etc.n_segs;
            fprintf('Segment order: %s\n', strjoin(seg_conditions, ' -> '));

            summary_info.n_segs           = n_segs;
            summary_info.seg_order        = strjoin(seg_conditions, ' -> ');
            summary_info.n_segs_social    = sum(strcmp(seg_conditions, 'social'));
            summary_info.n_segs_nonsocial = sum(strcmp(seg_conditions, 'nonsocial'));

            %% STEP 2: Bandpass filtering
            EEG = pop_eegfiltnew(EEG, 'hicutoff', 20);
            EEG = pop_eegfiltnew(EEG, 'locutoff', 1);
            fprintf('Bandpass filtered: 1-20 Hz\n');

            %% STEP 3: Bad channel detection and rejection (amplitude-based)
            all_chan_locs = EEG.chanlocs;
            all_labels    = {all_chan_locs.labels};

            srate       = EEG.srate;
            epoch_samps = round(qc_epoch_len_s * srate);
            n_chans     = EEG.nbchan;
            n_samps     = EEG.pnts;
            n_epochs    = floor(n_samps / epoch_samps);

            qc_data = EEG.data(:, 1:n_epochs*epoch_samps);
            qc_data = reshape(qc_data, n_chans, epoch_samps, n_epochs);

            fail_thresh = false(n_chans, n_epochs);
            fail_flat   = false(n_chans, n_epochs);
            fail_jump   = false(n_chans, n_epochs);

            half_samps = ceil(epoch_samps / 2);

            for c = 1:n_chans
                for e = 1:n_epochs
                    ep = squeeze(qc_data(c, :, e));
                    fail_thresh(c, e) = any(abs(ep) > qc_amp_thresh_uV);
                    fail_jump(c, e)   = any(abs(diff(ep)) > qc_jump_thresh_uV);

                    flat_found = false;
                    for w_start = 1:(epoch_samps - half_samps + 1)
                        win = ep(w_start : w_start + half_samps - 1);
                        if range(win) < qc_flat_thresh_uV
                            flat_found = true;
                            break
                        end
                    end
                    fail_flat(c, e) = flat_found;
                end
            end

            fail_any    = fail_thresh | fail_flat | fail_jump;
            qc_bad_mask = mean(fail_any, 2) > qc_fail_frac_cutoff;
            actual_bad  = all_labels(qc_bad_mask);
            
            % Recordings with more than max_bad_chans bad channels are
            % excluded: the bad-channel count is saved to the summary and
            % processing stops. eeg_qc1.R logs these recordings as
            % exclusions (n_bad_chans > 5), not as processing errors.
            if sum(qc_bad_mask) > max_bad_chans
                summary_info.bad_chans   = strjoin(actual_bad, ', ');
                summary_info.n_bad_chans = sum(qc_bad_mask);
                summary_info.notes       = sprintf('Excluded: %d bad channels (> %d); not processed further', ...
                    sum(qc_bad_mask), max_bad_chans);
                fprintf('%s\n', summary_info.notes);
                writetable(struct2table(summary_info, 'AsArray', true), ...
                    fullfile(dir_preproc_info, [participant_id '_preprocessing_summary.csv']));
                all_summaries{end+1} = summary_info;
                clear EEG qc_data fail_thresh fail_flat fail_jump fail_any
                continue
            end
            
            clear qc_data fail_thresh fail_flat fail_jump fail_any

            interp_idx = [];
            if isempty(actual_bad)
                summary_info.bad_chans   = '';
                summary_info.n_bad_chans = 0;
                fprintf('No bad channels detected\n');
            else
                summary_info.bad_chans   = strjoin(actual_bad, ', ');
                summary_info.n_bad_chans = length(actual_bad);
                interp_idx               = find(qc_bad_mask);
                fprintf('Removed %d bad channel(s): %s\n', ...
                    summary_info.n_bad_chans, summary_info.bad_chans);

                EEG = pop_select(EEG, 'nochannel', actual_bad);

                figure('Visible', 'off');
                topoplot(interp_idx, all_chan_locs, 'style', 'blank', ...
                    'emarker', {'.', 'k', [], 10}, 'electrodes', 'ptslabels');
                title([participant_id ' - bad channels'], 'Interpreter', 'none');
                set(gcf, 'Units', 'Inches', 'Position', [0 0 10 10], ...
                    'PaperUnits', 'Inches', 'PaperSize', [10 10]);
                saveas(gcf, fullfile(dir_bad_chans, [participant_id '_bad_chans.png']));
                close(gcf);
            end

            %% STEP 4: Interpolate bad channels and re-reference to average
            if summary_info.n_bad_chans > 0
                EEG = pop_interp(EEG, all_chan_locs, 'spherical');
                fprintf('Interpolated %d bad channel(s)\n', summary_info.n_bad_chans);
            else
                fprintf('No channels to interpolate\n');
            end

            EEG = pop_reref(EEG, []);
            fprintf('Re-referenced to average\n');

            %% STEP 5: Artifact Subspace Reconstruction (ASR)
            EEG_no_rej = EEG;

            EEG = pop_clean_rawdata(EEG, ...
                'FlatlineCriterion',         'off', ...
                'ChannelCriterion',          'off', ...
                'LineNoiseCriterion',        'off', ...
                'Highpass',                  'off', ...
                'BurstCriterion',            20,    ...
                'WindowCriterion',           0.25,  ...
                'BurstRejection',            'on',  ...
                'Distance',                  'Euclidian', ...
                'WindowCriterionTolerances', [-Inf 7], ...
                'MaxMem',                    64);

            summary_info.post_asr_data_length_s = EEG.pnts / EEG.srate;
            summary_info.asr_data_removed_s     = summary_info.raw_data_length_s - summary_info.post_asr_data_length_s;
            fprintf('Post-ASR data length: %.1f s (removed %.1f s)\n', ...
                summary_info.post_asr_data_length_s, summary_info.asr_data_removed_s);

            EEG = pop_reref(EEG, []);
            fprintf('Re-referenced to average (post-ASR)\n');

            %% STEP 6: Independent Component Analysis (ICA)
            fprintf('Running ICA on all %d channels\n', EEG.nbchan);
            EEG = pop_runica(EEG, 'icatype', 'runica', 'extended', 1);
            summary_info.n_ics_computed = size(EEG.icawinv, 2);
            fprintf('ICA complete: %d components computed\n', summary_info.n_ics_computed);

            try
                pop_topoplot(EEG, 0, 1:size(EEG.icawinv, 2), ...
                    'Independent Components', 0, 'electrodes', 'off');
                set(gcf, 'Units', 'Inches', 'Position', [0 0 10 10], ...
                    'PaperUnits', 'Inches', 'PaperSize', [10 10]);
                saveas(gcf, fullfile(dir_ica_plots, [participant_id '_ica_all.png']));
                summary_info.ica_all_plot_ok = true;
            catch ME_plot
                warning('All-components ICA plot failed for %s: %s', participant_id, ME_plot.message);
                summary_info.ica_all_plot_ok = false;
                close all hidden
            end
            close all hidden

            %% STEP 7: Artifact component classification and rejection (iMARA)
            all_rej = iMARA(EEG);

            summary_info.n_ics_rejected   = length(all_rej);
            summary_info.n_ics_retained   = summary_info.n_ics_computed - length(all_rej);
            summary_info.pct_ics_rejected = 100 * length(all_rej) / summary_info.n_ics_computed;

            fprintf('iMARA rejected %d / %d component(s) (%.1f%%)\n', ...
                length(all_rej), summary_info.n_ics_computed, summary_info.pct_ics_rejected);

            [~, pvar] = compvar(EEG.data(EEG.icachansind, :), ...
                {EEG.icasphere, EEG.icaweights}, EEG.icawinv, all_rej);
            summary_info.var_retained = 100 - pvar;
            fprintf('Variance retained after ICA: %.1f%%\n', summary_info.var_retained);

            if ~isempty(all_rej)
                try
                    figure;
                    pop_topoplot(EEG, 0, all_rej, 'Rejected Components', 0, ...
                        'electrodes', 'off');
                    set(gcf, 'Units', 'Inches', 'Position', [0 0 10 10], ...
                        'PaperUnits', 'Inches', 'PaperSize', [10 10]);
                    saveas(gcf, fullfile(dir_ica_rej, [participant_id '_ica_rejected.png']));
                    close all hidden
                    summary_info.ica_rej_plot_ok = true;
                catch ME_plot
                    warning('Rejected-components ICA plot failed for %s: %s', participant_id, ME_plot.message);
                    summary_info.ica_rej_plot_ok = false;
                    close all hidden
                end
            end

            %% STEP 8: Apply ICA weights to pre-ASR data
            EEG_no_rej.icawinv     = EEG.icawinv;
            EEG_no_rej.icasphere   = EEG.icasphere;
            EEG_no_rej.icaweights  = EEG.icaweights;
            EEG_no_rej.icachansind = EEG.icachansind;
            EEG = EEG_no_rej;

            if ~isempty(all_rej)
                EEG = pop_subcomp(EEG, all_rej, 0);
            end

            if isempty(all_rej)
                summary_info.ics_removed   = '';
                summary_info.n_ics_removed = 0;
            else
                summary_info.ics_removed   = num2str(all_rej);
                summary_info.n_ics_removed = length(all_rej);
            end

            fprintf('ICA subtraction complete. %d component(s) removed.\n', ...
                summary_info.n_ics_removed);

            %% STEP 9: Split continuous data back into conditions, epoching
            %%         EACH ORIGINAL SEGMENT INDIVIDUALLY before merging
            fprintf('Splitting into condition segments using onset markers (129/139)...\n');

            event_types_num = str2double({EEG.event.type});
            event_lats_all  = [EEG.event.latency];

            onset_mask = ismember(event_types_num, [129, 139]);
            onset_lats = event_lats_all(onset_mask);
            onset_types = event_types_num(onset_mask);

            n_onsets = length(onset_lats);
            fprintf('Found %d onset marker(s) (expected %d)\n', n_onsets, n_segs);
            if n_onsets ~= n_segs
                warning(['Found %d onset markers but EEG.etc.seg_conditions has %d segments. ' ...
                    'Proceeding with found markers.'], n_onsets, n_segs);
            end

            seg_starts = onset_lats;
            seg_ends   = [onset_lats(2:end) - 1, EEG.pnts];

            onset_conditions = cell(1, n_onsets);
            for s = 1:n_onsets
                if onset_types(s) == 139
                    onset_conditions{s} = 'social';
                else
                    onset_conditions{s} = 'nonsocial';
                end
                dur_s = (seg_ends(s) - seg_starts(s) + 1) / EEG.srate;
                fprintf('  Segment %d (%s): samples %d-%d (%.1f s)\n', ...
                    s, onset_conditions{s}, seg_starts(s), seg_ends(s), dur_s);
            end

            % Extract each segment and epoch it INDIVIDUALLY before merging
            social_segs           = {};
            nonsocial_segs         = {};
            social_seg_counter    = 0;
            nonsocial_seg_counter = 0;

            for s = 1:n_onsets
                EEG_seg = pop_select(EEG, 'point', [seg_starts(s), seg_ends(s)]);

                % A block whose pause was removed contains a 'boundary'
                % event where the clean pieces were joined. Each continuous
                % run between boundaries is epoched separately, and
                % run_tags records the run of each epoch, so that epochs
                % on either side of a junction are never treated as
                % adjacent.
                EEG_seg_epoched = epoch_continuous_runs(EEG_seg);

                if strcmp(onset_conditions{s}, 'social')
                    social_seg_counter = social_seg_counter + 1;
                    EEG_seg_epoched.etc.orig_segment_number = s;
                    EEG_seg_epoched.etc.cond_segment_number = social_seg_counter;
                    social_segs{end+1} = EEG_seg_epoched;
                else
                    nonsocial_seg_counter = nonsocial_seg_counter + 1;
                    EEG_seg_epoched.etc.orig_segment_number = s;
                    EEG_seg_epoched.etc.cond_segment_number = nonsocial_seg_counter;
                    nonsocial_segs{end+1} = EEG_seg_epoched;
                end
            end

            if ~isempty(social_segs)
                epoch_seg_tags = [];
                epoch_run_tags = [];
                n_runs_so_far  = 0;
                for s = 1:length(social_segs)
                    epoch_seg_tags = [epoch_seg_tags, ...
                        repmat(social_segs{s}.etc.cond_segment_number, 1, social_segs{s}.trials)]; %#ok<AGROW>
                    epoch_run_tags = [epoch_run_tags, social_segs{s}.etc.run_tags + n_runs_so_far]; %#ok<AGROW>
                    n_runs_so_far  = n_runs_so_far + max(social_segs{s}.etc.run_tags);
                end

                EEG_social = social_segs{1};
                for s = 2:length(social_segs)
                    EEG_social = pop_mergeset(EEG_social, social_segs{s});
                end
                EEG_social.etc.epoch_segment_number = epoch_seg_tags;
                EEG_social.etc.epoch_run_number     = epoch_run_tags;

                EEG_social = pop_reref(EEG_social, []);
                has_social = true;
                fprintf('Social epoched data: %d epochs across %d segment(s)\n', ...
                    EEG_social.trials, length(social_segs));
            else
                has_social = false;
                warning('No social segments found for %s', participant_id);
            end

            if ~isempty(nonsocial_segs)
                epoch_seg_tags = [];
                epoch_run_tags = [];
                n_runs_so_far  = 0;
                for s = 1:length(nonsocial_segs)
                    epoch_seg_tags = [epoch_seg_tags, ...
                        repmat(nonsocial_segs{s}.etc.cond_segment_number, 1, nonsocial_segs{s}.trials)]; %#ok<AGROW>
                    epoch_run_tags = [epoch_run_tags, nonsocial_segs{s}.etc.run_tags + n_runs_so_far]; %#ok<AGROW>
                    n_runs_so_far  = n_runs_so_far + max(nonsocial_segs{s}.etc.run_tags);
                end

                EEG_nonsocial = nonsocial_segs{1};
                for s = 2:length(nonsocial_segs)
                    EEG_nonsocial = pop_mergeset(EEG_nonsocial, nonsocial_segs{s});
                end
                EEG_nonsocial.etc.epoch_segment_number = epoch_seg_tags;
                EEG_nonsocial.etc.epoch_run_number     = epoch_run_tags;

                EEG_nonsocial = pop_reref(EEG_nonsocial, []);
                has_nonsocial = true;
                fprintf('Nonsocial epoched data: %d epochs across %d segment(s)\n', ...
                    EEG_nonsocial.trials, length(nonsocial_segs));
            else
                has_nonsocial = false;
                warning('No nonsocial segments found for %s', participant_id);
            end

            summary_info.has_social    = has_social;
            summary_info.has_nonsocial = has_nonsocial;

            %% STEP 10: Epoch flagging - interpolate sub-threshold, FLAG over-threshold
            ocular_chans = {'Fp1', 'Fp2', 'AF3', 'AF4', 'F7', 'F8'};

            for cond_label = {'social', 'nonsocial'}
                cond = cond_label{1};

                if strcmp(cond, 'social') && ~has_social, continue; end
                if strcmp(cond, 'nonsocial') && ~has_nonsocial, continue; end

                EEG_cond = eval(['EEG_' cond]);
                fprintf('Epoch flagging - %s:\n', cond);

                n_epochs_total = EEG_cond.trials;
                fprintf('  Already epoched (per-segment): %d epochs\n', n_epochs_total);

                if n_epochs_total == 0
                    warning('No epochs found for %s condition, %s', cond, participant_id);
                    eval(['has_' cond ' = false;']);
                    continue
                end

                ocular_idx = find(ismember({EEG_cond.chanlocs.labels}, ocular_chans));

                % ============= PART ONE: ocular criterion =============
                EEG_pre_p1 = EEG_cond;

                EEG_cond = pop_eegthresh(EEG_cond, 1, ocular_idx, -150, 150, 0, 0.996, 1, 0);
                n_flagged_ocular      = sum(EEG_cond.reject.rejthresh);
                ocular_bad_chan_count = sum(EEG_cond.reject.rejthreshE(ocular_idx, :), 1);
                ocular_reject_flag    = ocular_bad_chan_count >= 1;
                ocular_at_threshold   = sum(ocular_bad_chan_count == 1);

                EEG_tbt1 = pop_TBT(EEG_cond, EEG_cond.reject.rejthreshE, 1, 1, 0);
                expected_kept_p1 = n_epochs_total - sum(ocular_reject_flag);

                summary_info.([cond '_tbt1_expected_kept'])    = expected_kept_p1;
                summary_info.([cond '_tbt1_actual_kept'])      = EEG_tbt1.trials;
                summary_info.([cond '_tbt1_mismatch'])         = expected_kept_p1 - EEG_tbt1.trials;
                summary_info.([cond '_tbt1_ocular_at_thresh']) = ocular_at_threshold;

                if EEG_tbt1.trials ~= expected_kept_p1
                    warning(['TBT Part One trial count mismatch for %s/%s ' ...
                        '(expected %d kept, got %d) - skipping interpolation ' ...
                        'for this stage, using raw data instead.'], ...
                        participant_id, cond, expected_kept_p1, EEG_tbt1.trials);
                    EEG_cond = EEG_pre_p1;
                else
                    EEG_cond = EEG_pre_p1;
                    kept_idx = find(~ocular_reject_flag);
                    EEG_cond.data(:, :, kept_idx) = EEG_tbt1.data;
                end

                % ============= PART TWO: global criteria =============
                EEG_pre_p2 = EEG_cond;

                EEG_cond = pop_eegthresh(EEG_cond, 1, 1:EEG_cond.nbchan, -150, 150, 0, 0.996, 1, 0);
                n_flagged_thresh = sum(EEG_cond.reject.rejthresh);

                EEG_cond = pop_jointprob(EEG_cond, 1, 1:EEG_cond.nbchan, 3, 3, 1, 0, 0);
                n_flagged_jp = sum(EEG_cond.reject.rejjp);

                % Max-min difference > 100 uV within any 250-ms window (64
                % samples), sliding one sample at a time across the whole
                % epoch. pop_eegmaxmin takes times in ms and rounds them to
                % samples, so the step is one sample period (1000/srate ms).
                EEG_cond = pop_eegmaxmin(EEG_cond, 1:EEG_cond.nbchan, [0 1000], 100, 250, 1000/EEG_cond.srate, 0);
                n_flagged_maxmin = sum(EEG_cond.reject.rejmaxmin);

                combined_bad_chan      = EEG_cond.reject.rejthreshE | EEG_cond.reject.rejjpE | EEG_cond.reject.rejmaxminE;
                n_bad_chan_per_epoch   = sum(combined_bad_chan, 1);
                n_epochs_with_bad_chan = sum(n_bad_chan_per_epoch > 0);
                global_reject_flag     = n_bad_chan_per_epoch >= 4;
                global_at_threshold    = sum(n_bad_chan_per_epoch == 4);

                EEG_tbt2 = pop_TBT(EEG_cond, combined_bad_chan, 4, 1, 0);
                expected_kept_p2 = n_epochs_total - sum(global_reject_flag);

                summary_info.([cond '_tbt2_expected_kept'])    = expected_kept_p2;
                summary_info.([cond '_tbt2_actual_kept'])      = EEG_tbt2.trials;
                summary_info.([cond '_tbt2_mismatch'])         = expected_kept_p2 - EEG_tbt2.trials;
                summary_info.([cond '_tbt2_global_at_thresh']) = global_at_threshold;

                if EEG_tbt2.trials ~= expected_kept_p2
                    warning(['TBT Part Two trial count mismatch for %s/%s ' ...
                        '(expected %d kept, got %d) - skipping interpolation ' ...
                        'for this stage, using Part One result instead.'], ...
                        participant_id, cond, expected_kept_p2, EEG_tbt2.trials);
                    EEG_cond = EEG_pre_p2;
                else
                    EEG_cond = EEG_pre_p2;
                    kept_idx = find(~global_reject_flag);
                    EEG_cond.data(:, :, kept_idx) = EEG_tbt2.data;
                end

                % --- Combine into a single flag and store for review ---
                reject_flag = ocular_reject_flag | global_reject_flag;
                EEG_cond.reject.rejmanual = double(reject_flag);

                n_epochs_flagged   = sum(reject_flag);
                pct_epochs_flagged = 100 * n_epochs_flagged / n_epochs_total;

                fprintf('  Ocular: %d flagged (>=1 bad chan: %d) | Global: thresh=%d jp=%d maxmin=%d (>=4 bad chan: %d)\n', ...
                    n_flagged_ocular, sum(ocular_reject_flag), n_flagged_thresh, n_flagged_jp, n_flagged_maxmin, sum(global_reject_flag));
                fprintf('  Total flagged for review: %d / %d (%.1f%%) - flagged epochs left raw (not interpolated), no epochs removed\n', ...
                    n_epochs_flagged, n_epochs_total, pct_epochs_flagged);

                EEG_cond = pop_reref(EEG_cond, []);

                summary_info.([cond '_n_epochs_total'])        = n_epochs_total;
                summary_info.([cond '_n_epochs_flagged_bad'])  = n_epochs_flagged;
                summary_info.([cond '_pct_epochs_flagged'])    = pct_epochs_flagged;
                summary_info.([cond '_n_epochs_with_bad_chan']) = n_epochs_with_bad_chan;
                summary_info.([cond '_n_flagged_ocular'])       = n_flagged_ocular;
                summary_info.([cond '_n_flagged_thresh'])       = n_flagged_thresh;
                summary_info.([cond '_n_flagged_jp'])           = n_flagged_jp;
                summary_info.([cond '_n_flagged_maxmin'])       = n_flagged_maxmin;

                eval(['EEG_' cond ' = EEG_cond;']);
            end

            if ~has_social && ~has_nonsocial
                error('No epochs found in either condition.');
            end

            %% STEP 11: Plot and save channel spectra
            for cond_label = {'social', 'nonsocial'}
                cond = cond_label{1};
                if strcmp(cond, 'social') && ~has_social, continue; end
                if strcmp(cond, 'nonsocial') && ~has_nonsocial, continue; end
                EEG_cond = eval(['EEG_' cond]);

                spectra_time = EEG_cond.xmax * 1000;
                figure('Visible', 'off');
                pop_spectopo(EEG_cond, 1, [0 spectra_time], 'EEG', ...
                    'freqrange', [1 30], 'electrodes', 'off');
                title([participant_id ' - channel spectra (' cond ')'], ...
                    'Interpreter', 'none');
                set(gcf, 'Units', 'Inches', 'Position', [0 0 10 10], ...
                    'PaperUnits', 'Inches', 'PaperSize', [10 10]);
                saveas(gcf, fullfile(dir_spectra, ...
                    [participant_id '_' cond '_spectra.png']));
                close(gcf);
            end
            fprintf('Saved channel spectra plots\n');

            %% STEP 12: Save preprocessed condition files and summary
            if has_social
                pop_saveset(EEG_social, ...
                    'filename', [participant_id '_social_preprocessed.set'], ...
                    'filepath', dir_social_out);
                fprintf('Saved social preprocessed .set: %d epochs\n', EEG_social.trials);
            end

            if has_nonsocial
                pop_saveset(EEG_nonsocial, ...
                    'filename', [participant_id '_nonsocial_preprocessed.set'], ...
                    'filepath', dir_nonsocial_out);
                fprintf('Saved nonsocial preprocessed .set: %d epochs\n', EEG_nonsocial.trials);
            end

            csv_path = fullfile(dir_preproc_info, ...
                [participant_id '_preprocessing_summary.csv']);
            writetable(struct2table(summary_info, 'AsArray', true), csv_path);
            fprintf('Saved preprocessing summary CSV for %s\n', participant_id);

            all_summaries{end+1} = summary_info;

            clear EEG EEG_no_rej EEG_social EEG_nonsocial

        catch ME
            error_count = error_count + 1;
            error_log(error_count).file           = filename;
            error_log(error_count).participant_id  = participant_id;
            error_log(error_count).error_message  = ME.message;
            error_log(error_count).error_function = ME.stack(1).name;
            error_log(error_count).error_line     = ME.stack(1).line;

            fprintf('ERROR processing %s: %s (line %d)\n', ...
                participant_id, ME.message, ME.stack(1).line);

            summary_err                = struct();
            summary_err.participant_id = participant_id;
            summary_err.timepoint      = timepoint;
            summary_err.notes          = ['PROCESSING ERROR: ' ME.message];
            writetable(struct2table(summary_err, 'AsArray', true), ...
                fullfile(dir_preproc_info, [participant_id '_preprocessing_summary.csv']));

            all_summaries{end+1} = summary_err;

            clear EEG EEG_no_rej EEG_social EEG_nonsocial

            continue
        end

    end % end main participant loop (this timepoint)

    %% Save error log and combined summary CSV - this timepoint
    if error_count > 0
        writetable(struct2table(error_log), ...
            fullfile(dir_summary, [timepoint '_error_log' shard_tag '.csv']));
        fprintf('\n%d error(s) logged for %s\n', error_count, timepoint);
    else
        fprintf('\nAll %d file(s) processed without errors for %s.\n', length(set_files), timepoint);
    end

    % Combined summary (per-recording CSVs are the primary record; a
    % failure here must not stop the remaining timepoints)
    if ~isempty(all_summaries)
      try
        table_list = cell(length(all_summaries), 1);
        for s = 1:length(all_summaries)
            table_list{s} = struct2table(all_summaries{s}, 'AsArray', true);
        end

        all_vars = {};
        for s = 1:length(table_list)
            all_vars = union(all_vars, table_list{s}.Properties.VariableNames);
        end
        for s = 1:length(table_list)
            missing_vars = setdiff(all_vars, table_list{s}.Properties.VariableNames);
            for v = 1:length(missing_vars)
                table_list{s}.(missing_vars{v}) = NaN;
            end
        end

        combined_table = vertcat(table_list{:});
        writetable(combined_table, fullfile(dir_summary, ...
            ['all_participants_' timepoint '_preprocessing_summary' shard_tag '.csv']));
        fprintf('Saved combined summary CSV for %s\n', timepoint);
      catch ME_sum
        warning('Combined summary for %s not written (%s); run combine_summaries.R', ...
            timepoint, ME_sum.message);
      end
    end

    fprintf('\n############################################\n');
    fprintf('##  FINISHED TIMEPOINT: %s\n', timepoint);
    fprintf('############################################\n\n');

end % end outer timepoint loop

fprintf('\n\nALL TIMEPOINTS COMPLETE.\n');


%% =========================================================================
%  LOCAL FUNCTION
%% =========================================================================
function EEG_out = epoch_continuous_runs(EEG_seg)
% Split one video block at its 'boundary' events, cut each continuous run
% into consecutive 1-s epochs (eeg_regepochs) and merge the runs.
% EEG_out.etc.run_tags gives the run (1, 2, ...) of every epoch.

    srate = EEG_seg.srate;
    b_lat = [];
    if ~isempty(EEG_seg.event)
        is_b  = strcmp({EEG_seg.event.type}, 'boundary');
        b_lat = sort([EEG_seg.event(is_b).latency]);
    end

    % Run limits in samples: a boundary at latency b separates sample
    % floor(b) from sample floor(b) + 1
    cuts      = unique(floor(b_lat(b_lat > 1 & b_lat < EEG_seg.pnts)));
    run_start = [1, cuts + 1];
    run_end   = [cuts, EEG_seg.pnts];

    pieces   = {};
    run_tags = [];
    for r = 1:length(run_start)
        if run_end(r) - run_start(r) + 1 < srate
            continue  % shorter than one epoch
        end
        EEG_run = pop_select(EEG_seg, 'point', [run_start(r), run_end(r)]);
        EEG_run = eeg_regepochs(EEG_run, 'recurrence', 1, 'rmbase', NaN);
        if EEG_run.trials < 1
            continue
        end
        pieces{end+1} = EEG_run; %#ok<AGROW>
        run_tags = [run_tags, repmat(length(pieces), 1, EEG_run.trials)]; %#ok<AGROW>
    end

    if isempty(pieces)
        error('No complete 1-s epoch in block');
    end

    EEG_out = pieces{1};
    for r = 2:length(pieces)
        EEG_out = pop_mergeset(EEG_out, pieces{r});
    end
    EEG_out.etc.run_tags = run_tags;
end
