%% =========================================================================
%  PREP_DATA  Extract the coherence task from raw YOUth BDF recordings
%
%  For every BDF file at each timepoint (5m, 10m, 3y):
%    1. Load the recording and decode BioSemi trigger codes (bitmask 511).
%    2. Remove external (EXG) channels.
%    3. Resample to 256 Hz.
%    4. Assign BioSemi 32-channel 10-20 locations.
%    5. Locate video blocks: 129 = nonsocial onset, 139 = social onset.
%       Each block runs from its onset to the sample before the next onset
%       (or to the end of the recording for the last block).
%    6. Remove pauses with remove_pauses.m (10 s minimum piece, 60 s cap).
%    7. Concatenate the remaining blocks in recording order. Condition
%       labels, block durations and original block indices are stored in
%       EEG.etc for splitting after preprocessing.
%
%  Inputs   raw_root/<timepoint>/*.bdf                     (preproc_config.m)
%  Outputs  01_prep/<tp>/combined/<id>_combined.set
%           01_prep/<tp>/trial_info/<id>_coherence_summary.csv
%           01_prep/<tp>/trial_info/all_participants_<tp>_coherence_summary.csv
%           01_prep/<tp>/trial_info/<tp>_error_log.csv (if any file fails)
%           (folders set in preproc_config.m; in parallel runs the two
%           combined files are written per shard to trial_info/shards/ and
%           merged by combine_summaries.R)
%
%  Requires EEGLAB with the biosig plugin (sopen, pop_biosig) and
%  remove_pauses.m on the MATLAB path.
%
%  Usage    Edit preproc_config.m, then run this script from its folder.
%
%  Paper    Methods (Participants and EEG recording; EEG preprocessing) and
%           Supplementary Methods (preprocessing details).
% =========================================================================

preproc_config;

if ~exist('pop_loadset', 'file')
    addpath(eeglab_dir);
    eeglab nogui;
end

% BioSemi 32-channel layout (EEGLAB spherical coordinates, BioSemi website).
% Channels are assigned by position, following the BioSemi recording order.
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

for tp_idx = 1:length(timepoints)

    timepoint = timepoints{tp_idx};

    % Input and output directories for this timepoint
    data_dir      = fullfile(raw_root, timepoint);
    dir_combined  = fullfile(prep_dir, timepoint, 'combined');
    dir_info      = fullfile(prep_dir, timepoint, 'trial_info');

    for d = {dir_combined, dir_info}
        if ~exist(d{1}, 'dir'), mkdir(d{1}); end
    end

    % Get list of all BDF files in directory
    bdf_files = dir(fullfile(data_dir, '*.bdf'));
    fprintf('Found %d BDF file(s) in %s\n', length(bdf_files), data_dir);

    % Parallel runs: this process handles every n_shards-th file
    bdf_files = bdf_files(shard_id:n_shards:end);
    if n_shards > 1
        fprintf('Shard %d of %d: %d file(s)\n', shard_id, n_shards, length(bdf_files));
        dir_summary = fullfile(dir_info, 'shards');
        shard_tag   = sprintf('_shard%03d', shard_id);
    else
        dir_summary = dir_info;
        shard_tag   = '';
    end
    if ~exist(dir_summary, 'dir'), mkdir(dir_summary); end

    % Initialize error log and combined summary
    error_log     = struct('file', {}, 'participant_id', {}, 'error_message', {}, ...
                           'error_function', {}, 'error_line', {});
    error_count   = 0;
    all_summaries = {};

    %% MAIN LOOP

    for f = 1:length(bdf_files)
        filepath       = fullfile(data_dir, bdf_files(f).name);
        participant_id = strrep(bdf_files(f).name, '.bdf', '');

        fprintf('\n========================================\n');
        fprintf('Processing: %s (%d of %d)\n', participant_id, f, length(bdf_files));
        fprintf('========================================\n');

        try

            %% STEP 1: Load raw BDF and correct trigger codes
            % -----------------------------------------------------------------
            % BioSemi ActiveTwo records triggers in a Status channel using a
            % combined bit structure. Applying a 9-bit bitmask (bitand 511)
            % recovers the trigger codes. Events are read directly with biosig's
            % sopen() and replace the events created by pop_biosig.
            % -----------------------------------------------------------------

            raw = sopen(filepath);
            sclose(raw);
            event_pos    = double(raw.EVENT.POS);
            event_typ    = double(raw.EVENT.TYP);
            trigger_vals = bitand(int32(event_typ), 511);

            EEG = pop_biosig(filepath);
            EEG.event   = [];
            EEG.urevent = [];
            for i = 1:length(event_pos)
                EEG.event(i).type     = num2str(trigger_vals(i));
                EEG.event(i).latency  = event_pos(i);
                EEG.event(i).duration = 1;
            end
            EEG = eeg_checkset(EEG, 'eventconsistency');

            %% STEP 2: Remove EXG channels
            % -----------------------------------------------------------------
            % EXG1-8 are external channels (mastoids, eye electrode, unused).
            % Not all participants have them. Removed here as they are not
            % used in downstream analyses.
            % -----------------------------------------------------------------

            exg_idx = find(strncmp({EEG.chanlocs.labels}, 'EXG', 3));
            if ~isempty(exg_idx)
                EEG = pop_select(EEG, 'nochannel', exg_idx);
                fprintf('Removed %d EXG channel(s): %d channels remaining\n', ...
                    length(exg_idx), EEG.nbchan);
            else
                fprintf('No EXG channels found. %d channels retained.\n', EEG.nbchan);
            end

            %% STEP 3: Downsample to 256 Hz
            % -----------------------------------------------------------------
            % Data recorded at 2048 Hz. Downsampling here rather than in the
            % preprocessing script reduces file size immediately and speeds up
            % all subsequent operations. Done before segment extraction so
            % resampling is applied once to the full continuous recording
            % rather than separately per segment.
            % -----------------------------------------------------------------

            EEG = pop_resample(EEG, 256);
            fprintf('Downsampled to %d Hz\n', EEG.srate);

            %% STEP 4: Assign channel locations
            % -----------------------------------------------------------------
            % EEGLAB spherical coordinates from BioSemi website for standard
            % 32-channel 10-20 layout. Converted to Cartesian for topoplot etc.
            % Recorded relative to CMS/DRL near Cz (BioSemi active reference).
            % Average re-referencing will be applied during preprocessing.
            % -----------------------------------------------------------------

            for ch = 1:length(ch_labels)
                EEG.chanlocs(ch).labels    = ch_labels{ch};
                EEG.chanlocs(ch).sph_theta = sph_theta(ch);
                EEG.chanlocs(ch).sph_phi   = sph_phi(ch);
            end
            EEG = eeg_checkset(pop_chanedit(EEG, 'convert', {'sph' 'cart'}, 'gui', 'off'));

            %% STEP 5: Identify coherence task segments
            % -----------------------------------------------------------------
            % Coherence (resting) task markers:
            %   129 = non-social video onset (toys, ~60s)
            %   139 = social video onset (singing women, ~60s)
            % Up to 6 segments total (3 per condition), alternating order,
            % starting condition randomized across participants.
            % Segments defined from onset marker to next coherence marker
            % (or end of recording for last segment).
            % -----------------------------------------------------------------

            % Guard: no events in file
            if isempty(EEG.event)
                warning('No events found in %s. Skipping.', filepath);
                summary                   = struct();
                summary.participant_id    = participant_id;
                summary.n_segs_total      = 0;
                summary.n_segs_social     = 0;
                summary.n_segs_nonsocial  = 0;
                summary.total_duration_s  = 0;
                summary.seg_order         = '';
                summary.has_data          = false;
                summary.notes             = 'No events found in file';
                writetable(struct2table(summary, 'AsArray', true), ...
                    fullfile(dir_info, [participant_id '_coherence_summary.csv']));
                all_summaries{end+1} = summary;
                continue
            end

            srate        = EEG.srate;
            event_types  = str2double({EEG.event.type});
            event_lats   = [EEG.event.latency];
            cohe_markers = [129, 139];
            cohe_idx     = find(ismember(event_types, cohe_markers));

            fprintf('Found %d coherence segment(s)\n', length(cohe_idx));

            % Guard: no coherence segments found
            if isempty(cohe_idx)
                warning('No coherence segments found in %s. Saving log and skipping.', filepath);
                summary                   = struct();
                summary.participant_id    = participant_id;
                summary.n_segs_total      = 0;
                summary.n_segs_social     = 0;
                summary.n_segs_nonsocial  = 0;
                summary.total_duration_s  = 0;
                summary.seg_order         = '';
                summary.has_data          = false;
                summary.notes             = 'No coherence segments found in this file';
                writetable(struct2table(summary, 'AsArray', true), ...
                    fullfile(dir_info, [participant_id '_coherence_summary.csv']));
                all_summaries{end+1} = summary;
                fprintf('Saved empty summary CSV for %s\n', participant_id);
                continue
            end

            % Build coherence_segments struct in original temporal order
            coherence_segments = struct();
            for i = 1:length(cohe_idx)
                idx        = cohe_idx(i);
                onset_samp = event_lats(idx);
                condition  = event_types(idx);

                if i < length(cohe_idx)
                    next_onset  = event_lats(cohe_idx(i+1));
                    offset_samp = next_onset - 1;
                    between_idx = find(event_lats > onset_samp & event_lats < next_onset);
                    pause_start = event_lats(between_idx(event_types(between_idx) == 124));
                    pause_end   = event_lats(between_idx(event_types(between_idx) == 125));
                else
                    offset_samp = EEG.pnts;
                    between_idx = find(event_lats > onset_samp);
                    pause_start = event_lats(between_idx(event_types(between_idx) == 124));
                    pause_end   = event_lats(between_idx(event_types(between_idx) == 125));
                end

                if condition == 139
                    coherence_segments(i).label = 'social';
                else
                    coherence_segments(i).label = 'nonsocial';
                end

                coherence_segments(i).condition   = condition;
                coherence_segments(i).onset_samp  = onset_samp;
                coherence_segments(i).offset_samp = offset_samp;
                coherence_segments(i).duration_s  = (offset_samp - onset_samp) / srate;
                coherence_segments(i).pause_start = pause_start;
                coherence_segments(i).pause_end   = pause_end;
                coherence_segments(i).has_pause   = ~isempty(pause_start) | ~isempty(pause_end);

                fprintf('Segment %d: %s | onset=%.1fs | offset=%.1fs | duration=%.1fs | pause=%d\n', ...
                    i, coherence_segments(i).label, onset_samp/srate, offset_samp/srate, ...
                    coherence_segments(i).duration_s, coherence_segments(i).has_pause);
            end

            %% STEP 6: Extract segments and remove pauses
            % -----------------------------------------------------------------
            % Each segment extracted via pop_select, then pause periods removed
            % via remove_pauses(). Segments with no usable data after pause
            % removal (< 10s) are flagged and excluded from concatenation.
            % Original temporal order preserved throughout.
            % -----------------------------------------------------------------

            EEG_coherence  = cell(1, length(coherence_segments));
            pause_info_all = cell(1, length(coherence_segments));

            for i = 1:length(coherence_segments)
                onset_samp  = coherence_segments(i).onset_samp;
                offset_samp = coherence_segments(i).offset_samp;

                EEG_seg           = pop_select(EEG, 'point', [onset_samp offset_samp]);
                EEG_seg.condition = coherence_segments(i).label;
                EEG_seg.segment   = i;

                fprintf('Processing segment %d (%s)...\n', i, coherence_segments(i).label);
                [EEG_seg_clean, pause_info] = remove_pauses(EEG_seg, srate);

                EEG_coherence{i}  = EEG_seg_clean;
                pause_info_all{i} = pause_info;

                if ~pause_info.segment_discarded
                    fprintf('  Segment %d (%s): %.1f s retained\n', ...
                        i, coherence_segments(i).label, pause_info.duration_after_s);
                end
            end
            fprintf('Done. %d segment(s) processed.\n', length(EEG_coherence));

            %% STEP 7: Concatenate all valid segments in original temporal order
            % -----------------------------------------------------------------
            % Segments concatenated in recording order - social and nonsocial
            % interleaved as they occurred. Discarded segments (empty structs)
            % excluded. Condition labels, original segment indices, and clean
            % durations stored in EEG.etc for splitting after preprocessing.
            % Boundary events inserted at merge points by EEGLAB mark
            % discontinuities between concatenated segments.
            % -----------------------------------------------------------------

            % Identify valid (non-discarded) segments, preserving order
            valid_mask = ~cellfun(@(x) isempty(fieldnames(x)), EEG_coherence);
            valid_segs = EEG_coherence(valid_mask);
            valid_orig_idx = find(valid_mask);  % original segment indices

            if isempty(valid_segs)
                warning('No valid segments for %s.', participant_id);
                EEG_combined = [];
                has_data = false;
            else
                % Concatenate in order
                EEG_combined = valid_segs{1};
                for i = 2:length(valid_segs)
                    EEG_combined = pop_mergeset(EEG_combined, valid_segs{i});
                end

                % Store segment metadata in EEG.etc for post-preprocessing splitting
                seg_conditions  = cellfun(@(x) x.condition, valid_segs, 'UniformOutput', false);
                seg_durations_s = cellfun(@(x) x.pnts / x.srate, valid_segs);

                EEG_combined.etc.seg_conditions   = seg_conditions;   % {'social','nonsocial',...}
                EEG_combined.etc.seg_durations_s  = seg_durations_s;  % duration of each segment
                EEG_combined.etc.seg_orig_idx     = valid_orig_idx;   % original segment numbers
                EEG_combined.etc.n_segs           = length(valid_segs);
                EEG_combined.etc.timepoint        = timepoint;
                EEG_combined.etc.participant_id   = participant_id;

                has_data = true;

                fprintf('Combined: %d segments in order: %s\n', ...
                    length(valid_segs), strjoin(seg_conditions, ' -> '));
                fprintf('Total duration: %.1f s\n', EEG_combined.pnts / EEG_combined.srate);
                fprintf('Per-segment durations: %s\n', ...
                    strjoin(arrayfun(@(x) sprintf('%.1fs', x), seg_durations_s, ...
                    'UniformOutput', false), ', '));
            end

            %% STEP 8: Save outputs
            % -----------------------------------------------------------------
            % Single combined .set file per participant saved to dir_combined.
            % Condition labels and segment boundaries stored in EEG.etc for
            % later splitting after preprocessing.
            % Individual CSV summary saved per file; appended to combined CSV.
            % -----------------------------------------------------------------

            if has_data
                pop_saveset(EEG_combined, ...
                    'filename', [participant_id '_combined.set'], ...
                    'filepath', dir_combined);
                fprintf('Saved combined .set for %s\n', participant_id);
            end

            % Build summary struct
            summary                  = struct();
            summary.participant_id   = participant_id;
            summary.timepoint        = timepoint;
            summary.has_data         = has_data;

            if has_data
                summary.n_segs_total     = length(valid_segs);
                summary.n_segs_social    = sum(strcmp(seg_conditions, 'social'));
                summary.n_segs_nonsocial = sum(strcmp(seg_conditions, 'nonsocial'));
                summary.total_duration_s = EEG_combined.pnts / EEG_combined.srate;
                summary.seg_order        = strjoin(seg_conditions, ' -> ');
            else
                summary.n_segs_total     = 0;
                summary.n_segs_social    = 0;
                summary.n_segs_nonsocial = 0;
                summary.total_duration_s = 0;
                summary.seg_order        = '';
            end

            summary.any_pause         = any([coherence_segments.has_pause]);
            summary.n_segs_with_pause = sum([coherence_segments.has_pause]);
            summary.notes             = '';

            % Per-segment detail
            for i = 1:length(coherence_segments)
                pi_info = pause_info_all{i};
                summary.(['seg' num2str(i) '_condition'])             = coherence_segments(i).label;
                summary.(['seg' num2str(i) '_duration_raw_s'])        = coherence_segments(i).duration_s;
                summary.(['seg' num2str(i) '_duration_clean_s'])      = pi_info.duration_after_s;
                summary.(['seg' num2str(i) '_included'])              = valid_mask(i);
                summary.(['seg' num2str(i) '_n_pauses_complete'])     = pi_info.n_pauses_complete;
                summary.(['seg' num2str(i) '_n_pauses_orphan_start']) = pi_info.n_pauses_orphan_start;
                summary.(['seg' num2str(i) '_n_pauses_orphan_end'])   = pi_info.n_pauses_orphan_end;
                summary.(['seg' num2str(i) '_pieces_discarded'])      = pi_info.n_pieces_discarded;
                summary.(['seg' num2str(i) '_segment_discarded'])     = pi_info.segment_discarded;
                summary.(['seg' num2str(i) '_discard_reason'])        = pi_info.discard_reason;
            end

            % Save individual CSV
            csv_path = fullfile(dir_info, [participant_id '_coherence_summary.csv']);
            writetable(struct2table(summary, 'AsArray', true), csv_path);
            fprintf('Saved summary CSV for %s\n', participant_id);

            % Append to combined summary
            all_summaries{end+1} = summary;

        catch ME
            % Log error, save minimal CSV, and continue to next file
            error_count = error_count + 1;
            error_log(error_count).file           = bdf_files(f).name;
            error_log(error_count).participant_id  = participant_id;
            error_log(error_count).error_message  = ME.message;
            error_log(error_count).error_function = ME.stack(1).name;
            error_log(error_count).error_line     = ME.stack(1).line;

            fprintf('ERROR processing %s: %s (line %d)\n', ...
                participant_id, ME.message, ME.stack(1).line);

            summary_err                = struct();
            summary_err.participant_id = participant_id;
            summary_err.notes          = ['PROCESSING ERROR: ' ME.message];
            writetable(struct2table(summary_err, 'AsArray', true), ...
                fullfile(dir_info, [participant_id '_coherence_summary.csv']));

            all_summaries{end+1} = summary_err;
            continue
        end

    end

    %% Save error log and combined summary CSV
    % -------------------------------------------------------------------------
    % <tp>_error_log.csv: one row per failed file with error message and location
    % all_participants_[timepoint]_coherence_summary.csv: one row per file
    %   with full per-segment metadata. Files with fewer than 6 segments will
    %   have NaN in unused segment columns.
    % -------------------------------------------------------------------------

    if error_count > 0
        writetable(struct2table(error_log), ...
            fullfile(dir_summary, [timepoint '_error_log' shard_tag '.csv']));
        fprintf('\n%d error(s) logged\n', error_count);
    else
        fprintf('\nAll %d file(s) processed without errors.\n', length(bdf_files));
    end

    if ~isempty(all_summaries)
      try
        combined_table = struct2table(all_summaries{1}, 'AsArray', true);
        for s = 2:length(all_summaries)
            next_table     = struct2table(all_summaries{s}, 'AsArray', true);
            combined_table = outerjoin(combined_table, next_table, 'MergeKeys', true);
        end
        combined_csv_path = fullfile(dir_summary, ...
            ['all_participants_' timepoint '_coherence_summary' shard_tag '.csv']);
        writetable(combined_table, combined_csv_path);
        fprintf('Saved combined summary CSV: %s\n', combined_csv_path);
      catch ME_sum
        warning('Combined summary for %s not written (%s); run combine_summaries.R', ...
            timepoint, ME_sum.message);
      end
    end

end % timepoint loop
