function [EEG_clean, pause_info] = remove_pauses(EEG_seg, srate)
% REMOVE_PAUSES  Excise experimenter-initiated pauses from one video block.
%
%   [EEG_clean, pause_info] = remove_pauses(EEG_seg, srate)
%
%   Called by prep_data.m for each social or nonsocial video block of the
%   YOUth coherence (passive viewing) task.
%
%   Pause markers
%     124 = pause start (experimenter triggered)
%     125 = pause end
%
%   Rules
%     - 124 followed by 125:  samples between the two markers are removed.
%     - 124 without a 125:    data from the 124 marker to the end of the
%                             block are removed.
%     - 125 without a 124:    data from the start of the block to the 125
%                             marker are removed.
%     - Several pauses:       rules are applied in temporal order and the
%                             remaining clean pieces are concatenated.
%     - Clean pieces shorter than 10 s are discarded.
%     - The result is truncated to its first 60 s (the duration of one
%       video set). The task clock stops during a pause, so a paused block
%       runs longer than 60 s; any data beyond 60 s of clean data are
%       removed. Blocks shorter than 60 s are kept as they are.
%     - If no clean data remain, EEG_clean is returned as an empty struct.
%
%   Concatenating pieces with pop_mergeset inserts EEGLAB 'boundary'
%   events at the junctions. Epoching in process_data.m (eeg_regepochs /
%   pop_epoch) discards any epoch that spans a boundary event.
%
%   Inputs
%     EEG_seg  - EEGLAB EEG structure containing a single video block
%     srate    - sampling rate in Hz (data are already resampled to 256 Hz)
%
%   Outputs
%     EEG_clean  - EEG structure with pauses removed and at most 60 s of
%                  data, or an empty struct if no usable data remain
%     pause_info - structure with pause counts and durations for logging
%
%   Paper: Methods (EEG preprocessing) and Supplementary Methods
%   (preprocessing details, pause removal).

min_duration_samples = 10 * srate;  % minimum clean piece duration (10 s)
max_duration_samples = 60 * srate;  % maximum clean block duration (60 s)

% Logging structure
pause_info = struct();
pause_info.n_pauses_complete     = 0;
pause_info.n_pauses_orphan_start = 0;
pause_info.n_pauses_orphan_end   = 0;
pause_info.n_pieces_discarded    = 0;
pause_info.samples_removed       = 0;
pause_info.duration_before_s     = EEG_seg.pnts / srate;
pause_info.duration_after_s      = 0;
pause_info.segment_discarded     = false;
pause_info.discard_reason        = '';

% -------------------------------------------------------------------------
% No events: apply the 60 s cap and return
% -------------------------------------------------------------------------
if isempty(EEG_seg.event)
    EEG_clean = EEG_seg;
    if EEG_clean.pnts > max_duration_samples
        EEG_clean = pop_select(EEG_clean, 'point', [1, max_duration_samples]);
    end
    pause_info.duration_after_s = EEG_clean.pnts / srate;
    return;
end

% Event types and latencies within this block
event_types = str2double({EEG_seg.event.type});
event_lats  = [EEG_seg.event.latency];

pause_start_samps = event_lats(event_types == 124);
pause_end_samps   = event_lats(event_types == 125);

% -------------------------------------------------------------------------
% No pause markers: apply the 60 s cap and return
% -------------------------------------------------------------------------
if isempty(pause_start_samps) && isempty(pause_end_samps)
    EEG_clean = EEG_seg;
    if EEG_clean.pnts > max_duration_samples
        EEG_clean = pop_select(EEG_clean, 'point', [1, max_duration_samples]);
        fprintf('  Trimmed to 60s (was %.1fs)\n', EEG_seg.pnts / srate);
    end
    pause_info.duration_after_s = EEG_clean.pnts / srate;
    return;
end

% Chronological list of pause markers: column 2 is 1 = start, 2 = end
all_pause_events = [pause_start_samps(:), ones(length(pause_start_samps), 1);
                    pause_end_samps(:),   2*ones(length(pause_end_samps), 1)];
all_pause_events = sortrows(all_pause_events, 1);

% -------------------------------------------------------------------------
% Clean pieces as [start_sample, end_sample] pairs
% -------------------------------------------------------------------------
clean_pieces = [];
seg_start = 1;
seg_end   = EEG_seg.pnts;

i = 1;
while i <= size(all_pause_events, 1)
    ev_samp = all_pause_events(i, 1);
    ev_type = all_pause_events(i, 2);

    if ev_type == 1
        % Pause start (124): the clean piece ends just before this marker
        piece_end = ev_samp - 1;
        if piece_end >= seg_start
            clean_pieces = [clean_pieces; seg_start, piece_end]; %#ok<AGROW>
        end

        % Matching pause end (125) after this marker
        next_ends = all_pause_events(all_pause_events(:,1) > ev_samp & all_pause_events(:,2) == 2, 1);
        if ~isempty(next_ends)
            % Complete pause: resume after the 125 marker
            seg_start = next_ends(1) + 1;
            pause_info.n_pauses_complete = pause_info.n_pauses_complete + 1;
            pause_info.samples_removed   = pause_info.samples_removed + (next_ends(1) - ev_samp + 1);
            i = find(all_pause_events(:,1) == next_ends(1) & all_pause_events(:,2) == 2, 1) + 1;
        else
            % Pause start without an end: discard to the end of the block
            pause_info.n_pauses_orphan_start = pause_info.n_pauses_orphan_start + 1;
            pause_info.samples_removed = pause_info.samples_removed + (seg_end - ev_samp + 1);
            seg_start = seg_end + 1;
            break;
        end

    elseif ev_type == 2
        % Pause end without a preceding start: discard from the current
        % start up to and including this marker
        pause_info.n_pauses_orphan_end = pause_info.n_pauses_orphan_end + 1;
        pause_info.samples_removed = pause_info.samples_removed + (ev_samp - seg_start + 1);
        seg_start = ev_samp + 1;
        i = i + 1;
    end
end

% Final clean piece after the last pause
if seg_start <= seg_end
    clean_pieces = [clean_pieces; seg_start, seg_end];
end

% -------------------------------------------------------------------------
% Discard pieces shorter than 10 s
% -------------------------------------------------------------------------
if ~isempty(clean_pieces)
    piece_durations = clean_pieces(:,2) - clean_pieces(:,1) + 1;
    too_short = piece_durations < min_duration_samples;
    pause_info.n_pieces_discarded = sum(too_short);
    pause_info.samples_removed    = pause_info.samples_removed + sum(piece_durations(too_short));
    clean_pieces = clean_pieces(~too_short, :);
end

% -------------------------------------------------------------------------
% No usable data left
% -------------------------------------------------------------------------
if isempty(clean_pieces)
    EEG_clean = struct();
    pause_info.segment_discarded = true;
    pause_info.discard_reason    = 'No clean pieces >= 10s after pause removal';
    pause_info.duration_after_s  = 0;
    fprintf('  WARNING: block fully discarded, no usable data after pause removal\n');
    return;
end

% -------------------------------------------------------------------------
% Extract and concatenate clean pieces
% -------------------------------------------------------------------------
EEG_pieces = cell(1, size(clean_pieces, 1));
for p = 1:size(clean_pieces, 1)
    EEG_pieces{p} = pop_select(EEG_seg, 'point', [clean_pieces(p,1), clean_pieces(p,2)]);
end

EEG_clean = EEG_pieces{1};
for p = 2:size(clean_pieces, 1)
    EEG_clean = pop_mergeset(EEG_clean, EEG_pieces{p});
end

% -------------------------------------------------------------------------
% Truncate to the first 60 s of clean data
% -------------------------------------------------------------------------
duration_before_trim = EEG_clean.pnts / srate;
if EEG_clean.pnts > max_duration_samples
    EEG_clean = pop_select(EEG_clean, 'point', [1, max_duration_samples]);
    fprintf('  Trimmed to 60s (was %.1fs after pause removal)\n', duration_before_trim);
end

pause_info.duration_after_s = EEG_clean.pnts / srate;

fprintf('  Pause removal: %.1fs -> %.1fs (removed %.1fs across %d pause(s))\n', ...
    pause_info.duration_before_s, pause_info.duration_after_s, ...
    pause_info.samples_removed / srate, ...
    pause_info.n_pauses_complete + pause_info.n_pauses_orphan_start + pause_info.n_pauses_orphan_end);
end
