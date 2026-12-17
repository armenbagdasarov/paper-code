"""
microstate_utils.py
===================
Shared helper functions for Stage 1, Stage 2 and the backfit: file
discovery, the pycrostates spatial filter (with a fix for tied values),
the shared adjacency matrix, Stage 1 and Stage 2 clustering, and
median-GFP normalisation.
"""

import glob
import os

import numpy as np
import mne
from mne.io import read_epochs_eeglab

from pycrostates.cluster import ModKMeans
from pycrostates.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    dunn_score,
    davies_bouldin_score,
)


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------
def get_subject_files(data_dir, pattern="*.set"):
    files = sorted(glob.glob(os.path.join(data_dir, pattern)))
    return files


def subject_id_from_path(set_path):
    return os.path.splitext(os.path.basename(set_path))[0]


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
def load_and_spatial_filter(set_path, n_jobs=4, adjacency=None):
    epochs = read_epochs_eeglab(set_path)
    epochs.pick("eeg")
    # No re-referencing: the data are average-referenced in process_data.m.
    apply_spatial_filter_fixed(epochs, adjacency=adjacency, n_jobs=n_jobs)
    return epochs


def _channel_spatial_filter_fixed(index, data, adjacency_vector, interpolate_matrix):
    """pycrostates' _channel_spatial_filter (0.6.1) with tied values handled.

    pycrostates removes the maximum and minimum neighbour at each sample by
    value equality (neighbors_data == np.amax(...)); when two neighbours tie,
    both are removed, the number of kept neighbours varies across samples
    and array construction fails. Here exactly one lowest-ranked and one
    highest-ranked neighbour are removed by position (argsort). Without
    ties the output is identical to pycrostates. The channel is filtered
    from a copy of the data, so already filtered channels never feed into
    the filtering of other channels.
    """
    neighbors_data = data[adjacency_vector == 1, :]
    neighbor_indices = np.argwhere(adjacency_vector == 1).flatten()

    if len(neighbor_indices) <= 3:
        return data[index]

    n_samples = neighbors_data.shape[-1]
    # Rank each neighbor's value at every timepoint (ascending).
    order = np.argsort(neighbors_data, axis=0)
    # Drop the single lowest-ranked (min) and single highest-ranked (max)
    # row at every timepoint -- fixed shape (n_neighbors - 2, n_samples).
    keep_order = order[1:-1, :]

    channel_data = data[index].copy()
    for i in range(n_samples):
        keep_ind = neighbor_indices[keep_order[:, i]]
        weights = interpolate_matrix[keep_ind, index]
        weights = weights / np.linalg.norm(weights)
        channel_data[i] = np.average(data[keep_ind, i], weights=weights)
    return channel_data


def apply_spatial_filter_fixed(inst, ch_type="eeg", exclude_bads=True,
                                origin="auto", adjacency=None, n_jobs=1):
    """Drop-in replacement for pycrostates.preprocessing.apply_spatial_filter
    that fixes the tie-handling bug in _channel_spatial_filter (see docstring
    above). Mirrors the original function's structure; only the inner
    per-channel filter function differs."""
    from mne import pick_info
    from mne.bem import _check_origin
    from mne.channels.interpolation import _make_interpolation_matrix
    from mne.parallel import parallel_func
    from mne.utils import check_version

    if check_version("mne", "1.6"):
        from mne._fiff.pick import _picks_by_type
    else:
        from mne.io.pick import _picks_by_type

    from pycrostates.preprocessing.spatial_filter import _check_adjacency
    from pycrostates.utils._checks import _check_n_jobs

    n_jobs = _check_n_jobs(n_jobs)

    if inst.get_montage() is None:
        raise ValueError(
            "No montage was set on your data, but spatial filter can only "
            "work if digitization points for the EEG channels are available."
        )

    picks = dict(_picks_by_type(inst.info, exclude=[]))[ch_type]
    info = pick_info(inst.info, picks)

    adjacency_input = "auto" if adjacency is None else adjacency
    adjacency_matrix, ch_names = _check_adjacency(adjacency_input, info, ch_type)

    if exclude_bads:
        for c, chan in enumerate(ch_names):
            if chan in inst.info["bads"]:
                adjacency_matrix[c, :] = 0
                adjacency_matrix[:, c] = 0

    pos = inst._get_channel_positions(picks)
    origin = _check_origin(origin, info)
    pos = pos - origin
    interpolate_matrix = _make_interpolation_matrix(pos, pos)

    from mne import BaseEpochs
    data = inst.get_data(picks=picks)
    if isinstance(inst, BaseEpochs):
        data = np.hstack(data)

    if n_jobs == 1:
        spatial_filtered_data = [
            _channel_spatial_filter_fixed(index, data, adjacency_vector, interpolate_matrix)
            for index, adjacency_vector in enumerate(adjacency_matrix)
        ]
    else:
        parallel, p_fun, _ = parallel_func(
            _channel_spatial_filter_fixed, n_jobs, total=len(adjacency_matrix)
        )
        spatial_filtered_data = parallel(
            p_fun(index, data, adjacency_vector, interpolate_matrix)
            for index, adjacency_vector in enumerate(adjacency_matrix)
        )

    data = np.array(spatial_filtered_data)
    if isinstance(inst, BaseEpochs):
        data = data.reshape(
            (len(picks), inst._data.shape[0], inst._data.shape[-1])
        ).swapaxes(0, 1)
        inst._data[:, picks, :] = data
    else:
        inst._data[picks] = data

    return inst


def compute_reference_adjacency(set_path):
    """Adjacency matrix from the channel positions of one reference
    recording, reused for every recording so that all use the same
    neighbour structure (all recordings share the BioSemi 32 layout)."""
    from mne.channels import find_ch_adjacency

    epochs = read_epochs_eeglab(set_path)
    epochs.pick("eeg")
    adjacency, ch_names = find_ch_adjacency(info=epochs.info, ch_type="eeg")
    return adjacency


# ---------------------------------------------------------------------------
# Fit indices of a fitted ModKMeans
# ---------------------------------------------------------------------------
def compute_metrics(ModK):
    """Compute all 4 evaluation metrics + GEV for a single fitted ModKMeans."""
    return {
        "silhouette": silhouette_score(ModK),
        "calinski_harabasz": calinski_harabasz_score(ModK),
        "dunn": dunn_score(ModK),
        "davies_bouldin": davies_bouldin_score(ModK),
        "GEV": ModK.GEV_,
    }


# ---------------------------------------------------------------------------
# Stage 1: individual-level resampled clustering, all k fit on same draws
# ---------------------------------------------------------------------------
def stage1_individual_clustering(
    epochs, subject_id, k_range, n_epochs_stage1, coverage_stage1,
    n_init, random_state, n_jobs=4,
):
    """Returns dict {k: subject_centers_array} and shared info."""
    from pycrostates.preprocessing import extract_gfp_peaks, resample

    gfp_peaks = extract_gfp_peaks(epochs, min_peak_distance=3)

    resamples = resample(
        gfp_peaks,
        n_resamples=n_epochs_stage1,
        coverage=coverage_stage1,
        random_state=random_state,
    )

    epoch_centers_by_k = {k: [] for k in k_range}
    info = None

    for i, resamp in enumerate(resamples):
        for k in k_range:
            ModK = ModKMeans(n_clusters=k, n_init=n_init, random_state=random_state)
            ModK.fit(resamp, n_jobs=n_jobs, verbose="WARNING")
            epoch_centers_by_k[k].append(ModK.cluster_centers_)
            info = ModK.info
        print(f"  [{subject_id}] Stage 1 epoch {i + 1}/{n_epochs_stage1} done "
              f"(k={list(k_range)} all fit)")

    subject_centers_by_k = {
        k: np.vstack(epoch_centers_by_k[k]).T for k in k_range
    }
    return subject_centers_by_k, info


# ---------------------------------------------------------------------------
# Stage 2: group-level clustering (two-pass), single fixed k
# ---------------------------------------------------------------------------
def stage2_group_clustering_single_k(
    all_subject_centers_k, info, k, out_dir,
    n_epochs_stage2, coverage_stage2, n_init, random_state, n_jobs=4,
):
    from pycrostates.io import ChData
    from pycrostates.preprocessing import resample

    pooled = np.hstack(all_subject_centers_k)
    pooled = ChData(pooled, info)
    print(f"  [k={k}] Stage 2 pooled topographies: {pooled.get_data().shape}")

    resamples = resample(
        pooled,
        n_resamples=n_epochs_stage2,
        coverage=coverage_stage2,
        random_state=random_state,
    )

    pass1_centers = []
    for i, resamp in enumerate(resamples):
        ModK = ModKMeans(n_clusters=k, n_init=n_init, random_state=random_state)
        ModK.fit(resamp, n_jobs=n_jobs, verbose="WARNING")
        pass1_centers.append(ModK.cluster_centers_)
        print(f"    [k={k}] Stage 2 (pass 1) epoch {i + 1}/{n_epochs_stage2} "
              f"(GEV={ModK.GEV_:.3f})")

    pass1_combined = np.vstack(pass1_centers).T
    pass1_combined = ChData(pass1_combined, info)

    ModK_final = ModKMeans(n_clusters=k, n_init=n_init, random_state=random_state)
    ModK_final.fit(pass1_combined, n_jobs=n_jobs, verbose="WARNING")
    print(f"  [k={k}] Stage 2 FINAL fit done (GEV={ModK_final.GEV_:.3f})")

    metrics = compute_metrics(ModK_final)

    fig = ModK_final.plot()
    fig.savefig(os.path.join(out_dir, f"group_level_microstates_k{k}.png"), dpi=150)

    import pickle
    with open(os.path.join(out_dir, f"group_modk_k{k}.pkl"), "wb") as f:
        pickle.dump(ModK_final, f)

    return metrics


# ---------------------------------------------------------------------------
# GFP-median normalization (backfit)
# ---------------------------------------------------------------------------
def normalize_by_median_gfp(epochs):
    """Divide the entire data array by the median GFP (scalar), matching
    Cartool's per-participant GFP-median normalization."""
    data = epochs.get_data()  # (n_epochs, n_channels, n_times)
    gfp = data.std(axis=1)  # GFP per timepoint
    median_gfp = np.median(gfp)
    normalized_data = data / median_gfp
    normalized_epochs = mne.EpochsArray(
        normalized_data,
        epochs.info,
        events=epochs.events,
        tmin=epochs.tmin,
        event_id=epochs.event_id,
        verbose="WARNING",
    )
    return normalized_epochs, median_gfp
