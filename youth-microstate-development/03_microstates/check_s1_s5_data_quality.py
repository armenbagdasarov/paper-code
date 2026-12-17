"""
check_s1_s5_data_quality.py
===========================
What links S1/S5 coverage to data quality? (Noisier recordings show more S5
and less S1.)
Three diagnostics, using the 7-map backfit:

1. WHICH CHANNEL. QC2 records the noisiest channel of every recording
   (max_chan_RMSE_label). Tabulate it (posterior vs not), and test whether
   the S5-S1 link to the noise ratio is carried by recordings whose
   noisiest channel is posterior.

2. SAMPLE LEVEL. On a random, age x condition balanced
   subset of recordings, re-run the exact backfit and, for every sample,
   compute the single-channel dominance ratio = max |channel| / median
   |channel|. Within each recording, compare the class mix of its most
   channel-dominated samples (top 5% / top 10%) with its ordinary samples
   (bottom 50%). If S5 is over-represented in channel-dominated samples
   -- especially when the dominant channel is posterior -- the S5 labels
   are partly produced by single-channel noise (fixable in preprocessing).
   If not, the link is between recordings (e.g. state), not in the labels.

3. OUTLIERS OR GRADIENT. Within each age x condition cell, the S1/S5 vs
   noise-ratio correlation in all recordings, after dropping the noisiest
   10% and 25%, and in the cleaner half only. Disappears -> a stricter
   QC2 cutoff fixes it; persists -> a gradient through all the data.

Usage: (sample-level part uses all cores; ~10-20 min):
  python check_s1_s5_data_quality.py
Output: OUTPUT_ROOT/backfit/7map/s1s5_artifact_dx/
"""

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
sys.argv = sys.argv[:1] + ["7map"]          # backfit module reads the template from argv

import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy import stats

import backfit as bf     # same template, settings and smoothing cap as the backfit
from config import OUTPUT_ROOT, qc2_metrics_path, TOTAL_CORES, BESAG_FACTOR, HALF_WINDOW_MS, MIN_SEGMENT_MS
from microstate_utils import load_and_spatial_filter, normalize_by_median_gfp, compute_reference_adjacency

OUT_DIR = os.path.join(OUTPUT_ROOT, "backfit", "7map", "s1s5_artifact_dx")
CLASSES = ["S1", "S2", "S3", "S4", "S5", "Infant", "3y"]
AGES, CONDS = ["5m", "10m", "3y"], ["social", "nonsocial"]
N_PER_CELL = 60            # recordings per age x condition for the sample-level test (360 total)
SEED = 20261001
pd.set_option("display.width", 220); pd.set_option("display.max_columns", None)


def posterior_channels(info):
    """Channels behind the vertex (y < 0 in head coordinates)."""
    return {c["ch_name"] for c in info["chs"] if c["loc"][1] < 0}


def within_cell_rho(df, x, y):
    rhos = []
    for tp in AGES:
        for c in CONDS:
            d = df[(df.timepoint == tp) & (df.condition == c)][[x, y]].dropna()
            if len(d) > 30:
                rhos.append(stats.spearmanr(d[x], d[y])[0])
    return np.mean(rhos) if rhos else np.nan


# ---------------------------------------------------------------------------
# 2. sample level (worker)
# ---------------------------------------------------------------------------
def sample_level_one(task, adjacency, post_idx):
    try:
        ModK = bf.load_template()
        epochs = load_and_spatial_filter(task["set_path"], n_jobs=1, adjacency=adjacency)
        sfreq = epochs.info["sfreq"]
        hw = int(round(HALF_WINDOW_MS / 1000 * sfreq)); msl = int(round(MIN_SEGMENT_MS / 1000 * sfreq))
        norm_epochs, _ = normalize_by_median_gfp(epochs)
        C = ModK.cluster_centers_
        C = (C - C.mean(1, keepdims=True)); C = C / np.linalg.norm(C, axis=1, keepdims=True)
        labs, ratio, post, rratio, rpost, flip = [], [], [], [], [], []
        for a, b in bf.find_continuous_runs(task["orig_indices"], task["seg_numbers"]):
            raw = bf.build_raw_from_run(norm_epochs, a, b)
            seg = ModK.predict(raw, factor=BESAG_FACTOR, half_window_size=hw, min_segment_length=msl,
                               reject_edges=True, min_corr=bf.MIN_CORR)
            data = raw.get_data()
            x = np.abs(data)
            labs.append(seg.labels)
            ratio.append(x.max(0) / np.median(x, 0))
            post.append(np.isin(x.argmax(0), post_idx))
            # residual after removing the assigned map: an artifact on one channel
            # leaves a residual concentrated on that channel, whatever the map's shape
            v = data - data.mean(0, keepdims=True)
            lab = np.clip(seg.labels, 0, None)
            t = C[lab].T                                          # ch x time
            res = np.abs(v - t * np.sum(v * t, 0, keepdims=True))
            rratio.append(res.max(0) / np.median(res, 0))
            rpost.append(np.isin(res.argmax(0), post_idx))
            # drop-one-channel test: remove each sample's largest channel from data and
            # templates, re-correlate on the remaining channels; does the label change?
            mx = x.argmax(0)
            new = np.full(len(lab), -1)
            for j in np.unique(mx):
                m = mx == j
                keep = np.ones(len(C[0]), bool); keep[j] = False
                d = data[keep][:, m]; d = d - d.mean(0, keepdims=True)
                tt = C[:, keep]; tt = tt - tt.mean(1, keepdims=True)
                new[m] = np.argmax(np.abs(tt @ d) / (np.linalg.norm(tt, axis=1)[:, None] *
                                                    np.linalg.norm(d, axis=0)[None]), axis=0)
            flip.append(new != seg.labels)
        labs, ratio, post, rratio, rpost, flip = map(np.concatenate, (labs, ratio, post, rratio, rpost, flip))
        ok = labs >= 0
        labs, ratio, post, rratio, rpost, flip = labs[ok], ratio[ok], post[ok], rratio[ok], rpost[ok], flip[ok]
        q50, q90, q95 = np.quantile(ratio, [0.5, 0.9, 0.95])
        r50, r90 = np.quantile(rratio, [0.5, 0.9])
        out = {"participant_id": task["participant_id"], "timepoint": task["timepoint"],
               "condition": task["condition"], "median_ratio": float(q50), "median_resid_ratio": float(r50)}
        groups = {"low50": ratio <= q50, "top10": ratio >= q90, "top5": ratio >= q95,
                  "top10_posterior": (ratio >= q90) & post, "top10_other": (ratio >= q90) & ~post,
                  "res_low50": rratio <= r50, "res_top10": rratio >= r90,
                  "res_top10_posterior": (rratio >= r90) & rpost, "res_top10_other": (rratio >= r90) & ~rpost}
        for g, m in groups.items():
            out[f"n_{g}"] = int(m.sum())
            for k, c in enumerate(CLASSES):
                out[f"{c}_{g}"] = float(np.mean(labs[m] == k)) if m.sum() >= 20 else np.nan
        out["pct_top10_posterior"] = float(np.mean(post[ratio >= q90]))
        for k, c in enumerate(CLASSES):
            m = labs == k
            out[f"{c}_flip_all"] = float(flip[m].mean()) if m.sum() >= 20 else np.nan
            out[f"{c}_flip_posterior_max"] = float(flip[m & post].mean()) if (m & post).sum() >= 20 else np.nan
            out[f"{c}_flip_other_max"] = float(flip[m & ~post].mean()) if (m & ~post).sum() >= 20 else np.nan
        out["pct_res_top10_posterior"] = float(np.mean(rpost[rratio >= r90]))
        return out
    except Exception as e:
        return {"error": f"{task['participant_id']} {task['timepoint']} {task['condition']}: {e}\n{traceback.format_exc()}"}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(os.path.join(OUTPUT_ROOT, "backfit", "7map", "backfit_7map.csv"))
    q = []
    for tp in AGES:
        for c in CONDS:
            d = pd.read_csv(qc2_metrics_path(tp, c))
            q.append(d[["participant_id", "max_chan_RMSE_label", "max_median_chan_RMSE_ratio"]].assign(timepoint=tp, condition=c))
    q = pd.concat(q); q["participant_id"] = q.participant_id.astype(str).str.strip()
    df = df.merge(q, on=["participant_id", "timepoint", "condition"], how="left")
    df["S5_minus_S1"] = df.S5_timecov - df.S1_timecov

    ModK = bf.load_template()
    post_set = posterior_channels(ModK.info)
    ch = list(ModK.info["ch_names"])
    post_idx = np.array([i for i, c in enumerate(ch) if c in post_set])
    df["noisy_ch_posterior"] = df.max_chan_RMSE_label.isin(post_set)

    # ---- 1. Which channel ---------------------------------------------------
    print("1. NOISIEST CHANNEL PER RECORDING (QC2)")
    print(f"   posterior channels ({len(post_set)}): {sorted(post_set)}")
    tab = df.max_chan_RMSE_label.value_counts()
    print("   most frequent noisiest channels: " + ", ".join(f"{k} {v}" for k, v in tab.head(12).items()))
    print("   % of recordings whose noisiest channel is posterior, by age:")
    print("   " + "  ".join(f"{tp} {100 * df[df.timepoint == tp].noisy_ch_posterior.mean():.0f}%" for tp in AGES)
          + f"   (chance = {100 * len(post_set) / len(ch):.0f}%)")
    rows = []
    for grp, d in (("all", df), ("noisiest posterior", df[df.noisy_ch_posterior]), ("noisiest not posterior", df[~df.noisy_ch_posterior])):
        rows.append({"recordings": grp, "n": len(d),
                     **{f"rho_{m}": round(within_cell_rho(d, "max_median_chan_RMSE_ratio", f"{m}_timecov"), 3)
                        for m in ("S1", "S5")},
                     "rho_S5_minus_S1": round(within_cell_rho(d, "max_median_chan_RMSE_ratio", "S5_minus_S1"), 3)})
    r1 = pd.DataFrame(rows); r1.to_csv(os.path.join(OUT_DIR, "1_noisy_channel_location.csv"), index=False)
    print("   coverage vs noise ratio (within-cell Spearman):")
    print(r1.to_string(index=False))
    per_ch = (df.groupby("max_chan_RMSE_label").agg(n=("S5_timecov", "size"), S1=("S1_timecov", "mean"),
                                                    S5=("S5_timecov", "mean")).query("n >= 50")
              .sort_values("S5", ascending=False))
    per_ch["posterior"] = per_ch.index.isin(post_set)
    per_ch.round(4).to_csv(os.path.join(OUT_DIR, "1_coverage_by_noisiest_channel.csv"))
    print("   mean coverage by noisiest channel (channels with >= 50 recordings):")
    print((per_ch.assign(S1=100 * per_ch.S1, S5=100 * per_ch.S5)).round(1).to_string())

    # ---- 3. Outliers or gradient --------------------------------------------
    print("\n3. OUTLIERS OR GRADIENT (within-cell Spearman with the noise ratio)")
    rows = []
    for label, frac in (("all", 1.0), ("drop noisiest 10%", 0.9), ("drop noisiest 25%", 0.75), ("cleaner half only", 0.5)):
        keep = []
        for tp in AGES:
            for c in CONDS:
                d = df[(df.timepoint == tp) & (df.condition == c)]
                keep.append(d[d.max_median_chan_RMSE_ratio <= d.max_median_chan_RMSE_ratio.quantile(frac)])
        d = pd.concat(keep)
        rows.append({"subset": label, "n": len(d),
                     **{f"rho_{m}": round(within_cell_rho(d, "max_median_chan_RMSE_ratio", f"{m}_timecov"), 3)
                        for m in ("S1", "S5")}})
    r3 = pd.DataFrame(rows); r3.to_csv(os.path.join(OUT_DIR, "3_outliers_or_gradient.csv"), index=False)
    print(r3.to_string(index=False))

    # ---- 2. Sample level ----------------------------------------------------
    print(f"\n2. SAMPLE LEVEL ({N_PER_CELL} recordings per age x condition; re-running the backfit) ...")
    roster = pd.read_csv(bf.ROSTER_PATH, dtype=str)
    for c in roster.columns:
        roster[c] = roster[c].str.strip()
    tasks = bf.build_tasks(roster, bf.load_continuity())
    rng = np.random.default_rng(SEED)
    pick = []
    for tp in AGES:
        for c in CONDS:
            cell = [t for t in tasks if t["timepoint"] == tp and t["condition"] == c]
            pick += [cell[i] for i in rng.choice(len(cell), size=min(N_PER_CELL, len(cell)), replace=False)]
    ref = sorted(tasks, key=lambda t: (f"eeg_{t['timepoint']}_{t['condition']}", os.path.basename(t["set_path"])))[0]
    adjacency = compute_reference_adjacency(ref["set_path"])
    res = []
    with ProcessPoolExecutor(max_workers=min(TOTAL_CORES, len(pick))) as ex:
        for fut in as_completed([ex.submit(sample_level_one, t, adjacency, post_idx) for t in pick]):
            r = fut.result()
            if "error" in r:
                print("   FAILED:", r["error"].splitlines()[0])
            else:
                res.append(r)
    S = pd.DataFrame(res); S.to_csv(os.path.join(OUT_DIR, "2_sample_level_per_recording.csv"), index=False)
    print(f"   recordings analysed: {len(S)}")
    print(f"   median % of top-10% channel-dominated samples whose dominant channel is posterior: "
          f"{100 * S.pct_top10_posterior.median():.0f}%  (chance = {100 * len(post_set) / len(ch):.0f}%)")
    Tm = ModK.cluster_centers_ - ModK.cluster_centers_.mean(1, keepdims=True)
    focal = np.abs(Tm).max(1) / np.median(np.abs(Tm), 1)
    print("   template focality (max |value| / median |value| of each map; focal maps have high")
    print("   single-channel dominance by construction): "
          + ", ".join(f"{c} {f:.1f}" for c, f in zip(CLASSES, focal)))

    def summarize(prefix, low, top, top_p, top_o, title, fname):
        rows = []
        for c in CLASSES:
            row = {"class": c}
            for g in (low, top, top_p, top_o):
                row[f"%_{g}"] = round(100 * S[f"{c}_{g}"].median(), 1)
            d = S[[f"{c}_{low}", f"{c}_{top}"]].dropna()
            row["median_change_top10_vs_low50"] = round(100 * (d[f"{c}_{top}"] - d[f"{c}_{low}"]).median(), 1)
            row["wilcoxon_p"] = stats.wilcoxon(d[f"{c}_{top}"], d[f"{c}_{low}"]).pvalue if len(d) > 10 else np.nan
            rows.append(row)
        r = pd.DataFrame(rows); r.to_csv(os.path.join(OUT_DIR, fname), index=False)
        print(f"   {title}")
        print(r.to_string(index=False))

    summarize("", "low50", "top10", "top10_posterior", "top10_other",
              "(a) RAW single-channel dominance (confounded by map focality):", "2a_sample_level_raw.csv")
    print(f"   median % of top-10% RESIDUAL-dominated samples whose dominant channel is posterior: "
          f"{100 * S.pct_res_top10_posterior.median():.0f}%  (chance = {100 * len(post_set) / len(ch):.0f}%)")
    summarize("res_", "res_low50", "res_top10", "res_top10_posterior", "res_top10_other",
              "(b) RESIDUAL dominance -- one channel dominates what the assigned map does NOT explain\n"
              "       (independent of map shape; this is the artifact test):", "2b_sample_level_residual.csv")
    rows = []
    for c in CLASSES:
        rows.append({"class": c, "%_flip_all": round(100 * S[f"{c}_flip_all"].median(), 1),
                     "%_flip_when_max_ch_posterior": round(100 * S[f"{c}_flip_posterior_max"].median(), 1),
                     "%_flip_when_max_ch_elsewhere": round(100 * S[f"{c}_flip_other_max"].median(), 1)})
    r2c = pd.DataFrame(rows); r2c.to_csv(os.path.join(OUT_DIR, "2c_drop_one_channel.csv"), index=False)
    print("   (c) DROP-ONE-CHANNEL test -- % of a class's samples whose label changes when the single\n"
          "       largest channel is removed (a real distributed topography should keep its label):")
    print(r2c.to_string(index=False))
    print("   channel dominance by age (median over recordings):")
    print(S.groupby("timepoint")[["median_ratio", "median_resid_ratio"]].median().reindex(AGES).round(3).to_string())
    print(f"\nTables: {OUT_DIR}")


if __name__ == "__main__":
    main()
