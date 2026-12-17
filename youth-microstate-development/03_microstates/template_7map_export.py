"""
template_7map_export.py
=======================
Exports the 7-map template (S1-S5, Infant, M7) for use outside pycrostates.
The exported maps were compared with published templates in the Microstate
Template Explorer (Koenig), a separate interactive tool.

Input:  OUTPUT_ROOT/stage2/template_7map/group_modk_k7.pkl
Output: OUTPUT_ROOT/stage2/template_7map/export/
  template_7map_maps.csv   one row per map, one column per channel (labels in header)
  template_7map.ep         Cartool format: one line per map, channels in .xyz order
  template_7map.xyz        Cartool electrode file (x y z label)
  template_7map.set/.fdt   EEGLAB dataset: 32 channels x 7 "samples" (one per map),
                           with channel locations (needs eeglabio; skipped if missing)
  channels.csv             channel order and positions

Maps are average-referenced and scaled to unit norm. Polarity is arbitrary.

Usage:  python template_7map_export.py   (after template_7map_build.py)

Paper: Results (Microstate maps across early childhood: correspondence with
canonical maps).
"""

import os
import pickle

import mne
import numpy as np
import pandas as pd

from config import OUTPUT_ROOT

SRC = os.path.join(OUTPUT_ROOT, "stage2", "template_7map", "group_modk_k7.pkl")
OUT = os.path.join(OUTPUT_ROOT, "stage2", "template_7map", "export")
NAMES = ["S1", "S2", "S3", "S4", "S5", "Infant", "M7"]


def main():
    os.makedirs(OUT, exist_ok=True)
    with open(SRC, "rb") as f:
        t = pickle.load(f)
    maps = np.asarray(t.cluster_centers_, dtype=float)          # (7, n_ch)
    names = list(getattr(t, "cluster_names", NAMES)) or NAMES
    info = t.info
    ch = info["ch_names"]
    print(f"Template: {maps.shape[0]} maps x {maps.shape[1]} channels; names {names}")

    maps = maps - maps.mean(axis=1, keepdims=True)
    maps = maps / np.linalg.norm(maps, axis=1, keepdims=True)

    pd.DataFrame(maps, index=names, columns=ch).rename_axis("map").to_csv(
        os.path.join(OUT, "template_7map_maps.csv"))

    pos = np.array([info["chs"][i]["loc"][:3] for i in range(len(ch))])
    pd.DataFrame({"channel": ch, "x": pos[:, 0], "y": pos[:, 1], "z": pos[:, 2]}).to_csv(
        os.path.join(OUT, "channels.csv"), index=False)

    # Cartool .ep (rows = maps) and .xyz (positions in mm)
    np.savetxt(os.path.join(OUT, "template_7map.ep"), maps, fmt="%.6f")
    with open(os.path.join(OUT, "template_7map.xyz"), "w") as f:
        f.write(f"{len(ch)}\t1\n")
        for (x, y, z), lab in zip(pos * 1000, ch):
            f.write(f"{x:.3f}\t{y:.3f}\t{z:.3f}\t{lab}\n")

    # EEGLAB .set: each map is one sample
    try:
        minfo = mne.create_info(list(ch), sfreq=256.0, ch_types="eeg")
        minfo.set_montage(mne.channels.make_dig_montage(dict(zip(ch, pos)), coord_frame="head"))
        raw = mne.io.RawArray(maps.T * 1e-6, minfo, verbose=False)
        raw.export(os.path.join(OUT, "template_7map.set"), fmt="eeglab", overwrite=True)
        print("Wrote EEGLAB .set (sample i = map", ", ".join(f"{i + 1}: {n}" for i, n in enumerate(names)), ")")
    except Exception as e:
        print(f"EEGLAB export skipped ({e}). Install with: pip install eeglabio")

    print("Saved to", OUT)


if __name__ == "__main__":
    main()
