"""
figure_style.py
===============
Shared settings for the manuscript figures: map and age colors, fonts and
sizes for a 180-mm (double-column) page, and saving to OUTPUT_ROOT/figures.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import OUTPUT_ROOT

FIG_DIR = os.path.join(OUTPUT_ROOT, "figures")
MM = 1 / 25.4

NAMES = ["S1", "S2", "S3", "S4", "S5", "Infant", "M7"]
RAW_NAMES = {"3y": "M7"}            # the seventh map is stored as "3y" in the template and outputs
CLASS_COL = {"S1": "#3B6FB6", "S2": "#2A9D8F", "S3": "#7FB8DA", "S4": "#9B72B0",
             "S5": "#E9A23B", "Infant": "#D1495B", "M7": "#8A8A8A"}
AGES = ["5m", "10m", "3y"]
AGE_LABEL = {"5m": "5 months", "10m": "10 months", "3y": "3 years"}
AGE_SHORT = {"5m": "5 mo", "10m": "10 mo", "3y": "3 y"}
AGE_COL = {"5m": "#3B0F70", "10m": "#2A9D8F", "3y": "#D4A017"}
DASH = (0, (3, 1.5))

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 7.5, "axes.titleweight": "bold", "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "legend.frameon": False, "savefig.dpi": 600, "pdf.fonttype": 42,
})


def map_name(n):
    """Paper name of a map ("3y" -> "M7")."""
    return RAW_NAMES.get(str(n), str(n))


def letter(ax, s, x=-0.2, y=1.07):
    """Panel letter above the top-left corner of an axis."""
    ax.text(x, y, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def save(fig, name, exts=("png", "pdf")):
    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in exts:
        fig.savefig(os.path.join(FIG_DIR, f"{name}.{ext}"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote figures/{name}." + "/.".join(exts))
