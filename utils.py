"""
utils.py — Shared constants, feature definitions, and helper functions
for the Amazon Music Clustering project.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns

# ── Feature columns used for clustering ───────────────────────────────────────
FEATURE_COLS = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "duration_ms",
]

# Columns to drop before clustering (identifiers only)
DROP_COLS = ["track_id", "track_name", "artist_name"]

# ── Cluster mood labels (assigned after profiling) ────────────────────────────
CLUSTER_MOODS = {
    0: "🎉 Party / High Energy",
    1: "😌 Chill / Acoustic",
    2: "🎤 Vocal / Speech-Heavy",
    3: "🎸 Instrumental / Focus",
    4: "💃 Dance / Electronic",
    5: "🌙 Mellow / Low Tempo",
    6: "🔊 Loud / Intense",
    7: "🌿 Ambient / Calm",
}

# ── Plot styling ───────────────────────────────────────────────────────────────
PALETTE = [
    "#E74C3C", "#3498DB", "#2ECC71", "#F39C12",
    "#9B59B6", "#1ABC9C", "#E67E22", "#34495E",
    "#E91E63", "#00BCD4",
]

def set_style():
    """Apply consistent matplotlib style."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor":   "#F8F9FA",
        "axes.grid":        True,
        "grid.color":       "#E0E0E0",
        "grid.linewidth":   0.6,
        "axes.spines.top":  False,
        "axes.spines.right":False,
        "font.family":      "DejaVu Sans",
        "axes.titlesize":   14,
        "axes.labelsize":   11,
        "xtick.labelsize":  9,
        "ytick.labelsize":  9,
    })


def save_fig(fig, path: str, dpi: int = 150):
    """Save a figure and close it."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✅ Saved → {path}")


def cluster_profile(df: pd.DataFrame, label_col: str = "cluster") -> pd.DataFrame:
    """Return mean feature values per cluster."""
    return df.groupby(label_col)[FEATURE_COLS].mean().round(4)


def assign_mood(cluster_id: int) -> str:
    """Return a mood label for a cluster index."""
    return CLUSTER_MOODS.get(cluster_id, f"Cluster {cluster_id}")
