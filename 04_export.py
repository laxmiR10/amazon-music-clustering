"""
04_export.py — Final Export & Summary Report
=============================================
Generates the final CSV with cluster labels + mood tags,
shows top songs per cluster, and writes a text summary report.

Usage:
    python 04_export.py
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime

from utils import FEATURE_COLS, cluster_profile, assign_mood
from sklearn.metrics import silhouette_score, davies_bouldin_score

OUTPUT_DIR = "./outputs"
REPORT_PATH = os.path.join(OUTPUT_DIR, "cluster_summary_report.txt")
CSV_PATH    = os.path.join(OUTPUT_DIR, "final_clustered_songs.csv")


def load():
    df = pd.read_csv("./data/processed/df_clustered.csv")
    X  = np.load("./data/processed/X_scaled.npy")
    return df, X


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    """Add mood label column."""
    df = df.copy()
    df["mood_label"] = df["cluster"].apply(assign_mood)
    return df


def top_songs_per_cluster(df: pd.DataFrame, n: int = 5) -> dict:
    """Return top n songs per cluster (by danceability + energy combined)."""
    df = df.copy()
    df["score"] = df["danceability"] + df["energy"]
    result = {}
    for cid in sorted(df["cluster"].unique()):
        subset = df[df["cluster"] == cid].nlargest(n, "score")
        cols = [c for c in ["track_name", "artist_name", "danceability",
                             "energy", "valence", "tempo"] if c in subset.columns]
        result[int(cid)] = subset[cols].reset_index(drop=True)
    return result


def write_report(df: pd.DataFrame, X: np.ndarray, top: dict):
    profile = cluster_profile(df)
    sil     = silhouette_score(X, df["cluster"].values)
    db      = davies_bouldin_score(X, df["cluster"].values)
    k       = df["cluster"].nunique()

    lines = [
        "=" * 65,
        "  AMAZON MUSIC CLUSTERING — SUMMARY REPORT",
        f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "=" * 65,
        "",
        "PROJECT OVERVIEW",
        "-" * 40,
        "Goal    : Group songs by audio similarity (unsupervised ML)",
        "Method  : K-Means (primary) + DBSCAN + Hierarchical",
        f"Dataset : {len(df):,} songs  |  {len(FEATURE_COLS)} audio features",
        "",
        "MODEL PERFORMANCE",
        "-" * 40,
        f"Optimal k (clusters) : {k}",
        f"Silhouette Score     : {sil:.4f}  (higher = better, max=1.0)",
        f"Davies-Bouldin Index : {db:.4f}  (lower = better)",
        "",
        "CLUSTER PROFILES",
        "-" * 40,
    ]

    for cid, row in profile.iterrows():
        count = int((df["cluster"] == cid).sum())
        mood  = assign_mood(int(cid))
        lines += [
            f"",
            f"  Cluster {cid} — {mood}",
            f"  Songs        : {count:,}",
            f"  Danceability : {row['danceability']:.3f}",
            f"  Energy       : {row['energy']:.3f}",
            f"  Valence      : {row['valence']:.3f}",
            f"  Tempo        : {row['tempo']:.1f} BPM",
            f"  Acousticness : {row['acousticness']:.3f}",
            f"  Loudness     : {row['loudness']:.2f} dB",
            f"  Speechiness  : {row['speechiness']:.3f}",
        ]
        if int(cid) in top:
            lines.append(f"  Top tracks   :")
            for _, r in top[int(cid)].iterrows():
                name   = r.get("track_name",   "N/A")
                artist = r.get("artist_name",  "N/A")
                lines.append(f"    • {name} — {artist}")

    lines += [
        "",
        "=" * 65,
        "FEATURE IMPORTANCE NOTES",
        "-" * 40,
        "• Danceability + energy are the strongest cluster separators.",
        "• Acousticness inversely correlates with energy.",
        "• Speechiness distinguishes vocal-heavy / rap clusters.",
        "• Tempo alone is a weak separator; combined features work better.",
        "",
        "BUSINESS RECOMMENDATIONS",
        "-" * 40,
        "• Use K-Means clusters directly as playlist buckets.",
        "• DBSCAN noise points = unique/experimental tracks — curate separately.",
        "• Filter by mood_label for mood-based recommendation engines.",
        "• Retrain monthly as new music is added to the catalogue.",
        "",
        "OUTPUT FILES",
        "-" * 40,
        "• outputs/final_clustered_songs.csv     — full dataset + labels",
        "• outputs/eda/                          — EDA plots",
        "• outputs/clustering/                   — elbow, silhouette, dendrogram",
        "• outputs/visualization/                — PCA, t-SNE, heatmap, radar",
        "=" * 65,
    ]

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  ✅ Report saved → {REPORT_PATH}")


def main():
    print("[INFO] Exporting final results …")
    df, X = load()
    df    = enrich(df)
    top   = top_songs_per_cluster(df)

    # ── Save final CSV ─────────────────────────────────────────────────────
    export_cols = [c for c in
        ["track_name", "artist_name", "cluster", "mood_label"] + FEATURE_COLS
        if c in df.columns]
    df[export_cols].to_csv(CSV_PATH, index=False)
    print(f"  ✅ CSV saved → {CSV_PATH}  ({len(df):,} rows)")

    # ── Write report ───────────────────────────────────────────────────────
    write_report(df, X, top)

    # ── Print top songs console ────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("TOP SONGS PER CLUSTER")
    print("=" * 55)
    for cid, tdf in top.items():
        print(f"\nCluster {cid} — {assign_mood(cid)}")
        print(tdf.to_string(index=False))

    print("\n✅ Export complete!")


if __name__ == "__main__":
    main()
