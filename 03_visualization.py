"""
03_visualization.py — Cluster Visualization & Profiling
=========================================================
Reads the clustered dataset, applies PCA / t-SNE for 2D projections,
and produces all interpretability plots.

Outputs → outputs/visualization/

Usage:
    python 03_visualization.py
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from utils import FEATURE_COLS, PALETTE, set_style, save_fig, cluster_profile, assign_mood

warnings.filterwarnings("ignore")
set_style()
OUTPUT_DIR = "./outputs/visualization"


# ── Load ───────────────────────────────────────────────────────────────────────

def load():
    df = pd.read_csv("./data/processed/df_clustered.csv")
    X  = np.load("./data/processed/X_scaled.npy")
    print(f"[INFO] Loaded {len(df)} songs, {df['cluster'].nunique()} K-Means clusters")
    return df, X


# ── PCA 2D ────────────────────────────────────────────────────────────────────

def pca_scatter(df: pd.DataFrame, X: np.ndarray):
    print("\n[VIZ] PCA 2D scatter …")
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)
    ev = pca.explained_variance_ratio_

    df_plot = pd.DataFrame({
        "PC1": coords[:, 0], "PC2": coords[:, 1],
        "cluster": df["cluster"].values
    })

    k = df["cluster"].nunique()
    fig, ax = plt.subplots(figsize=(12, 8))

    for cid in sorted(df_plot["cluster"].unique()):
        mask = df_plot["cluster"] == cid
        ax.scatter(
            df_plot.loc[mask, "PC1"], df_plot.loc[mask, "PC2"],
            c=PALETTE[cid % len(PALETTE)], s=18, alpha=0.55,
            label=f"Cluster {cid}", edgecolors="none"
        )

    ax.set_xlabel(f"PC1 ({ev[0]*100:.1f}% variance)", fontsize=11)
    ax.set_ylabel(f"PC2 ({ev[1]*100:.1f}% variance)", fontsize=11)
    ax.set_title("PCA 2D — K-Means Clusters", fontsize=14, fontweight="bold")
    ax.legend(title="Cluster", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=9)
    plt.tight_layout()
    save_fig(fig, os.path.join(OUTPUT_DIR, "01_pca_scatter.png"))

    return coords


def pca_variance(X: np.ndarray):
    """Explained variance bar chart."""
    pca = PCA(random_state=42).fit(X)
    ev  = pca.explained_variance_ratio_
    cum = np.cumsum(ev)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(range(1, len(ev)+1), ev*100, color="#3498DB", alpha=0.8, label="Individual")
    ax.plot(range(1, len(ev)+1), cum*100, "ro-", lw=2, ms=5, label="Cumulative")
    ax.axhline(80, color="gray", ls="--", lw=1, label="80% threshold")
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Explained Variance (%)")
    ax.set_title("PCA Explained Variance", fontsize=13, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    save_fig(fig, os.path.join(OUTPUT_DIR, "02_pca_variance.png"))


# ── t-SNE 2D ──────────────────────────────────────────────────────────────────

def tsne_scatter(df: pd.DataFrame, X: np.ndarray, sample_n: int = 3000):
    print("\n[VIZ] t-SNE 2D scatter (sampled) …")
    n = min(sample_n, len(X))
    idx = np.random.RandomState(42).choice(len(X), n, replace=False)
    X_s = X[idx]
    labels_s = df["cluster"].values[idx]

    tsne = TSNE(n_components=2, perplexity=40, random_state=42, max_iter=800)
    coords = tsne.fit_transform(X_s)

    fig, ax = plt.subplots(figsize=(12, 8))
    for cid in sorted(np.unique(labels_s)):
        mask = labels_s == cid
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            c=PALETTE[cid % len(PALETTE)], s=20, alpha=0.6,
            label=f"Cluster {cid}", edgecolors="none"
        )

    ax.set_xlabel("t-SNE Dim 1")
    ax.set_ylabel("t-SNE Dim 2")
    ax.set_title(f"t-SNE 2D — K-Means Clusters  (n={n})", fontsize=14, fontweight="bold")
    ax.legend(title="Cluster", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=9)
    plt.tight_layout()
    save_fig(fig, os.path.join(OUTPUT_DIR, "03_tsne_scatter.png"))


# ── Cluster profiling ─────────────────────────────────────────────────────────

def plot_feature_means(df: pd.DataFrame):
    """Bar charts of mean feature values per cluster."""
    print("\n[VIZ] Feature mean per cluster …")
    profile = cluster_profile(df)
    k = len(profile)

    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    fig.suptitle("Mean Feature Value per Cluster", fontsize=15, fontweight="bold", y=1.01)

    for ax, feat in zip(axes.flatten(), FEATURE_COLS):
        vals = profile[feat]
        colors = [PALETTE[i % len(PALETTE)] for i in range(k)]
        ax.bar(vals.index.astype(str), vals.values, color=colors, edgecolor="white")
        ax.set_title(feat, fontsize=10, fontweight="bold")
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Mean Value")

    plt.tight_layout()
    save_fig(fig, os.path.join(OUTPUT_DIR, "04_feature_means_per_cluster.png"))


def plot_heatmap(df: pd.DataFrame):
    """Heatmap of normalised mean features per cluster."""
    print("\n[VIZ] Cluster feature heatmap …")
    profile = cluster_profile(df)
    # Normalise each feature to [0,1] for comparability
    normed = (profile - profile.min()) / (profile.max() - profile.min() + 1e-9)

    fig, ax = plt.subplots(figsize=(13, max(4, len(profile) * 0.7)))
    sns.heatmap(
        normed, annot=True, fmt=".2f", cmap="YlOrRd",
        linewidths=0.5, ax=ax, annot_kws={"size": 9},
        cbar_kws={"label": "Normalised Mean Value"}
    )
    ax.set_title("Cluster Feature Heatmap (Normalised)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Cluster")
    ax.set_xlabel("Feature")
    plt.tight_layout()
    save_fig(fig, os.path.join(OUTPUT_DIR, "05_cluster_heatmap.png"))


def plot_radar(df: pd.DataFrame):
    """Radar / spider chart per cluster."""
    print("\n[VIZ] Radar chart …")
    profile = cluster_profile(df)
    normed  = (profile - profile.min()) / (profile.max() - profile.min() + 1e-9)

    features = list(normed.columns)
    N = len(features)
    angles = [n / float(N) * 2 * 3.14159 for n in range(N)]
    angles += angles[:1]

    k = len(normed)
    cols = 3
    rows = (k + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 4),
                              subplot_kw=dict(polar=True))
    axes = np.array(axes).flatten()

    for i, (cid, row) in enumerate(normed.iterrows()):
        vals = row.tolist() + row.tolist()[:1]
        ax   = axes[i]
        color = PALETTE[int(cid) % len(PALETTE)]
        ax.plot(angles, vals, "o-", lw=2, color=color)
        ax.fill(angles, vals, alpha=0.25, color=color)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(features, size=7)
        ax.set_yticks([0.25, 0.5, 0.75])
        ax.set_yticklabels(["0.25", "0.5", "0.75"], size=6)
        ax.set_title(f"Cluster {cid}\n{assign_mood(int(cid))}",
                     size=10, fontweight="bold", pad=12)

    # Hide unused subplots
    for j in range(k, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Cluster Audio Profiles (Radar)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig(fig, os.path.join(OUTPUT_DIR, "06_radar_chart.png"))


def plot_distribution_by_cluster(df: pd.DataFrame):
    """Violin plots of key features split by cluster."""
    print("\n[VIZ] Violin plots …")
    key_feats = ["danceability", "energy", "valence", "tempo", "acousticness"]
    fig, axes = plt.subplots(1, len(key_feats), figsize=(20, 6))
    fig.suptitle("Feature Distribution by Cluster", fontsize=14, fontweight="bold")

    palette = {str(c): PALETTE[int(c) % len(PALETTE)] for c in df["cluster"].unique()}
    df = df.copy()
    df["cluster"] = df["cluster"].astype(str)

    for ax, feat in zip(axes, key_feats):
        sns.violinplot(data=df, x="cluster", y=feat, ax=ax,
                       palette=palette, inner="quartile", linewidth=0.8)
        ax.set_title(feat, fontweight="bold")
        ax.set_xlabel("Cluster")

    plt.tight_layout()
    save_fig(fig, os.path.join(OUTPUT_DIR, "07_violin_plots.png"))


# ── Cluster summary table ──────────────────────────────────────────────────────

def print_cluster_summary(df: pd.DataFrame):
    print("\n" + "="*60)
    print("CLUSTER SUMMARY")
    print("="*60)
    profile = cluster_profile(df)

    for cid, row in profile.iterrows():
        mood  = assign_mood(int(cid))
        count = (df["cluster"] == cid).sum()
        top_dance = row["danceability"]
        top_energy = row["energy"]
        top_valence = row["valence"]
        print(f"\n  Cluster {cid} — {mood}  ({count} songs)")
        print(f"    Danceability : {top_dance:.3f}")
        print(f"    Energy       : {top_energy:.3f}")
        print(f"    Valence      : {top_valence:.3f}")
        print(f"    Tempo        : {row['tempo']:.1f} BPM")
        print(f"    Acousticness : {row['acousticness']:.3f}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df, X = load()

    pca_scatter(df, X)
    pca_variance(X)
    tsne_scatter(df, X)
    plot_feature_means(df)
    plot_heatmap(df)
    plot_radar(df)
    plot_distribution_by_cluster(df)
    print_cluster_summary(df)

    print("\n✅ All visualizations saved to outputs/visualization/")


if __name__ == "__main__":
    main()
