"""
02_clustering.py — Clustering Pipeline
=======================================
Applies K-Means (primary), DBSCAN (outlier detection), and Hierarchical
Clustering (dendrogram) to the scaled music feature matrix.

Saves:
  - outputs/clustering/ — plots (elbow, silhouette, dendrogram)
  - data/processed/df_clustered.csv — dataset with cluster labels

Usage:
    python 02_clustering.py
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns

from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, silhouette_samples, davies_bouldin_score
from sklearn.neighbors import NearestNeighbors
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform

from utils import FEATURE_COLS, PALETTE, set_style, save_fig, cluster_profile

warnings.filterwarnings("ignore")
set_style()
OUTPUT_DIR = "./outputs/clustering"
RANDOM_STATE = 42


# ── Load processed data ────────────────────────────────────────────────────────

def load_processed():
    df = pd.read_csv("./data/processed/df_clean.csv")
    X = np.load("./data/processed/X_scaled.npy")
    print(f"[INFO] Loaded: {df.shape[0]} songs, {X.shape[1]} features")
    return df, X


# ══════════════════════════════════════════════════════════════════════════════
# K-MEANS
# ══════════════════════════════════════════════════════════════════════════════

def elbow_method(X: np.ndarray, k_range=range(2, 12)) -> int:
    """Plot SSE vs k and return the elbow k."""
    print("\n[K-Means] Running elbow method …")
    inertias, sil_scores = [], []

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X, labels))
        print(f"  k={k}  inertia={km.inertia_:.1f}  silhouette={sil_scores[-1]:.4f}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("K-Means: Optimal k Selection", fontsize=15, fontweight="bold")

    ax1.plot(k_range, inertias, "o-", color="#E74C3C", lw=2, ms=7)
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("Inertia (SSE)")
    ax1.set_title("Elbow Method")

    ax2.plot(k_range, sil_scores, "s-", color="#3498DB", lw=2, ms=7)
    ax2.set_xlabel("Number of Clusters (k)")
    ax2.set_ylabel("Silhouette Score")
    ax2.set_title("Silhouette Score vs k")

    # Highlight best k
    best_k = list(k_range)[np.argmax(sil_scores)]
    ax2.axvline(best_k, color="#2ECC71", ls="--", lw=1.5, label=f"Best k={best_k}")
    ax2.legend()

    plt.tight_layout()
    save_fig(fig, os.path.join(OUTPUT_DIR, "01_elbow_silhouette.png"))
    print(f"  ➡  Best k by silhouette: {best_k}")
    return best_k


def silhouette_plot(X: np.ndarray, labels: np.ndarray, k: int):
    """Silhouette plot showing per-sample cohesion."""
    fig, ax = plt.subplots(figsize=(10, 6))
    sil_vals = silhouette_samples(X, labels)
    y_lower = 10

    for i in range(k):
        cluster_vals = np.sort(sil_vals[labels == i])
        size = cluster_vals.shape[0]
        y_upper = y_lower + size
        color = cm.nipy_spectral(float(i) / k)
        ax.fill_betweenx(np.arange(y_lower, y_upper), 0, cluster_vals,
                         facecolor=color, edgecolor=color, alpha=0.7)
        ax.text(-0.05, y_lower + 0.5 * size, str(i), fontsize=9)
        y_lower = y_upper + 10

    avg = sil_vals.mean()
    ax.axvline(avg, color="red", ls="--", lw=1.5, label=f"Avg = {avg:.4f}")
    ax.set_xlabel("Silhouette Coefficient")
    ax.set_ylabel("Cluster")
    ax.set_title(f"Silhouette Plot  (k={k})", fontsize=13, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    save_fig(fig, os.path.join(OUTPUT_DIR, "02_silhouette_plot.png"))


def run_kmeans(X: np.ndarray, k: int) -> np.ndarray:
    print(f"\n[K-Means] Fitting with k={k} …")
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=15, max_iter=500)
    labels = km.fit_predict(X)

    sil  = silhouette_score(X, labels)
    db   = davies_bouldin_score(X, labels)
    print(f"  Silhouette Score    : {sil:.4f}")
    print(f"  Davies-Bouldin Index: {db:.4f}")
    print(f"  Inertia             : {km.inertia_:.2f}")

    silhouette_plot(X, labels, k)
    return labels


# ══════════════════════════════════════════════════════════════════════════════
# DBSCAN
# ══════════════════════════════════════════════════════════════════════════════

def tune_dbscan_eps(X: np.ndarray, min_samples: int = 5) -> float:
    """K-distance plot to select eps for DBSCAN (sampled for memory safety)."""
    print("\n[DBSCAN] K-distance plot for eps tuning …")
    # Sample up to 5000 rows to keep memory safe
    n = min(5000, len(X))
    idx = np.random.RandomState(RANDOM_STATE).choice(len(X), n, replace=False)
    X_s = X[idx]

    nbrs = NearestNeighbors(n_neighbors=min_samples).fit(X_s)
    distances, _ = nbrs.kneighbors(X_s)
    distances = np.sort(distances[:, -1])

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(distances, color="#9B59B6", lw=1.8)
    ax.set_xlabel("Points sorted by distance")
    ax.set_ylabel(f"{min_samples}-NN Distance")
    ax.set_title("DBSCAN: K-Distance Plot (eps selection)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    save_fig(fig, os.path.join(OUTPUT_DIR, "03_dbscan_kdistance.png"))

    # Heuristic: elbow ≈ 90th percentile
    eps = float(np.percentile(distances, 90))
    print(f"  Suggested eps (90th pct): {eps:.4f}")
    return eps


def run_dbscan(X: np.ndarray) -> np.ndarray:
    eps = tune_dbscan_eps(X)
    print(f"\n[DBSCAN] Fitting (eps={eps:.3f}, min_samples=5) …")
    db = DBSCAN(eps=eps, min_samples=5, n_jobs=-1)
    labels = db.fit_predict(X)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise    = (labels == -1).sum()
    print(f"  Clusters found : {n_clusters}")
    print(f"  Noise points   : {n_noise} ({n_noise/len(labels)*100:.1f}%)")
    if n_clusters > 1:
        core_mask = labels != -1
        sil = silhouette_score(X[core_mask], labels[core_mask])
        print(f"  Silhouette (core): {sil:.4f}")
    return labels


# ══════════════════════════════════════════════════════════════════════════════
# HIERARCHICAL
# ══════════════════════════════════════════════════════════════════════════════

def run_hierarchical(X: np.ndarray, k: int, sample_size: int = 300) -> np.ndarray:
    """
    Agglomerative clustering on a safe-sized sample + dendrogram.

    Ward linkage builds an O(n²) distance matrix, so we cap both the
    clustering and the dendrogram at `sample_size` rows to avoid
    MemoryError on large datasets. Labels for the full dataset are
    propagated from the nearest sample point.
    """
    # ── Safe sample ───────────────────────────────────────────────────────
    rng = np.random.RandomState(RANDOM_STATE)
    n   = min(sample_size, len(X))
    idx = rng.choice(len(X), n, replace=False)
    X_sample = X[idx]

    print(f"\n[Hierarchical] Fitting on sample (n={n}, k={k}) …")

    # ── Fit AgglomerativeClustering on sample ─────────────────────────────
    agg            = AgglomerativeClustering(n_clusters=k, linkage="ward")
    sample_labels  = agg.fit_predict(X_sample)

    # ── Propagate labels to full dataset via nearest neighbour ────────────
    from sklearn.neighbors import KNeighborsClassifier
    knn = KNeighborsClassifier(n_neighbors=1)
    knn.fit(X_sample, sample_labels)
    labels = knn.predict(X)

    sil = silhouette_score(X, labels)
    db  = davies_bouldin_score(X, labels)
    print(f"  Silhouette Score     : {sil:.4f}")
    print(f"  Davies-Bouldin Index : {db:.4f}")

    # ── Dendrogram on the same sample ─────────────────────────────────────
    print(f"  Building dendrogram on sample (n={n}) …")
    Z = linkage(X_sample, method="ward")

    fig, ax = plt.subplots(figsize=(16, 6))
    dendrogram(
        Z, ax=ax,
        truncate_mode="lastp", p=30,
        leaf_rotation=90, leaf_font_size=9,
        color_threshold=Z[-k, 2],
        above_threshold_color="#AAAAAA",
    )
    ax.set_title(f"Hierarchical Clustering Dendrogram  (sample n={n})",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Song index (or cluster size)")
    ax.set_ylabel("Ward Distance")
    plt.tight_layout()
    save_fig(fig, os.path.join(OUTPUT_DIR, "04_dendrogram.png"))

    return labels


# ══════════════════════════════════════════════════════════════════════════════
# Cluster size comparison
# ══════════════════════════════════════════════════════════════════════════════

def plot_cluster_sizes(km_labels, db_labels, hier_labels, k):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Cluster Size Comparison", fontsize=14, fontweight="bold")

    for ax, labels, title in zip(
        axes,
        [km_labels, db_labels, hier_labels],
        ["K-Means", "DBSCAN", "Hierarchical"]
    ):
        counts = pd.Series(labels).value_counts().sort_index()
        colors = [PALETTE[i % len(PALETTE)] for i in range(len(counts))]
        ax.bar(counts.index.astype(str), counts.values, color=colors, edgecolor="white")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Number of Songs")

    plt.tight_layout()
    save_fig(fig, os.path.join(OUTPUT_DIR, "05_cluster_sizes.png"))


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df, X = load_processed()

    # ── K-Means ───────────────────────────────────────────────────────────────
    best_k = elbow_method(X)
    km_labels = run_kmeans(X, best_k)

    # ── DBSCAN ────────────────────────────────────────────────────────────────
    db_labels = run_dbscan(X)

    # ── Hierarchical ──────────────────────────────────────────────────────────
    hier_labels = run_hierarchical(X, best_k)

    # ── Size comparison ───────────────────────────────────────────────────────
    plot_cluster_sizes(km_labels, db_labels, hier_labels, best_k)

    # ── Save final dataset with K-Means labels (primary) ─────────────────────
    df["cluster"]            = km_labels
    df["cluster_dbscan"]     = db_labels
    df["cluster_hier"]       = hier_labels

    out_path = "./data/processed/df_clustered.csv"
    df.to_csv(out_path, index=False)
    print(f"\n[INFO] Clustered dataset saved → {out_path}")
    print(f"[INFO] K-Means cluster distribution:")
    print(df["cluster"].value_counts().sort_index().to_string())
    print("\n✅ Clustering complete!")

    return best_k


if __name__ == "__main__":
    main()
