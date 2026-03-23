"""
01_eda.py — Data Exploration & Preprocessing
=============================================
Loads the Amazon Music dataset, performs EDA, handles missing values,
normalises features, and saves the cleaned data for clustering.

Usage:
    python 01_eda.py --data_path ./data/single_genre_artists.csv
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import StandardScaler

from utils import FEATURE_COLS, DROP_COLS, set_style, save_fig

set_style()
OUTPUT_DIR = "./outputs/eda"


# ── Load ───────────────────────────────────────────────────────────────────────

def load_data(path: str) -> pd.DataFrame:
    print(f"\n[INFO] Loading dataset from: {path}")
    df = pd.read_csv(path)
    print(f"  Shape      : {df.shape}")
    print(f"  Columns    : {list(df.columns)}")
    return df


# ── Explore ────────────────────────────────────────────────────────────────────

def explore(df: pd.DataFrame):
    print("\n[INFO] Basic info:")
    print(df.dtypes.to_string())

    print("\n[INFO] Missing values:")
    missing = df.isnull().sum()
    print(missing[missing > 0].to_string() if missing.any() else "  None found ✅")

    print("\n[INFO] Duplicates:", df.duplicated().sum())
    print("\n[INFO] Summary statistics:")
    print(df[FEATURE_COLS].describe().round(3).to_string())


# ── Visualise distributions ────────────────────────────────────────────────────

def plot_distributions(df: pd.DataFrame):
    """Histograms for all feature columns."""
    fig, axes = plt.subplots(2, 5, figsize=(18, 7))
    fig.suptitle("Feature Distributions (Raw)", fontsize=16, fontweight="bold", y=1.01)

    for ax, col in zip(axes.flatten(), FEATURE_COLS):
        ax.hist(df[col].dropna(), bins=40, color="#3498DB", alpha=0.8, edgecolor="white")
        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.set_xlabel("")

    plt.tight_layout()
    save_fig(fig, os.path.join(OUTPUT_DIR, "01_feature_distributions.png"))


def plot_correlation(df: pd.DataFrame):
    """Correlation heatmap of features."""
    corr = df[FEATURE_COLS].corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
        center=0, linewidths=0.5, ax=ax,
        annot_kws={"size": 8}, vmin=-1, vmax=1,
    )
    ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold", pad=12)
    plt.tight_layout()
    save_fig(fig, os.path.join(OUTPUT_DIR, "02_correlation_heatmap.png"))


def plot_boxplots(df: pd.DataFrame):
    """Boxplots before and after scaling."""
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))

    df[FEATURE_COLS].plot.box(ax=axes[0], patch_artist=True,
                               boxprops=dict(facecolor="#3498DB", alpha=0.6))
    axes[0].set_title("Before Scaling", fontsize=13, fontweight="bold")
    axes[0].tick_params(axis="x", rotation=45)

    scaler = StandardScaler()
    scaled = pd.DataFrame(scaler.fit_transform(df[FEATURE_COLS]), columns=FEATURE_COLS)
    scaled.plot.box(ax=axes[1], patch_artist=True,
                    boxprops=dict(facecolor="#2ECC71", alpha=0.6))
    axes[1].set_title("After Standard Scaling", fontsize=13, fontweight="bold")
    axes[1].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    save_fig(fig, os.path.join(OUTPUT_DIR, "03_boxplots_scaling.png"))


# ── Preprocess ─────────────────────────────────────────────────────────────────

def preprocess(df: pd.DataFrame) -> tuple:
    """Clean, drop, scale. Returns (df_clean, X_scaled, scaler)."""
    print("\n[INFO] Preprocessing …")

    # Drop identifier columns (keep only what exists)
    cols_to_drop = [c for c in DROP_COLS if c in df.columns]
    df_clean = df.drop(columns=cols_to_drop).copy()

    # Drop rows with missing feature values
    before = len(df_clean)
    df_clean.dropna(subset=FEATURE_COLS, inplace=True)
    df_clean.drop_duplicates(inplace=True)
    print(f"  Rows removed (null/dup): {before - len(df_clean)}")
    print(f"  Rows remaining         : {len(df_clean)}")

    # Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_clean[FEATURE_COLS])
    print("  Scaling: StandardScaler ✅")

    return df_clean, X_scaled, scaler


# ── Main ───────────────────────────────────────────────────────────────────────

def main(data_path: str):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = load_data(data_path)
    explore(df)

    print("\n[INFO] Generating EDA plots …")
    plot_distributions(df)
    plot_correlation(df)
    plot_boxplots(df)

    df_clean, X_scaled, _ = preprocess(df)

    # Save processed data for downstream scripts
    os.makedirs("./data/processed", exist_ok=True)
    df_clean.to_csv("./data/processed/df_clean.csv", index=False)
    np.save("./data/processed/X_scaled.npy", X_scaled)
    print("\n[INFO] Saved cleaned data → ./data/processed/")
    print("✅ EDA complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="./data/single_genre_artists.csv")
    args = parser.parse_args()
    main(args.data_path)
