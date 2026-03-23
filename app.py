"""
app.py — Amazon Music Clustering · Streamlit Dashboard
=======================================================
Run:
    streamlit run app.py

Expects pre-computed files:
    data/processed/df_clustered.csv
    data/processed/X_scaled.npy
    outputs/final_clustered_songs.csv  (optional)
"""

import os
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

from utils import FEATURE_COLS, PALETTE, cluster_profile, assign_mood, CLUSTER_MOODS

warnings.filterwarnings("ignore")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🎵 Music Clustering · Amazon",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
h1, h2, h3 { font-family: 'Space Mono', monospace; }

section[data-testid="stSidebar"] { background: #0d1117; }
section[data-testid="stSidebar"] * { color: #f0f0f0 !important; }

.metric-card {
    background: #161b22; border-left: 4px solid #3498DB;
    border-radius: 8px; padding: 16px 20px; color: #fff; margin-bottom: 10px;
}
.metric-card .label { font-size: 11px; text-transform: uppercase; letter-spacing: 1px; color: #aaa; }
.metric-card .value { font-size: 30px; font-weight: 700; font-family: 'Space Mono', monospace; }

.cluster-tag {
    display: inline-block; background: #21262d; border-radius: 20px;
    padding: 4px 14px; margin: 4px; font-size: 13px; color: #c9d1d9;
}
.stButton > button {
    background: #3498DB; color: white; border: none;
    border-radius: 6px; font-family: 'Space Mono', monospace;
    font-weight: 700; padding: 8px 22px;
}
.stButton > button:hover { background: #2980B9; color: white; }
</style>
""", unsafe_allow_html=True)

# ── Colour map ────────────────────────────────────────────────────────────────
def cluster_color(cid):
    return PALETTE[int(cid) % len(PALETTE)]

# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    clustered_path = "./data/processed/df_clustered.csv"
    scaled_path    = "./data/processed/X_scaled.npy"

    if os.path.exists(clustered_path) and os.path.exists(scaled_path):
        df = pd.read_csv(clustered_path)
        X  = np.load(scaled_path)
        df["mood_label"] = df["cluster"].apply(assign_mood)
        return df, X
    return None, None

@st.cache_data
def compute_pca(X):
    pca    = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)
    ev     = pca.explained_variance_ratio_
    return coords, ev

@st.cache_data
def compute_pca3d(X):
    pca    = PCA(n_components=3, random_state=42)
    coords = pca.fit_transform(X)
    return coords

df, X = load_data()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎵 Music Clustering")
    st.markdown("---")
    page = st.radio("Navigation", [
        "📊 Overview",
        "🗺️ Cluster Explorer",
        "🎶 Song Browser",
        "🔬 Feature Analysis",
        "🔍 Song Finder",
        "ℹ️ About",
    ])
    st.markdown("---")

    if df is not None:
        st.success(f"✅ {len(df):,} songs loaded")
        k = df["cluster"].nunique()
        st.info(f"🎯 {k} clusters found")
    else:
        st.warning("⚠️ No processed data found.\nRun the pipeline first:\n```\npython 01_eda.py\npython 02_clustering.py\n```")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if "📊 Overview" in page:
    st.title("📊 Amazon Music Clustering")
    st.caption("Unsupervised ML to group songs by audio characteristics")

    if df is None:
        st.error("No data found. Run the pipeline scripts first.")
        st.stop()

    k   = df["cluster"].nunique()
    sil = silhouette_score(X, df["cluster"].values)
    db  = davies_bouldin_score(X, df["cluster"].values)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Songs",       f"{len(df):,}")
    c2.metric("Clusters",          f"{k}")
    c3.metric("Silhouette Score",  f"{sil:.4f}")
    c4.metric("Davies-Bouldin",    f"{db:.4f}")

    st.markdown("---")

    # Cluster size donut chart
    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown("### Cluster Distribution")
        counts = df["cluster"].value_counts().sort_index()
        labels = [f"Cluster {i}" for i in counts.index]
        fig = go.Figure(go.Pie(
            labels=labels, values=counts.values,
            hole=0.45,
            marker=dict(colors=[cluster_color(i) for i in counts.index]),
            textinfo="label+percent"
        ))
        fig.update_layout(height=380, margin=dict(t=20, b=10, l=10, r=10),
                          paper_bgcolor="rgba(0,0,0,0)", font_color="#333")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("### Cluster Moods")
        for cid in sorted(df["cluster"].unique()):
            count = (df["cluster"] == cid).sum()
            mood  = assign_mood(int(cid))
            pct   = count / len(df) * 100
            st.markdown(f"""
            <div style='display:flex; align-items:center; margin-bottom:8px;'>
              <div style='width:14px; height:14px; border-radius:3px; background:{cluster_color(cid)}; margin-right:10px;'></div>
              <span style='font-weight:600; margin-right:8px;'>Cluster {cid}</span>
              <span style='color:#666; flex:1;'>{mood}</span>
              <span style='color:#999; font-size:12px;'>{count:,} ({pct:.1f}%)</span>
            </div>
            """, unsafe_allow_html=True)

    # PCA plot
    st.markdown("---")
    st.markdown("### 2D PCA — All Songs Coloured by Cluster")
    coords, ev = compute_pca(X)
    df_plot = pd.DataFrame({
        "PC1": coords[:, 0], "PC2": coords[:, 1],
        "Cluster": df["cluster"].astype(str),
        "Mood": df["mood_label"],
        "Energy": df["energy"],
        "Danceability": df["danceability"],
    })
    if "track_name" in df.columns:
        df_plot["Track"] = df["track_name"]
    if "artist_name" in df.columns:
        df_plot["Artist"] = df["artist_name"]

    fig = px.scatter(
        df_plot, x="PC1", y="PC2", color="Cluster",
        color_discrete_sequence=PALETTE,
        hover_data={col: True for col in ["Mood", "Energy", "Danceability",
                                           "Track" if "Track" in df_plot.columns else None,
                                           "Artist" if "Artist" in df_plot.columns else None]
                    if col is not None},
        labels={"PC1": f"PC1 ({ev[0]*100:.1f}% var)", "PC2": f"PC2 ({ev[1]*100:.1f}% var)"},
        opacity=0.55,
    )
    fig.update_traces(marker=dict(size=4))
    fig.update_layout(height=500, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="#F8F9FA", legend_title="Cluster")
    st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE — CLUSTER EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
elif "🗺️ Cluster Explorer" in page:
    st.title("🗺️ Cluster Explorer")

    if df is None:
        st.error("No data found."); st.stop()

    k = df["cluster"].nunique()
    selected = st.selectbox("Select a Cluster", [f"Cluster {i} — {assign_mood(i)}" for i in range(k)])
    cid = int(selected.split()[1])
    subset = df[df["cluster"] == cid]

    st.markdown(f"### {assign_mood(cid)}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Songs in Cluster", f"{len(subset):,}")
    c2.metric("Avg Energy",       f"{subset['energy'].mean():.3f}")
    c3.metric("Avg Danceability", f"{subset['danceability'].mean():.3f}")

    # Radar chart for this cluster
    profile = cluster_profile(df)
    normed  = (profile - profile.min()) / (profile.max() - profile.min() + 1e-9)
    row     = normed.loc[cid]

    fig = go.Figure(go.Scatterpolar(
        r=row.values.tolist() + [row.values[0]],
        theta=list(row.index) + [row.index[0]],
        fill="toself",
        fillcolor=cluster_color(cid),
        opacity=0.4,
        line=dict(color=cluster_color(cid), width=2),
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        height=400, paper_bgcolor="rgba(0,0,0,0)",
        title=f"Audio Profile — Cluster {cid}"
    )
    st.plotly_chart(fig, use_container_width=True)

    # Feature distributions
    st.markdown("### Feature Distributions")
    feat_choice = st.multiselect("Features to compare", FEATURE_COLS,
                                  default=["danceability", "energy", "valence", "tempo"])
    if feat_choice:
        fig = go.Figure()
        for feat in feat_choice:
            fig.add_trace(go.Histogram(
                x=subset[feat], name=feat, opacity=0.7, nbinsx=30
            ))
        fig.update_layout(barmode="overlay", height=400,
                          paper_bgcolor="rgba(0,0,0,0)",
                          title="Feature Distributions in this Cluster")
        st.plotly_chart(fig, use_container_width=True)

    # Top songs
    st.markdown("### Top Songs in this Cluster")
    subset_sorted = subset.sort_values(["danceability", "energy"], ascending=False)
    show_cols = [c for c in ["track_name", "artist_name"] + FEATURE_COLS if c in subset.columns]
    st.dataframe(subset_sorted[show_cols].head(20), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE — SONG BROWSER
# ══════════════════════════════════════════════════════════════════════════════
elif "🎶 Song Browser" in page:
    st.title("🎶 Song Browser")

    if df is None:
        st.error("No data found."); st.stop()

    col1, col2 = st.columns(2)
    with col1:
        cluster_filter = st.multiselect(
            "Filter by Cluster", options=sorted(df["cluster"].unique()),
            default=sorted(df["cluster"].unique()),
            format_func=lambda x: f"Cluster {x} — {assign_mood(x)}"
        )
    with col2:
        if "artist_name" in df.columns:
            search = st.text_input("Search artist or track name")
        else:
            search = ""

    filtered = df[df["cluster"].isin(cluster_filter)]
    if search:
        mask = (
            filtered.get("track_name",  pd.Series(dtype=str)).str.contains(search, case=False, na=False) |
            filtered.get("artist_name", pd.Series(dtype=str)).str.contains(search, case=False, na=False)
        )
        filtered = filtered[mask]

    st.caption(f"Showing {len(filtered):,} songs")
    show_cols = [c for c in ["track_name", "artist_name", "cluster", "mood_label"] + FEATURE_COLS
                 if c in filtered.columns]
    st.dataframe(filtered[show_cols].reset_index(drop=True), use_container_width=True, hide_index=True)

    csv = filtered[show_cols].to_csv(index=False).encode()
    st.download_button("⬇ Download Filtered CSV", csv, "filtered_songs.csv", "text/csv")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE — FEATURE ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
elif "🔬 Feature Analysis" in page:
    st.title("🔬 Feature Analysis")

    if df is None:
        st.error("No data found."); st.stop()

    # Heatmap
    st.markdown("### Cluster Feature Heatmap")
    profile = cluster_profile(df)
    normed  = (profile - profile.min()) / (profile.max() - profile.min() + 1e-9)

    fig = px.imshow(
        normed, text_auto=".2f", color_continuous_scale="RdBu_r",
        aspect="auto", zmin=0, zmax=1,
        labels=dict(x="Feature", y="Cluster", color="Normalised Value"),
    )
    fig.update_layout(height=400, paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)

    # Scatter any two features
    st.markdown("### Feature Scatter Explorer")
    col1, col2 = st.columns(2)
    with col1:
        fx = st.selectbox("X Axis", FEATURE_COLS, index=0)
    with col2:
        fy = st.selectbox("Y Axis", FEATURE_COLS, index=1)

    sample_n = min(5000, len(df))
    sample   = df.sample(sample_n, random_state=42)

    fig = px.scatter(
        sample, x=fx, y=fy,
        color=sample["cluster"].astype(str),
        color_discrete_sequence=PALETTE,
        opacity=0.55,
        hover_data={c: True for c in ["track_name", "artist_name"] if c in sample.columns},
    )
    fig.update_traces(marker=dict(size=5))
    fig.update_layout(height=450, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="#F8F9FA")
    st.plotly_chart(fig, use_container_width=True)

    # 3D PCA
    st.markdown("### 3D PCA Projection")
    coords3 = compute_pca3d(X)
    sample_idx = np.random.RandomState(42).choice(len(df), min(3000, len(df)), replace=False)
    df3 = pd.DataFrame({
        "PC1": coords3[sample_idx, 0],
        "PC2": coords3[sample_idx, 1],
        "PC3": coords3[sample_idx, 2],
        "Cluster": df["cluster"].values[sample_idx].astype(str),
    })
    fig = px.scatter_3d(df3, x="PC1", y="PC2", z="PC3", color="Cluster",
                         color_discrete_sequence=PALETTE, opacity=0.55,
                         size_max=4)
    fig.update_traces(marker=dict(size=2.5))
    fig.update_layout(height=550, paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE — SONG FINDER
# ══════════════════════════════════════════════════════════════════════════════
elif "🔍 Song Finder" in page:
    st.title("🔍 Song Finder")
    st.caption("Adjust audio features below to find the matching cluster and similar songs.")

    if df is None:
        st.error("No data found."); st.stop()

    col1, col2 = st.columns(2)
    with col1:
        dance = st.slider("Danceability",    0.0, 1.0, 0.7, 0.01)
        energy = st.slider("Energy",          0.0, 1.0, 0.8, 0.01)
        loudness = st.slider("Loudness (dB)", -60.0, 0.0, -5.0, 0.5)
        speech = st.slider("Speechiness",    0.0, 1.0, 0.05, 0.01)
        acoustic = st.slider("Acousticness", 0.0, 1.0, 0.1, 0.01)
    with col2:
        instrument = st.slider("Instrumentalness", 0.0, 1.0, 0.0, 0.01)
        liveness = st.slider("Liveness",           0.0, 1.0, 0.1, 0.01)
        valence = st.slider("Valence",             0.0, 1.0, 0.6, 0.01)
        tempo = st.slider("Tempo (BPM)",           60.0, 220.0, 120.0, 1.0)
        duration = st.slider("Duration (ms)",      60000, 600000, 210000, 1000)

    user_vec = np.array([[dance, energy, loudness, speech, acoustic,
                           instrument, liveness, valence, tempo, duration]])

    # Scale using dataset stats
    scaler = StandardScaler()
    scaler.fit(df[FEATURE_COLS].values)
    user_scaled = scaler.transform(user_vec)

    # Predict cluster using K-Means
    km = KMeans(n_clusters=df["cluster"].nunique(), random_state=42, n_init=10)
    km.fit(np.load("./data/processed/X_scaled.npy"))
    pred_cluster = int(km.predict(user_scaled)[0])

    st.markdown("---")
    st.markdown(f"### 🎯 Predicted Cluster: **{pred_cluster} — {assign_mood(pred_cluster)}**")

    # Find nearest songs by Euclidean distance
    dists = np.linalg.norm(
        np.load("./data/processed/X_scaled.npy") - user_scaled, axis=1
    )
    nearest_idx = np.argsort(dists)[:10]
    similar = df.iloc[nearest_idx]

    st.markdown("### 🎵 Most Similar Songs")
    show_cols = [c for c in ["track_name", "artist_name", "cluster", "mood_label"] + FEATURE_COLS
                 if c in similar.columns]
    st.dataframe(similar[show_cols].reset_index(drop=True), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE — ABOUT
# ══════════════════════════════════════════════════════════════════════════════
elif "ℹ️ About" in page:
    st.title("ℹ️ About This Project")
    st.markdown("""
    ## Amazon Music Clustering

    An **unsupervised machine learning** project that groups Amazon Music songs
    by audio characteristics — no genre labels needed.

    ### Clustering Methods
    | Method | Purpose |
    |---|---|
    | **K-Means** | Primary clustering — fast, interpretable |
    | **DBSCAN** | Outlier / noise detection |
    | **Hierarchical** | Dendrogram for visualising merge structure |

    ### Audio Features Used
    `danceability` · `energy` · `loudness` · `speechiness` · `acousticness`
    · `instrumentalness` · `liveness` · `valence` · `tempo` · `duration_ms`

    ### Evaluation Metrics
    | Metric | What it measures |
    |---|---|
    | Silhouette Score | Cohesion vs. separation (higher = better) |
    | Davies-Bouldin Index | Cluster compactness (lower = better) |
    | Inertia | Within-cluster variance (lower = better) |

    ### Tech Stack
    `Python` · `scikit-learn` · `Pandas` · `NumPy` · `Plotly` · `Streamlit` · `Matplotlib` · `Seaborn`

    ### Pipeline
    ```
    01_eda.py         → EDA, cleaning, normalisation
    02_clustering.py  → K-Means + DBSCAN + Hierarchical
    03_visualization.py → PCA, t-SNE, heatmaps, radar
    04_export.py      → Final CSV + summary report
    app.py            → This Streamlit dashboard
    ```
    """)
