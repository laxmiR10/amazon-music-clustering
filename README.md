# 🎵 Amazon Music Clustering

Unsupervised ML to automatically group Amazon Music songs by audio characteristics — no genre labels needed.

---

## 📁 Project Structure

```
music_clustering/
├── 01_eda.py               # Data exploration, cleaning & normalisation
├── 02_clustering.py        # K-Means + DBSCAN + Hierarchical clustering
├── 03_visualization.py     # PCA, t-SNE, heatmap, radar, violin plots
├── 04_export.py            # Final CSV + summary report
├── app.py                  # Streamlit dashboard (6 pages)
├── utils.py                # Shared constants & helpers
├── requirements.txt        # Python dependencies
├── README.md               # This file
├── data/
│   ├── single_genre_artists.csv   ← Place your dataset here
│   └── processed/                 ← Auto-created by pipeline
└── outputs/
    ├── eda/                       ← EDA plots
    ├── clustering/                ← Elbow, silhouette, dendrogram
    ├── visualization/             ← PCA, t-SNE, heatmaps, radar
    ├── final_clustered_songs.csv  ← Final output
    └── cluster_summary_report.txt ← Text report
```

---

## 🚀 Quick Start

### 1. Set up environment

```bash
cd music_clustering
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Add the dataset

Place `single_genre_artists.csv` inside the `data/` folder.

### 3. Run the pipeline (in order)

```bash
# Step 1 — EDA & preprocessing
python 01_eda.py --data_path ./data/single_genre_artists.csv

# Step 2 — Clustering
python 02_clustering.py

# Step 3 — Visualizations
python 03_visualization.py

# Step 4 — Export final results
python 04_export.py
```

### 4. Launch the Streamlit app

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## 🧠 Clustering Approach

| Method | Role | Why |
|---|---|---|
| **K-Means** | Primary | Fast, interpretable, tunable with Elbow + Silhouette |
| **DBSCAN** | Outlier detection | Finds noise/experimental tracks |
| **Hierarchical** | Dendrogram | Visualises merge structure without fixed k |

### Audio Features Used
| Feature | Description |
|---|---|
| `danceability` | How suitable for dancing (0–1) |
| `energy` | Intensity and activity (0–1) |
| `loudness` | Overall loudness in dB |
| `speechiness` | Presence of spoken words (0–1) |
| `acousticness` | Acoustic vs. electronic (0–1) |
| `instrumentalness` | No vocals likelihood (0–1) |
| `liveness` | Presence of live audience (0–1) |
| `valence` | Musical positiveness (0–1) |
| `tempo` | Estimated BPM |
| `duration_ms` | Track duration in milliseconds |

---

## 📊 Evaluation Metrics

| Metric | Ideal |
|---|---|
| Silhouette Score | Closer to **1.0** is better |
| Davies-Bouldin Index | Closer to **0.0** is better |
| Inertia (K-Means) | Lower is better |

---

## 🖥️ Streamlit App Pages

| Page | Description |
|---|---|
| 📊 Overview | KPIs, cluster distribution donut, PCA scatter |
| 🗺️ Cluster Explorer | Deep-dive into any single cluster |
| 🎶 Song Browser | Search & filter songs by cluster/artist |
| 🔬 Feature Analysis | Heatmap, scatter explorer, 3D PCA |
| 🔍 Song Finder | Input custom audio features → find matching cluster + similar songs |
| ℹ️ About | Project info, tech stack, pipeline |

---

## 📦 Dependencies

`pandas` · `numpy` · `scikit-learn` · `matplotlib` · `seaborn` · `scipy` · `plotly` · `streamlit`
