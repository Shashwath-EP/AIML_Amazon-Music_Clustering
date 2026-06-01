# 🎵 Amazon Music Clustering Dashboard

An interactive, premium unsupervised machine learning dashboard to segment and explore **95,837 Amazon Music tracks** based on their acoustic features. The application uses **K-Means**, **DBSCAN**, and **Hierarchical Clustering** to categorize tracks, profile genres automatically, generate playlist recommendations, and allow clustering of custom uploaded music datasets.

---

## 🖥️ App Dashboard Preview

![App Dashboard Screenshot](plots/main.png)

---

## 🌟 Key Features

1. **Model Selection**: Switch dynamically between **K-Means** (centroid partitioning), **DBSCAN** (density-based with outlier detection), and **Hierarchical Clustering** (Ward linkage agglomeration) in the sidebar.
2. **Interactive 2D PCA Cluster Map**: A high-fidelity interactive scatter plot showing the distribution and density of track groups projected onto the first two Principal Components.
3. **Cluster Profiling**: Dynamic radar charts illustrating the normalized audio signature (energy, acousticness, danceability, etc.) for each cluster.
4. **Playlist Recommendation Engine**: Generate a playlist of 10 acoustically similar tracks from the same cluster based on a reference song search query using Cosine Similarity over the 10-dimensional scaled feature space.
5. **Custom Track Clustering**: Upload custom track datasets in CSV format to immediately apply feature scaling, active model clustering predictions (using trained KNN out-of-sample models), and PCA projections.

---

## 📊 Analytics & Model Plots

### 1. Model Comparisons in PCA Space
DBSCAN, K-Means, and Hierarchical Clustering capture different properties of the dataset. Below is their mapping in the 2D PCA space:

![Clustering Comparison PCA](plots/clustering_comparison_pca.png)

### 2. K-Means Elbow & Silhouette Optimization
We ran K-Means across clusters $k \in [2, 8]$ and calculated the silhouette scores on a sample of 10,000 points to identify $k=5$ as the optimal number of segments:

![K-Means Optimization](plots/kmeans_optimization.png)

### 3. Hierarchical Dendrogram
Ward's linkage tree truncated to 30 nodes on a sample of 2,000 tracks to inspect cluster breaks:

![Hierarchical Dendrogram](plots/hierarchical_dendrogram.png)

### 4. Correlation Heatmap
A correlation matrix showing linear relations between audio traits (e.g. strong negative relationship between acousticness and energy):

![Feature Correlation](plots/feature_correlation.png)

---

## ⚙️ Project Structure

- `app.py`: Streamlit-based dark mode analytics dashboard.
- `build_clustering.py`: Script to train K-Means, DBSCAN, Hierarchical models, fit KNN predictors, auto-profile clusters, and output the model files.
- `create_notebook.py`: Script to dynamically generate the structured Jupyter Notebook.
- `Amazon_Music_Clustering.ipynb`: Fully executed Jupyter Notebook with step-by-step analytics, explanations, and outputs.
- `Dataset/`:
  - `single_genre_artists.csv`: Original dataset containing raw song traits.
  - `clustered_songs.csv`: Dataset updated with pre-computed cluster labels for all models.
- `plots/`: Generated charts, visualizations, and dashboard screenshots.
- `kmeans_model.pkl`, `dbscan_model.pkl`, `hierarchical_model.pkl`: Serialized model predictors.
- `scaler.pkl`: StandardScaler fitted model.
- `cluster_metadata.pkl`: Serialized dynamic cluster mapping names and profiles.
- `requirements.txt`: Python package dependencies.

---

## 🚀 Setup & Execution

### Prerequisites
Make sure Python 3.10+ is installed on your system.

### 1. Install Dependencies
Clone this repository, navigate to the folder, and run:
```bash
pip install -r requirements.txt
```

### 2. Train Models and Precompute Clusters (Optional)
If you wish to retrain the clustering algorithms:
```bash
python build_clustering.py
```

### 3. Start the Interactive Dashboard
To launch the dark mode Streamlit dashboard locally:
```bash
streamlit run app.py
```
The app will open automatically in your browser at `http://localhost:8501`.

### 4. Open the Jupyter Notebook
To explore the code step-by-step:
```bash
jupyter notebook Amazon_Music_Clustering.ipynb
```
