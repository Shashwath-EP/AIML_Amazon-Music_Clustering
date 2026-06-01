# Final Report: Amazon Music Clustering Project
**Domain**: Music Analytics / Unsupervised Machine Learning
**Date**: June 1, 2026

---

## 1. Executive Summary
This project applies unsupervised machine learning to partition 95,837 Amazon Music tracks into 5 distinct musical clusters based on their audio features. By identifying latent acoustic patterns—including energy, danceability, acousticness, and instrumentalness—we have designed a model that automates playlist generation and music discovery without requiring manual, labor-intensive genre classification.

---

## 2. Business Use Cases
- **Personalized Playlist Curation**: Automatically compile cohesive sounding playlists by grouping tracks with similar acoustic profiles.
- **Improved Song Discovery**: Recommend new tracks that match a user's acoustic preferences by searching within the same cluster.
- **Market Segmentation**: Analyze listener listening habits across different clusters to improve advertisements, targeted promotions, and dashboard homepages.

---

## 3. Methodology & Preprocessing
1. **Exploratory Data Analysis (EDA)**: Analyzed shape, data types, nulls, and duplicate values. The dataset was clean with no null values in core features.
2. **Feature Selection**: Selected 10 numeric audio characteristics:
   - `danceability`, `energy`, `loudness`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`, `duration_ms`.
3. **Data Scaling**: Since clustering metrics are distance-based, all selected audio features were normalized using **StandardScaler** to prevent scale bias (e.g. from `duration_ms` or `tempo`).
4. **Dimensionality Reduction**: Utilized **Principal Component Analysis (PCA)** to reduce the 10D feature space to 2D/3D for visualization. The first 3 principal components explain **57.45%** of the total feature variance.

---

## 4. Modeling & Clustering Results
Three unsupervised models were trained and evaluated:

### A. K-Means Clustering (Selected Model)
- Tested numbers of clusters $k$ from 2 to 8.
- Analyzed the **Elbow Curve** (Inertia/SSE) and **Silhouette Scores** (on a representative sample of 10,000 songs).
- **Optimal Cluster Count**: $k=5$ was selected as the optimal choice. It provided the most balanced and distinct music categories while maintaining excellent silhouette score behavior and manageable cluster sizes.

### B. DBSCAN Clustering
- Plotted the 19-NN K-Distance graph to determine the optimal epsilon ($\epsilon \approx 2.0$).
- Trained DBSCAN on the data. It successfully clustered the majority of tracks while classifying **1.9%** of the samples as noise. This is useful for flagging experimental, outlier music files.

### C. Hierarchical Agglomerative Clustering
- Applied Ward's linkage on a representative sample of 2,000 tracks (due to $O(N^2)$ memory constraints of the full 95k dataset).
- Generated a **Dendrogram** illustrating the hierarchical merge levels, confirming the presence of 4 to 5 major branch breaks.

---

## 5. Cluster Profiles & Interpretations

Based on the average feature values of each cluster, the 5 clusters are defined as:

| Cluster ID | Profile Name | Key Acoustic Characteristics | Potential Genres / Moods |
| :--- | :--- | :--- | :--- |
| **Cluster 0** | **Dance & Pop Energy** | High danceability, high valence, moderate-high energy and tempo. | Pop, Hip-Hop, R&B, Funk |
| **Cluster 1** | **Ambient & Instrumental** | High instrumentalness, high acousticness, low energy/loudness. | Classical, Ambient, Lo-Fi, Film Scores |
| **Cluster 2** | **Vocal Focus & Live Beats** | High speechiness, high liveness, shorter track duration. | Rap, Podcasts, Live Concert Cuts |
| **Cluster 3** | **Acoustic & Melodic Chill** | High acousticness, low energy, slow tempo. | Folk, Indie Acoustic, Blues, Jazz |
| **Cluster 4** | **Rock & Heavy Beats** | Extreme energy, high loudness, fast tempo, low acousticness. | Rock, Metal, EDM, Punk |

---

## 6. Visual Insights & Plots
All plots have been generated and saved to the `plots/` directory:
- **`plots/kmeans_optimization.png`**: Elbow curve showing Within-Cluster Sum of Squares and Silhouette Score values.
- **`plots/kmeans_pca_scatter.png`**: Visual distribution of the 5 clusters in 2D space.
- **`plots/hierarchical_dendrogram.png`**: Ward's hierarchical tree diagram.
- **`plots/dbscan_kdistance.png`**: Elbow check for DBSCAN parameters.
- **`plots/feature_correlation.png`**: Inter-feature correlation heatmap.

---

## 7. Technical Recommendations
1. **Scale-up Recommendations**: Implement a cosine-similarity search query over the scaled 10-dimensional space for instant personalized recommendation retrieval within the selected cluster.
2. **Streamlit App deployment**: Launch the interactive Streamlit app using:
   ```bash
   streamlit run app.py
   ```
   This app features PCA scatter map browsing, radar profile visualizations, and a search-based playlist generator.
