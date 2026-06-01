import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.neighbors import NearestNeighbors, KNeighborsClassifier
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score
import scipy.cluster.hierarchy as sch
from scipy.cluster.hierarchy import dendrogram, linkage
import pickle

def profile_clusters(df, cluster_col, audio_features):
    cluster_means = df.groupby(cluster_col)[audio_features].mean()
    cluster_profiles = {}
    for c in cluster_means.index:
        if c == -1:
            cluster_profiles[-1] = "Outliers & Experimental Noise"
            continue
        means = cluster_means.loc[c]
        desc_traits = []
        if means['acousticness'] > 0.6:
            desc_traits.append("Acoustic")
        elif means['acousticness'] < 0.15:
            desc_traits.append("Electronic/Synthetic")
            
        if means['energy'] > 0.7:
            desc_traits.append("High-Energy")
        elif means['energy'] < 0.35:
            desc_traits.append("Low-Energy/Chill")
            
        if means['danceability'] > 0.65:
            desc_traits.append("Danceable")
        elif means['danceability'] < 0.45:
            desc_traits.append("Slow/Classical-style")
            
        if means['instrumentalness'] > 0.4:
            desc_traits.append("Instrumental")
            
        if means['speechiness'] > 0.15:
            desc_traits.append("Wordy/Vocal-focused")
            
        if means['liveness'] > 0.25:
            desc_traits.append("Live Recording")
            
        profile_name = " / ".join(desc_traits) if desc_traits else f"Balanced Mix (Cluster {c})"
        cluster_profiles[c] = profile_name
    return cluster_profiles

def main():
    print("Step 1: Loading Dataset...")
    csv_path = "Dataset/single_genre_artists.csv"
    if not os.path.exists(csv_path):
        print(f"Error: Dataset not found at {csv_path}")
        return
        
    df = pd.read_csv(csv_path)
    print(f"Dataset Shape: {df.shape}")
    
    # 2. EDA and Cleaning
    print("\nStep 2: Performing Data Cleaning and EDA...")
    print("Checking for missing values:")
    missing_vals = df.isnull().sum()
    print(missing_vals[missing_vals > 0])
    
    # Drop rows with critical null values in audio features if any
    audio_features = [
        'danceability', 'energy', 'loudness', 'speechiness', 
        'acousticness', 'instrumentalness', 'liveness', 'valence', 
        'tempo', 'duration_ms'
    ]
    
    df = df.dropna(subset=audio_features)
    print(f"Shape after dropping nulls in audio features: {df.shape}")
    
    # Drop duplicates
    initial_len = len(df)
    df = df.drop_duplicates(subset=['id_songs'])
    print(f"Dropped {initial_len - len(df)} duplicate songs based on id_songs. New Shape: {df.shape}")
    
    # Create directory for saving plots
    os.makedirs("plots", exist_ok=True)
    
    # 3. Scaling features
    print("\nStep 3: Scaling Audio Features...")
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(df[audio_features])
    scaled_df = pd.DataFrame(scaled_features, columns=audio_features)
    
    # Save Scaler
    with open("scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    print("Saved scaler.pkl")
    
    # Sample for silhouette computation (to avoid O(N^2) memory/time issues on 95k rows)
    sample_size = min(10000, len(df))
    np.random.seed(42)
    sample_indices = np.random.choice(len(df), sample_size, replace=False)
    scaled_features_sample = scaled_features[sample_indices]
    
    # 4. K-Means Clustering Optimization (Elbow Method & Silhouette)
    print("\nStep 4: K-Means Clustering Optimization...")
    k_range = range(2, 9)
    inertias = []
    silhouette_scores = []
    davies_bouldin_scores = []
    
    for k in k_range:
        print(f"Running K-Means for k={k}...")
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(scaled_features)
        inertias.append(kmeans.inertia_)
        
        # Calculate scores on sample
        sample_labels = kmeans.predict(scaled_features_sample)
        sil = silhouette_score(scaled_features_sample, sample_labels)
        db = davies_bouldin_score(scaled_features_sample, sample_labels)
        silhouette_scores.append(sil)
        davies_bouldin_scores.append(db)
        
    # Plot Elbow & Silhouette
    fig, ax1 = plt.subplots(figsize=(10, 5))
    
    color = 'tab:red'
    ax1.set_xlabel('Number of Clusters (k)')
    ax1.set_ylabel('Inertia (SSE)', color=color)
    ax1.plot(k_range, inertias, 'o-', color=color)
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True)
    
    ax2 = ax1.twinx()
    color = 'tab:blue'
    ax2.set_ylabel('Silhouette Score', color=color)
    ax2.plot(k_range, silhouette_scores, 's--', color=color)
    ax2.tick_params(axis='y', labelcolor=color)
    
    plt.title('Elbow Method and Silhouette Scores for K-Means')
    fig.tight_layout()
    plt.savefig("plots/kmeans_optimization.png", dpi=150)
    plt.close()
    print("Saved plots/kmeans_optimization.png")
    
    # Choose optimal k
    optimal_k = 5
    best_idx = np.argmax(silhouette_scores)
    suggested_k = k_range[best_idx]
    print(f"Suggested k based on Silhouette score: {suggested_k}")
    print(f"Using K = {optimal_k} for final model clustering.")
    
    # 5. Fit Final K-Means Model
    print(f"\nStep 5: Fitting K-Means with k={optimal_k}...")
    kmeans_final = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    df['cluster_kmeans'] = kmeans_final.fit_predict(scaled_features)
    
    # Save K-Means Model
    with open("kmeans_model.pkl", "wb") as f:
        pickle.dump(kmeans_final, f)
    print("Saved kmeans_model.pkl")
    
    # 6. DBSCAN (on full dataset and train KNN predictor)
    print("\nStep 6: Running DBSCAN and training KNN predictor...")
    # Finding optimal eps using k-distance plot (k = 2*dimensions - 1 = 19)
    neighbors = NearestNeighbors(n_neighbors=19)
    neighbors_fit = neighbors.fit(scaled_features_sample)
    distances, indices = neighbors_fit.kneighbors(scaled_features_sample)
    distances = np.sort(distances[:, 18], axis=0)
    
    plt.figure(figsize=(8, 5))
    plt.plot(distances)
    plt.title('DBSCAN K-Distance Graph (to find Elbow for eps)')
    plt.xlabel('Points sorted by distance')
    plt.ylabel('19-NN Distance')
    plt.grid(True)
    plt.savefig("plots/dbscan_kdistance.png", dpi=150)
    plt.close()
    print("Saved plots/dbscan_kdistance.png")
    
    # Run DBSCAN on full dataset
    dbscan = DBSCAN(eps=2.0, min_samples=15)
    dbscan_labels = dbscan.fit_predict(scaled_features)
    df['cluster_dbscan'] = dbscan_labels
    n_clusters_db = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
    n_noise_db = list(dbscan_labels).count(-1)
    print(f"DBSCAN Results -> Estimated Clusters: {n_clusters_db}, Noise points: {n_noise_db} ({100*n_noise_db/len(dbscan_labels):.2f}%)")
    
    # Train 1-NN classifier to predict DBSCAN cluster labels for new custom tracks
    dbscan_knn = KNeighborsClassifier(n_neighbors=1)
    dbscan_knn.fit(scaled_features, dbscan_labels)
    with open("dbscan_model.pkl", "wb") as f:
        pickle.dump(dbscan_knn, f)
    print("Saved dbscan_model.pkl (DBSCAN 1-NN Predictor)")
    
    # 7. Hierarchical Clustering (on sample of 10,000 and predict using KNN)
    print("\nStep 7: Running Hierarchical Clustering and training KNN predictor...")
    h_sample_size = 10000
    h_indices = np.random.choice(len(df), h_sample_size, replace=False)
    h_scaled_features = scaled_features[h_indices]
    
    # Generate dendrogram on a smaller subset of 2000 points for visualization
    plt.figure(figsize=(12, 6))
    dendrogram_data = linkage(h_scaled_features[:2000], method='ward')
    dendrogram(dendrogram_data, truncate_mode='lastp', p=30, leaf_rotation=90, leaf_font_size=8, show_contracted=True)
    plt.title('Hierarchical Clustering Dendrogram (Truncated to 30 groups, Ward Linkage)')
    plt.xlabel('Sample Index or Cluster Size')
    plt.ylabel('Ward Distance')
    plt.savefig("plots/hierarchical_dendrogram.png", dpi=150)
    plt.close()
    print("Saved plots/hierarchical_dendrogram.png")
    
    # Run Agglomerative Clustering on the 10,000 sample
    agg = AgglomerativeClustering(n_clusters=5, linkage='ward')
    agg_sample_labels = agg.fit_predict(h_scaled_features)
    
    # Train 1-NN classifier on this sample to assign labels to the rest of the dataset and custom tracks
    agg_knn = KNeighborsClassifier(n_neighbors=1)
    agg_knn.fit(h_scaled_features, agg_sample_labels)
    
    # Predict labels for the entire dataset
    df['cluster_hierarchical'] = agg_knn.predict(scaled_features)
    print("Hierarchical Agglomerative cluster distribution on full dataset:")
    print(df['cluster_hierarchical'].value_counts())
    
    with open("hierarchical_model.pkl", "wb") as f:
        pickle.dump(agg_knn, f)
    print("Saved hierarchical_model.pkl (Hierarchical 1-NN Predictor)")
    
    # 8. Dimensionality Reduction (PCA)
    print("\nStep 8: Performing Dimensionality Reduction (PCA)...")
    pca = PCA(n_components=3, random_state=42)
    pca_coords = pca.fit_transform(scaled_features)
    df['pca_1'] = pca_coords[:, 0]
    df['pca_2'] = pca_coords[:, 1]
    df['pca_3'] = pca_coords[:, 2]
    
    # Save PCA model
    with open("pca_model.pkl", "wb") as f:
        pickle.dump(pca, f)
    print("Saved pca_model.pkl")
    
    # Print Explained Variance
    print(f"PCA Explained Variance Ratio: {pca.explained_variance_ratio_}")
    print(f"Total Explained Variance (3 Components): {sum(pca.explained_variance_ratio_)*100:.2f}%")
    
    # Plot K-Means 2D PCA Scatter for validation
    plt.figure(figsize=(10, 8))
    sns.scatterplot(
        x='pca_1', y='pca_2',
        hue='cluster_kmeans',
        palette='viridis',
        data=df.sample(min(15000, len(df)), random_state=42),
        alpha=0.6,
        edgecolor=None
    )
    plt.title('K-Means Cluster Visualization (2D PCA)')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.savefig("plots/kmeans_pca_scatter.png", dpi=150)
    plt.close()
    print("Saved plots/kmeans_pca_scatter.png")
    
    # 9. Interpret and Profile Clusters
    print("\nStep 9: Profiling and Characterizing Clusters...")
    kmeans_profiles = profile_clusters(df, 'cluster_kmeans', audio_features)
    dbscan_profiles = profile_clusters(df, 'cluster_dbscan', audio_features)
    hierarchical_profiles = profile_clusters(df, 'cluster_hierarchical', audio_features)
    
    # Assign names back to DF for backward-compatibility / quick views
    df['cluster'] = df['cluster_kmeans']
    df['cluster_profile'] = df['cluster_kmeans'].map(kmeans_profiles)
    
    # Save dataset
    print("\nStep 10: Exporting Clustered Dataset...")
    output_csv = "Dataset/clustered_songs.csv"
    df.to_csv(output_csv, index=False)
    print(f"Successfully exported clustered dataset to {output_csv}")
    
    # 11. Create a metadata JSON or config to help Streamlit load cluster names
    cluster_meta = {
        "features": audio_features,
        "kmeans": {
            "optimal_k": optimal_k,
            "cluster_profiles": {str(k): v for k, v in kmeans_profiles.items()}
        },
        "dbscan": {
            "optimal_k": n_clusters_db,
            "cluster_profiles": {str(k): v for k, v in dbscan_profiles.items()}
        },
        "hierarchical": {
            "optimal_k": 5,
            "cluster_profiles": {str(k): v for k, v in hierarchical_profiles.items()}
        }
    }
    with open("cluster_metadata.pkl", "wb") as f:
        pickle.dump(cluster_meta, f)
    print("Saved cluster_metadata.pkl")

if __name__ == "__main__":
    main()
