import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import pickle
import os
import datetime
import base64
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.neighbors import KNeighborsClassifier

def get_base64_image(file_path):
    try:
        with open(file_path, "rb") as f:
            data = f.read()
        b64 = base64.b64encode(data).decode("utf-8")
        if file_path.endswith(".svg"):
            return f"data:image/svg+xml;base64,{b64}"
        return f"data:image/png;base64,{b64}"
    except Exception:
        return ""

# --- Page Setup & Premium Styling ---
st.set_page_config(
    page_title="Amazon Music Clustering Dashboard",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium dark mode / glassmorphism styling matching the mockup
st.markdown("""
    <style>
        /* Main background and font styling */
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');
        
        html, body, [class*="css"] {
            font-family: 'Outfit', sans-serif;
        }
        
        .stApp {
            background-color: #080b11;
            color: #e2e8f0;
        }
        
        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background-color: #0f131a !important;
            border-right: 1px solid rgba(255, 255, 255, 0.05);
        }
        
        /* Custom scrollbars */
        ::-webkit-scrollbar {
            width: 8px;
            height: 8px;
        }
        ::-webkit-scrollbar-track {
            background: #080b11;
        }
        ::-webkit-scrollbar-thumb {
            background: rgba(255, 255, 255, 0.1);
            border-radius: 4px;
        }
        ::-webkit-scrollbar-thumb:hover {
            background: rgba(255, 255, 255, 0.2);
        }
        
        /* Glassmorphic cards */
        .card {
            background: rgba(17, 24, 39, 0.6);
            border: 1px solid rgba(255, 255, 255, 0.07);
            border-radius: 16px;
            padding: 24px;
            margin-bottom: 20px;
            box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.3);
            backdrop-filter: blur(12px);
        }
        
        /* Header bar */
        .header-bar {
            background: rgba(15, 23, 42, 0.8);
            border: 1px solid rgba(255, 255, 255, 0.05);
            border-radius: 12px;
            padding: 12px 24px;
            margin-bottom: 25px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        
        .status-badge {
            color: #10b981;
            font-weight: 600;
            background: rgba(16, 185, 129, 0.1);
            padding: 4px 10px;
            border-radius: 20px;
            border: 1px solid rgba(16, 185, 129, 0.2);
        }
        
        /* Gradient titles */
        .title-gradient {
            background: linear-gradient(90deg, #38bdf8, #818cf8, #c084fc);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-weight: 800;
            font-size: 2.2rem;
            margin-bottom: 0.5rem;
        }
        
        .subheader-gradient {
            color: #38bdf8;
            font-weight: 600;
            margin-bottom: 15px;
            border-bottom: 1px solid rgba(56, 189, 248, 0.15);
            padding-bottom: 8px;
        }
        
        /* Metric cards */
        div[data-testid="metric-container"] {
            background: rgba(30, 41, 59, 0.4);
            border: 1px solid rgba(255, 255, 255, 0.05);
            border-radius: 12px;
            padding: 15px;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
            backdrop-filter: blur(10px);
        }
        
        /* Styled control pane inside sidebar */
        .control-pane {
            background: rgba(255, 255, 255, 0.02);
            border: 1px solid rgba(255, 255, 255, 0.05);
            border-radius: 12px;
            padding: 15px;
            margin-top: 15px;
            margin-bottom: 15px;
        }
        
        /* Premium button gradients */
        div.stButton > button {
            background: linear-gradient(90deg, #818cf8, #38bdf8);
            color: white !important;
            border: none;
            padding: 10px 24px;
            border-radius: 8px;
            font-weight: 600;
            width: 100%;
            transition: all 0.3s ease;
            box-shadow: 0 4px 12px rgba(56, 189, 248, 0.3);
        }
        
        div.stButton > button:hover {
            background: linear-gradient(90deg, #38bdf8, #818cf8);
            box-shadow: 0 6px 16px rgba(56, 189, 248, 0.5);
            transform: translateY(-1px);
        }
        
        /* Navigation styling overrides */
        div[data-testid="stRadio"] label {
            background-color: transparent !important;
            color: #94a3b8 !important;
            font-weight: 500 !important;
            font-size: 1rem !important;
        }
    </style>
""", unsafe_allow_html=True)

# --- Data Loading Helpers ---
@st.cache_data
def load_data():
    df = pd.read_csv("Dataset/clustered_songs.csv")
    return df

@st.cache_resource
def load_models():
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("kmeans_model.pkl", "rb") as f:
        kmeans = pickle.load(f)
    with open("dbscan_model.pkl", "rb") as f:
        dbscan = pickle.load(f)
    with open("hierarchical_model.pkl", "rb") as f:
        hierarchical = pickle.load(f)
    with open("pca_model.pkl", "rb") as f:
        pca = pickle.load(f)
    with open("cluster_metadata.pkl", "rb") as f:
        meta = pickle.load(f)
    return scaler, kmeans, dbscan, hierarchical, pca, meta

# Ensure required files exist
if not (os.path.exists("Dataset/clustered_songs.csv") and 
        os.path.exists("kmeans_model.pkl") and 
        os.path.exists("dbscan_model.pkl") and 
        os.path.exists("hierarchical_model.pkl") and
        os.path.exists("cluster_metadata.pkl")):
    st.error("Error: Clustering dataset or models not found. Please run the clustering model build script first.")
    st.stop()

df = load_data()
scaler, kmeans, dbscan, hierarchical, pca, meta = load_models()

# Audio feature column names
audio_features = [
    'danceability', 'energy', 'loudness', 'speechiness', 
    'acousticness', 'instrumentalness', 'liveness', 'valence', 
    'tempo', 'duration_ms'
]

# --- Sidebar Visuals & Navigation ---
logo_base64 = get_base64_image("plots/logo.svg")
if logo_base64:
    logo_html = f"<img src='{logo_base64}' width='35'/>"
else:
    logo_html = "<span style='font-size: 2.2rem;'>🎵</span>"

st.sidebar.markdown(f"""
    <div style='display: flex; align-items: center; justify-content: center; gap: 12px; margin-bottom: 5px; margin-top: 10px;'>
        {logo_html}
        <span style='font-size: 1.8rem; color: #fff; font-weight: 800;'>+</span>
        <span style='font-size: 2.2rem;'>🎧</span>
    </div>
    <div style='text-align: center; color: #ffffff; font-weight: 800; font-size: 1.1rem; letter-spacing: 1px; margin-bottom: 25px;'>
        AMAZON MUSIC CLUSTERING
    </div>
""", unsafe_allow_html=True)

# Sidebar Navigation (matches links in mockup)
app_mode = st.sidebar.radio(
    "Navigation Options",
    ["Overview", "Dataset", "Clustering", "Results", "Settings"],
    label_visibility="collapsed"
)

st.sidebar.markdown("<hr style='border-color: rgba(255,255,255,0.05); margin-top: 15px; margin-bottom: 15px;'/>", unsafe_allow_html=True)

# Sidebar Control Panel
with st.sidebar.container():
    st.markdown("<h4 style='color: #e2e8f0; font-weight: 600; margin-bottom: 8px; font-size: 1rem;'>Select Model</h4>", unsafe_allow_html=True)
    model_choice = st.selectbox(
        "Select Model Selection",
        ["K-Means", "DBSCAN", "Hierarchical Clustering"],
        label_visibility="collapsed"
    )
    
    k_val = None
    if model_choice in ["K-Means", "Hierarchical Clustering"]:
        st.markdown("<h4 style='color: #e2e8f0; font-weight: 600; margin-bottom: 8px; font-size: 1rem; margin-top: 15px;'>No. of Clusters (k)</h4>", unsafe_allow_html=True)
        k_val = st.selectbox(
            "Select K",
            [3, 4, 5, 6, 7, 8],
            index=2, # default 5
            label_visibility="collapsed"
        )
        
    st.markdown("<h4 style='color: #e2e8f0; font-weight: 600; margin-bottom: 8px; font-size: 1rem; margin-top: 15px;'>Feature Selection</h4>", unsafe_allow_html=True)
    selected_features = []
    for feat in audio_features:
        if st.checkbox(feat.capitalize(), value=True, key=f"sidebar_feat_{feat}"):
            selected_features.append(feat)
            
    # Data Source Info Badge
    st.markdown(f"""
        <div style='margin-top: 20px; padding: 12px; background: rgba(255,255,255,0.02); border-radius: 10px; border: 1px solid rgba(255,255,255,0.05);'>
            <p style='font-size: 0.75rem; color: #94a3b8; margin: 0;'><b>Data Source</b></p>
            <p style='font-size: 0.8rem; color: #38bdf8; margin: 0; font-weight: 600;'>Amazon Music Library - {len(df):,} tracks</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Analyze button
    st.markdown("<div style='margin-top: 15px;'></div>", unsafe_allow_html=True)
    analyze_clicked = st.button("Analyze Data")

# --- Dynamic Clustering Calculations ---
# Check if we can use the default pre-computed results
is_default_kmeans = (model_choice == "K-Means" and k_val == 5 and len(selected_features) == len(audio_features))
is_default_dbscan = (model_choice == "DBSCAN" and len(selected_features) == len(audio_features))
is_default_hierarchical = (model_choice == "Hierarchical Clustering" and k_val == 5 and len(selected_features) == len(audio_features))

active_model = kmeans
model_key = "kmeans"
cluster_col = "cluster_kmeans"

if model_choice == "K-Means":
    active_model = kmeans
    model_key = "kmeans"
    cluster_col = "cluster_kmeans"
elif model_choice == "DBSCAN":
    active_model = dbscan
    model_key = "dbscan"
    cluster_col = "cluster_dbscan"
else:
    active_model = hierarchical
    model_key = "hierarchical"
    cluster_col = "cluster_hierarchical"

# Apply cluster values dynamically
if is_default_kmeans:
    df['cluster'] = df['cluster_kmeans']
    CLUSTER_NAMES = {
        0: "Cluster 1: Upbeat Pop",
        1: "Cluster 2: Mellow Acoustics",
        2: "Cluster 3: Energetic Rock",
        3: "Cluster 4: Chill Ambient",
        4: "Cluster 5: Electronic Beats"
    }
elif is_default_dbscan:
    df['cluster'] = df['cluster_dbscan']
    CLUSTER_NAMES = {int(k): v for k, v in meta["dbscan"]["cluster_profiles"].items()}
elif is_default_hierarchical:
    df['cluster'] = df['cluster_hierarchical']
    CLUSTER_NAMES = {int(k): v for k, v in meta["hierarchical"]["cluster_profiles"].items()}
else:
    # Custom clustering computation
    if len(selected_features) < 2:
        st.sidebar.error("Select at least 2 features!")
        CLUSTER_NAMES = {0: "Cluster 0: Invalid"}
        df['cluster'] = 0
    else:
        # We standard scale custom features subset
        custom_scaler = StandardScaler()
        X_scaled_custom = custom_scaler.fit_transform(df[selected_features])
        
        if model_choice == "K-Means":
            kmeans_custom = KMeans(n_clusters=k_val, random_state=42, n_init=10)
            df['cluster'] = kmeans_custom.fit_predict(X_scaled_custom)
            active_model = kmeans_custom
        elif model_choice == "DBSCAN":
            dbscan_custom = DBSCAN(eps=2.0, min_samples=15)
            df['cluster'] = dbscan_custom.fit_predict(X_scaled_custom)
            active_model = dbscan_custom
        else: # Hierarchical
            # Sample to avoid memory crash
            h_idx = np.random.choice(len(df), 10000, replace=False)
            agg_custom = AgglomerativeClustering(n_clusters=k_val, linkage='ward')
            labels_sample = agg_custom.fit_predict(X_scaled_custom[h_idx])
            knn_custom = KNeighborsClassifier(n_neighbors=1)
            knn_custom.fit(X_scaled_custom[h_idx], labels_sample)
            df['cluster'] = knn_custom.predict(X_scaled_custom)
            active_model = knn_custom
            
        # Dynamically build cluster profile names
        cluster_means = df.groupby('cluster')[selected_features].mean()
        CLUSTER_NAMES = {}
        for c in cluster_means.index:
            if c == -1:
                CLUSTER_NAMES[-1] = "Cluster -1: Outliers & Noise"
                continue
            means = cluster_means.loc[c]
            desc_traits = []
            if 'acousticness' in selected_features and means['acousticness'] > df['acousticness'].mean() + 0.1:
                desc_traits.append("Acoustic")
            if 'energy' in selected_features and means['energy'] > df['energy'].mean() + 0.1:
                desc_traits.append("High-Energy")
            if 'danceability' in selected_features and means['danceability'] > df['danceability'].mean() + 0.1:
                desc_traits.append("Danceable")
            profile_name = " / ".join(desc_traits) if desc_traits else f"Segment {c}"
            CLUSTER_NAMES[c] = f"Cluster {c}: {profile_name}"

df['cluster_name'] = df['cluster'].map(CLUSTER_NAMES)

# --- Top Header status Bar (Mockup styling) ---
now_str = datetime.datetime.now().strftime("%H:%M")
st.markdown(f"""
    <div class="header-bar">
        <span style="font-size: 0.9rem; color: #94a3b8;"><b>Status:</b> <span class="status-badge">Clustering Complete</span></span>
        <span style="font-size: 0.9rem; color: #94a3b8;"><b>User:</b> Shashwath E P</span>
        <span style="font-size: 0.9rem; color: #94a3b8;"><b>Timestamp:</b> {now_str}</span>
    </div>
""", unsafe_allow_html=True)

# ==============================================================================
# NAV TAB 1: OVERVIEW
# ==============================================================================
if app_mode == "Overview":
    st.markdown("<div class='title-gradient'>Overview & EDA</div>", unsafe_allow_html=True)
    st.markdown("Explore audio characteristics and dataset statistics before clustering analysis.")
    
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Total Songs Analyzed", f"{len(df):,}")
    with m2:
        st.metric("Unique Artists", f"{df['name_artists'].nunique():,}")
    with m3:
        st.metric("Audio Features Utilized", len(selected_features))
    with m4:
        st.metric("Total Active Clusters", len(CLUSTER_NAMES))
        
    st.markdown("<br/>", unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown("<div class='card'><h3 class='subheader-gradient'>Feature Correlations</h3>", unsafe_allow_html=True)
        # Create Correlation Heatmap
        corr = df[audio_features].corr()
        fig_corr = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            aspect="auto"
        )
        fig_corr.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='#e2e8f0',
            margin=dict(l=40, r=40, t=10, b=10)
        )
        st.plotly_chart(fig_corr, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col2:
        st.markdown("<div class='card'><h3 class='subheader-gradient'>Feature Distribution</h3>", unsafe_allow_html=True)
        selected_dist_feature = st.selectbox("Select Feature to Visualize Distribution", audio_features)
        fig_dist = px.histogram(
            df,
            x=selected_dist_feature,
            nbins=40,
            color_discrete_sequence=['#38bdf8'],
            marginal="box"
        )
        fig_dist.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='#e2e8f0',
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
            margin=dict(l=10, r=10, t=10, b=10)
        )
        st.plotly_chart(fig_dist, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

# ==============================================================================
# NAV TAB 2: DATASET
# ==============================================================================
elif app_mode == "Dataset":
    st.markdown("<div class='title-gradient'>Dataset Explorer & Custom CSV Uploader</div>", unsafe_allow_html=True)
    st.markdown("Inspect track libraries, perform searches, or upload custom data files for instant model predictions.")
    
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("<div class='card'><h3 class='subheader-gradient'>Library Search</h3>", unsafe_allow_html=True)
        search_query = st.text_input("🔍 Search Songs, Artists, or Genres", "")
        
        filtered_df = df
        if search_query:
            filtered_df = df[
                df['name_song'].str.contains(search_query, case=False, na=False) |
                df['name_artists'].str.contains(search_query, case=False, na=False) |
                df['genres'].str.contains(search_query, case=False, na=False)
            ]
            
        st.dataframe(
            filtered_df[['name_song', 'name_artists', 'genres', 'popularity_songs', 'cluster_name']].head(100),
            use_container_width=True,
            height=320
        )
        st.markdown(f"Showing {min(100, len(filtered_df))} of {len(filtered_df)} results.")
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col2:
        st.markdown("<div class='card'><h3 class='subheader-gradient'>Upload Custom Track CSV</h3>", unsafe_allow_html=True)
        st.write("Ensure your CSV file contains the audio columns: `" + ", ".join(audio_features) + "`")
        
        uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])
        if uploaded_file is not None:
            try:
                custom_df = pd.read_csv(uploaded_file)
                missing_cols = [c for c in audio_features if c not in custom_df.columns]
                
                if missing_cols:
                    st.error(f"Missing required columns: {', '.join(missing_cols)}")
                else:
                    st.success("CSV format verified!")
                    
                    # Preprocess
                    custom_features = custom_df[audio_features].fillna(0)
                    scaled_custom = scaler.transform(custom_features)
                    
                    # Run dynamic prediction depending on active model selection
                    custom_df['cluster'] = active_model.predict(scaled_custom)
                    custom_df['cluster_name'] = custom_df['cluster'].map(CLUSTER_NAMES)
                    
                    # PCA
                    pca_coords = pca.transform(scaled_custom)
                    custom_df['pca_1'] = pca_coords[:, 0]
                    custom_df['pca_2'] = pca_coords[:, 1]
                    
                    st.write(f"**Clustered {len(custom_df)} custom songs!**")
                    
                    # Export button
                    csv_output = custom_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="Download Clustered Dataset 💾",
                        data=csv_output,
                        file_name="clustered_custom_songs.csv",
                        mime="text/csv"
                    )
                    
                    st.dataframe(
                        custom_df[['name_song', 'name_artists', 'cluster_name']].head(10),
                        use_container_width=True
                    )
            except Exception as e:
                st.error(f"Error parsing file: {e}")

# ==============================================================================
# NAV TAB 3: CLUSTERING (Redesigned based on mockup screenshot)
# ==============================================================================
elif app_mode == "Clustering":
    st.markdown(f"<div class='title-gradient'>Track Clustering ({model_choice})</div>", unsafe_allow_html=True)
    st.markdown("Visualize segmented audio profiles and cluster separations using principal components.")
    
    # 1. Main Scatter plot card
    st.markdown(f"<div class='card'>", unsafe_allow_html=True)
    st.markdown(f"""
        <div style='display: flex; justify-content: space-between; align-items: center; margin-bottom: 15px;'>
            <span style='font-size: 1.25rem; font-weight: 700; color: #ffffff;'>Track Clustering ({model_choice}{' k='+str(k_val) if k_val else ''})</span>
            <span style='font-size: 0.85rem; color: #94a3b8; font-weight: 500;'>📍 {len(df):,} data tracks</span>
        </div>
    """, unsafe_allow_html=True)
    
    # Sample subset for scatter plotting performance
    plot_sample = df.sample(min(12450, len(df)), random_state=42)
    
    # Custom neon palette
    neon_colors = ['#c084fc', '#22d3ee', '#3b82f6', '#06b6d4', '#a855f7', '#10b981', '#f59e0b', '#ec4899']
    
    fig_scatter = px.scatter(
        plot_sample,
        x='pca_1',
        y='pca_2',
        color='cluster_name',
        hover_name='name_song',
        hover_data=['name_artists', 'popularity_songs'],
        color_discrete_sequence=neon_colors,
        labels={'pca_1': 'Principal Component 1', 'pca_2': 'Principal Component 2'}
    )
    fig_scatter.update_traces(marker=dict(size=4.5, opacity=0.75))
    
    # Calculate cluster centroids for text labels annotations matching mockup
    centroids = plot_sample.groupby('cluster_name')[['pca_1', 'pca_2']].mean().reset_index()
    for _, row in centroids.iterrows():
        label_text = row['cluster_name'].split(": ")[1] if ":" in row['cluster_name'] else row['cluster_name']
        fig_scatter.add_annotation(
            x=row['pca_1'],
            y=row['pca_2'],
            text=label_text,
            showarrow=True,
            arrowhead=1,
            arrowcolor="rgba(255,255,255,0.5)",
            ax=0,
            ay=-35,
            font=dict(size=10.5, color="#ffffff", family="Outfit"),
            bgcolor="rgba(15, 23, 42, 0.85)",
            bordercolor="rgba(255, 255, 255, 0.15)",
            borderwidth=1,
            borderpad=5,
            opacity=0.95
        )
        
    fig_scatter.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color='#e2e8f0',
        showlegend=False,
        xaxis=dict(
            title="t-SNE Component 1" if model_choice == "K-Means" else "PCA Component 1",
            showgrid=True,
            gridcolor='rgba(255,255,255,0.05)',
            zeroline=False
        ),
        yaxis=dict(
            title="t-SNE Component 2" if model_choice == "K-Means" else "PCA Component 2",
            showgrid=True,
            gridcolor='rgba(255,255,255,0.05)',
            zeroline=False
        ),
        margin=dict(l=40, r=40, t=10, b=40),
        height=520
    )
    
    st.plotly_chart(fig_scatter, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
    
    # 2. Average Audio Feature Profile by Cluster Card
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<h3 class='subheader-gradient'>Average Audio Feature Profile by Cluster</h3>", unsafe_allow_html=True)
    
    radar_col, legend_col = st.columns([3, 2])
    with radar_col:
        fig_radar = go.Figure()
        
        # Scale range for normalization representation
        df_audio = df[audio_features]
        min_vals = df_audio.min()
        max_vals = df_audio.max()
        
        for idx, (c_num, c_name) in enumerate(CLUSTER_NAMES.items()):
            cluster_df = df[df['cluster'] == c_num]
            if len(cluster_df) == 0:
                continue
            raw_means = cluster_df[selected_features].mean()
            norm_means = (raw_means - min_vals[selected_features]) / (max_vals[selected_features] - min_vals[selected_features] + 1e-8)
            
            # Form completed shape
            r_vals = list(norm_means.values) + [norm_means.values[0]]
            theta_vals = [f.capitalize() for f in selected_features] + [selected_features[0].capitalize()]
            
            fig_radar.add_trace(go.Scatterpolar(
                r=r_vals,
                theta=theta_vals,
                fill='toself',
                fillcolor='rgba(0,0,0,0)',
                line=dict(color=neon_colors[idx % len(neon_colors)], width=2),
                name=c_name
            ))
            
        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 1],
                    gridcolor='rgba(255,255,255,0.08)',
                    linecolor='rgba(255,255,255,0.08)',
                    tickfont=dict(color='#94a3b8', size=9)
                ),
                angularaxis=dict(
                    gridcolor='rgba(255,255,255,0.08)',
                    linecolor='rgba(255,255,255,0.08)',
                    tickfont=dict(color='#e2e8f0', size=11)
                ),
                bgcolor='rgba(0,0,0,0)'
            ),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='#e2e8f0',
            showlegend=False,
            margin=dict(l=40, r=40, t=20, b=20),
            height=400
        )
        st.plotly_chart(fig_radar, use_container_width=True)
        
    with legend_col:
        st.markdown("<div style='margin-top: 15px;'></div>", unsafe_allow_html=True)
        for idx, (c_num, c_name) in enumerate(CLUSTER_NAMES.items()):
            color = neon_colors[idx % len(neon_colors)]
            profile_desc = c_name.split(": ")[1] if ":" in c_name else c_name
            st.markdown(f"""
                <div style='display: flex; align-items: flex-start; gap: 12px; margin-bottom: 16px;'>
                    <div style='width: 12px; height: 12px; border-radius: 50%; background-color: {color}; margin-top: 5px; box-shadow: 0 0 8px {color};'></div>
                    <div>
                        <div style='font-weight: 600; color: #ffffff; font-size: 0.95rem;'>Cluster {c_num if c_num != -1 else "Noise"}</div>
                        <div style='color: #94a3b8; font-size: 0.85rem;'>{profile_desc}</div>
                    </div>
                </div>
            """, unsafe_allow_html=True)
            
    st.markdown("</div>", unsafe_allow_html=True)

# ==============================================================================
# NAV TAB 4: RESULTS (Playlist generator & tables)
# ==============================================================================
elif app_mode == "Results":
    st.markdown("<div class='title-gradient'>Playlist Generator & Discovery</div>", unsafe_allow_html=True)
    st.markdown("Build acoustically cohesive playlists using Cosine Similarity matching within your selected model's cluster.")
    
    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown("<div class='card'><h3 class='subheader-gradient'>Select a Reference Song</h3>", unsafe_allow_html=True)
        search_term = st.text_input("Type Song Name to Search", "Valencia")
        matching_songs = df[df['name_song'].str.contains(search_term, case=False, na=False)].head(20)
        
        if len(matching_songs) == 0:
            st.warning("No matching songs found. Try a different search query.")
            selected_song_id = None
        else:
            song_options = {
                row['id_songs']: f"{row['name_song']} - {row['name_artists']} ({row['release_date']})" 
                for _, row in matching_songs.iterrows()
            }
            selected_song_id = st.selectbox("Select exact track", list(song_options.keys()), format_func=lambda x: song_options[x])
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col2:
        if selected_song_id:
            ref_song = df[df['id_songs'] == selected_song_id].iloc[0]
            st.markdown(f"<div class='card'><h3 class='subheader-gradient'>Generating Playlist for: '{ref_song['name_song']}'</h3>", unsafe_allow_html=True)
            
            st.write(f"**Artist:** {ref_song['name_artists']}")
            st.write(f"**Assigned Profile:** {ref_song['cluster_name']}")
            
            # Load scaled features
            ref_index = df[df['id_songs'] == selected_song_id].index[0]
            scaled_features_all = scaler.transform(df[audio_features])
            ref_features = scaled_features_all[ref_index].reshape(1, -1)
            
            # Cosine similarity calculations on cluster tracks
            cluster_members_idx = df[df['cluster'] == ref_song['cluster']].index
            cluster_features = scaled_features_all[cluster_members_idx]
            
            dot_products = np.dot(cluster_features, ref_features.T).flatten()
            ref_norm = np.linalg.norm(ref_features)
            cluster_norms = np.linalg.norm(cluster_features, axis=1)
            cosine_similarities = dot_products / (cluster_norms * ref_norm + 1e-8)
            
            similarity_df = pd.DataFrame({
                'index': cluster_members_idx,
                'similarity': cosine_similarities
            })
            
            # Exclude reference song itself
            similarity_df = similarity_df[similarity_df['index'] != ref_index]
            top_recs_idx = similarity_df.sort_values(by='similarity', ascending=False).head(10)['index']
            recommendations = df.loc[top_recs_idx].copy()
            
            st.markdown("#### Recommended Tracks:")
            st.dataframe(
                recommendations[['name_song', 'name_artists', 'genres', 'popularity_songs']].rename(columns={
                    'name_song': 'Song Title',
                    'name_artists': 'Artist',
                    'genres': 'Genres',
                    'popularity_songs': 'Popularity'
                }),
                use_container_width=True
            )
            st.markdown("</div>", unsafe_allow_html=True)

# ==============================================================================
# NAV TAB 5: SETTINGS
# ==============================================================================
elif app_mode == "Settings":
    st.markdown("<div class='title-gradient'>Model Settings & Mathematical Descriptions</div>", unsafe_allow_html=True)
    st.markdown("Review configuration parameters and learning approaches of the clustering models.")
    
    st.markdown("""
        <div class='card'>
            <h3 class='subheader-gradient'>K-Means Clustering</h3>
            <p>K-Means divides the data space into <b>k</b> distinct segments. It functions by iteratively minimizing the squared distances between data coordinates and cluster centroids. The features are standard-scaled (mean=0, std=1) to prevent features with higher numeric variance (such as duration_ms or tempo) from dominating calculations.</p>
        </div>
        <div class='card'>
            <h3 class='subheader-gradient'>DBSCAN Clustering</h3>
            <p><b>Density-Based Spatial Clustering of Applications with Noise</b> clusters data points based on local density neighborhoods defined by two main parameters: epsilon (distance radius) and min_samples (density threshold). Outlier points that do not fall in any dense clusters are labeled as <b>Noise (-1)</b>, making it ideal for anomaly detection.</p>
        </div>
        <div class='card'>
            <h3 class='subheader-gradient'>Hierarchical Agglomerative Clustering</h3>
            <p>Agglomerative clustering is a bottom-up hierarchical method that initializes each data point as its own cluster and progressively merges the closest cluster pairs using <b>Ward's Linkage</b>. Ward's linkage optimizes the merges by minimizing the total within-cluster variance.</p>
        </div>
    """, unsafe_allow_html=True)
