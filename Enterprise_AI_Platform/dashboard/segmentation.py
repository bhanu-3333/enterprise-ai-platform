import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
import plotly.express as px
import plotly.graph_objects as go
from utils.helper import render_page_header, render_section_title, render_status_badge, get_chart_layout
from utils.loader import DatasetLoader

def _preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize numerical features and handle missing values for clustering."""
    df = df.dropna().reset_index(drop=True)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    scaler = StandardScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    return df

def _apply_dimensionality_reduction(df: pd.DataFrame, method: str) -> pd.DataFrame:
    if method == "PCA":
        reducer = PCA(n_components=2)
    elif method == "t-SNE":
        reducer = TSNE(n_components=2, random_state=42)
    elif method == "UMAP":
        reducer = umap.UMAP(n_components=2, random_state=42)
    else:
        st.error(f"Unsupported reduction method: {method}")
        return df
    reduced = reducer.fit_transform(df.select_dtypes(include=[np.number]))
    return pd.DataFrame(reduced, columns=["Dim1", "Dim2"])

def _cluster(df: pd.DataFrame, algorithm: str) -> pd.Series:
    if algorithm == "KMeans":
        model = KMeans(n_clusters=4, random_state=42)
    elif algorithm == "DBSCAN":
        model = DBSCAN(eps=0.5, min_samples=5)
    elif algorithm == "Agglomerative":
        model = AgglomerativeClustering(n_clusters=4)
    else:
        st.error(f"Unsupported clustering algorithm: {algorithm}")
        return pd.Series([-1] * len(df))
    labels = model.fit_predict(df)
    return pd.Series(labels, name="Cluster")

def render() -> None:
    """Customer Segmentation page (Module D)."""
    render_page_header(
        "Customer Segmentation",
        "Clustering Analysis & Dimensionality Reduction Workspace",
        "Mall Customers Dataset"
    )

    df = DatasetLoader.load_dataset("mall_customers")
    if df is None:
        st.warning("Mall Customers dataset not found. Please upload via the Data Upload page.")
        return

    st.markdown(render_status_badge("✓ Dataset Loaded", "success"), unsafe_allow_html=True)

    # Let user inspect loaded dataset
    with st.expander("📋 Inspect Loaded Dataset Data"):
        st.dataframe(df.head(), use_container_width=True)

    # Sidebar controls
    st.sidebar.subheader("🔧 Clustering Settings")
    algorithm = st.sidebar.selectbox("Clustering Algorithm", ["KMeans", "DBSCAN", "Agglomerative"])
    reduction = st.sidebar.selectbox("Dimensionality Reduction", ["PCA", "t-SNE", "UMAP"])
    include_original = st.sidebar.checkbox("Show original features on hover", value=True)

    # Preprocess and reduce
    processed = _preprocess(df)
    reduced = _apply_dimensionality_reduction(processed, reduction)
    clusters = _cluster(reduced, algorithm)
    reduced["Cluster"] = clusters

    # Concatenate the preprocessed features to the dimensions dataframe so Plotly can access hover_data columns
    plot_df = pd.concat([reduced, processed], axis=1)

    # Plot interactive scatter
    render_section_title(f"Customer Clustering Projection Matrix")
    
    # Custom colored layout
    fig = px.scatter(
        plot_df,
        x="Dim1",
        y="Dim2",
        color="Cluster",
        hover_data=processed.columns if include_original else None,
        title=f"{algorithm} Clustering with {reduction} Projection Map",
        color_continuous_scale="RdPu"
    )
    
    # Ensure layout aligns with our custom light theme
    chart_layout = get_chart_layout()
    chart_layout.update(
        xaxis_title=f"Dimension 1 ({reduction})",
        yaxis_title=f"Dimension 2 ({reduction})"
    )
    fig.update_layout(**chart_layout)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("")
    st.markdown(
        """
        <div class="dash-card" style="border-left: 4px solid #E8364F; margin-top: 12px;">
            <div style="font-size: 14px; color: #1A1A2E; font-weight: 600; margin-bottom: 6px;">💡 Feature Processing Notes</div>
            <div style="font-size: 13px; color: #5A5A6A; line-height: 1.7;">
                Data is standardized using <strong>StandardScaler</strong> with all missing rows dropped before performing dimensionality reduction.
                Dimensionality reduction techniques (PCA, t-SNE, UMAP) project the customer characteristics space into a 2D matrix for cluster evaluation.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )
