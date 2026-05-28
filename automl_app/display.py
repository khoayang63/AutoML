import pandas as pd
import streamlit as st


def arrow_safe_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce object columns to string so Streamlit/Arrow can render mixed-type tables."""
    if df is None or df.empty:
        return df

    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object:
            out[col] = out[col].map(lambda x: "" if x is None else str(x))
    return out


def show_dataframe(df: pd.DataFrame) -> None:
    st.dataframe(arrow_safe_dataframe(df), width="stretch")


def render_data_visualization(df: pd.DataFrame, target: str, inferred: str) -> None:
    """Render interactive PCA, t-SNE, and Correlation Map visualization tabs in a Streamlit expander."""
    with st.expander("Data visualization (PCA, t-SNE, Correlation Map)", expanded=False):
        st.caption("Visualize high-dimensional relationships and feature correlations.")
        
        import numpy as np

import pandas as pd
import streamlit as st


def arrow_safe_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce object columns to string so Streamlit/Arrow can render mixed-type tables."""
    if df is None or df.empty:
        return df

    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object:
            out[col] = out[col].map(lambda x: "" if x is None else str(x))
    return out


def show_dataframe(df: pd.DataFrame) -> None:
    st.dataframe(arrow_safe_dataframe(df), width="stretch")


def render_data_visualization(df: pd.DataFrame, target: str, inferred: str) -> None:
    """Render interactive PCA, t-SNE, and Correlation Map visualization tabs in a Streamlit expander."""
    with st.expander("Data visualization (PCA, t-SNE, Correlation Map)", expanded=False):
        st.caption("Visualize high-dimensional relationships and feature correlations.")
        
        import numpy as np

        # Check numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) < 2:
            st.warning("Need at least 2 numerical columns to run visualization.")
            return

        # Define tabs based on inferred task type
        if inferred == "classification":
            tab1, tab2, tab3 = st.tabs(["📊 Correlation Map (CMAP)", "🌀 PCA Projection (2D)", "🔮 t-SNE Projection (2D)"])
        else:
            tab1, = st.tabs(["📊 Correlation Map (CMAP)"])
            st.info("PCA and t-SNE visual projections are enabled for Classification tasks to show class boundary separation. Pick a classification target to enable them.")

        # Tab 1: Correlation Map
        with tab1:
            try:
                import plotly.express as px
                corr = df[numeric_cols].corr()
                fig_corr = px.imshow(
                    corr,
                    text_auto=".2f",
                    aspect="auto",
                    color_continuous_scale="RdBu_r",
                    title="Correlation Matrix Heatmap"
                )
                fig_corr.update_layout(height=600)
                st.plotly_chart(fig_corr, use_container_width=True)
            except Exception as e:
                st.error(f"Failed to generate Correlation Map: {e}")

        # If classification, render PCA and t-SNE tabs
        if inferred == "classification":
            features_cols = [c for c in numeric_cols if c != target]
            if len(features_cols) < 2:
                with tab2:
                    st.warning("Need at least 2 numerical features (excluding target) to run projection.")
                with tab3:
                    st.warning("Need at least 2 numerical features (excluding target) to run projection.")
            else:
                # Prepare data
                X = df[features_cols].fillna(df[features_cols].mean())
                y_label = df[target].astype(str)
                
                from sklearn.preprocessing import StandardScaler
                X_scaled = StandardScaler().fit_transform(X)

                with tab2:
                    st.subheader("Principal Component Analysis (PCA)")
                    st.caption("PCA is a linear dimensionality reduction method that projects features onto directions of maximum variance.")
                    try:
                        from sklearn.decomposition import PCA
                        pca = PCA(n_components=2, random_state=42)
                        X_pca = pca.fit_transform(X_scaled)
                        
                        df_pca = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
                        df_pca["Class"] = y_label.values
                        
                        # Add top 5 features to the dataframe for hover display
                        hover_features = list(X.columns[:5])
                        for c in hover_features:
                            df_pca[c] = df[c].values
                        
                        import plotly.express as px
                        fig_pca = px.scatter(
                            df_pca,
                            x="PC1",
                            y="PC2",
                            color="Class",
                            title="PCA 2D Projection of Features",
                            labels={"PC1": f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)", 
                                    "PC2": f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)"},
                            opacity=0.75,
                            hover_data=hover_features
                        )
                        fig_pca.update_layout(height=500, legend_title_text=target)
                        st.plotly_chart(fig_pca, use_container_width=True)
                    except Exception as e:
                        st.error(f"PCA generation failed: {e}")

                with tab3:
                    st.subheader("t-Distributed Stochastic Neighbor Embedding (t-SNE)")
                    st.caption("t-SNE is a powerful non-linear method that maps high-dimensional data to 2D while preserving local similarities (ideal for seeing class clusters).")
                    
                    # Sampling logic for t-SNE (since t-SNE is slow)
                    max_tsne_rows = 1500
                    if len(df) > max_tsne_rows:
                        st.info(f"Dataset has {len(df):,} rows. To maintain high performance, t-SNE will be computed on a random sample of {max_tsne_rows:,} rows.")
                        df_sampled = df.sample(n=max_tsne_rows, random_state=42)
                    else:
                        df_sampled = df
                        
                    # Recalculate for sample
                    X_sample = df_sampled[features_cols].fillna(df[features_cols].mean())
                    y_label_sample = df_sampled[target].astype(str)
                    X_scaled_sample = StandardScaler().fit_transform(X_sample)

                    if st.button("Compute and Run t-SNE Projection"):
                        try:
                            from sklearn.manifold import TSNE
                            with st.spinner("Computing t-SNE projection (may take a few seconds)..."):
                                tsne = TSNE(n_components=2, random_state=42, n_jobs=-1)
                                X_tsne = tsne.fit_transform(X_scaled_sample)
                                
                                df_tsne = pd.DataFrame(X_tsne, columns=["t-SNE 1", "t-SNE 2"])
                                df_tsne["Class"] = y_label_sample.values
                                
                                import plotly.express as px
                                fig_tsne = px.scatter(
                                    df_tsne,
                                    x="t-SNE 1",
                                    y="t-SNE 2",
                                    color="Class",
                                    title="t-SNE 2D Projection of Features",
                                    opacity=0.75
                                )
                                fig_tsne.update_layout(height=500, legend_title_text=target)
                                st.plotly_chart(fig_tsne, use_container_width=True)
                        except Exception as e:
                            st.error(f"t-SNE generation failed: {e}")
