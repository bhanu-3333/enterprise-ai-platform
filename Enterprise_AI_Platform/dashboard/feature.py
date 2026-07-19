import streamlit as st
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from utils.helper import render_page_header, render_section_title, render_status_badge, render_kpi_card
from utils.loader import DatasetLoader
from typing import Tuple

def is_valid_classification_target(series: pd.Series) -> Tuple[bool, str]:
    """Helper to check if a pandas Series is suitable for SMOTE classification."""
    series = series.dropna()
    if len(series) == 0:
        return False, "Column is empty or contains only NaNs."
    
    num_unique = series.nunique()
    if num_unique < 2:
        return False, "Target must have at least 2 distinct classes."
    if num_unique > 15:
        return False, f"Target has too many distinct classes ({num_unique} classes). Continuous or high-cardinality fields are not suitable for SMOTE."
    
    # Check if float with decimals
    if np.issubdtype(series.dtype, np.floating):
        if not np.all(series.values == series.values.astype(int)):
            return False, "Target contains continuous floating-point values."
            
    return True, ""

def _display_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Display missing value summary and allow user to fill or drop."""
    render_section_title("🔎 Missing Values Overview")
    missing = df.isnull().sum()
    missing_items = missing[missing > 0]
    
    if len(missing_items) > 0:
        st.write(missing_items)
        if st.checkbox("Drop rows with missing values"):
            df.dropna(inplace=True)
            st.markdown(render_status_badge("✓ Rows with missing values dropped", "success"), unsafe_allow_html=True)
    else:
        st.markdown(
            """
            <div style="background-color: #EAFAF1; border-left: 4px solid #27AE60; padding: 12px 16px; border-radius: 8px; font-size: 13.5px; color: #27AE60; margin-bottom: 16px;">
                ✓ Perfect Integrity: No missing values detected in the current active dataset.
            </div>
            """,
            unsafe_allow_html=True
        )
    return df

def _remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    render_section_title("🧹 Duplicate Removal")
    dup_count = df.duplicated().sum()
    
    if dup_count > 0:
        st.markdown(f'<div style="font-size: 13.5px; color: #5A5A6A; margin-bottom: 12px;">Found <strong>{dup_count}</strong> duplicate records.</div>', unsafe_allow_html=True)
        if st.button("Remove duplicates"):
            df = df.drop_duplicates().reset_index(drop=True)
            st.markdown(render_status_badge("✓ Duplicates removed successfully", "success"), unsafe_allow_html=True)
    else:
        st.markdown(
            """
            <div style="background-color: #EAFAF1; border-left: 4px solid #27AE60; padding: 12px 16px; border-radius: 8px; font-size: 13.5px; color: #27AE60; margin-bottom: 16px;">
                ✓ Uniqueness Verified: No duplicate rows found.
            </div>
            """,
            unsafe_allow_html=True
        )
    return df

def _encode_and_scale(df: pd.DataFrame) -> pd.DataFrame:
    render_section_title("⚙️ Encoding & Scaling Output")
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    transformer = ColumnTransformer([
        ("onehot", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("scaler", StandardScaler(), num_cols),
    ])
    transformed = transformer.fit_transform(df)
    
    # Convert to DataFrame with generated column names
    ohe = transformer.named_transformers_["onehot"]
    ohe_cols = ohe.get_feature_names_out(cat_cols)
    all_cols = list(ohe_cols) + num_cols
    
    df_out = pd.DataFrame(transformed.toarray() if hasattr(transformed, "toarray") else transformed, columns=all_cols)
    return df_out

def _apply_smote(df: pd.DataFrame, target: str) -> pd.DataFrame:
    render_section_title("🧪 SMOTE Over‑Sampling")
    if target not in df.columns:
        st.warning(f"Target column '{target}' not found.")
        return df
        
    series = df[target].dropna()
    is_valid, err_msg = is_valid_classification_target(series)
    if not is_valid:
        st.warning(f"SMOTE requires a categorical classification target. {err_msg}")
        return df

    # Prepare features and target
    df_clean = df.dropna(subset=[target])
    X = df_clean.drop(columns=[target])
    y = df_clean[target]
    
    # If target is object/category, convert
    if y.dtype == object or y.dtype.name == 'category':
        y = y.astype("category").cat.codes
    
    # One-hot encode categorical variables in X
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    if cat_cols:
        X = pd.get_dummies(X, columns=cat_cols)
        
    # Check class counts
    class_counts = y.value_counts()
    minority_count = class_counts.min()
    
    if minority_count < 2:
        st.warning(f"SMOTE cannot be applied because the minority class has only {minority_count} sample(s). At least 2 samples are required.")
        return df
        
    k_neighbors = min(5, minority_count - 1)
    
    try:
        sm = SMOTE(k_neighbors=k_neighbors, random_state=42)
        X_res, y_res = sm.fit_resample(X, y)
        
        # Display class distribution
        st.markdown("**Class Distribution Comparison:**")
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            st.write("Before SMOTE:")
            st.write(class_counts)
        with col_c2:
            st.write("After SMOTE:")
            st.write(pd.Series(y_res).value_counts())
            
        st.markdown(
            f"""
            <div style="background-color: #EAFAF1; border-left: 4px solid #27AE60; padding: 12px 16px; border-radius: 8px; font-size: 13.5px; color: #27AE60; margin-bottom: 16px;">
                ✓ SMOTE successfully applied with k_neighbors={k_neighbors}.
            </div>
            """,
            unsafe_allow_html=True
        )
        return pd.concat([X_res, pd.Series(y_res, name=target)], axis=1)
    except Exception as e:
        st.error(f"SMOTE balance operation failed: {str(e)}")
        return df

def _pipeline_demo(df: pd.DataFrame, target: str) -> None:
    render_section_title("🔧 Scikit‑Learn Pipeline Execution")
    
    # If target is None or "None", we just run preprocessing/SelectKBest without SMOTE
    if target == "None" or not target:
        st.info("No classification target selected. Running transformation pipeline without SMOTE.")
        try:
            cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
            num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            transformer = ColumnTransformer([
                ("onehot", OneHotEncoder(handle_unknown="ignore"), cat_cols),
                ("scaler", StandardScaler(), num_cols),
            ])
            res = transformer.fit_transform(df)
            st.markdown(
                f"""
                <div class="dash-card">
                    <div class="dash-card-title">Preprocessing Pipeline Output</div>
                    <div style="font-size: 13.5px; color: #4A4A5A; line-height: 1.8; margin-top: 8px;">
                        • Original DataFrame Shape: <strong>{df.shape}</strong><br/>
                        • Transformed Output Shape: <strong>{res.shape}</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
        except Exception as e:
            st.error(f"Pipeline execution failed: {str(e)}")
        return
        
    # Validate target for SMOTE pipeline
    series = df[target].dropna()
    is_valid, err_msg = is_valid_classification_target(series)
    
    if not is_valid:
        st.warning(f"Selected target '{target}' does not support class balancing ({err_msg}). Running feature selection pipeline without SMOTE.")
        try:
            df_clean = df.dropna(subset=[target])
            X = df_clean.drop(columns=[target])
            y = df_clean[target]
            
            cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
            if cat_cols:
                X = pd.get_dummies(X, columns=cat_cols)
                
            max_k = min(10, X.shape[1])
            
            from sklearn.feature_selection import f_regression
            score_func = f_regression if np.issubdtype(y.dtype, np.number) else f_classif
            
            pipeline = Pipeline([
                ("selectk", SelectKBest(score_func=score_func, k=max_k))
            ])
            X_new = pipeline.fit_transform(X, y)
            st.markdown(
                f"""
                <div class="dash-card">
                    <div class="dash-card-title">Feature Selection Pipeline Output</div>
                    <div style="font-size: 13.5px; color: #4A4A5A; line-height: 1.8; margin-top: 8px;">
                        • Original Features Shape: <strong>{X.shape}</strong><br/>
                        • Post Feature Selection Shape (SelectKBest [k={max_k}]): <strong>{X_new.shape}</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
        except Exception as e:
            st.error(f"Pipeline execution failed: {str(e)}")
        return

    # Valid target path with SMOTE Pipeline
    df_clean = df.dropna(subset=[target])
    X = df_clean.drop(columns=[target])
    y = df_clean[target]
    
    if y.dtype == object or y.dtype.name == 'category':
        y = y.astype("category").cat.codes
        
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    if cat_cols:
        X = pd.get_dummies(X, columns=cat_cols)
        
    class_counts = y.value_counts()
    minority_count = class_counts.min()
    if minority_count < 2:
        st.warning(f"Pipeline cannot run SMOTE because the minority class has only {minority_count} sample(s). Running SelectKBest without SMOTE.")
        try:
            max_k = min(10, X.shape[1])
            pipeline = Pipeline([
                ("selectk", SelectKBest(score_func=f_classif, k=max_k))
            ])
            X_new = pipeline.fit_transform(X, y)
            st.write("Post Pipeline Shape (SelectKBest only):", X_new.shape)
        except Exception as e:
            st.error(f"Pipeline execution failed: {str(e)}")
        return
        
    k_neighbors = min(5, minority_count - 1)
    max_k = min(10, X.shape[1])
    
    try:
        pipeline = Pipeline([
            ("selectk", SelectKBest(score_func=f_classif, k=max_k)),
            ("smote", SMOTE(k_neighbors=k_neighbors, random_state=42)),
        ])
        X_new, y_new = pipeline.fit_resample(X, y)
        
        st.markdown(
            f"""
            <div class="dash-card">
                <div class="dash-card-title">Pipeline Output Shapes</div>
                <div style="font-size: 13.5px; color: #4A4A5A; line-height: 1.8; margin-top: 8px;">
                    • Original Shape: <strong>{X.shape}</strong><br/>
                    • Post Pipeline Shape (SelectKBest [k={max_k}] + SMOTE [k_neighbors={k_neighbors}]): <strong>{X_new.shape}</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
    except Exception as e:
        st.error(f"Pipeline execution failed: {str(e)}")

def render() -> None:
    """Feature Engineering page (Module E)."""
    dataset_options = {
        "mall_customers": "Mall Customers Dataset",
        "creditcard": "Credit Card Fraud Dataset"
    }
    
    selected_name = st.sidebar.selectbox(
        "Select Dataset for Feature Engineering:",
        options=list(dataset_options.values())
    )
    dataset_key = [k for k, v in dataset_options.items() if v == selected_name][0]
    
    render_page_header(
        "Feature Engineering",
        "Pipeline Transformation & Data Balancing Workbench",
        dataset_options[dataset_key]
    )

    df = DatasetLoader.load_dataset(dataset_key)
    if df is None:
        st.warning("Selected dataset not found. Upload via Data Upload page.")
        return

    st.markdown(render_status_badge("✓ Dataset Loaded", "success"), unsafe_allow_html=True)

    # Let user inspect loaded dataset
    with st.expander("📋 Inspect Active Dataset Data"):
        st.dataframe(df.head(), use_container_width=True)

    # Layout using tabs to organize steps cleanly
    tab1, tab2, tab3 = st.tabs(["🧹 Data Cleaning", "⚙️ Scaling & Encoding", "🧪 Class Balancing (SMOTE)"])

    with tab1:
        # Step 1: Missing values
        df = _display_missing(df)
        
        # Step 2: Duplicates
        df = _remove_duplicates(df)

    with tab2:
        render_section_title("Pre-processing Transforms")
        st.markdown(
            '<p style="color: #5A5A6A; font-size: 13px;">Applies standard one-hot encoding for all categorical columns and standard scaling for numerical features.</p>',
            unsafe_allow_html=True
        )
        
        if st.checkbox("Run Encoding & Scaling Pipeline"):
            try:
                df_enc = _encode_and_scale(df)
                st.markdown(render_status_badge("✓ Transformation Completed", "success"), unsafe_allow_html=True)
                st.dataframe(df_enc.head(), use_container_width=True)
            except Exception as e:
                st.error(f"Transformation failed: {str(e)}")

    with tab3:
        render_section_title("SMOTE Oversampling Configuration")
        
        # Determine valid classification targets for SMOTE
        def get_valid_targets(df: pd.DataFrame) -> list:
            """Return columns suitable for SMOTE balancing.
            Excludes numeric columns even if they have low cardinality.
            Relies on is_valid_classification_target for class count checks.
            """
            valid = []
            for col in df.columns:
                series = df[col]
                # Exclude numeric dtypes (int, float) as they are not categorical labels
                if np.issubdtype(series.dtype, np.number):
                    continue
                is_valid, _ = is_valid_classification_target(series)
                if is_valid:
                    valid.append(col)
            return valid
        
        valid_targets = get_valid_targets(df)
        # Default target for creditcard dataset if valid
        default_target = "Class" if dataset_key == "creditcard" and "Class" in valid_targets else "None"
        # Include "None" option
        target_candidates = ["None"] + valid_targets
        # Determine default index
        default_idx = target_candidates.index(default_target) if default_target in target_candidates else 0
            
        target = st.selectbox("Select target column for SMOTE (optional)", options=target_candidates, index=default_idx)
        
        if target != "None":
            col_b1, col_b2 = st.columns(2)
            with col_b1:
                if st.button("Apply SMOTE Balancer"):
                    try:
                        df_smote = _apply_smote(df, target)
                        st.dataframe(df_smote.head(), use_container_width=True)
                    except Exception as e:
                        st.error(f"SMOTE balance operation failed: {str(e)}")
            with col_b2:
                if st.button("Run End-to-End Pipeline Demo"):
                    try:
                        _pipeline_demo(df, target)
                    except Exception as e:
                        st.error(f"Pipeline execution failed: {str(e)}")
        else:
            st.info("Select a target column above to enable SMOTE/Pipeline actions.")

    st.markdown("")
    st.markdown(
        """
        <div class="dash-card" style="border-left: 4px solid #E8364F; margin-top: 12px;">
            <div style="font-size: 13px; color: #5A5A6A; line-height: 1.7;">
                All feature transformation utilities are powered by scikit-learn's <strong>ColumnTransformer</strong>, 
                <strong>Pipeline</strong>, and imbalanced-learn's <strong>SMOTE</strong> libraries.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )
