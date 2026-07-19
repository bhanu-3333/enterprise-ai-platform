import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import roc_curve, auc
from config import logger
from utils.helper import render_page_header, render_kpi_card, render_section_title, render_status_badge, get_chart_layout, CHART_ACCENT, CHART_SECONDARY
from utils.loader import DatasetLoader
from customer_analytics.utils import train_test_split_custom, calculate_classification_metrics, compute_confusion_matrix
from risk_detection.lstm_model import LSTMModelTrainer
from risk_detection.gru_model import GRUModelTrainer
from risk_detection.anomaly_detection import AnomalyDetector

def render() -> None:
    """
    Renders the Risk Detection dashboard (Module C).
    Extracts a balanced subset from creditcard.csv, fits LSTM, GRU, and Isolation Forest,
    and displays interactive ROC curves, confusion matrices, and transaction selectors.
    """
    try:
        logger.info("Rendering Risk Detection dashboard page.")
        render_page_header(
            "Risk Detection",
            "Risk Mitigation Matrix — Deep Learning & Anomaly Detection",
            "Credit Card Fraud Dataset"
        )

        # Load dataset
        df = DatasetLoader.load_dataset("creditcard")
        if df is None:
            return

        st.markdown(render_status_badge("✓ Dataset Loaded", "success"), unsafe_allow_html=True)

        # Check standard columns
        if "Class" not in df.columns:
            st.error("Error: The loaded CSV dataset must contain a binary 'Class' column (0 for Normal, 1 for Fraud).")
            return

        # UI Sidebar Controls
        st.sidebar.subheader("⚙️ Risk Detection Parameters")
        model_choice = st.sidebar.selectbox("Select Model Architecture:", ["LSTM (PyTorch Recurrent)", "GRU (PyTorch Recurrent)", "Isolation Forest (Unsupervised)"])

        # Explain scaling and sampling
        st.markdown(
            """
            <div class="dash-card" style="border-left: 4px solid #2E86C1;">
                <div style="font-size: 13px; color: #5A5A6A; line-height: 1.7;">
                    <strong style="color: #1A1A2E;">ℹ️ Data Resampling:</strong> The raw dataset contains 284,807 transactions (highly imbalanced).
                    To ensure rapid, interactive training, we extract a balanced subset: all fraudulent transactions (~492) plus 1,500 random normal transactions.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Create balanced subset
        try:
            df_fraud = df[df["Class"] == 1]
            df_normal = df[df["Class"] == 0].sample(n=1500, random_state=42)
            df_balanced = pd.concat([df_fraud, df_normal]).sample(frac=1.0, random_state=42) # shuffle

            # Prepare feature matrices
            feature_cols = [c for c in df_balanced.columns if c not in ["Class", "Time"]]
            X = df_balanced[feature_cols].values.astype(float)
            y = df_balanced["Class"].values.astype(float)

            # Standard scaling
            mean_X = np.mean(X, axis=0)
            std_X = np.std(X, axis=0)
            std_X[std_X == 0.0] = 1.0
            X_scaled = (X - mean_X) / std_X

            # Train / Test split
            X_train, X_test, y_train, y_test = train_test_split_custom(X_scaled, y, test_size=0.2, random_state=42)

        except Exception as sample_ex:
            logger.error(f"Error sampling creditcard dataset: {str(sample_ex)}")
            st.error(f"Failed to process creditcard transaction vectors: {str(sample_ex)}")
            return

        # Model specific parameters
        if "Isolation" in model_choice:
            contamination = st.sidebar.slider("Contamination Rate (Isolation Forest):", min_value=0.005, max_value=0.1, value=0.02, step=0.005)
        else:
            epochs = st.sidebar.slider("Training Epochs:", min_value=5, max_value=50, value=20, step=5)
            learning_rate = st.sidebar.select_slider("Learning Rate:", options=[0.001, 0.005, 0.01, 0.05], value=0.01)

        if st.button("🚨 Train Detection Model"):
            render_section_title("Training Execution")

            try:
                if "LSTM" in model_choice:
                    trainer = LSTMModelTrainer(input_dim=X_train.shape[1], lr=learning_rate, epochs=epochs)
                    with st.spinner("Fitting PyTorch LSTM recurrent layers..."):
                        losses = trainer.fit(X_train, y_train)
                    y_prob = trainer.predict_proba(X_test).flatten()
                    y_pred = trainer.predict(X_test).flatten()
                    model_object = trainer

                elif "GRU" in model_choice:
                    trainer = GRUModelTrainer(input_dim=X_train.shape[1], lr=learning_rate, epochs=epochs)
                    with st.spinner("Fitting PyTorch GRU recurrent layers..."):
                        losses = trainer.fit(X_train, y_train)
                    y_prob = trainer.predict_proba(X_test).flatten()
                    y_pred = trainer.predict(X_test).flatten()
                    model_object = trainer

                else: # Isolation Forest
                    detector = AnomalyDetector(contamination=contamination)
                    with st.spinner("Fitting Isolation Forest splits..."):
                        detector.fit(X_train)
                    res = detector.predict_anomaly(X_test)
                    y_pred = res["is_anomaly"]
                    # Map anomaly scores to pseudo-probabilities for ROC plotting (lower decision function = more anomalous)
                    # We invert scores
                    scores = res["anomaly_score"]
                    y_prob = 1.0 - (scores - np.min(scores)) / (np.max(scores) - np.min(scores) + 1e-15)
                    losses = None
                    model_object = detector

                # Save models in session state
                st.session_state["risk_model"] = model_object
                st.session_state["risk_mean"] = mean_X
                st.session_state["risk_std"] = std_X
                st.session_state["risk_features"] = feature_cols
                st.session_state["risk_model_choice"] = model_choice

                # Metrics
                metrics = calculate_classification_metrics(y_test, y_pred)
                conf_matrix = compute_confusion_matrix(y_test, y_pred)

                render_section_title("Metrics & Performance Validation")

                # Metric Cards
                mc1, mc2, mc3, mc4 = st.columns(4)
                with mc1:
                    render_kpi_card("Recall (Sensitivity)", f"{metrics['recall']*100:.2f}%", "Fraud Caught Rate", "up")
                with mc2:
                    render_kpi_card("Precision (PPV)", f"{metrics['precision']*100:.2f}%", "Accuracy of Alarms", "up")
                with mc3:
                    render_kpi_card("Test Accuracy", f"{metrics['accuracy']*100:.2f}%", "Overall correctness", "up")
                with mc4:
                    render_kpi_card("F1 Detection Score", f"{metrics['f1_score']:.4f}", "Harmonic Mean", "up")

                # Visualizations columns
                col_v1, col_v2 = st.columns(2)

                with col_v1:
                    render_section_title("ROC Curve — AUC Diagnostic")
                    fpr, tpr, _ = roc_curve(y_test, y_prob)
                    roc_auc = auc(fpr, tpr)

                    fig_roc = go.Figure()
                    fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, name=f"ROC (AUC = {roc_auc:.4f})", line=dict(color=CHART_ACCENT, width=2.5)))
                    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Random Guess", line=dict(color="#B0B0BA", dash='dash')))
                    chart_layout = get_chart_layout()
                    chart_layout.update(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
                    fig_roc.update_layout(**chart_layout)
                    st.plotly_chart(fig_roc, use_container_width=True)

                with col_v2:
                    render_section_title("Confusion Matrix")
                    fig_cm = px.imshow(
                        conf_matrix,
                        text_auto=True,
                        aspect="auto",
                        labels=dict(x="Predicted Class", y="True Class"),
                        x=["Legitimate", "Fraudulent"],
                        y=["Legitimate", "Fraudulent"],
                        color_continuous_scale="RdPu"
                    )
                    cm_layout = get_chart_layout()
                    fig_cm.update_layout(**cm_layout)
                    st.plotly_chart(fig_cm, use_container_width=True)

            except Exception as train_ex:
                logger.error(f"Failed to fit risk detection model: {str(train_ex)}")
                st.error(f"Error training model: {str(train_ex)}")

        # Interactive prediction selector using real creditcard records
        st.markdown("")
        st.markdown("---")
        render_section_title("Interactive Transaction Inspector")

        if "risk_model" not in st.session_state:
            st.markdown(
                """
                <div class="dash-card" style="border-left: 4px solid #2E86C1;">
                    <div style="font-size: 14px; color: #1A1A2E; font-weight: 600; margin-bottom: 6px;">💡 Model Not Trained</div>
                    <div style="font-size: 13px; color: #5A5A6A;">
                        Please select parameters on the left and click <strong>Train Detection Model</strong> to activate the prediction dashboard.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
            return

        model = st.session_state["risk_model"]
        mean_X = st.session_state["risk_mean"]
        std_X = st.session_state["risk_std"]
        feature_cols = st.session_state["risk_features"]
        model_choice = st.session_state["risk_model_choice"]

        st.markdown('<p style="color: #5A5A6A; font-size: 13px;">Select a sample transaction from the test set to execute real-time model inference:</p>', unsafe_allow_html=True)

        # Display 3 normal and 3 fraud transactions for user verification
        try:
            normal_test_indices = df_balanced[df_balanced["Class"] == 0].index[:4].tolist()
            fraud_test_indices = df_balanced[df_balanced["Class"] == 1].index[:4].tolist()

            sample_options = {}
            for i, idx in enumerate(normal_test_indices):
                amount = df.loc[idx, "Amount"]
                sample_options[f"Legitimate Transaction #{i+1} (Amount: ${amount:.2f})"] = idx
            for i, idx in enumerate(fraud_test_indices):
                amount = df.loc[idx, "Amount"]
                sample_options[f"🚨 Fraudulent Transaction #{i+1} (Amount: ${amount:.2f})"] = idx

            selected_option = st.selectbox("Choose a transaction record:", list(sample_options.keys()))
            selected_idx = sample_options[selected_option]

            # Get values
            raw_vals = df.loc[selected_idx, feature_cols].values.reshape(1, -1)
            true_cls = int(df.loc[selected_idx, "Class"])

            # Predict
            scaled_vals = (raw_vals - mean_X) / std_X

            if "Isolation" in model_choice:
                res = model.predict_anomaly(scaled_vals)
                pred_cls = int(res["is_anomaly"][0])
                score = float(res["anomaly_score"][0])
                metric_label = "Isolation Score"
                metric_val = f"{score:.4f}"
            else:
                prob = float(model.predict_proba(scaled_vals)[0][0])
                pred_cls = 1 if prob >= 0.5 else 0
                metric_label = "Fraud Probability"
                metric_val = f"{prob*100:.2f}%"

            pred_text = "FRAUD DETECTED" if pred_cls == 1 else "LEGITIMATE (NORMAL)"
            true_text = "FRAUDULENT" if true_cls == 1 else "LEGITIMATE"

            # Output cards
            o_col1, o_col2 = st.columns(2)
            with o_col1:
                render_kpi_card("Model Decision", pred_text, f"Ground Truth: {true_text}", "down" if pred_cls == 1 else "up")
            with o_col2:
                render_kpi_card(metric_label, metric_val, "Confidence Metrics", "down" if (pred_cls == 1 or ("Isolation" in model_choice and score < 0.0)) else "up")

            # Values preview
            with st.expander("🔬 View Raw Feature Matrix for this Transaction"):
                df_features_preview = pd.DataFrame(raw_vals, columns=feature_cols)
                st.dataframe(df_features_preview, use_container_width=True)

        except Exception as select_ex:
            logger.error(f"Error handling transaction selection: {str(select_ex)}")
            st.error("Failed to extract credit card samples from dataset.")

    except Exception as e:
        logger.error(f"Global Risk dashboard error: {str(e)}")
        st.error(f"Failed to load Risk Detection page: {str(e)}")
