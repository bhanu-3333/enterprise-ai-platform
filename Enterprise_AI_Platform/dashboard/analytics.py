import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from config import logger
from utils.helper import render_page_header, render_kpi_card, render_section_title, render_status_badge, get_chart_layout, CHART_ACCENT, CHART_SECONDARY
from utils.loader import DatasetLoader
from customer_analytics.neural_network import Perceptron, MultiLayerPerceptron
from customer_analytics.utils import train_test_split_custom, calculate_classification_metrics, compute_confusion_matrix

def render() -> None:
    """
    Renders the Customer Analytics Page: Conversion Engine.
    Trains Custom Perceptron and Multi-Layer Perceptron (MLP) networks in real time on Mall Customers dataset,
    plotting losses, metrics, and exposing an inference form.
    """
    try:
        logger.info("Rendering Customer Analytics dashboard.")
        render_page_header(
            "Customer Analytics",
            "Conversion Engine — Neural Network Classifier",
            "Mall Customers Dataset"
        )

        # Load dataset
        df = DatasetLoader.load_dataset("mall_customers")
        if df is None:
            return

        st.markdown(render_status_badge("✓ Dataset Loaded", "success"), unsafe_allow_html=True)

        # Display dataset preview inside an expander
        with st.expander("📋 Inspect Loaded Dataset Data"):
            st.dataframe(df, use_container_width=True)

        # Target preparation
        # We classify Customer as "High Spender" (Spending Score > 50) based on Age, Gender, and Annual Income
        try:
            # Check for correct columns
            gender_col = 'Gender' if 'Gender' in df.columns else df.columns[1]
            age_col = 'Age' if 'Age' in df.columns else df.columns[2]
            income_col = 'Annual Income (k$)' if 'Annual Income (k$)' in df.columns else df.columns[3]
            spending_col = 'Spending Score (1-100)' if 'Spending Score (1-100)' in df.columns else df.columns[4]

            # Encode Gender: Male = 1, Female = 0
            df_proc = df.copy()
            df_proc['Gender_Encoded'] = df_proc[gender_col].apply(lambda g: 1.0 if str(g).lower().strip() == 'male' else 0.0)

            X = df_proc[['Gender_Encoded', age_col, income_col]].values.astype(float)
            y = (df_proc[spending_col].values > 50).astype(float)

            # Standard scale the inputs for better Neural Network performance
            # Custom mean/std scaling
            mean_X = np.mean(X, axis=0)
            std_X = np.std(X, axis=0)
            std_X[std_X == 0.0] = 1.0  # avoid division by zero
            X_scaled = (X - mean_X) / std_X

            # Split dataset
            X_train, X_test, y_train, y_test = train_test_split_custom(X_scaled, y, test_size=0.2, random_state=42)

        except Exception as e:
            logger.error(f"Error preprocessing Mall Customers: {str(e)}")
            st.error(f"Failed to preprocess dataset columns: {str(e)}")
            return

        render_section_title("Model Configuration")

        # UI Selection controls
        col_ctrl1, col_ctrl2 = st.columns(2)
        with col_ctrl1:
            model_type = st.selectbox(
                "Select Neural Architecture:",
                ["Multi Layer Perceptron (MLP)", "Single Layer Perceptron"]
            )
            epochs = st.slider("Training Epochs:", min_value=10, max_value=500, value=150, step=10)

        with col_ctrl2:
            learning_rate = st.select_slider(
                "Learning Rate (Learning Step):",
                options=[0.0001, 0.001, 0.01, 0.05, 0.1, 0.2],
                value=0.01
            )

            if model_type == "Multi Layer Perceptron (MLP)":
                activation = st.selectbox("Activation Function (Hidden Layers):", ["Sigmoid", "ReLU", "Tanh"])
                optimizer = st.selectbox("Optimization Algorithm:", ["Adam", "RMSProp", "SGD"])
                hidden_structure = st.text_input("Hidden layers configuration (neurons split by comma):", "8,4")
            else:
                activation = "step"
                optimizer = "sgd"
                hidden_structure = ""

        # Parse MLP layers
        if model_type == "Multi Layer Perceptron (MLP)":
            try:
                hidden_layers = [int(n.strip()) for n in hidden_structure.split(",") if n.strip().isdigit()]
                if not hidden_layers:
                    hidden_layers = [8, 4]
                # Network layer architecture: Input (3) -> Hidden Layers -> Output (1)
                layer_dims = [X_train.shape[1]] + hidden_layers + [1]
            except Exception as ex:
                st.warning("Invalid hidden layer structure format. Using default [8, 4].")
                layer_dims = [X_train.shape[1], 8, 4, 1]

        # Trigger model training
        if st.button("🚀 Train Neural Network Model"):
            render_section_title("Training Progress")

            # Initial placeholder for curves
            progress_bar = st.progress(0)
            status_text = st.empty()

            try:
                if model_type == "Single Layer Perceptron":
                    model = Perceptron(input_dim=X_train.shape[1], lr=learning_rate, epochs=epochs)
                    train_losses = model.fit(X_train, y_train)
                    # Create val losses matching train losses for format validation
                    val_losses = train_losses
                    history = {"train_loss": train_losses, "val_loss": val_losses}
                    y_pred_train = model.predict(X_train)
                    y_pred_test = model.predict(X_test)
                    y_prob_test = model.predict_proba(X_test)
                else:
                    model = MultiLayerPerceptron(
                        layers=layer_dims,
                        activation=activation.lower(),
                        optimizer=optimizer.lower(),
                        lr=learning_rate,
                        epochs=epochs
                    )

                    # Custom fit loop to update progress bar in UI
                    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
                    for ep in range(epochs):
                        # Single epoch step
                        activations = model.forward(X_train)
                        y_pred = activations[-1]

                        loss = -np.mean(y_train.reshape(-1, 1) * np.log(y_pred + 1e-15) + (1.0 - y_train.reshape(-1, 1)) * np.log(1.0 - y_pred + 1e-15))
                        acc = np.mean((y_pred >= 0.5).astype(float) == y_train.reshape(-1, 1))

                        # Backward pass
                        dw, db = model.backward(activations, y_train)
                        model._update_parameters(dw, db)

                        # Validate
                        val_act = model.forward(X_test)
                        val_pred = val_act[-1]
                        val_loss = -np.mean(y_test.reshape(-1, 1) * np.log(val_pred + 1e-15) + (1.0 - y_test.reshape(-1, 1)) * np.log(1.0 - val_pred + 1e-15))
                        val_acc = np.mean((val_pred >= 0.5).astype(float) == y_test.reshape(-1, 1))

                        history["train_loss"].append(loss)
                        history["train_acc"].append(acc)
                        history["val_loss"].append(val_loss)
                        history["val_acc"].append(val_acc)

                        progress_bar.progress((ep + 1) / epochs)
                        status_text.text(f"Epoch {ep+1}/{epochs} | Loss: {loss:.4f} | Val Loss: {val_loss:.4f}")

                    y_pred_train = model.predict(X_train).flatten()
                    y_pred_test = model.predict(X_test).flatten()
                    y_prob_test = model.predict_proba(X_test).flatten()

                # Compute metrics
                metrics_test = calculate_classification_metrics(y_test, y_pred_test)
                conf_matrix = compute_confusion_matrix(y_test, y_pred_test)

                # Store trained model & scales in session state for later predictions
                st.session_state["trained_model"] = model
                st.session_state["model_scaled_mean"] = mean_X
                st.session_state["model_scaled_std"] = std_X
                st.session_state["model_type"] = model_type

                render_section_title("Training Diagnostics & Metrics")

                # Performance Cards
                m_col1, m_col2, m_col3, m_col4 = st.columns(4)
                with m_col1:
                    render_kpi_card("Test Accuracy", f"{metrics_test['accuracy']*100:.2f}%", "Out of Sample", "up")
                with m_col2:
                    render_kpi_card("Test Precision", f"{metrics_test['precision']*100:.2f}%", "Positive Class", "up")
                with m_col3:
                    render_kpi_card("Test Recall", f"{metrics_test['recall']*100:.2f}%", "Sensitivity", "up")
                with m_col4:
                    render_kpi_card("F1-Score", f"{metrics_test['f1_score']:.4f}", "Harmonic Mean", "up")

                # Visualizations column: Loss Curves & Confusion matrix
                fig_col1, fig_col2 = st.columns(2)

                with fig_col1:
                    render_section_title("Loss Convergence Curve")
                    fig_loss = go.Figure()
                    fig_loss.add_trace(go.Scatter(y=history["train_loss"], name="Train Loss", line=dict(color=CHART_ACCENT, width=2)))
                    if "val_loss" in history:
                        fig_loss.add_trace(go.Scatter(y=history["val_loss"], name="Val Loss", line=dict(color=CHART_SECONDARY, width=2, dash='dash')))
                    chart_layout = get_chart_layout()
                    chart_layout.update(xaxis_title="Epochs", yaxis_title="BCE Loss")
                    fig_loss.update_layout(**chart_layout)
                    st.plotly_chart(fig_loss, use_container_width=True)

                with fig_col2:
                    render_section_title("Confusion Matrix Heatmap")
                    # Visual representation
                    fig_cm = px.imshow(
                        conf_matrix,
                        text_auto=True,
                        aspect="auto",
                        labels=dict(x="Predicted Label", y="True Label"),
                        x=["Low Spender", "High Spender"],
                        y=["Low Spender", "High Spender"],
                        color_continuous_scale="RdPu"
                    )
                    cm_layout = get_chart_layout()
                    fig_cm.update_layout(**cm_layout)
                    st.plotly_chart(fig_cm, use_container_width=True)

            except Exception as ex_fit:
                logger.error(f"Error training network: {str(ex_fit)}")
                st.error(f"Failed during model training: {str(ex_fit)}")

        # Interactive Inference Section (Using stored models)
        st.markdown("")
        st.markdown("---")
        render_section_title("Target Customer Conversion Predictor")

        if "trained_model" not in st.session_state:
            st.markdown(
                """
                <div class="dash-card" style="border-left: 4px solid #2E86C1;">
                    <div style="font-size: 14px; color: #1A1A2E; font-weight: 600; margin-bottom: 6px;">💡 Model Not Trained</div>
                    <div style="font-size: 13px; color: #5A5A6A;">
                        Please customize your model configuration above and click the <strong>Train</strong> button to activate the prediction dashboard.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
            return

        model = st.session_state["trained_model"]
        mean_X = st.session_state["model_scaled_mean"]
        std_X = st.session_state["model_scaled_std"]

        # User input fields for prediction
        p_col1, p_col2, p_col3 = st.columns(3)
        with p_col1:
            input_gender = st.selectbox("Gender:", ["Female", "Male"])
        with p_col2:
            input_age = st.slider("Customer Age:", min_value=18, max_value=80, value=34)
        with p_col3:
            input_income = st.slider("Annual Income (k$):", min_value=10, max_value=150, value=65)

        if st.button("🔍 Estimate Conversion Score"):
            try:
                # Preprocess input values using the exact same scaling statistics
                gender_val = 1.0 if input_gender == "Male" else 0.0
                raw_input = np.array([[gender_val, float(input_age), float(input_income)]])
                scaled_input = (raw_input - mean_X) / std_X

                # Predict
                prob = model.predict_proba(scaled_input)[0][0]
                label = "High Value Customer" if prob >= 0.5 else "Standard Customer"

                # Results layout
                res_col1, res_col2 = st.columns(2)
                with res_col1:
                    render_kpi_card("Conversion Likelihood Score", f"{prob*100:.2f}%", f"Predict Target: {label}", "up" if prob >= 0.5 else "down")
                with res_col2:
                    st.markdown(
                        f"""
                        <div class="dash-card">
                            <div class="dash-card-title">📋 Input Parameters Details</div>
                            <ul style="color: #4A4A5A; font-size: 13px; line-height: 2; padding-left: 18px; margin-top: 8px;">
                                <li><strong>Demographic</strong>: {input_gender}, {input_age} years old.</li>
                                <li><strong>Financial</strong>: ${input_income},000 annual income.</li>
                                <li><strong>Decision Boundary</strong>: Model estimates <strong>{label}</strong>.</li>
                            </ul>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
            except Exception as pred_ex:
                logger.error(f"Inference prediction failed: {str(pred_ex)}")
                st.error(f"Failed to generate conversion score prediction: {str(pred_ex)}")

    except Exception as e:
        logger.error(f"Global error rendering customer conversion: {str(e)}")
        st.error(f"Failed to load analytics engine page: {str(e)}")
