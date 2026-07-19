import streamlit as st
from config import logger
from utils.helper import render_page_header, render_section_title, render_status_badge, render_kpi_card, get_chart_layout
from utils.loader import DatasetLoader

# Optional: suppress warnings from statsmodels/prophet
import warnings
warnings.filterwarnings("ignore")

# Helper imports
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Time series models
try:
    import pmdarima as pm
except Exception:
    pm = None
try:
    from prophet import Prophet
except Exception:
    Prophet = None

import plotly.graph_objects as go
import plotly.express as px

def _prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare Superstore data for time‑series forecasting.
    Expected columns: 'Order Date' (date) and 'Sales' (numeric).
    Returns a DataFrame indexed by month with total sales.
    """
    if "Order Date" not in df.columns:
        st.error("Dataset must contain an 'Order Date' column.")
        return pd.DataFrame()
    df["Order Date"] = pd.to_datetime(df["Order Date"], errors="coerce")
    df = df.dropna(subset=["Order Date", "Sales"]).copy()
    df.set_index("Order Date", inplace=True)
    monthly = df["Sales"].resample("M").sum().reset_index()
    monthly.columns = ["ds", "y"]  # Prophet convention
    return monthly

def _train_arima(series: pd.Series):
    # Try pmdarima first
    if pm is not None:
        try:
            logger.info("Attempting auto_arima using pmdarima")
            model = pm.auto_arima(series, seasonal=True, m=12, trace=False, error_action="ignore")
            return ("pm", model)
        except Exception as e:
            logger.warning(f"pmdarima auto_arima fit failed: {str(e)}. Falling back to statsmodels ARIMA.")
            
    # Statsmodels ARIMA fallback
    logger.info("Using statsmodels ARIMA fallback.")
    from statsmodels.tsa.arima.model import ARIMA as StatsARIMA
    try:
        best_aic = float("inf")
        best_order = (1, 1, 1)
        best_model = None
        
        # Perform a small grid search to select a sensible order
        for p in [1, 2]:
            for d in [1]:
                for q in [0, 1]:
                    try:
                        model = StatsARIMA(series, order=(p, d, q))
                        res = model.fit()
                        if res.aic < best_aic:
                            best_aic = res.aic
                            best_order = (p, d, q)
                            best_model = res
                    except Exception:
                        continue
                        
        if best_model is None:
            model = StatsARIMA(series, order=(1, 1, 1))
            best_model = model.fit()
            
        return ("statsmodels", best_model)
    except Exception as e:
        logger.error(f"Failed to fit statsmodels ARIMA: {str(e)}")
        return None

def _train_prophet(df: pd.DataFrame):
    if Prophet is None:
        st.warning("Prophet not installed; skipping Prophet model.")
        return None
    try:
        model = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
        model.fit(df)
        return model
    except Exception as e:
        logger.error(f"Prophet training failed: {str(e)}")
        return None

def _forecast_arima(model_tuple, periods: int):
    if model_tuple is None:
        return None
    model_type, model = model_tuple
    try:
        if model_type == "pm":
            forecast = model.predict(n_periods=periods)
            return np.asarray(forecast).flatten()
        else:
            forecast = model.forecast(steps=periods)
            return np.asarray(forecast).flatten()
    except Exception as e:
        logger.error(f"ARIMA forecast failed: {str(e)}")
        return None

def _forecast_prophet(model, future: pd.DataFrame):
    if model is None:
        return None
    forecast = model.predict(future)
    return forecast

def _metrics(y_true, y_pred):
    try:
        # Convert values to 1D float arrays
        y_true = np.asarray(y_true, dtype=float).flatten()
        y_pred = np.asarray(y_pred, dtype=float).flatten()
        
        # Ensure identical lengths
        min_len = min(len(y_true), len(y_pred))
        y_true = y_true[:min_len]
        y_pred = y_pred[:min_len]
        
        # Mask non-finite values (NaN, Inf) in both true and pred
        finite_mask = np.isfinite(y_true) & np.isfinite(y_pred)
        y_true_clean = y_true[finite_mask]
        y_pred_clean = y_pred[finite_mask]
        
        if len(y_true_clean) == 0:
            return None, None, None
            
        mae = mean_absolute_error(y_true_clean, y_pred_clean)
        rmse = np.sqrt(mean_squared_error(y_true_clean, y_pred_clean))
        
        # Avoid division-by-zero for MAPE
        mape_mask = np.abs(y_true_clean) > 1e-8
        y_true_mape = y_true_clean[mape_mask]
        y_pred_mape = y_pred_clean[mape_mask]
        
        if len(y_true_mape) > 0:
            mape = np.mean(np.abs((y_true_mape - y_pred_mape) / y_true_mape)) * 100
        else:
            mape = None
            
        return mae, rmse, mape
    except Exception as e:
        logger.error(f"Error calculating time-series metrics: {str(e)}")
        return None, None, None

def render() -> None:
    """Financial Demand Forecasting (Module F) using ARIMA & Prophet.
    Shows data preview, model training, forecasts, and evaluation metrics.
    """
    render_page_header(
        "Sales Forecasting",
        "Financial Demand Engine — Time-Series Forecast & Diagnostics",
        "Sample - Superstore Dataset"
    )

    df_raw = DatasetLoader.load_dataset("superstore")
    if df_raw is None:
        st.warning("Superstore dataset not found. Upload via Data Upload page.")
        return

    st.markdown(render_status_badge("✓ Dataset Loaded", "success"), unsafe_allow_html=True)

    # Let user inspect loaded raw dataset
    with st.expander("📋 Inspect Raw Superstore Dataset Data"):
        st.dataframe(df_raw.head(), use_container_width=True)

    # Prepare time series
    ts = _prepare_data(df_raw)
    if ts.empty:
        return

    render_section_title("🗓️ Monthly Sales Overview")
    
    # Render line chart for historical sales
    fig = px.line(
        ts,
        x="ds",
        y="y",
        title="Monthly Sales (Aggregated Historical Trend)",
        color_discrete_sequence=["#E8364F"]
    )
    
    chart_layout = get_chart_layout()
    chart_layout.update(
        xaxis_title="Timeline (Months)",
        yaxis_title="Total Aggregate Sales ($)"
    )
    fig.update_layout(**chart_layout)
    st.plotly_chart(fig, use_container_width=True)

    # Train‑test split (last 12 months as test)
    train = ts.iloc[:-12]
    test = ts.iloc[-12:]

    # Visual side-by-side or stacked expanders with premium headers and metrics
    # ARIMA
    with st.expander("🔹 ARIMA Statistical Forecasting Model", expanded=True):
        with st.spinner("Fitting auto-ARIMA parameters..."):
            arima_model = _train_arima(train["y"])
            
        if arima_model:
            arima_forecast = _forecast_arima(arima_model, periods=12)
            if arima_forecast is not None:
                # Align actuals and forecast index
                arima_pred = pd.Series(arima_forecast, index=test.index)
                mae, rmse, mape = _metrics(test["y"], arima_pred)
                
                # Show key metrics in KPI cards
                mae_val = f"${mae:,.2f}" if mae is not None else "N/A"
                rmse_val = f"${rmse:,.2f}" if rmse is not None else "N/A"
                mape_val = f"{mape:.2f}%" if mape is not None else "N/A"
                
                col_m1, col_m2, col_m3 = st.columns(3)
                with col_m1:
                    render_kpi_card("Mean Absolute Error (MAE)", mae_val, "ARIMA Model Accuracy", "up")
                with col_m2:
                    render_kpi_card("Root Mean Squared Error (RMSE)", rmse_val, "Out-of-sample fit", "up")
                with col_m3:
                    render_kpi_card("Mean Absolute Percentage Error (MAPE)", mape_val, "Percentage Dev.", "up")
                
                fig_arima = go.Figure()
                fig_arima.add_trace(go.Scatter(x=train["ds"], y=train["y"], mode="lines", name="Train Series", line=dict(color="#2E86C1", width=2)))
                fig_arima.add_trace(go.Scatter(x=test["ds"], y=test["y"], mode="markers+lines", name="Actual Test Series", marker=dict(color="#1A1A2E", size=6)))
                fig_arima.add_trace(go.Scatter(x=test["ds"], y=arima_pred, mode="lines", name="ARIMA Forecast Horizon", line=dict(color="#E8364F", width=2.5, dash='dash')))
                
                arima_layout = get_chart_layout()
                arima_layout.update(
                    title="ARIMA Out-of-Sample Prediction vs Ground Truth",
                    xaxis_title="Timeline (Months)",
                    yaxis_title="Demand / Sales ($)"
                )
                fig_arima.update_layout(**arima_layout)
                st.plotly_chart(fig_arima, use_container_width=True)
        else:
            st.info("ARIMA model could not be trained.")

    # Prophet
    with st.expander("🔹 Prophet Modern Seasonal Forecasting Model", expanded=True):
        with st.spinner("Fitting Prophet seasonal components..."):
            prophet_model = _train_prophet(train)
            
        if prophet_model:
            future = prophet_model.make_future_dataframe(periods=12, freq="M")
            prophet_forecast = _forecast_prophet(prophet_model, future)
            if prophet_forecast is not None:
                # Align prediction
                pred = prophet_forecast.set_index("ds").loc[test["ds"], "yhat"]
                mae, rmse, mape = _metrics(test["y"], pred)
                
                # Show key metrics in KPI cards
                mae_val = f"${mae:,.2f}" if mae is not None else "N/A"
                rmse_val = f"${rmse:,.2f}" if rmse is not None else "N/A"
                mape_val = f"{mape:.2f}%" if mape is not None else "N/A"
                
                col_p1, col_p2, col_p3 = st.columns(3)
                with col_p1:
                    render_kpi_card("Mean Absolute Error (MAE)", mae_val, "Prophet Model Accuracy", "up")
                with col_p2:
                    render_kpi_card("Root Mean Squared Error (RMSE)", rmse_val, "Out-of-sample fit", "up")
                with col_p3:
                    render_kpi_card("Mean Absolute Percentage Error (MAPE)", mape_val, "Percentage Dev.", "up")
                
                fig_prophet = go.Figure()
                fig_prophet.add_trace(go.Scatter(x=train["ds"], y=train["y"], mode="lines", name="Train Series", line=dict(color="#27AE60", width=2)))
                fig_prophet.add_trace(go.Scatter(x=test["ds"], y=test["y"], mode="markers+lines", name="Actual Test Series", marker=dict(color="#1A1A2E", size=6)))
                fig_prophet.add_trace(go.Scatter(x=test["ds"], y=pred, mode="lines", name="Prophet Forecast Horizon", line=dict(color="#E8364F", width=2.5, dash='dash')))
                
                prophet_layout = get_chart_layout()
                prophet_layout.update(
                    title="Prophet Out-of-Sample Prediction vs Ground Truth",
                    xaxis_title="Timeline (Months)",
                    yaxis_title="Demand / Sales ($)"
                )
                fig_prophet.update_layout(**prophet_layout)
                st.plotly_chart(fig_prophet, use_container_width=True)
        else:
            st.info("Prophet model could not be trained or prophet package is not installed.")

    st.markdown("")
    st.markdown(
        """
        <div class="dash-card" style="border-left: 4px solid #E8364F; margin-top: 12px;">
            <div style="font-size: 13px; color: #5A5A6A; line-height: 1.7;">
                Forecasting holds out the final 12 months as the evaluation test horizon. Model prediction metrics (MAE, RMSE, MAPE) are calculated exactly against this test horizon.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )
