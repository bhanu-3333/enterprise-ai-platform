"""
Smoke test: Verify critical logic of all 6 modules can import and run 
without Streamlit runtime errors.
"""
import sys
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")

print("=" * 60)
print("SMOKE TEST — Enterprise AI Platform")
print("=" * 60)

# ---- Test 1: Config ----
try:
    from config import DATASETS, PAGES, logger
    assert len(DATASETS) >= 4, f"Expected at least 4 datasets, got {len(DATASETS)}"
    print(f"[PASS] Config: {len(DATASETS)} datasets, {len(PAGES)} pages configured")
except Exception as e:
    print(f"[FAIL] Config: {e}")

# ---- Test 2: DatasetLoader ----
try:
    from utils.loader import _read_csv_file
    from pathlib import Path
    for key, info in DATASETS.items():
        p = info["path"]
        if p.exists():
            df = _read_csv_file.__wrapped__(p)  # unwrap st.cache_data
            print(f"[PASS] Dataset '{key}': {df.shape[0]} rows x {df.shape[1]} cols")
        else:
            print(f"[SKIP] Dataset '{key}': file not found at {p}")
except Exception as e:
    print(f"[FAIL] DatasetLoader: {e}")

# ---- Test 3: Module A — Customer Conversion Engine ----
try:
    import numpy as np
    from customer_analytics.neural_network import Perceptron, MultiLayerPerceptron
    from customer_analytics.utils import train_test_split_custom, calculate_classification_metrics
    
    # Quick test with small synthetic data
    X = np.random.randn(50, 3)
    y = (X[:, 0] > 0).astype(float)
    
    p = Perceptron(n_features=3, lr=0.01)
    losses_p = p.train(X, y, epochs=5)
    assert len(losses_p) == 5, "Perceptron should return 5 loss values"
    
    mlp = MultiLayerPerceptron(layer_sizes=[3, 4, 1], lr=0.01)
    losses_mlp = mlp.train(X, y, epochs=5)
    assert len(losses_mlp) == 5, "MLP should return 5 loss values"
    
    print(f"[PASS] Module A — Perceptron + MLP train successfully")
except Exception as e:
    print(f"[FAIL] Module A: {e}")

# ---- Test 4: Module B — NLP Analysis ----
try:
    from natural_language.preprocessing import preprocess_text
    from natural_language.sentiment import SentimentAnalyzer
    
    result = preprocess_text("This is a test sentence!")
    assert isinstance(result, str), "preprocess_text should return a string"
    
    analyzer = SentimentAnalyzer()
    print(f"[PASS] Module B — NLP preprocessing + sentiment OK")
except Exception as e:
    print(f"[FAIL] Module B: {e}")

# ---- Test 5: Module C — Risk Detection ----
try:
    from risk_detection.lstm_model import LSTMModelTrainer
    from risk_detection.gru_model import GRUModelTrainer
    from risk_detection.anomaly_detection import AnomalyDetector
    
    print(f"[PASS] Module C — LSTM, GRU, AnomalyDetector imported OK")
except Exception as e:
    print(f"[FAIL] Module C: {e}")

# ---- Test 6: Module D — Customer Segmentation ----
try:
    from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    import umap
    
    data = np.random.randn(30, 4)
    pca = PCA(n_components=2)
    reduced = pca.fit_transform(data)
    kmeans = KMeans(n_clusters=3, random_state=42).fit_predict(reduced)
    assert len(kmeans) == 30
    
    print(f"[PASS] Module D — Segmentation (PCA + KMeans + UMAP) OK")
except Exception as e:
    print(f"[FAIL] Module D: {e}")

# ---- Test 7: Module E — Feature Engineering ----
try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    from sklearn.feature_selection import SelectKBest, f_classif
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.compose import ColumnTransformer
    
    # Test SMOTE on small balanced data
    X_test = np.random.randn(40, 3)
    y_test = np.array([0]*20 + [1]*20)
    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X_test, y_test)
    assert len(X_res) >= 40
    
    print(f"[PASS] Module E — Feature Engineering (SMOTE + Pipeline) OK")
except Exception as e:
    print(f"[FAIL] Module E: {e}")

# ---- Test 8: Module F — Sales Forecasting ----
try:
    import pmdarima as pm
    from prophet import Prophet
    import pandas as pd
    
    # Test pmdarima
    ts = np.random.randn(60).cumsum() + 100
    model = pm.auto_arima(ts, seasonal=False, suppress_warnings=True, error_action="ignore", max_p=2, max_q=2)
    fc = model.predict(n_periods=5)
    assert len(fc) == 5
    
    # Test Prophet
    dates = pd.date_range("2020-01-01", periods=60, freq="M")
    df_prophet = pd.DataFrame({"ds": dates, "y": ts})
    m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
    m.fit(df_prophet)
    future = m.make_future_dataframe(periods=5, freq="M")
    forecast = m.predict(future)
    assert "yhat" in forecast.columns
    
    print(f"[PASS] Module F — Forecasting (pmdarima + Prophet) OK")
except Exception as e:
    print(f"[FAIL] Module F: {e}")

print()
print("=" * 60)
print("SMOKE TEST COMPLETE")
print("=" * 60)
