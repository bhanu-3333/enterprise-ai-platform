import logging
from pathlib import Path
from typing import Dict, Any

# Configure standard logging format
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("EnterpriseAIPlatform")

# Base Directories using Pathlib (OS-independent)
BASE_DIR: Path = Path(__file__).resolve().parent
DATASETS_DIR: Path = BASE_DIR / "datasets"
OUTPUTS_DIR: Path = BASE_DIR / "outputs"
GRAPHS_DIR: Path = OUTPUTS_DIR / "graphs"
PREDICTIONS_DIR: Path = OUTPUTS_DIR / "predictions"
MODELS_DIR: Path = OUTPUTS_DIR / "models"

# Ensure directories exist with parent creation
for directory in [DATASETS_DIR, OUTPUTS_DIR, GRAPHS_DIR, PREDICTIONS_DIR, MODELS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Datasets file configurations (Single source of truth)
DATASETS: Dict[str, Dict[str, Any]] = {
    "mall_customers": {
        "filename": "Mall_Customers.csv",
        "path": DATASETS_DIR / "Mall_Customers.csv",
        "name": "Mall Customer Segmentation",
        "description": "Used for Customer Conversion Engine (Neural Networks) & Customer Segmentation (Clustering)."
    },
    "amazon_reviews": {
        "filename": "amazon_reviews.csv",
        "path": DATASETS_DIR / "amazon_reviews.csv",
        "name": "Amazon Reviews",
        "description": "Used for Sentiment & Feedback Engine (NLP: Sentiment, TF-IDF, POS, NER, Word Embeddings)."
    },
    "creditcard": {
        "filename": "creditcard.csv",
        "path": DATASETS_DIR / "creditcard.csv",
        "name": "Credit Card Fraud Detection",
        "description": "Used for Risk Mitigation Matrix (LSTM, GRU, Anomaly Detection) & Feature Engineering."
    },
    "superstore": {
        "filename": "Sample - Superstore.csv",
        "path": DATASETS_DIR / "Sample - Superstore.csv",
        "name": "Superstore Sales",
        "description": "Used for Feature Engineering & Financial Demand Forecasting (ARIMA, Prophet)."
    }
}

# UI Theme Config
UI_COLORS: Dict[str, str] = {
    "primary": "#E8364F",      # Rose/red accent
    "secondary": "#FF6B81",    # Lighter rose
    "bg_dark": "#FAF9F7",       # Warm off-white background
    "card_dark": "#FFFFFF",     # White cards
    "accent": "#E8364F",       # Rose accent
    "success": "#27AE60"       # Clean green for positive flags
}

# Page titles matching sidebar
PAGES: Dict[str, str] = {
    "home": "Home Overview",
    "analytics": "Customer Analytics",
    "nlp": "NLP Analysis",
    "risk": "Risk Detection",
    "segmentation": "Customer Segmentation",
    "feature": "Feature Engineering",
    "forecasting": "Sales Forecasting"
}
