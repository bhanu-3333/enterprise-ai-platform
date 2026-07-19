# Enterprise AI Business Intelligence & Analytics Platform

A premium, production-grade SaaS-style Business Intelligence (BI) and Machine Learning workspace designed as a unified analytical hub. The platform features responsive visual styling, custom modular components, and real-time execution of deep learning, natural language processing, statistical clustering, and time-series forecasting.

---

## 📋 Problem & Solution

### The Problem
Traditional business intelligence platforms are often disconnected from actual machine learning operations. Business users look at static or basic descriptive statistics, while data scientists run models in isolated notebooks. There is a lack of a unified, premium visual interface that bridges the gap, allowing users to customize parameters, train models in real time, inspect convergence diagnostics, and run live interactive predictions on actual datasets.

### The Solution
The **Enterprise AI Business Intelligence & Analytics Platform** bridges this gap. It provides a cohesive, interactive workspace with custom-built models running directly on real datasets. By wrapping complex NumPy neural networks, PyTorch recurrent structures, scikit-learn preprocessing pipelines, and Plotly charts under a unified Streamlit server, the platform delivers an accessible, high-performance dashboard fit for live client presentations and academic demonstrations.

---

## 🚀 Key Features

The platform consists of a unified Home overview and six core operational modules:

### 1. Unified Home Hub
- High-level platform KPIs (Engines integrated, dataset sources, backend architecture, UI status).
- Core feature listings and local directory checks.
- Diagnostic checklist showing local load states for all target datasets.

### 2. Customer Conversion Engine (Module A)
- Real-time model configuration of a **Custom Perceptron** and **Multi-Layer Perceptron (MLP)** built from scratch in NumPy.
- Backpropagation options supporting **SGD, Adam, and RMSProp** optimizers, along with **Sigmoid, ReLU, and Tanh** hidden layers.
- Real-time training loop updates with BCE loss convergence curves and interactive Confusion Matrices.
- Inference form to calculate real customer conversion probability.

### 3. Sentiment & Feedback Engine (Module B)
- Real-time NLP parsing: Tokenization, Stopword Removal, Lemmatization, and Part-Of-Speech (POS) tagging.
- Embedded word space visualization comparing **Word2Vec (Gensim)** vs. a local co-occurrence factorization equivalent to **GloVe (Truncated SVD)**.
- Sentiment classification using a fitted **Logistic Regression** model trained dynamically on Amazon Reviews.
- Visual Word Clouds and Named Entity Recognition (NER).

### 4. Risk Mitigation Matrix (Module C)
- Custom deep learning recurrent layers using **PyTorch LSTM** and **PyTorch GRU** trained on transaction records.
- Outlier and anomaly profiling using unsupervised **Isolation Forest** algorithms.
- ROC diagnostic curves with calculated Area Under the Curve (AUC) and Confusion Matrices.
- Interactive transaction inspector allowing real-time selection of legitimate vs. fraudulent records.

### 5. Customer Segmentation (Module D)
- Unsupervised clustering via **K-Means, DBSCAN, or Agglomerative Clustering**.
- Dimensionality reduction algorithms including **PCA, t-SNE, and UMAP**.
- Interactive 2D cluster projection scatter plots with customizable hover tooltips.

### 6. Feature Engineering Pipeline (Module E)
- Data cleaning workspace featuring missing value highlights and duplicate row removal.
- Column preprocessing using scikit-learn's **ColumnTransformer** (One-Hot Encoding + Standard Scaling).
- Class imbalance resolution using **SMOTE** (Synthetic Minority Over-sampling Technique).
- End-to-end scikit-learn **Pipeline** demonstration combining `SelectKBest` and `SMOTE`.

### 7. Financial Demand Forecasting (Module F)
- Historical monthly sales aggregation and line charts.
- Out-of-sample forecasting using statistical **Auto-ARIMA** (`pmdarima`) and seasonal **Prophet** models.
- Side-by-side performance cards tracking **MAE, RMSE, and MAPE** validation scores on a 12-month holdout horizon.

---

## 🏗️ System Architecture

```mermaid
graph TD
    A[Raw Datasets] --> B(Dataset Loader & Validation)
    B --> C{Module Selector}

    C -->|Module A| D[NumPy Perceptron / MLP Classifier]
    C -->|Module B| E[NLP POS / NER / Embeddings / Sentiment LR]
    C -->|Module C| F[PyTorch LSTM / GRU / Isolation Forest]
    C -->|Module D| G[Clustering KMeans / DBSCAN + PCA / UMAP]
    C -->|Module E| H[Preprocessors Scale / Encode / SMOTE Pipeline]
    C -->|Module F| I[Forecasting ARIMA / Prophet Engine]

    D --> J[Streamlit Premium Visual Dashboard]
    E --> J
    F --> J
    G --> J
    H --> J
    I --> J
```

---

## 💻 Tech Stack

- **Core Framework**: Python 3.10+, Streamlit (Web Server & Routing)
- **Mathematical Processing**: NumPy, SciPy
- **Data Engineering**: Pandas, Scikit-learn
- **Deep Learning**: PyTorch (LSTM/GRU)
- **Natural Language Processing**: Gensim (Word2Vec), NLTK (Tokenization, POS, NER, WordNet), WordCloud
- **Time Series & Statistics**: Statsmodels, Prophet, Pmdarima
- **Class Balancing & Oversampling**: Imbalanced-learn (SMOTE)
- **Dimensionality Reduction**: UMAP-learn (`umap`)
- **Data Visualization**: Plotly Express & Graph Objects, Matplotlib

---

## 📊 Dataset Information

The workspace maps four real datasets located in the `datasets/` folder:

1. **Mall Customers (`Mall_Customers.csv`)**
   - *Description*: Contains demographic features (Gender, Age, Annual Income) and Spending Scores.
   - *Used by*: Module A (Conversion Engine), Module D (Customer Segmentation), Module E (Feature Engineering).

2. **Amazon Reviews (`amazon_reviews.csv`)**
   - *Description*: Textual reviews containing summaries, star ratings, and body texts.
   - *Used by*: Module B (Sentiment & Feedback Engine).

3. **Credit Card Transactions (`creditcard.csv`)**
   - *Description*: Highly imbalanced transactional vectors labeled as standard or fraudulent.
   - *Note*: File excluded from git (143 MB). Download from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place in `datasets/`.
   - *Used by*: Module C (Risk Mitigation Matrix).

4. **Superstore Sales (`Sample - Superstore.csv`)**
   - *Description*: Commercial sales transaction register with dates, locations, categories, and financials.
   - *Used by*: Module F (Financial Demand Forecasting).

---

## 📁 Folder Structure

```text
Enterprise_AI_Platform/
│
├── .streamlit/
│   └── config.toml             # Custom Light Theme styling foundation
│
├── assets/                     # Visual assets and background assets
│
├── customer_analytics/         # Module A - Custom Perceptron & MLP code
│   ├── __init__.py
│   ├── neural_network.py
│   └── utils.py
│
├── natural_language/           # Module B - Preprocessing, sentiment LR, SVD embeddings
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── embeddings.py
│   ├── sentiment.py
│   └── ner.py
│
├── risk_detection/             # Module C - PyTorch LSTM, GRU & Isolation Forest
│   ├── __init__.py
│   ├── lstm_model.py
│   ├── gru_model.py
│   └── anomaly_detection.py
│
├── dashboard/                  # Streamlit dashboard pages for all modules
│   ├── __init__.py
│   ├── home.py
│   ├── analytics.py
│   ├── nlp.py
│   ├── risk.py
│   ├── segmentation.py
│   ├── feature.py
│   └── forecasting.py
│
├── datasets/                   # Storage folder for CSV datasets
│   ├── Mall_Customers.csv
│   ├── amazon_reviews.csv
│   ├── creditcard.csv          # Not tracked in git (143 MB — download separately)
│   └── Sample - Superstore.csv
│
├── outputs/                    # Local storage folder for checkpoints and metrics
│   ├── graphs/
│   ├── models/
│   └── predictions/
│
├── utils/                      # Core utility functions
│   ├── __init__.py
│   ├── config.py               # Centralized configuration & colors
│   ├── helper.py               # Reusable CSS injectors & KPI templates
│   └── loader.py               # Cached loader & file upload wrappers
│
├── app.py                      # Streamlit application entry point & router
└── requirements.txt            # System dependencies manifest
```

---

## 🛠️ Installation

1. **Clone or Download the Repository**

2. **Initialize a Python Virtual Environment**
   ```bash
   python -m venv .venv
   ```

3. **Activate the Virtual Environment**
   - On Windows:
     ```bash
     .venv\Scripts\activate
     ```
   - On macOS/Linux:
     ```bash
     source .venv/bin/activate
     ```

4. **Install Required Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

5. **Download the Credit Card Dataset**
   - Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
   - Place it in `Enterprise_AI_Platform/datasets/`

---

## 🚀 How to Run

Launch the centralized Streamlit server from the project directory:
```bash
streamlit run app.py
```

Open your browser and navigate to the local address displayed in the terminal console (typically `http://localhost:8501`).

---

## 📸 Screenshots

### 🏠 Home Dashboard
![Home Dashboard](Enterprise_AI_Platform/assets/home.png)

---

### 🧠 Customer Analytics — Perceptron / MLP
![Customer Analytics](Enterprise_AI_Platform/assets/customer-analytics.png)

---

### 💬 NLP Analysis — Sentiment & Embeddings
![NLP Analysis](Enterprise_AI_Platform/assets/NLP-analysis.png)

---

### 🛡️ Risk Detection — LSTM / GRU / Isolation Forest
![Risk Detection](Enterprise_AI_Platform/assets/Risk-detection.png)

---

### 👥 Customer Segmentation — Clustering & PCA
![Customer Segmentation](Enterprise_AI_Platform/assets/customer-segmentation.png)

---

### 📈 Sales Forecasting — ARIMA / Prophet
![Sales Forecasting](Enterprise_AI_Platform/assets/sales-forcasting.png)