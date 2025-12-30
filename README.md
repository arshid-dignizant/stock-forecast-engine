# Advanced Stock Forecasting Engine

A production-ready stock prediction system leveraging **Transformer-based Time Series Forecasting** (PatchTST + TFT), **Semantic Analysis** (FinBERT), and **Conformal Prediction** for robust uncertainty quantification.

## 🚀 Key Features

- **Hybrid Model Architecture**: Combines **PatchTST** (Channel-Independent Transformers) for long-term dependencies with **TFT** (Temporal Fusion Transformer) components for variable selection.
- **Advanced Feature Engineering**:
  - **Microstructure**: Volume Pressure, Corwin-Schultz Spread.
  - **Stationarity**: Fractional Differentiation (`FracDiff`) to preserve memory while removing non-stationarity.
  - **Sentiment**: FinBERT embeddings from financial news titles (via NewsAPI).
  - **Macroeconomics**: Integration of FRED references (CPI, GDP, Fed Rate).
- **Uncertainty Quantification**: Implements **Conformal Prediction** (CQR) to provide mathematically valid prediction intervals (e.g., 90% confidence), adaptive to recent market volatility.
- **Production Stack**:
  - **FastAPI**: High-performance inference server.
  - **Redis**: Caching layer for sub-millisecond repeated lookups.
  - **MLflow**: Experiment tracking and concept drift monitoring.
  - **Docker**: Fully containerized microservices architecture.

## 🛠️ Tech Stack

- **Language**: Python 3.10+
- **ML Framework**: PyTorch
- **Data**: YFinance, FRED API, NewsAPI
- **Backend**: FastAPI, Uvicorn
- **Infra**: Docker Compose, Redis

## 📂 Project Structure

```
stock-forecast-engine/
├── src/
│   ├── data.py              # Data Loaders (Market, Macro, News)
│   ├── features.py          # Feature Engineering (Tech, Micro, Sent, FracDiff)
│   ├── pipeline.py          # Centralized ETL Logic
│   ├── model.py             # Hybrid Model Architecture (PatchTST + TFT)
│   ├── inference_service.py # Inference Logic with Conformal Calibration
│   ├── train_manual.py      # Training Script
│   ├── drift.py             # Concept Drift Detection
│   ├── utils.py             # Loss Functions & Calibration Utils
│   ├── config.py            # Configuration
│   └── app.py               # FastAPI Entrypoint
├── model_artifacts/         # Trained PyTorch Models
├── docker-compose.yml       # Service Orchestration
├── requirements.txt         # Python Dependencies
└── Advanced_Stock_Forecasting.ipynb # Research Notebook
```

## 🚀 Quick Start

### Prerequisites

- Docker & Docker Compose
- API Keys (Optional but recommended for full features):
  - `NEWS_API_KEY` (from newsapi.org)
  - `FRED_API_KEY` (from stlouisfed.org)

### 1. Environment Setup

Create a `.env` file in the root directory:

```env
NEWS_API_KEY=your_news_key_here
FRED_API_KEY=your_fred_key_here
REDIS_HOST=stock-redis
REDIS_PORT=6379
MLFLOW_TRACKING_URI=http://stock-mlflow:5000
```

### 2. Run with Docker

Build and start the entire stack:
```bash
docker compose up --build
```

Access the API documentation at: **http://localhost:8000/docs**

### 3. Run Manually (Local Dev)

Install dependencies:
```bash
# Create virtual env
python -m venv env
.\env\Scripts\activate

# Install
pip install -r requirements.txt
```

Run Training:
```bash
python src/train_manual.py
```

Run API:
```bash
uvicorn src.app:app --reload
```

## 📡 API Usage

**Endpoint**: `POST /predict`

**Request**:
```json
{
  "ticker": "RELIANCE.NS"
}
```

**Response**:
```json
{
  "ticker": "RELIANCE.NS",
  "date": "2025-12-30",
  "prediction": 2517.50,
  "range": [2480.20, 2550.80],
  "last_close": 2510.00,
  "source": "on-demand"
}
```

## 🧠 Model Details

The model takes in a lookback window of **64 days** with **30 features**, including:
- **Price**: Close, Open, High, Low, Volume
- **Volatility**: VIX, ATR, BB Width
- **Momentum**: RSI, MACD, ADX
- **Microstructure**: Illiquidity, Volume Pressure
- **Macro**: US CPI, GDP, Fed Rate
- **Sentiment**: 10-dim FinBERT Embeddings

It outputs 3 quantiles (10th, 50th, 90th), which are then adjusted using conformal calibration based on the error distribution of the last 30 time steps.
