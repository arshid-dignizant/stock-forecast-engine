import os
import torch  # <--- Import torch to check availability
from dotenv import load_dotenv

# Load .env file
load_dotenv()

class Config:
    """
    Central configuration for the Stock Forecasting Engine.
    """
    # --- API Keys ---
    NEWS_API_KEY = os.getenv("NEWS_API_KEY")
    FRED_API_KEY = os.getenv("FRED_API_KEY")

    # --- Infrastructure ---
    REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
    REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
    
    # --- MLflow Configuration ---
    MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    
    # --- Model Configuration ---
    MODEL_PATH = os.getenv("MODEL_PATH", "model_artifacts/notebook_model.pth")
    
    # --- SMART DEVICE DETECTION ---
    # Check what the user wants vs what is actually available
    requested_device = os.getenv("DEVICE", "cuda")
    
    if requested_device == "cuda" and torch.cuda.is_available():
        DEVICE = "cuda"
        print("✅ Config: Using GPU (CUDA)")
    else:
        DEVICE = "cpu"
        print(f"⚠️ Config: GPU not found or not requested. Fallback to CPU.")
    
    # --- Hyperparameters ---
    CONTEXT_WINDOW = 64
    D_MODEL = 64
    TFT_HIDDEN = 64
    N_HEADS = 4
    NUM_CHANNELS = 30 

    # --- Tickers to Monitor ---
    WATCHLIST = [
        "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", 
        "ICICIBANK.NS", "SBIN.NS", "BHARTIARTL.NS", "ITC.NS"
    ]