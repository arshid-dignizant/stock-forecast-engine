import torch
import torch.optim as optim
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler

from src.config import Config
from src.model import HybridModel
from src.pipeline import DataPipeline
from src.drift import DriftDetector
from src.utils import PinballLoss # Ensure you have this class in utils.py

def manual_retrain(ticker="RELIANCE.NS", epochs=5, lr=0.0001):
    print(f"🔧 STARTING MANUAL RETRAINING for {ticker}...")
    device = Config.DEVICE
    
    # 1. Fetch Fresh Data (Last 2 Years)
    # 1. Fetch Fresh Data (Last 2 Years)
    pipeline = DataPipeline(use_news=False, use_macro=True)
    
    
    # Use the new helper to get separated X and y
    # We want y to be the 'Close' price
    X_df, y_series = pipeline.get_training_data(ticker, start_date="2022-01-01", target_col='Close')
    
    if X_df is None or len(X_df) < Config.CONTEXT_WINDOW + 10:
        print("❌ Not enough data to train.")
        return

    # 2. Process Features & Target
    X_raw = X_df.values
    y_raw = y_series.values.reshape(-1, 1) # (N, 1)
    
    # Independent Scalers (Important!)
    scaler_X = StandardScaler()
    X_scaled = scaler_X.fit_transform(X_raw)
    
    scaler_y = StandardScaler()
    y_scaled = scaler_y.fit_transform(y_raw) # Scale target (Close price)
    
    # 3. Prepare Tensors (Sliding Window)
    X_train, y_train = [], []
    window = Config.CONTEXT_WINDOW # 64
    
    # Create training sequences
    # We predict the CLOSE price at t (or t+1? usually next step)
    # The existing code seemed to want next step.
    # Let's align: X[0:64] -> Predict y[64] (The 65th step)
    
    for i in range(len(X_scaled) - window):
        # Input: 64 steps of FEATURES
        X_train.append(X_scaled[i : i+window])
        
        # Target: The target value AT step i+window (Next step relative to window end)
        y_train.append(y_scaled[i+window]) 

    X_tensor = torch.tensor(np.array(X_train), dtype=torch.float32).to(device)
    y_tensor = torch.tensor(np.array(y_train), dtype=torch.float32).to(device)
    
    # Debug info
    print(f"Tensor Shapes - X: {X_tensor.shape}, y: {y_tensor.shape}")
    
    # 4. Load Existing Model
    model = HybridModel(
        num_channels=30, context_window=64, d_model=64, tft_hidden=64, n_heads=4
    ).to(device)
    
    if os.path.exists(Config.MODEL_PATH):
        print("Loading existing weights...")
        model.load_state_dict(torch.load(Config.MODEL_PATH, map_location=device))
    
    # 5. Training Loop
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = PinballLoss(quantiles=[0.1, 0.5, 0.9])
    
    print(f"Training on {len(X_train)} samples for {epochs} epochs...")
    for epoch in range(epochs):
        optimizer.zero_grad()
        output, _ = model(X_tensor)
        # Pinball loss needs (Batch, 3) vs (Batch)
        loss = criterion(output, y_tensor)
        loss.backward()
        optimizer.step()
        print(f"Epoch {epoch+1}: Loss {loss.item():.6f}")
        
    # 6. Save Artifacts
    if os.path.dirname(Config.MODEL_PATH):
        os.makedirs(os.path.dirname(Config.MODEL_PATH), exist_ok=True)
    
    torch.save(model.state_dict(), Config.MODEL_PATH)
    print(f"✅ New model saved to {Config.MODEL_PATH}")
    
    # 7. Update Drift Reference
    # We save the most recent data as the new "Normal"
    # Note: Drift expects (N, Features). X_scaled is (N, Features).
    detector = DriftDetector()
    detector.update_reference(X_scaled[-100:]) # Save last 100 days as reference

if __name__ == "__main__":
    # You can change the ticker to whatever your primary index/stock is
    manual_retrain("RELIANCE.NS", epochs=10)