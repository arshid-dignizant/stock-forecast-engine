import torch
import numpy as np
import pandas as pd
import redis
import json
from datetime import datetime, timedelta
from src.data import MarketDataLoader
from src.pipeline import DataPipeline
from src.features import FractionalDifferentiator, TechnicalFeatures
from src.model import HybridModel
from sklearn.preprocessing import StandardScaler

from src.utils import ConformalCalibrator

class PredictionService:
    def __init__(self, model_path, config):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.config = config
        
        # 1. Connect to Redis
        try:
            self.cache = redis.Redis(
                host=config.REDIS_HOST, 
                port=config.REDIS_PORT, 
                decode_responses=True
            )
            self.cache.ping()
            print("✅ Service Connected to Redis")
        except:
            print("⚠️ Redis connection failed. Caching disabled.")
            self.cache = None

        # 2. Load Global Model
        print(f"Loading Model from {model_path}...")
        self.model = HybridModel(
            num_channels=30, # Match config.NUM_CHANNELS
            context_window=config.CONTEXT_WINDOW,
            d_model=config.D_MODEL,
            tft_hidden=config.TFT_HIDDEN
        ).to(self.device)
        
        try:
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.model.eval()
        except Exception as e:
            print(f"❌ Model load failed: {e}")

        self.pipeline = DataPipeline(use_news=False, use_macro=True) # Unified Pipeline
    
    def get_prediction(self, ticker: str):
        """
        Lazy Loading Implementation:
        1. Check Redis
        2. If miss, Run ETL + Inference
        3. Save to Redis
        4. Return
        """
        today_str = datetime.now().strftime('%Y-%m-%d')
        cache_key = f"pred:{ticker}:{today_str}"

        # A. FAST PATH: Check Cache
        if self.cache:
            try:
                cached_res = self.cache.get(cache_key)
                if cached_res:
                    print(f"⚡ Cache Hit: {ticker}")
                    return json.loads(cached_res)
            except Exception as e:
                print(f"Cache Read Error: {e}")

        # B. SLOW PATH: On-Demand Inference
        print(f"🐢 Cache Miss: {ticker}. Running On-Demand ETL...")
        result = self._run_pipeline_on_the_fly(ticker)

        # C. Update Cache (if successful)
        if result and self.cache:
            try:
                self.cache.setex(cache_key, 86400, json.dumps(result)) # 24h TTL
            except Exception as e:
                print(f"Cache Write Error: {e}")
            
        return result

    def _run_pipeline_on_the_fly(self, ticker):
        """
        The heavy lifting: Download -> Feature Eng -> Predict
        Uses the CENTRALIZED DataPipeline to ensure logic consistency.
        Adds Conformal Calibration (Notebook Parity).
        """
        try:
            # 1. Fetch Data via Pipeline
            # We need ~200 days to be safe for Macro fills + Technicals + 64 window + 30 Callibration
            X_df, y_series = self.pipeline.get_training_data(ticker, start_date="2022-01-01", target_col='Close')
            
            if X_df is None or len(X_df) < 100: # Need extra for calibration
                print(f"Insufficient data for {ticker}")
                return None
                
            # 2. Scale
            # In strict prod, we should load a pre-fitted scaler.
            # Here we fit on history (Local approximator)
            # This is acceptable for 'Lazy' loading of new tickers not in training set
            X_raw = X_df.values
            y_raw = y_series.values.reshape(-1, 1)
            
            scaler_X = StandardScaler().fit(X_raw)
            scaler_y = StandardScaler().fit(y_raw)
            
            X_scaled = scaler_X.transform(X_raw)
            y_scaled = scaler_y.transform(y_raw).flatten()

            # 3. Calibration (Calculate Q Adjustment on recent history)
            # Mimics notebook: "Calibrating uncertainty on recent data..."
            calibration_window = 30
            context_window = 64
            
            cal_preds_low = []
            cal_preds_high = []
            cal_targets = []
            
            # Use the last N windows BEFORE the final target for calibration
            # Data: 0 ... T (Target)
            # Cal Range: T-30 ... T-1
            # But each inference needs 64 steps prior.
            
            start_cal_idx = len(X_scaled) - calibration_window - 1 
            # Ensure we have enough data before cal set
            if start_cal_idx < context_window:
                print("Not enough history for calibration, using raw quantiles.")
                q_adj = 0.0
            else:
                cal_inputs = []
                for i in range(start_cal_idx, len(X_scaled) - 1):
                   idx_start = i - context_window
                   # X[idx_start:i] -> predicts y[i] (conceptually)
                   # Wait, standard is X[0:64] -> Predicts t=64?
                   # train_manual: X_train.append(X_scaled[i : i+window]), y_train.append(y_scaled[i+window])
                   # So input ending at i, predicts i.
                   # Yes.
                   
                   cal_inputs.append(X_scaled[idx_start:i])
                   cal_targets.append(y_scaled[i])
                   
                # Batch Inference for Calibration
                cal_tensor_in = torch.tensor(np.array(cal_inputs), dtype=torch.float32).to(self.device)
                
                with torch.no_grad():
                    cal_out = self.model(cal_tensor_in)[0].cpu().numpy() # (Batch, 3)
                
                # Calibrate
                calibrator = ConformalCalibrator(alpha=0.1) # 90% Confidence
                q_adj = calibrator.calibrate(preds_low=cal_out[:, 0], preds_high=cal_out[:, 2], targets=np.array(cal_targets))
                print(f"🔍 Conformal Adjustment (q_adj): {q_adj:.4f}")

            # 4. Inference (Target)
            # Get last window
            last_window_raw = X_raw[-64:] 
            if len(last_window_raw) != 64:
                print("Window size mismatch")
                return None
                
            last_window_scaled = scaler_X.transform(last_window_raw)
            tensor_in = torch.tensor(last_window_scaled, dtype=torch.float32).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                preds = self.model(tensor_in)[0].cpu().numpy()[0]

            # 5. Decode & Apply Calibration
            # Raw Quantiles
            p_low_raw = preds[0]
            p_med_raw = preds[1]
            p_high_raw = preds[2]
            
            # Apply Q Adjustment (Expand Uncertainty)
            p_low_adj = p_low_raw - q_adj
            p_high_adj = p_high_raw + q_adj
            
            # Inverse Transform
            med_price = scaler_y.inverse_transform([[p_med_raw]])[0][0]
            low_price = scaler_y.inverse_transform([[p_low_adj]])[0][0]
            high_price = scaler_y.inverse_transform([[p_high_adj]])[0][0]
            
            last_close = y_series.iloc[-1]
            
            return {
                "ticker": ticker,
                "date": datetime.now().strftime('%Y-%m-%d'),
                "prediction": round(float(med_price), 2),
                "range": [round(float(low_price), 2), round(float(high_price), 2)],
                "last_close": round(float(last_close), 2),
                "source": "on-demand"
            }

        except Exception as e:
            print(f"Pipeline Error for {ticker}: {e}")
            return None