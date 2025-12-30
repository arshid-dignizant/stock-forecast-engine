import schedule
import time
import torch
import pandas as pd
import mlflow
import redis
import json
import numpy as np
from datetime import datetime
from sklearn.preprocessing import StandardScaler

from src.config import Config
from src.model import HybridModel
from src.pipeline import DataPipeline
from src.drift import DriftDetector

def run_production_pipeline():
    print(f"\n[{datetime.now()}] 🏭 STARTING PRODUCTION PIPELINE...")
    
    # Infrastructure
    device = Config.DEVICE
    pipeline = DataPipeline(use_news=False, use_macro=True) 
    drift_detector = DriftDetector()
    
    # Redis
    try:
        cache = redis.Redis(host=Config.REDIS_HOST, port=Config.REDIS_PORT, decode_responses=True)
    except:
        cache = None

    # --- CONNECT TO MLFLOW SERVER ---
    mlflow.set_tracking_uri(Config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment("Production_Inference_Dev")

    # Load Model
    model = HybridModel(
        num_channels=30, context_window=64, d_model=64, tft_hidden=64, n_heads=4
    ).to(device)
    
    try:
        model.load_state_dict(torch.load(Config.MODEL_PATH, map_location=device))
        model.eval()
    except Exception as e:
        print(f"❌ Critical: Model Load Failed - {e}")
        return

    # Start MLflow Run
    with mlflow.start_run(run_name=f"Run_{datetime.now().date()}"):
        print(f"{'TICKER':<10} | {'PRED':<8} | {'DRIFT P-VAL':<11} | {'STATUS'}")
        
        for ticker in Config.WATCHLIST:
            try:
                # 1. ETL (Corrected Method Name: run_etl)
                df = pipeline.run_etl(ticker, start_date="2023-01-01")
                if len(df) < 64: continue
                
                features = pipeline.get_feature_list(df)
                if len(features) != 30: continue
                
                data_np = df[features].values
                scaler_X = StandardScaler(); scaler_X.fit(data_np)
                scaler_y = StandardScaler(); scaler_y.fit(df['Close'].values.reshape(-1, 1))
                
                # 2. Prepare Inference Data
                inference_raw = data_np[-64:]
                inference_scaled = scaler_X.transform(inference_raw)
                
                # 3. Drift Check (Logs to MLflow internally)
                is_drift, p_val = drift_detector.check_drift(inference_scaled, ticker)
                
                # 4. Inference
                input_tensor = torch.tensor(inference_scaled, dtype=torch.float32).unsqueeze(0).to(device)
                with torch.no_grad():
                    preds = model(input_tensor)[0].cpu().numpy()[0]

                # 5. Process & Filter
                raw_med = scaler_y.inverse_transform([[preds[1]]])[0][0]
                raw_low = scaler_y.inverse_transform([[preds[0] - 0.5]])[0][0]
                raw_high = scaler_y.inverse_transform([[preds[2] + 0.5]])[0][0]
                last_close = df['Close'].iloc[-1]
                
                # Reality Filter (5% Clamp)
                raw_pct = ((raw_med - last_close) / last_close) * 100
                MAX_MOVE = 5.0
                shift = 0.0
                note = "OK"
                if abs(raw_pct) > MAX_MOVE:
                    direction = 1 if raw_pct > 0 else -1
                    clamped = last_close * (1 + (direction * MAX_MOVE / 100))
                    shift = clamped - raw_med
                    note = "Clamped"
                
                final_med = raw_med + shift
                final_low = raw_low + shift
                final_high = raw_high + shift
                
                # 6. Log Prediction & Close to MLflow
                mlflow.log_metric(f"{ticker}_pred", final_med)
                mlflow.log_metric(f"{ticker}_close", last_close)
                
                result = {
                    "ticker": ticker,
                    "date": datetime.now().strftime('%Y-%m-%d'),
                    "last_close": round(last_close, 2),
                    "prediction": round(float(final_med), 2),
                    "range": [round(float(final_low), 2), round(float(final_high), 2)],
                    "drift_warning": is_drift,
                    "note": note
                }
                
                if cache:
                    key = f"pred:{ticker}:{datetime.now().strftime('%Y-%m-%d')}"
                    cache.setex(key, 86400, json.dumps(result))

                status = "🚨 DRIFT" if is_drift else "✅ OK"
                print(f"{ticker:<10} | {round(final_med,1):<8} | {p_val:.5f}     | {status}")

            except Exception as e:
                print(f"❌ {ticker}: {e}")

if __name__ == "__main__":
    print("🚀 Production Scheduler Initialized")
    run_production_pipeline()
    schedule.every().day.at("16:30").do(run_production_pipeline)
    while True:
        schedule.run_pending()
        time.sleep(60)