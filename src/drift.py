import numpy as np
from scipy.stats import ks_2samp
import mlflow
import os
from src.config import Config

class DriftDetector:
    def __init__(self, reference_data_path="model_artifacts/ref_data.npy"):
        self.ref_path = reference_data_path
        self.reference_data = None
        
        # --- CONNECT TO MLFLOW SERVER ---
        mlflow.set_tracking_uri(Config.MLFLOW_TRACKING_URI)
        
        # Load baseline data (saved during last training)
        if os.path.exists(reference_data_path):
            try:
                self.reference_data = np.load(reference_data_path)
            except:
                print("⚠️ Could not load reference data.")

    def check_drift(self, current_features: np.ndarray, ticker: str):
        """
        Compare current inference data (Last Window) vs Training Data distribution.
        Checks each feature independently.
        """
        if self.reference_data is None: 
            return False, 1.0

        # Ref Data: (N_Samples, 30)
        # Curr Data: (64, 30) - We take the mean or just all points?
        # KS Test compares two distributions.
        
        n_features = self.reference_data.shape[1]
        drifted_features = 0
        p_values = []
        
        for i in range(n_features):
            ref_dist = self.reference_data[:, i]
            curr_dist = current_features[:, i] # 64 points
            
            # KS Test
            try:
                stat, p_val = ks_2samp(ref_dist, curr_dist)
                p_values.append(p_val)
                if p_val < 0.01: # Strict threshold
                    drifted_features += 1
            except:
                pass
        
        # Heuristic: If > 20% of features drift, the model is invalid
        drift_ratio = drifted_features / n_features
        drift_detected = drift_ratio > 0.2
        avg_p = np.mean(p_values) if p_values else 1.0
        
        # Log to MLflow
        mlflow.log_metric(f"{ticker}_drift_ratio", drift_ratio)
        mlflow.log_param(f"{ticker}_drift_status", "DRIFT" if drift_detected else "STABLE")
        
        if drift_detected:
            print(f"🚨 DRIFT ALERT: {ticker} ({drifted_features}/{n_features} features drifted).")
            
        return drift_detected, avg_p

    def update_reference(self, new_data: np.ndarray):
        """Called after manual retraining to save new baseline"""
        np.save(self.ref_path, new_data)
        print(f"✅ Drift reference updated at {self.ref_path}")